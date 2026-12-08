"""Prepare KiTS23 data: take 12 cases from number 100 and save the 6 largest-tumor slices of each.

Output: data/slices/case_XXXXX_zNNN.npz with keys raw, kidney, tumor, case, z
Run: python prepare_data.py
"""
import subprocess
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

ROOT = Path(__file__).resolve().parent
TMP = ROOT.parent / "extra" / "raw_downloads"   # 12 GB of downloads, kept outside the submission
OUT = ROOT / "data" / "slices"
FIRST_CASE, N_CASES = 100, 12                # a case that cannot be used is replaced by the next number
SLICES_PER_CASE, MIN_GAP = 6, 5              # 6 slices, at least 5 apart in z
IMG_URL = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/case_{:05d}.nii.gz"


def get_labels():
    """Shallow-clone the KiTS23 repo (it holds segmentation.nii.gz for every case)."""
    if not TMP.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/neheller/kits23", str(TMP)], check=True)


def get_imaging(case):
    """Download imaging.nii.gz for one case next to its labels; return (ct_path, seg_path)."""
    folder = TMP / "dataset" / f"case_{case:05d}"
    ct = folder / "imaging.nii.gz"
    if not ct.exists():
        urllib.request.urlretrieve(IMG_URL.format(case), ct)
    return ct, folder / "segmentation.nii.gz"


def load_upright(path):
    """Load a NIfTI as RAS array (x, y, z), then make each axial slice [row=anterior->posterior, col] upright."""
    arr = nib.as_closest_canonical(nib.load(path)).get_fdata(dtype=np.float32)
    return np.flip(arr.transpose(1, 0, 2), axis=0)     # (H, W, Z), anterior at the top


def pick_slices(tumor_area):
    """Greedy: z indices with the largest tumor area, each >= gap apart from those already chosen.
    Small tumors span <26 slices, so if 6 slices do not fit with gap 5 the gap is relaxed (3, 2, 1)
    instead of dropping the case (otherwise 10 of the first 20 cases would be skipped)."""
    for gap in (MIN_GAP, 3, 2, 1):
        chosen = []
        for z in np.argsort(tumor_area)[::-1]:
            if tumor_area[z] == 0 or len(chosen) == SLICES_PER_CASE:
                break
            if all(abs(z - c) >= gap for c in chosen):
                chosen.append(int(z))
        if len(chosen) == SLICES_PER_CASE:
            break
    return chosen


def process_case(case):
    """Save the chosen slices of one case; return their z list (empty if the case has too few tumor slices)."""
    ct_path, seg_path = get_imaging(case)
    raw, seg = load_upright(ct_path), load_upright(seg_path).astype(np.uint8)
    assert raw.shape == seg.shape and raw.shape[:2] == (512, 512), f"unexpected shape {raw.shape}"
    zs = pick_slices((seg >= 2).sum(axis=(0, 1)))      # tumor = labels 2 (tumor) + 3 (cyst)
    if len(zs) < SLICES_PER_CASE:
        return []
    for z in zs:
        np.savez_compressed(OUT / f"case_{case:05d}_z{z:03d}.npz", raw=raw[:, :, z],
                            kidney=seg[:, :, z] > 0, tumor=seg[:, :, z] >= 2, case=case, z=z)
    return zs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    get_labels()
    done, case = [], FIRST_CASE
    while len(done) < N_CASES:
        try:
            ok = bool(process_case(case))
        except Exception as e:                       # failed download etc: skip, take the next case number
            print(f"case {case} skipped: {e}")
            ok = False
        if ok:
            done.append(case)
        else:
            print(f"case {case} skipped (no usable tumor slices or error); trying the next number")
        case += 1
    files = sorted(OUT.glob("case_*.npz"))
    px = np.array([np.load(f)["tumor"].sum() for f in files])
    print(f"cases {done}: {len(files)} slices, tumor px min/median/max = {px.min()}/{int(np.median(px))}/{px.max()}")


if __name__ == "__main__":
    main()
