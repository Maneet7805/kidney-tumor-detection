"""Prepare KiTS23 data: save the chosen slices of the chosen cases.

Output per slice in data/slices: case_XXXXX_zNNN.png (16-bit, raw value + 2048)
and the 0/255 masks ..._kidney.png and ..._tumor.png
Run: python prepare_data.py
"""
import subprocess
import urllib.request
from pathlib import Path

import nibabel as nib
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
TMP = ROOT.parent / "extra" / "raw_downloads"   # 12 GB of downloads, kept outside the submission
OUT = ROOT / "data" / "slices"
OFFSET = 2048   # PNG cannot store negative values; phase1.load_slices subtracts it again
# The final image set (test patients: 114 and 516). Rule: tumour clearly visible (CNR >= 1.8), up to 8 slices per
# patient, at least 4. Then patient 60 and slice 56/58 were removed because their segmentation scored too low.
# 17 Dec: the truth is the KIDNEY TUMOUR only (label 2); a cyst (label 3) is not our organ. So patient 465 and slices
# 178/68, 69, 72 (cyst only) are gone, and 7 slices were added in training patients 56, 178, 192 by the same rule
# but CNR >= 1.5 (the 1.8 rule gives only 1 more), largest tumour first, fewest-slices patient first: 40 training slices.
SLICES = {
    42: [87, 89, 92, 95, 97, 99, 109, 116],
    56: [57, 58, 60, 61, 62, 63, 65],
    114: [138, 139, 140, 141, 142],
    178: [56, 57, 58, 59],
    192: [39, 41, 43, 44, 45, 46],
    516: [31, 34, 42, 45, 48, 51, 54, 59],
    572: [369, 370, 371, 372, 373, 374, 376, 377],
    582: [78, 79, 86, 87, 88, 89, 90],
}
# Phase 3 "no tumour" rows. Rule: kidney visible (500 px or more), no tumour or cyst on the slice or the 4 slices
# either side, evenly spaced, 2 per training patient and 2 per extra test patient. Training patients without such
# slices give none. Cases 5 and 50 (15 Dec, 4 more training slices) are the two lowest-numbered scans already
# on disk that nobody uses. Test patients 114 and 516 have none, so the three lowest-numbered downloaded cases in nobody's set stand in for testing.
NO_TUMOUR = {
    "train": {42: [168, 174], 56: [40, 42], 192: [67, 69], 572: [252, 263], 582: [62, 70], 5: [414, 610], 50: [35, 43]},
    "test": {8: [59, 65], 25: [11, 19], 41: [7, 17]},
}
NO_TUMOUR_OUT = ROOT / "data" / "slices_no_tumour"   # its own folder, so Phase 1 and 2 results do not change
LOCAL = ROOT.parents[1] / "data" / "kits23"          # scans already downloaded for the case search
SLICES_PER_CASE, MIN_GAP = 6, 5              # used by pick_slices (the selection scripts)
IMG_URL = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/case_{:05d}.nii.gz"


def get_labels():
    """Shallow-clone the KiTS23 repo (it holds segmentation.nii.gz for every case)."""
    if not TMP.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/neheller/kits23", str(TMP)], check=True)


def get_imaging(case):
    """Download imaging.nii.gz for one case next to its labels; return (ct_path, seg_path)."""
    folder = TMP / "dataset" / f"case_{case:05d}"
    ct = folder / "imaging.nii.gz"
    local = LOCAL / "images" / f"case_{case:05d}.nii.gz"
    if local.exists():
        return local, folder / "segmentation.nii.gz"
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


def save_png(case, z, raw, kidney, tumor, out=OUT):
    """One slice as PNG files: the image keeps every raw value, the masks are black and white."""
    name = out / f"case_{case:05d}_z{z:03d}"
    image = (raw + OFFSET).astype(np.uint16)
    assert np.array_equal(image.astype(np.float32) - OFFSET, raw), f"values do not fit in {name.name}"
    for suffix, picture in (("", image), ("_kidney", kidney.astype(np.uint8) * 255),
                            ("_tumor", tumor.astype(np.uint8) * 255)):
        assert cv2.imwrite(f"{name}{suffix}.png", picture), f"could not write {name.name}{suffix}"


def pick_no_tumour(seg, count=2):
    """Evenly spaced slices that show kidney and are at least 5 slices from any tumour or cyst."""
    lesion = np.nonzero((seg >= 2).any((0, 1)))[0]
    kidney = (seg == 1).sum((0, 1))
    free = [z for z in range(seg.shape[2]) if kidney[z] >= 500 and np.abs(lesion - z).min() >= 5]
    return [free[int((i + 0.5) * len(free) / count)] for i in range(count)] if len(free) >= count else free


def save_slices(case, zs, out=OUT):
    """Save the listed slices of one case."""
    ct_path, seg_path = get_imaging(case)
    raw, seg = load_upright(ct_path), load_upright(seg_path).astype(np.uint8)
    assert raw.shape == seg.shape and raw.shape[:2] == (512, 512), f"unexpected shape {raw.shape}"
    for z in zs:
        assert out == OUT or not (seg[:, :, z] >= 2).any(), f"case {case} slice {z} has a tumour"
        save_png(case, z, raw[:, :, z], seg[:, :, z] > 0, seg[:, :, z] == 2, out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    get_labels()
    for case, zs in SLICES.items():
        save_slices(case, zs)
    print(f"{len(list(OUT.glob('case_*_z???.png')))} slices in {OUT}")
    for split, cases in NO_TUMOUR.items():
        (NO_TUMOUR_OUT / split).mkdir(parents=True, exist_ok=True)
        for case, zs in cases.items():
            save_slices(case, zs, NO_TUMOUR_OUT / split)


if __name__ == "__main__":
    main()
