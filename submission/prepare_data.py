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
SLICES = {
    42: [87, 89, 92, 95, 97, 99, 109, 116],
    56: [60, 61, 62, 63, 65],
    114: [138, 139, 140, 141, 142],
    178: [57, 68, 69, 72],
    192: [39, 43, 44, 45],
    465: [51, 52, 53, 54, 55, 58, 59, 60],
    516: [31, 34, 42, 45, 48, 51, 54, 59],
    572: [369, 370, 371, 372, 373, 374, 376, 377],
    582: [78, 79, 86, 87, 88, 89, 90],
}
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


def save_png(case, z, raw, kidney, tumor):
    """One slice as PNG files: the image keeps every raw value, the masks are black and white."""
    name = OUT / f"case_{case:05d}_z{z:03d}"
    image = (raw + OFFSET).astype(np.uint16)
    assert np.array_equal(image.astype(np.float32) - OFFSET, raw), f"values do not fit in {name.name}"
    for suffix, picture in (("", image), ("_kidney", kidney.astype(np.uint8) * 255),
                            ("_tumor", tumor.astype(np.uint8) * 255)):
        assert cv2.imwrite(f"{name}{suffix}.png", picture), f"could not write {name.name}{suffix}"


def save_slices(case, zs):
    """Save the listed slices of one case."""
    ct_path, seg_path = get_imaging(case)
    raw, seg = load_upright(ct_path), load_upright(seg_path).astype(np.uint8)
    assert raw.shape == seg.shape and raw.shape[:2] == (512, 512), f"unexpected shape {raw.shape}"
    for z in zs:
        save_png(case, z, raw[:, :, z], seg[:, :, z] > 0, seg[:, :, z] >= 2)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    get_labels()
    for case, zs in SLICES.items():
        save_slices(case, zs)
    print(f"{len(list(OUT.glob('case_*_z???.png')))} slices in {OUT}")


if __name__ == "__main__":
    main()
