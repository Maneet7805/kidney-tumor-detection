"""
CheckImageRule.py - do my chosen images follow the image-selection rule?   READ ONLY.

The rule (from the handover of the pull request):
    1. tumour in the slice            >= 4000 px
    2. organ (kidney + tumour)        >= 1000 px     (cyst is NOT counted as organ)
    3. cyst                           <= 25% of (kidney + tumour + cyst)
    4. at most 3 slices per patient (in one set)
    5. slices of the same patient     >= 5 mm apart  (slice distance x voxel gap in the header)
Also checked: no patient is in both the train and the test set.

It works from the SEGMENTATION FILES, not from the numbers saved in the CSV, so it is an
independent check. The ground truth is used only for this check. Nothing in the dataset is changed.

Two kinds of list are understood:
    selected_slices.csv          columns: image_id, set, case, slice          (one slice per row)
    selected_slices_designB.csv  columns: set, case, slices                   (slices separated by spaces)

Set CSV_FILES below. The check does not run any algorithm and does not touch test results.
"""
import csv
import os
from pathlib import Path

import numpy as np
import nibabel as nib

# ---------------- SETTINGS ----------------
DATASET_ROOT = Path(os.environ.get("KITS23_DATASET", r"C:\IPPR Assignment\IPPR_Kidney_Tumour\kits23\dataset"))
HERE = Path(__file__).resolve().parent                                   # CSV files are looked up next to this script
CSV_FILES = ["selected_slices.csv"]                                      # files that are not found are skipped
SETS_TO_CHECK = ["train", "test"]

MIN_TUMOR_PX = 4000
MIN_ORGAN_PX = 1000
MAX_CYST_FRACTION = 0.25
MAX_SLICES_PER_PATIENT = 3
MIN_GAP_MM = 5.0
LABEL_KIDNEY, LABEL_TUMOR, LABEL_CYST = 1, 2, 3      # KiTS23 labels (cyst is not counted as tumour)


def read_list(path):
    """Return a list of (set, case, slice) from either kind of CSV."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if "slice" in r and r["slice"]:
                rows.append((r["set"], int(r["case"]), int(r["slice"])))
            else:
                for z in r["slices"].split():
                    rows.append((r["set"], int(r["case"]), int(z)))
    return rows


_cache = {}


def case_facts(case):
    """Per-slice tumour, kidney and cyst pixel counts of one case, and the slice gap in mm."""
    if case in _cache:
        return _cache[case]
    folder = DATASET_ROOT / f"case_{case:05d}"
    seg_files = sorted(folder.glob("segmentation.nii*"))
    img_files = sorted(folder.glob("imaging.nii*"))
    if not seg_files or not img_files:
        _cache[case] = None
        return None
    scan = nib.load(img_files[0])
    codes = nib.aff2axcodes(scan.affine)
    axis = next((a for a, c in enumerate(codes) if c in ("S", "I")), None)
    labels = np.moveaxis(np.asanyarray(nib.load(seg_files[0]).dataobj), axis, 0)
    facts = {"tumor": (labels == LABEL_TUMOR).sum(axis=(1, 2)),
             "kidney": (labels == LABEL_KIDNEY).sum(axis=(1, 2)),
             "cyst": (labels == LABEL_CYST).sum(axis=(1, 2)),
             "gap": float(scan.header.get_zooms()[axis])}
    _cache[case] = facts
    return facts


def check_file(path):
    rows = [r for r in read_list(path) if r[0] in SETS_TO_CHECK]
    print("=" * 96)
    print(f"{path}: {len(rows)} images in {SETS_TO_CHECK}")
    print("=" * 96)
    print(f"{'image':<16}{'set':<6}{'tumour':>8}{'organ':>8}{'cyst%':>7}{'gap mm':>8}   result")
    failed = 0
    for s, case, z in rows:
        f = case_facts(case)
        if f is None:
            print(f"case{case:05d}_z{z:03d}  {s:<6}   missing CT image or segmentation on this computer")
            failed += 1
            continue
        t, k, c = int(f["tumor"][z]), int(f["kidney"][z]), int(f["cyst"][z])
        organ = t + k
        cyst_share = c / max(organ + c, 1)
        problems = []
        if t < MIN_TUMOR_PX:
            problems.append(f"tumour {t} < {MIN_TUMOR_PX}")
        if organ < MIN_ORGAN_PX:
            problems.append(f"organ {organ} < {MIN_ORGAN_PX}")
        if cyst_share > MAX_CYST_FRACTION:
            problems.append(f"cyst {100 * cyst_share:.0f}% > {100 * MAX_CYST_FRACTION:.0f}%")
        failed += bool(problems)
        print(f"case{case:05d}_z{z:03d}  {s:<6}{t:8d}{organ:8d}{100 * cyst_share:7.1f}{f['gap']:8.2f}   "
              f"{'OK' if not problems else 'FAILS: ' + '; '.join(problems)}")

    print("\n--- per patient (slice count and distance between slices) ---")
    patient_problems = 0
    for s in SETS_TO_CHECK:
        for case in sorted({c for st, c, _ in rows if st == s}):
            slices = sorted(z for st, c, z in rows if st == s and c == case)
            f = case_facts(case)
            note = []
            if len(slices) > MAX_SLICES_PER_PATIENT:
                note.append(f"{len(slices)} slices (max {MAX_SLICES_PER_PATIENT})")
            if f is not None:
                for a, b in zip(slices, slices[1:]):
                    if (b - a) * f["gap"] < MIN_GAP_MM - 1e-6:
                        note.append(f"z{a} and z{b} are only {(b - a) * f['gap']:.1f} mm apart")
            patient_problems += bool(note)
            print(f"{s:<6} case {case:<4} slices {slices}   {'OK' if not note else 'FAILS: ' + '; '.join(note)}")

    both = {c for st, c, _ in rows if st == "train"} & {c for st, c, _ in rows if st == "test"}
    print(f"\nPatients in both train and test: {sorted(both) if both else 'none'}")
    print(f"SUMMARY for {path}: {len(rows) - failed} of {len(rows)} images follow the slice rule; "
          f"{patient_problems} patients break the slices-per-patient or 5 mm rule; "
          f"{'a patient is in both sets' if both else 'no patient in both sets'}.\n")


if __name__ == "__main__":
    if not DATASET_ROOT.is_dir():
        print(f"Folder not found: {DATASET_ROOT}")
    for name in CSV_FILES:
        path = HERE / name
        if path.is_file():
            check_file(path)
        else:
            print(f"{path}: not found, skipped\n")