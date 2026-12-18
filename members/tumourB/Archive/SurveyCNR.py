"""
TUMOR B - SURVEY: HOW MANY SLICES HAVE A TUMOUR THAT STANDS OUT FROM THE KIDNEY?

Question: if images were chosen with CNR >= 1.8, are there enough on the cases already on
this computer, or must more cases be downloaded?

For every case on disk (not taken by another member) it
  1. finds the USABLE slices (same rule as step2: tumour >= 500 px, kidney + tumour >= 1000 px,
     cyst <= 25%),
  2. takes a few of them, spread evenly across the case,
  3. normalizes each slice exactly like the main code (LoadDataAndNormalise.py),
  4. measures CNR = |mean tumour - mean kidney| / std kidney.

The ground truth is used ONLY to measure and to choose slices (allowed). No algorithm is run.
Nothing in the dataset is changed. Results are saved after every case, so you can stop the
script (Ctrl+C) and run it again: finished cases are skipped.

Needs: numpy, nibabel, and LoadDataAndNormalise.py, Phase1.py (for the cnr function)
"""
import csv
import numpy as np
import nibabel as nib
from pathlib import Path

import LoadDataAndNormalise as L
from LoadDataAndNormalise import DATASET_ROOT, load_image
from Phase1 import cnr

# ---------------- SETTINGS ----------------
CASES_TO_SCAN = range(0, 219)        # cases that have a CT file on this computer (0 to 218)
MAX_SLICES_PER_CASE = 6              # usable slices measured per case (reading slices is slow)
CNR_TARGET = 1.8                     # the suggested selection rule
MIN_KIDNEY_PIXELS = 500              # CNR is unreliable with a tiny kidney part
OUTPUT_CSV = "survey_cnr.csv"

# usable slice rule (same as step2_select_slices.py)
MIN_TUMOR_PIXELS, MIN_ORGAN_PIXELS, MAX_CYST_FRACTION = 500, 1000, 0.25

# cases taken by other members (they must not be used)
OTHERS = {
    "Abdul":  [12, 17, 18, 20, 21, 22, 36, 38, 16, 19, 23, 37],
    "Suhail": [0, 1, 2, 10, 11, 13, 14, 15, 3, 4, 6, 7, 9],
    "Maneet": [8, 25, 41, 42, 56, 114, 172, 178, 192, 465, 516, 519, 572, 582],
}
MINE = [99, 40, 86, 45, 46, 51, 52, 55, 57, 59,
        24, 26, 28, 29, 31, 32, 35, 44, 49, 61, 63, 66, 67, 68, 73, 79, 84, 89, 91, 93, 95, 96]
TAKEN_BY_OTHERS = {c for cases in OTHERS.values() for c in cases}

FIELDS = ["case", "owner", "slice", "slice_gap_mm", "tumor_px", "kidney_px", "cyst_px", "cnr"]


def usable_slices(case):
    """Read the segmentation of one case and return (usable slice numbers, counts, gap in mm)."""
    folder = DATASET_ROOT / f"case_{case:05d}"
    scan = nib.load(next(folder.glob("imaging.nii*")))
    seg = nib.load(next(folder.glob("segmentation.nii*")))
    axis = next(a for a, c in enumerate(nib.aff2axcodes(scan.affine)) if c in ("S", "I"))
    labels = np.moveaxis(np.asanyarray(seg.dataobj), axis, 0)
    tumor = (labels == L.LABEL_TUMOR).sum(axis=(1, 2))
    kidney = (labels == L.LABEL_KIDNEY).sum(axis=(1, 2))
    cyst = (labels == 3).sum(axis=(1, 2))                    # label 3 = cyst (assumed, not counted as tumour)
    organ = kidney + tumor
    share = cyst / np.maximum(organ + cyst, 1)
    ok = np.where((tumor >= MIN_TUMOR_PIXELS) & (organ >= MIN_ORGAN_PIXELS) & (share <= MAX_CYST_FRACTION))[0]
    return ok, tumor, kidney, cyst, round(float(scan.header.get_zooms()[axis]), 2)


def evenly_spread(slices, how_many):
    """Pick up to how_many slices spread evenly over the list."""
    if len(slices) <= how_many:
        return [int(s) for s in slices]
    positions = np.linspace(0, len(slices) - 1, how_many).round().astype(int)
    return [int(slices[p]) for p in sorted(set(positions))]


# ---------------- run ----------------
done = set()
if Path(OUTPUT_CSV).exists():
    with open(OUTPUT_CSV, newline="") as f:
        done = {int(r["case"]) for r in csv.DictReader(f)}
    print(f"{len(done)} cases already in {OUTPUT_CSV}; they are skipped.")

new_file = not Path(OUTPUT_CSV).exists()
with open(OUTPUT_CSV, "a", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=FIELDS)
    if new_file:
        writer.writeheader()
    for case in CASES_TO_SCAN:
        folder = DATASET_ROOT / f"case_{case:05d}"
        if case in TAKEN_BY_OTHERS or case in done:
            continue
        if not folder.is_dir() or not list(folder.glob("imaging.nii*")) or not list(folder.glob("segmentation.nii*")):
            continue
        try:
            ok, tumor, kidney, cyst, gap = usable_slices(case)
            owner = "mine" if case in MINE else "free"
            chosen = evenly_spread(ok, MAX_SLICES_PER_CASE)
            for z in chosen:
                data = load_image(case, z)                    # same loading + normalization as the main code
                value = cnr(data["normalized"], data["tumor_gt"], data["kidney_gt"])
                writer.writerow({"case": case, "owner": owner, "slice": z, "slice_gap_mm": gap,
                                 "tumor_px": int(tumor[z]), "kidney_px": int(kidney[z]),
                                 "cyst_px": int(cyst[z]), "cnr": "" if np.isnan(value) else round(value, 3)})
            if not chosen:                                    # remember that this case has no usable slice
                writer.writerow({"case": case, "owner": owner, "slice": "", "slice_gap_mm": gap,
                                 "tumor_px": 0, "kidney_px": 0, "cyst_px": 0, "cnr": ""})
            f.flush()
            print(f"case {case:3d} ({owner}): {len(ok):3d} usable slices, {len(chosen)} measured")
        except Exception as error:                            # keep going if one case is damaged
            print(f"case {case}: skipped ({error})")

# ---------------- summary ----------------
with open(OUTPUT_CSV, newline="") as f:
    rows = [r for r in csv.DictReader(f) if r["slice"] != ""]
good = [r for r in rows if r["cnr"] != "" and int(r["kidney_px"]) >= MIN_KIDNEY_PIXELS]
values = np.array([float(r["cnr"]) for r in good])
cases_scanned = {r["case"] for r in rows}
print("\n" + "=" * 70)
print(f"cases with measured slices          : {len(cases_scanned)}")
print(f"slices measured (kidney >= {MIN_KIDNEY_PIXELS} px)  : {len(values)}")
if len(values):
    print(f"CNR mean / median                   : {values.mean():.2f} / {np.median(values):.2f}")
    for t in (1.0, 1.5, CNR_TARGET, 2.5):
        hit = [r for r in good if float(r["cnr"]) >= t]
        print(f"slices with CNR >= {t:<4}            : {len(hit):4d}  (in {len({r['case'] for r in hit})} cases)")
    hit = [r for r in good if float(r["cnr"]) >= CNR_TARGET]
    print(f"\nCases with a slice at CNR >= {CNR_TARGET} (case: slices, free cases only):")
    for case in sorted({int(r['case']) for r in hit if r['owner'] == 'free'}):
        mine = [r for r in hit if int(r["case"]) == case]
        print(f"  case {case:3d}: {len(mine)} slice(s), tumour px {min(int(r['tumor_px']) for r in mine)}"
              f" to {max(int(r['tumor_px']) for r in mine)}")
print("=" * 70)
print("Only", MAX_SLICES_PER_CASE, "usable slices per case were measured, so the counts are a lower bound.")