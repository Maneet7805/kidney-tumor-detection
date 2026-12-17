"""
TUMOR B - PHASE 3, STEP 1: THE 30 FEATURES (the group's shared formulas)

The feature functions below are COPIED from Suhail's phase3_classify.py
(github.com/suhaill7/kidney-segmentation, commit ae323f9, 14 Dec 2026) so every member measures
the same way. Only the "run on my images" part at the bottom is mine.

What goes in:   my normalised grey picture (0-255) + my PREDICTED tumour mask (Phase 2).
What comes out: ONE file, TumourB_Features.csv, one row per image: member, organ, case, slice, split,
                has_kidney, has_tumor (1/0), then the 30 numbers. train and test rows share the file.
No ground truth is used for the features. The ground truth is only used for the two label columns.

Run (from the folder with the other Tumor B files):
    python TumourB_Phase3.py train        # the 40 training images + 12 all-zero rows
    python TumourB_Phase3.py test         # ONLY when the settings are final (run once, note the date)
Running one set replaces only that set's rows in TumourB_Features.csv; the other set's rows are kept.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kurtosis, skew
from skimage.measure import label, regionprops
try:
    from skimage.feature import graycoprops          # scikit-image 0.19 and newer
except ImportError:
    from skimage.feature import greycoprops as graycoprops   # older spelling

# =====================================================================
#                              SETTINGS
# =====================================================================
MEMBER, ORGAN = "Stephie", "tumour"      # written in the first two columns. Change if the group uses other words
METHOD = "watershed"                     # "watershed" = method 1, "adaptive" = method 2 (TumourB_Phase2.py)
MIN_LABEL_PIXELS = 1                     # ground-truth pixels needed to write 1 in has_kidney / has_tumor
N_ZERO_ROWS = {"train": 12, "test": 3}   # all-zero "no organ" rows, same numbers as Suhail's file (to confirm)
OUTPUT_FILE = "TumourB_Features.csv"     # the one file this script writes (next to this script)

# =====================================================================
#          COPIED FROM SUHAIL (do not change the maths here)
# =====================================================================
LEVELS = 32
DISTANCE = 1
ANGLES = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}
GLCM_PROPS = ["energy", "contrast", "homogeneity", "correlation", "entropy"]

ID_COLUMNS = ["member", "organ", "case", "slice"]
LABEL_COLUMNS = ["has_kidney", "has_tumor"]
SHAPE_COLUMNS = ["area", "perimeter_area_ratio", "compactness", "circularity", "eccentricity", "solidity"]
GLCM_COLUMNS = [f"{p}_{a}" for p in GLCM_PROPS for a in ANGLES]
STAT_COLUMNS = ["mean", "variance", "skewness", "kurtosis"]
FEATURES = SHAPE_COLUMNS + GLCM_COLUMNS + STAT_COLUMNS          # 30 numbers
EXTRA_COLUMNS = ["split", "image_id"]
COLUMNS = ID_COLUMNS + LABEL_COLUMNS + FEATURES + EXTRA_COLUMNS
# the column order of TumourB_Features.csv (mine: split next to the ID columns, no image_id)
OUTPUT_COLUMNS = ["member", "organ", "case", "slice", "split", "has_kidney", "has_tumor"] + FEATURES


def shape_features(region):
    area, perimeter = float(region.area), float(region.perimeter) + 1e-8
    return {"area": area,
            "perimeter_area_ratio": perimeter / area,
            "compactness": perimeter ** 2 / (4 * np.pi * area),
            "circularity": 4 * np.pi * area / perimeter ** 2,
            "eccentricity": float(region.eccentricity),
            "solidity": float(region.solidity)}


def glcm_one_angle(levels, mask, dy, dx):
    h, w = levels.shape
    y0, y1 = max(0, -dy), h - max(0, dy)
    x0, x1 = max(0, -dx), w - max(0, dx)
    a, b = levels[y0:y1, x0:x1], levels[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    both = mask[y0:y1, x0:x1] & mask[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    m = np.zeros((LEVELS, LEVELS), np.float64)
    np.add.at(m, (a[both], b[both]), 1)
    m = m + m.T
    return m / m.sum() if m.sum() > 0 else m


def glcm_features(grey, mask):
    levels = (grey.astype(np.int32) * LEVELS // 256).astype(np.int64)
    out = {}
    for angle, (dy, dx) in ANGLES.items():
        m = glcm_one_angle(levels, mask, dy * DISTANCE, dx * DISTANCE)
        if m.sum() == 0:
            out.update({f"{p}_{angle}": 0.0 for p in GLCM_PROPS})
            continue
        p4 = m[:, :, None, None]
        out[f"energy_{angle}"] = float(graycoprops(p4, "energy")[0, 0])
        out[f"contrast_{angle}"] = float(graycoprops(p4, "contrast")[0, 0])
        out[f"homogeneity_{angle}"] = float(graycoprops(p4, "homogeneity")[0, 0])
        out[f"correlation_{angle}"] = float(np.nan_to_num(graycoprops(p4, "correlation")[0, 0]))
        out[f"entropy_{angle}"] = float(-np.sum(m[m > 0] * np.log2(m[m > 0])))
    return out


def stat_features(grey, mask):
    v = grey[mask].astype(np.float64)
    return {"mean": float(v.mean()), "variance": float(v.var()),
            "skewness": float(np.nan_to_num(skew(v))), "kurtosis": float(np.nan_to_num(kurtosis(v)))}


def feature_values(grey, predicted_mask):
    """The 30 values of one image. Every separate piece (>= 2 pixels) is measured on its own, then averaged.
    Empty mask -> all zeros."""
    parts = label(predicted_mask)
    blobs = [r for r in regionprops(parts) if r.area >= 2]
    if not blobs:
        return {c: 0.0 for c in FEATURES}
    per_blob = []
    for r in blobs:
        blob = parts == r.label
        per_blob.append({**shape_features(r), **glcm_features(grey, blob), **stat_features(grey, blob)})
    return {c: float(np.mean([f[c] for f in per_blob])) for c in FEATURES}


def make_row(case, slice_z, grey, predicted_mask, has_kidney, has_tumor,
             member=MEMBER, organ=ORGAN, split="", image_id=""):
    return {"member": member, "organ": organ, "case": int(case), "slice": int(slice_z),
            "has_kidney": int(has_kidney), "has_tumor": int(has_tumor),
            **feature_values(grey, predicted_mask),
            "split": split, "image_id": image_id}


def zero_rows(split):
    """All-zero records for 'no organ' images (case and slice are -1: they are not real slices)."""
    return [make_row(-1, -1, np.zeros((2, 2), np.uint8), np.zeros((2, 2), bool), 0, 0,
                     split=split, image_id=f"no_kidney_{split}_{i + 1:02d}")
            for i in range(N_ZERO_ROWS[split])]


# =====================================================================
#                    MINE: run it on the Tumor B images
# =====================================================================
def run(which):
    # imported here so the formulas above can be tested without the dataset
    from TumourB_Load_Normalise import list_images, load_image
    import TumourB_Phase2
    segment = TumourB_Phase2.segment if METHOD == "watershed" else TumourB_Phase2.segment_adaptive

    rows = []
    for item in list_images(which):
        data = load_image(item["case"], item["slice"])
        grey = data["normalized"]                                   # my grey picture, 0-255, no HU
        mask = segment(grey)                                        # my predicted mask (no ground truth used)
        has_kidney = (data["kidney_gt"] | data["tumor_gt"]).sum() >= MIN_LABEL_PIXELS   # labels only
        has_tumor = data["tumor_gt"].sum() >= MIN_LABEL_PIXELS
        row = make_row(item["case"], item["slice"], grey, mask, has_kidney, has_tumor,
                       split=which, image_id=item["image_id"])
        rows.append(row)
        print(f"{item['image_id']}: predicted mask {int(mask.sum())} px, area feature {row['area']:.0f}, "
              f"mean grey {row['mean']:.1f}")
    rows += zero_rows(which)

    save(rows, which)


def clean(value):
    """Numbers as they are written in the file: 9 decimals at most, whole numbers without '.0'."""
    value = round(float(value), 9)
    return int(value) if value == int(value) else value


def save(rows, which):
    """Write TumourB_Features.csv. Rows of the OTHER set that are already in the file are kept."""
    path = Path(__file__).resolve().parent / OUTPUT_FILE
    new = [{"member": r["member"], "organ": r["organ"], "case": int(r["case"]), "slice": int(r["slice"]),
            "split": r["split"], "has_kidney": int(r["has_kidney"]), "has_tumor": int(r["has_tumor"]),
            **{c: clean(r[c]) for c in FEATURES}} for r in rows]
    kept = []
    if path.exists():
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames == OUTPUT_COLUMNS:
                kept = [r for r in reader if r["split"] != which]
            else:
                print(f"WARNING: {OUTPUT_FILE} has other columns, it is replaced, not merged.")
    order = {"train": 0, "test": 1}
    combined = sorted(kept + new, key=lambda r: order.get(r["split"], 9))     # stable: train first, then test
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()
        writer.writerows(combined)
    print(f"\n{len(new) - N_ZERO_ROWS[which]} {which} images + {N_ZERO_ROWS[which]} all-zero rows written.")
    print(f"{OUTPUT_FILE}: {len(combined)} rows in total")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "train"
    if which not in ("train", "test"):
        sys.exit('use:  python TumourB_Phase3.py train   or   python TumourB_Phase3.py test')
    if which == "test":
        print("TEST SET: run this once, only with the final settings. Write down today's date and the settings.")
    run(which)