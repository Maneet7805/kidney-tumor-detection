"""
TumourB_Load_Normalise.py - load the selected KiTS23 slices and normalise them to 0-255.
No HU window: each slice is scaled between the 25th and 99th percentile of its own body pixels.
Also holds the shared paths and helpers used by the other TumourB scripts.
"""
import os
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu

# KITS_DATASET overrides the dataset path on another computer
DATASET_DIR = Path(os.environ.get("KITS_DATASET", r"C:\IPPR Assignment\IPPR_Kidney_Tumour\kits23\dataset"))
BASE_DIR = Path(__file__).resolve().parent
SELECTED_CSV = BASE_DIR / "TumourB_Selected_Slices.csv"    # tumour slices
NOTUMOUR_CSV = BASE_DIR / "TumourB_NoTumour_Slices.csv"    # kidney but no tumour

OUT_DIR = BASE_DIR / "TumourB_Output"
GT_DIR = OUT_DIR / "00_ground_truth"
NORM_DIR = OUT_DIR / "01_normalised"
ENHANCED_DIR = OUT_DIR / "02_enhanced"
MANIFEST_CSV = OUT_DIR / "TumourB_Manifest.csv"

KIDNEY_LABEL, TUMOUR_LABEL = 1, 2           # KiTS23: 1 kidney, 2 tumour, 3 cyst
BODY_PERCENTILES = (25, 99)                 # black / white points inside the body


def read_slice_list():
    """Both slice CSVs as one table, one row per slice."""
    rows = []
    for csv_path, has_tumour in [(SELECTED_CSV, 1), (NOTUMOUR_CSV, 0)]:
        for _, r in pd.read_csv(csv_path).iterrows():
            for s in str(r["slices"]).split():
                case, sl = int(r["case"]), int(s)
                rows.append({"name": f"case{case:05d}_s{sl:03d}", "set": r["set"].strip(),
                             "case": case, "slice": sl, "tumour_slice": has_tumour})
    return pd.DataFrame(rows)


def read_manifest():
    """Table of every slice, made by main()."""
    if not MANIFEST_CSV.exists():
        raise FileNotFoundError("Run TumourB_Load_Normalise.py first.")
    return pd.read_csv(MANIFEST_CSV)


def read_gray(path):
    """Read a PNG as a grey image."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def load_normalised(name):
    """Normalised 0-255 image of one slice."""
    return read_gray(NORM_DIR / f"{name}.png")


def load_gt(name, organ="tumour"):
    """Ground-truth mask (evaluation only)."""
    return read_gray(GT_DIR / f"{name}_{organ}.png") > 0


def dice_iou(pred, gt):
    """Dice and IoU between our mask and the doctor's mask."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    total = pred.sum() + gt.sum()
    union = np.logical_or(pred, gt).sum()
    dice = 2 * inter / total if total else 1.0
    iou = inter / union if union else 1.0
    return float(dice), float(iou)


def body_mask(img, threshold=0):
    """Threshold, closing, largest component, holes filled. threshold=None uses Otsu (raw CT)."""
    if threshold is None:
        threshold = threshold_otsu(img)
    mask = (img > threshold).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask.astype(bool)
    mask = (labels == 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(mask, contours, -1, 1, thickness=cv2.FILLED)      # fill bowel gas / lungs
    return mask.astype(bool)


def normalise_slice(raw, return_limits=False):
    """Raw CT -> 0-255 using body percentiles. return_limits=True also gives (low, high)."""
    raw = raw.astype(np.float32)
    low, high = np.percentile(raw[body_mask(raw, threshold=None)], BODY_PERCENTILES)
    scaled = ((np.clip(raw, low, high) - low) / (high - low) * 255.0).astype(np.uint8)
    return (scaled, (float(low), float(high))) if return_limits else scaled


def load_raw_slice(case, sl):
    """One axial slice (array axis 0) and its labels, without loading the whole volume."""
    case_dir = DATASET_DIR / f"case_{case:05d}"
    image = np.asarray(nib.load(case_dir / "imaging.nii.gz").dataobj[sl])
    seg = np.asarray(nib.load(case_dir / "segmentation.nii.gz").dataobj[sl]).astype(np.uint8)
    return image, seg


def main():
    """Normalise every listed slice and save the images, masks and manifest."""
    for d in (NORM_DIR, GT_DIR):
        d.mkdir(parents=True, exist_ok=True)
    records = []
    for _, r in read_slice_list().iterrows():
        raw, seg = load_raw_slice(r["case"], r["slice"])
        img, (low, high) = normalise_slice(raw, return_limits=True)
        tumour, kidney = seg == TUMOUR_LABEL, seg == KIDNEY_LABEL
        cv2.imwrite(str(NORM_DIR / f"{r['name']}.png"), img)
        cv2.imwrite(str(GT_DIR / f"{r['name']}_tumour.png"), tumour.astype(np.uint8) * 255)
        cv2.imwrite(str(GT_DIR / f"{r['name']}_kidney.png"), kidney.astype(np.uint8) * 255)

        rec = r.to_dict()
        rec.update({"height": img.shape[0], "width": img.shape[1],
                    "kidney_px": int(kidney.sum()), "tumour_px": int(tumour.sum()),
                    "cyst_px": int((seg == 3).sum()),
                    "raw_min": float(raw.min()), "raw_max": float(raw.max()),
                    "limit_low": round(low, 1), "limit_high": round(high, 1)})
        rec["tumour_larger_than_kidney"] = int(rec["tumour_px"] > rec["kidney_px"])   # edge case in the brief
        rec["check"] = "OK"                                                             # CSV label vs ground truth
        if r["tumour_slice"] == 1 and rec["tumour_px"] == 0:
            rec["check"] = "WARNING: no tumour pixels"
        if r["tumour_slice"] == 0 and rec["tumour_px"] > 0:
            rec["check"] = "WARNING: tumour present"
        records.append(rec)
        print(f"{r['name']:<18} {r['set']:<5} kidney={rec['kidney_px']:>6} tumour={rec['tumour_px']:>6} {rec['check']}")

    manifest = pd.DataFrame(records)
    manifest.to_csv(MANIFEST_CSV, index=False)

    tum = manifest[manifest["tumour_slice"] == 1]
    print("\nSummary")
    print(manifest.groupby(["set", "tumour_slice"]).size().rename("slices").to_string())
    print(f"Tumour slices where tumour area > kidney area: {tum['tumour_larger_than_kidney'].sum()} of {len(tum)}")
    print("  cases:", sorted(tum.loc[tum["tumour_larger_than_kidney"] == 1, "case"].unique().tolist()))
    print("Warnings:", (manifest["check"] != "OK").sum())
    print("Saved:", MANIFEST_CSV)


if __name__ == "__main__":
    main()
