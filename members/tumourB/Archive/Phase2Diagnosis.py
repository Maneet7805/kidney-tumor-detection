"""
TUMOR B - WHY DID PHASE 2 FAIL?  (evidence for the report)

Question: if we threshold the enhanced image inside the ROI, how good can it EVER get?
For every training image we let the GROUND TRUTH pick the best possible gray-level band
[low, high]: all pixels inside the band are called "tumour". The best band gives the
highest Dice this kind of brightness rule can reach on that image.

  - This is NOT a segmentation method (it cheats on purpose, using the ground truth).
  - It is an UPPER LIMIT for one global brightness band (one fixed threshold range per image).
    Local methods (adaptive threshold, watershed) also use the neighbourhood, so their limit
    can differ; their real results are in phase2_comparison*.csv.
  - If even this limit is far below 0.75, no choice of a single threshold range can reach 0.75.

Run for the big ROI and for the smaller kidney ROI. Output: phase2_diagnosis.csv

Needs: Phase1.py, Phase2.py, AutoROI.py, KidneyROI.py, LoadDataAndNormalise.py
"""
import csv
import numpy as np

from LoadDataAndNormalise import list_images, load_image
from Phase1 import run_phase1
from AutoROI import find_roi
from KidneyROI import find_kidney_roi
import Phase2

# ---------------- SETTINGS ----------------
IMAGES_TO_RUN = "train"                  # "train" (keep it so)
PHASE1_INPUT = "Anisotropic diffusion"   # the enhanced image that is thresholded
OUTPUT_CSV = "phase2_diagnosis.csv"


def best_band(image, area, truth):
    """Best gray band [low, high] (0-255) for this image, found with the ground truth.
    Returns (best_dice, low, high, overlap) where overlap = share of the NON-tumour pixels
    of the area that have a gray level inside the tumour's own 10-90 percentile range."""
    area_hist = np.bincount(image[area], minlength=256).astype(float)          # all allowed pixels
    tumor_hist = np.bincount(image[area & truth], minlength=256).astype(float)  # tumour pixels
    area_cum = np.concatenate([[0], np.cumsum(area_hist)])      # cum[k] = pixels with gray < k
    tumor_cum = np.concatenate([[0], np.cumsum(tumor_hist)])
    total_tumor = truth.sum()                                    # whole tumour, even outside the area

    best = (0.0, 0, 0)
    low = np.arange(256)[:, None]                                # every band: low .. high inclusive
    high = np.arange(256)[None, :]
    predicted = area_cum[high + 1] - area_cum[low]
    inside = tumor_cum[high + 1] - tumor_cum[low]
    dice = np.where(high >= low, 2 * inside / np.maximum(predicted + total_tumor, 1), 0)
    k = np.unravel_index(np.argmax(dice), dice.shape)
    best = (float(dice[k]), int(k[0]), int(k[1]))

    tumor_pixels = image[truth & area]
    overlap = float("nan")
    others = image[area & ~truth]
    if tumor_pixels.size > 20 and others.size > 0:
        lo, hi = np.percentile(tumor_pixels, [10, 90])
        overlap = float(((others >= lo) & (others <= hi)).mean())
    return best[0], best[1], best[2], overlap


if __name__ == "__main__":
    rows = []
    images = list_images(IMAGES_TO_RUN)
    for n, info in enumerate(images, start=1):
        print(f"[{n}/{len(images)}] {info['image_id']}")
        data = load_image(info["case"], info["slice"])
        truth = data["tumor_gt"]                                      # evaluation / analysis only
        enhanced = run_phase1(data["normalized"])[PHASE1_INPUT]
        rois = {"big": find_roi(data["normalized"])["roi"],
                "kidney": find_kidney_roi(data["normalized"])["roi"]}
        for roi_name, roi in rois.items():
            area = Phase2.candidate_area(enhanced, roi)               # same pixels Phase 2 may use
            dice, low, high, overlap = best_band(enhanced, area, truth)
            rows.append({"image_id": info["image_id"], "roi": roi_name, "tumor_px": int(truth.sum()),
                         "tumor_in_area": round(100 * (truth & area).sum() / max(truth.sum(), 1), 1),
                         "best_dice": round(dice, 4), "band_low": low, "band_high": high,
                         "overlap": round(overlap, 3)})

    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {OUTPUT_CSV}\n")

    print("BEST POSSIBLE Dice of a brightness-band rule (the ground truth picks the band):")
    print(f"{'ROI':8s} {'mean':>6s} {'median':>7s} {'max':>6s} {'>=0.5':>7s} {'>=0.75':>7s}   mean overlap")
    for roi_name in ["big", "kidney"]:
        mine = [r for r in rows if r["roi"] == roi_name]
        d = np.array([r["best_dice"] for r in mine])
        ov = np.nanmean([r["overlap"] for r in mine])
        print(f"{roi_name:8s} {d.mean():6.2f} {np.median(d):7.2f} {d.max():6.2f} "
              f"{(d >= 0.5).sum():4d}/{len(d):<3d}{(d >= 0.75).sum():4d}/{len(d):<3d}   {ov:.2f}")
    print("\noverlap = share of the other (non-tumour) pixels in the area whose gray level lies inside")
    print("the tumour's own 10-90 percentile gray range. High overlap = brightness cannot tell them apart.")