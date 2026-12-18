"""
TumourB_Phase2.py - tumour segmentation on the Phase 1 output, inside the automatic ROI.
  Strategy A: body mask eroded (r=5) -> adaptive local threshold -> fill holes -> opening (r=18)
  Strategy B: marker-controlled watershed (multi-Otsu tissue mask, distance-transform markers)
Both pick the tumour with the same rule (kidney position relative to the spine, then the thickest
region), then closing (r=5) + fill holes. Winner = higher mean training Dice.
The ground truth is only used to compute Dice and IoU.
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import sobel, threshold_local, threshold_multiotsu
from skimage.measure import label, regionprops
from skimage.segmentation import watershed

from TumourB_Load_Normalise import (ENHANCED_DIR, OUT_DIR, dice_iou, load_gt, load_normalised, normalise_slice,
                                    read_gray, read_manifest)
from TumourB_Phase1 import enhance
from TumourB_Phase1 import read_winner as read_phase1_winner
from TumourB_ROI import kidney_roi

PHASE2_DIR = OUT_DIR / "04_phase2"
MASK_DIR = OUT_DIR / "04_masks"               # winner masks (input of Phase 3)
WINNER_FILE = PHASE2_DIR / "phase2_winner.txt"


def disk(radius):
    """Disk-shaped structuring element (diameter 2r+1)."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


SE_BODY_A = disk(5)       # A: erode the body mask before thresholding (keeps away from the skin edge)
SE_OPEN_A = disk(18)      # A: cut tumour free from touching organs
SE_OPEN_B = disk(6)       # B: smooth each watershed region
SE_TISSUE = disk(3)       # B: remove speckle from the tissue mask
SE_CLOSE = disk(5)        # final boundary smoothing
SE_DILATE = disk(2)       # B: keep background marker away from tissue

LOCAL_BLOCK, LOCAL_OFFSET = 101, 10
WS_MIN_DISTANCE, WS_MIN_RADIUS, WS_FAT_FRACTION, WS_SIGMA = 30, 15, 0.6, 0.5

MIN_AREA, MIN_MEAN = 1500, 30
DX_RANGE, DY_RANGE = (0.12, 0.36), (-0.32, 0.08)   # candidate centre relative to spine (fraction of body)

STRATEGIES = {"A": "Adaptive Local Thresholding", "B": "Marker-Controlled Watershed"}


# ----------------------------------------------------------------------------- strategies
def search_area_a(roi):
    """Strategy A search area: the spine boxes inside the body, with the body edge eroded away."""
    return roi["mask"] & cv2.erode(roi["body"].astype(np.uint8), SE_BODY_A).astype(bool)


def strategy_a_regions(img, roi, steps=None):
    """Label image of candidates. Each step is appended to `steps` as (title, image) if given."""
    steps = [] if steps is None else steps
    T = threshold_local(img.astype(float), LOCAL_BLOCK, method="gaussian", offset=LOCAL_OFFSET)
    mask = (img > T) & search_area_a(roi)
    steps.append((f"Local threshold (block {LOCAL_BLOCK}, offset {LOCAL_OFFSET}) in ROI", mask))
    mask = ndi.binary_fill_holes(mask).astype(np.uint8)
    steps.append(("Fill holes", mask.astype(bool)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, SE_OPEN_A)
    steps.append(("Opening (disk r=18)", mask.astype(bool)))
    return label(mask)


def strategy_b_regions(img, roi, steps=None):
    """Label image of candidates. Each step is appended to `steps` as (title, image) if given."""
    steps = [] if steps is None else steps
    region = roi["mask"] & roi["body"]
    t_fat = threshold_multiotsu(img[region], classes=3)[0]           # fat / soft-tissue threshold
    tissue = (img > t_fat) & region
    steps.append(("Multi-Otsu tissue mask in ROI", tissue))
    tissue = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, SE_TISSUE)
    tissue = ndi.binary_fill_holes(tissue)
    steps.append(("Opening (disk r=3) + fill holes", tissue))

    dist = cv2.distanceTransform(tissue.astype(np.uint8), cv2.DIST_L2, 5)
    peaks = peak_local_max(dist, min_distance=WS_MIN_DISTANCE, threshold_abs=WS_MIN_RADIUS, labels=label(tissue))

    markers = np.zeros(img.shape, np.int32)
    for i, (y, x) in enumerate(peaks, start=2):                        # 2, 3, ... = objects
        cv2.circle(markers, (int(x), int(y)), max(3, int(0.5 * dist[y, x])), i, -1)
    fat = (img < WS_FAT_FRACTION * t_fat) & ~cv2.dilate(tissue.astype(np.uint8), SE_DILATE).astype(bool)
    markers[fat | ~region] = 1                                         # 1 = background
    steps.append(("Markers (1 = background, 2+ = objects)", markers))

    gradient = sobel(cv2.GaussianBlur(img, (0, 0), WS_SIGMA).astype(float) / 255)
    ws = watershed(gradient, markers)
    steps.append(("Watershed on Sobel gradient", np.where(ws > 1, ws - 1, 0)))

    regions = np.zeros(img.shape, np.int32)
    for i in range(2, len(peaks) + 2):
        r = cv2.morphologyEx((ws == i).astype(np.uint8), cv2.MORPH_OPEN, SE_OPEN_B)
        regions[ndi.binary_fill_holes(r)] = i - 1
    steps.append(("Opening (disk r=6) + fill holes per region", regions))
    return regions


# ----------------------------------------------------------------------------- selection
def describe_candidates(regions, img, roi):
    """Position relative to the spine, mean grey level and thickness of each candidate."""
    sx, sy = roi["spine"]
    W, H = roi["size"]
    cands = []
    for p in regionprops(regions, intensity_image=img):
        if p.area < MIN_AREA:
            continue
        m = regions == p.label
        cy, cx = p.centroid
        cands.append({"mask": m, "area": p.area, "mean": p.intensity_mean,
                      "dx": abs(cx - sx) / W, "dy": (cy - sy) / H,
                      "radius": cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 5).max()})
    return cands


def select_tumour(cands, steps=None):
    """Kidney-position + brightness gate, then the thickest region (largest inscribed circle)."""
    steps = [] if steps is None else steps
    ok = [c for c in cands if DX_RANGE[0] <= c["dx"] <= DX_RANGE[1]
          and DY_RANGE[0] <= c["dy"] <= DY_RANGE[1] and c["mean"] > MIN_MEAN]
    if not ok:
        return None
    best = max(ok, key=lambda c: c["radius"])["mask"].astype(np.uint8)
    steps.append(("Selected region (position + thickness)", best.astype(bool)))
    final = ndi.binary_fill_holes(cv2.morphologyEx(best, cv2.MORPH_CLOSE, SE_CLOSE))
    steps.append(("Closing (disk r=5) + fill holes = final", final))
    return final


def segment_steps(enhanced, strategy="A"):
    """Phase 2 on one enhanced image, keeping every step.
    Returns dict: roi, raw (first binary result), regions, final, steps [(title, image)], structuring_elements."""
    roi = kidney_roi(enhanced)
    steps = []
    if strategy == "A":
        regions = strategy_a_regions(enhanced, roi, steps)
        se_text = "Body mask eroded by disk r=5 before thresholding; opening disk r=18; final closing disk r=5"
    else:
        regions = strategy_b_regions(enhanced, roi, steps)
        se_text = "Tissue opening disk r=3; region opening disk r=6; background gap dilation disk r=2; final closing disk r=5"
    raw = steps[0][1].astype(bool)
    final = select_tumour(describe_candidates(regions, enhanced, roi), steps)
    if final is None:
        final = np.zeros(enhanced.shape, bool)
        steps.append(("No region passed the selection", final))
    return {"roi": roi, "raw": raw, "regions": regions, "final": final, "steps": steps,
            "structuring_elements": se_text}


def segment(enhanced, strategy="A"):
    """(tumour mask, roi, candidate regions)"""
    result = segment_steps(enhanced, strategy)
    return result["final"], result["roi"], result["regions"]


def run_on_slice(raw_ct):
    """Raw CT slice -> normalised -> Phase 1 winner -> Phase 2 winner mask (for the group GUI)."""
    normalised = normalise_slice(raw_ct)
    enhanced = enhance(normalised, read_phase1_winner())
    return {"normalised": normalised, "enhanced": enhanced, "mask": segment(enhanced, read_winner())[0]}


def read_winner():
    """Name of the Phase 2 winner (A or B), saved by main()."""
    if not WINNER_FILE.exists():
        raise FileNotFoundError("Run TumourB_Phase2.py first.")
    return WINNER_FILE.read_text().strip()


# ----------------------------------------------------------------------------- figures
def overlay(original, pred, gt=None):
    """Prediction outline in red, ground-truth outline in green."""
    out = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
    if gt is not None:
        c, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, c, -1, (0, 255, 0), 2)
    c, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, c, -1, (0, 0, 255), 2)
    return out


def save_morphology_figure(name):
    """Erosion, dilation, opening and closing on the raw Strategy A threshold mask."""
    raw = segment_steps(read_gray(ENHANCED_DIR / f"{name}.png"), "A")["raw"].astype(np.uint8)
    se = disk(5)
    panels = [("Local threshold mask", raw), ("Erosion (disk r=5)", cv2.erode(raw, se)),
              ("Dilation (disk r=5)", cv2.dilate(raw, se)), ("Opening (disk r=5)", cv2.morphologyEx(raw, cv2.MORPH_OPEN, se)),
              ("Closing (disk r=5)", cv2.morphologyEx(raw, cv2.MORPH_CLOSE, se)),
              ("Fill holes + opening (disk r=18)", cv2.morphologyEx(ndi.binary_fill_holes(raw).astype(np.uint8), cv2.MORPH_OPEN, SE_OPEN_A))]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for ax, (title, m) in zip(axes.ravel(), panels):
        ax.imshow(m, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"Morphological operations - {name}")
    fig.tight_layout()
    fig.savefig(PHASE2_DIR / "phase2_morphology.png", dpi=100)
    plt.close(fig)


def save_strategy_figure(names):
    """Original, A candidates, B regions and both final outlines for each example."""
    fig, axes = plt.subplots(len(names), 4, figsize=(16, 4 * len(names)))
    for row, name in zip(np.atleast_2d(axes), names):
        orig, enh, gt = load_normalised(name), read_gray(ENHANCED_DIR / f"{name}.png"), load_gt(name)
        mask_a, _, reg_a = segment(enh, "A")
        mask_b, _, reg_b = segment(enh, "B")
        row[0].imshow(orig, cmap="gray")
        row[0].set_title(name)
        row[1].imshow(reg_a, cmap="nipy_spectral")
        row[1].set_title("A: candidate regions")
        row[2].imshow(reg_b, cmap="nipy_spectral")
        row[2].set_title("B: watershed regions")
        both = overlay(orig, mask_a, gt)
        c, _ = cv2.findContours(mask_b.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(both, c, -1, (255, 0, 0), 2)
        row[3].imshow(both[:, :, ::-1])
        row[3].set_title(f"A red {dice_iou(mask_a, gt)[0]:.2f} | B blue {dice_iou(mask_b, gt)[0]:.2f} | GT green")
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(PHASE2_DIR / "phase2_strategy_comparison.png", dpi=80)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    """Segment every slice with A and B, score Dice / IoU, pick the winner, save masks."""
    for d in (PHASE2_DIR, MASK_DIR):
        d.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest()

    masks, rows = {}, []
    for _, r in manifest.iterrows():
        enh = read_gray(ENHANCED_DIR / f"{r['name']}.png")
        for s in STRATEGIES:
            result = segment_steps(enh, s)
            pred = result["final"]
            masks[(r["name"], s)] = pred
            if r["tumour_slice"] == 1:
                gt = load_gt(r["name"])
                dice, iou = dice_iou(pred, gt)
                dice_raw, iou_raw = dice_iou(result["raw"], gt)       # before any clean-up
                rows.append({"image": r["name"], "case": r["case"], "set": r["set"], "strategy": s,
                             "Dice": dice, "IoU": iou, "Dice_before_cleanup": dice_raw,
                             "IoU_before_cleanup": iou_raw, "pred_px": int(pred.sum()), "gt_px": r["tumour_px"]})
    results = pd.DataFrame(rows)
    results.to_csv(PHASE2_DIR / "phase2_dice_iou_per_image.csv", index=False)

    summary = results.groupby(["strategy", "set"])[["Dice", "IoU", "Dice_before_cleanup"]].agg(
        ["mean", "median", "min"]).round(3)
    summary.to_csv(PHASE2_DIR / "phase2_summary.csv")
    print(summary.to_string())
    train_dice = results[results["set"] == "train"].groupby("strategy")["Dice"].mean()
    winner = train_dice.idxmax()
    WINNER_FILE.write_text(winner)
    print(f"\nPhase 2 winner: Strategy {winner} ({STRATEGIES[winner]}), mean training Dice = {train_dice[winner]:.3f}")
    print("Requirement (>= 0.75 training Dice):", "MET" if train_dice[winner] >= 0.75 else "NOT MET")

    wide = results.pivot(index=["image", "set"], columns="strategy", values="Dice").round(3)
    print("\nPer-image Dice:\n" + wide.to_string())

    for name in manifest["name"]:
        cv2.imwrite(str(MASK_DIR / f"{name}.png"), masks[(name, winner)].astype(np.uint8) * 255)

    # report figures: best, middle and worst training slice
    train_res = results[(results["set"] == "train") & (results["strategy"] == winner)].sort_values("Dice")
    examples = [train_res.iloc[-1]["image"], train_res.iloc[len(train_res) // 2]["image"], train_res.iloc[0]["image"]]
    save_strategy_figure(examples)
    save_morphology_figure(examples[0])
    print("Saved masks and figures to", OUT_DIR)


if __name__ == "__main__":
    main()
