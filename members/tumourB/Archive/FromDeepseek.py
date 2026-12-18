# ============================================================
# Phase 1 & Phase 2 Pipeline - KiTS23 Kidney Tumor
# ============================================================
import os
import numpy as np
import pandas as pd
import nibabel as nib
import cv2
from scipy import ndimage
from skimage.filters import threshold_local
from skimage.segmentation import watershed
from skimage.feature import peak_local_max

DATASET_ROOT = r"C:\IPPR Assignment\IPPR_Kidney_Tumour\kits23\dataset"
CSV_PATH     = "selected_slices.csv"



# ------------------------------------------------------------
# Data Loading
# ------------------------------------------------------------
def load_slice_from_row(row):
    """
    Load a 2D slice from KiTS23 .nii.gz using a row from selected_slices.csv.
    Uses slice_axis from CSV to pick the correct plane.
    Returns:
        img_8bit : uint8 grayscale (no HU values used; percentile-normalized)
        gt_tumor : uint8 binary tumor mask (label == 2)
    """
    case_id   = int(row["case"])
    slice_idx = int(row["slice"])
    axis      = int(row["slice_axis"])

    case_dir = os.path.join(DATASET_ROOT, f"case_{case_id:05d}")
    img_path = os.path.join(case_dir, "imaging.nii.gz")
    seg_path = os.path.join(case_dir, "segmentation.nii.gz")

    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Missing imaging file: {img_path}")
    if not os.path.exists(seg_path):
        raise FileNotFoundError(f"Missing segmentation file: {seg_path}")

    img_vol = nib.load(img_path).get_fdata()
    seg_vol = nib.load(seg_path).get_fdata()

    # FIX: slice_axis=0 means index axis 0, not axis 2
    if axis == 0:
        img_slice = img_vol[slice_idx, :, :]
        seg_slice = seg_vol[slice_idx, :, :]
    elif axis == 1:
        img_slice = img_vol[:, slice_idx, :]
        seg_slice = seg_vol[:, slice_idx, :]
    else:
        img_slice = img_vol[:, :, slice_idx]
        seg_slice = seg_vol[:, :, slice_idx]

    # Tumor label = 2. Label 3 is cyst — keep as tumor only here.
    # If you decide to merge cyst into lesion class, use:
    # tumor_mask = ((seg_slice == 2) | (seg_slice == 3)).astype(np.uint8)
    tumor_mask = (seg_slice == 2).astype(np.uint8)

    # Normalize WITHOUT HU values: percentile clip + min-max to 8-bit
    img_float = img_slice.astype(np.float32)
    p1, p99 = np.percentile(img_float, (1, 99))
    img_clipped = np.clip(img_float, p1, p99)
    img_norm = cv2.normalize(img_clipped, None, 0, 255, cv2.NORM_MINMAX)
    img_8bit = img_norm.astype(np.uint8)

    return img_8bit, tumor_mask


# ------------------------------------------------------------
# PHASE 1: ENHANCEMENT (all algorithms run on ORIGINAL image)
# ------------------------------------------------------------

# --- 1A. Spatial Domain: Anisotropic Diffusion vs Median ---
def anisotropic_diffusion(img, niter=10, kappa=30, gamma=0.15):
    """Perona-Malik anisotropic diffusion. Edge-preserving smoothing."""
    img_f = img.astype(np.float32)
    for _ in range(niter):
        dN = np.roll(img_f, -1, axis=0) - img_f
        dS = np.roll(img_f,  1, axis=0) - img_f
        dE = np.roll(img_f, -1, axis=1) - img_f
        dW = np.roll(img_f,  1, axis=1) - img_f

        cN = np.exp(-(dN / kappa) ** 2)
        cS = np.exp(-(dS / kappa) ** 2)
        cE = np.exp(-(dE / kappa) ** 2)
        cW = np.exp(-(dW / kappa) ** 2)

        img_f += gamma * (cN * dN + cS * dS + cE * dE + cW * dW)
        img_f = np.clip(img_f, 0, 255)
    return img_f.astype(np.uint8)


def median_filter(img, ksize=5):
    return cv2.medianBlur(img, ksize)


# --- 1B. Histogram: CLAHE vs Standard Histogram Equalization ---
def apply_clahe(img, clip_limit=3.0, tile_grid=(8, 8)):
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(img)


def apply_hist_eq(img):
    return cv2.equalizeHist(img)


# --- 1C. Frequency Domain: Homomorphic vs Butterworth Lowpass ---
def homomorphic_filter(img, sigma=30, gamma_l=0.5, gamma_h=2.0, c=1.0):
    img_f = img.astype(np.float32) + 1.0
    log_img = np.log(img_f)

    fft = np.fft.fft2(log_img)
    fft_shift = np.fft.fftshift(fft)

    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    d2 = (x - ccol) ** 2 + (y - crow) ** 2

    H = (gamma_h - gamma_l) * (1 - np.exp(-c * d2 / (2 * sigma ** 2))) + gamma_l

    filtered = fft_shift * H
    img_back = np.real(np.fft.ifft2(np.fft.ifftshift(filtered)))
    img_exp = np.exp(img_back)

    img_out = cv2.normalize(img_exp, None, 0, 255, cv2.NORM_MINMAX)
    return img_out.astype(np.uint8)


def butterworth_lowpass(img, cutoff=50, order=2):
    fft = np.fft.fft2(img.astype(np.float32))
    fft_shift = np.fft.fftshift(fft)

    rows, cols = img.shape
    crow, ccol = rows // 2, cols // 2
    y, x = np.ogrid[:rows, :cols]
    d = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)

    H = 1.0 / (1.0 + (d / cutoff) ** (2 * order))
    filtered = fft_shift * H
    img_back = np.real(np.fft.ifft2(np.fft.ifftshift(filtered)))

    img_out = cv2.normalize(img_back, None, 0, 255, cv2.NORM_MINMAX)
    return img_out.astype(np.uint8)


# --- 1D. Enhancement metrics ---
def compute_psnr(original, enhanced):
    mse = np.mean((original.astype(np.float32) - enhanced.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255.0 ** 2 / mse)


def compute_cnr(enhanced, mask):
    """CNR between tumor ROI and surrounding background."""
    roi = enhanced[mask == 1].astype(np.float32)
    bg = enhanced[mask == 0].astype(np.float32)
    if roi.size == 0 or bg.size == 0:
        return 0.0
    return float(abs(roi.mean() - bg.mean()) / (roi.std() + bg.std() + 1e-8))


# --- 1E. Run all Phase 1 algorithms on ORIGINAL image, pick best ---
def run_phase1(img_original, gt_mask):
    results = {
        "anisotropic_diffusion": anisotropic_diffusion(img_original),
        "median":               median_filter(img_original, ksize=5),
        "clahe":                apply_clahe(img_original),
        "hist_eq":              apply_hist_eq(img_original),
        "homomorphic":          homomorphic_filter(img_original),
        "butterworth_lp":       butterworth_lowpass(img_original, cutoff=50, order=2),
    }

    scores = {}
    for name, enhanced in results.items():
        scores[name] = {
            "cnr": compute_cnr(enhanced, gt_mask),
            "psnr": compute_psnr(img_original, enhanced),
        }

    best_name = max(scores, key=lambda k: scores[k]["cnr"])
    return best_name, results[best_name], results, scores


# ------------------------------------------------------------
# PHASE 2: SEGMENTATION (on enhanced image from Phase 1)
# ------------------------------------------------------------
def segment_adaptive_threshold(enhanced_img, block_size=35, C=5):
    """Strategy A: Adaptive Local Thresholding + morphological cleanup."""
    if block_size % 2 == 0:
        block_size += 1

    thresh = threshold_local(enhanced_img, block_size=block_size, offset=C)
    binary = (enhanced_img > thresh).astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return binary
    largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return (labels == largest_label).astype(np.uint8)


def segment_marker_watershed(enhanced_img, min_distance=20):
    """Strategy B: Marker-Controlled Watershed."""
    _, fg = cv2.threshold(enhanced_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    fg = fg.astype(np.uint8)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel, iterations=1)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel, iterations=2)

    dist = ndimage.distance_transform_edt(fg)
    local_max = peak_local_max(dist, min_distance=min_distance, labels=fg, exclude_border=False)
    markers = np.zeros_like(fg, dtype=np.int32)
    for i, (r, c) in enumerate(local_max, start=1):
        markers[r, c] = i

    labels = watershed(-dist, markers, mask=fg)

    if labels.max() == 0:
        return np.zeros_like(fg)
    unique, counts = np.unique(labels[labels > 0], return_counts=True)
    largest_label = unique[np.argmax(counts)]
    return (labels == largest_label).astype(np.uint8)


def compute_dice(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    if pred.sum() + gt.sum() == 0:
        return 1.0
    return 2.0 * inter / (pred.sum() + gt.sum())


def compute_iou(pred, gt):
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return inter / union


def run_phase2(enhanced_img, gt_mask):
    pred_adaptive  = segment_adaptive_threshold(enhanced_img)
    pred_watershed = segment_marker_watershed(enhanced_img)

    return {
        "adaptive_threshold": {
            "mask": pred_adaptive,
            "dice": compute_dice(pred_adaptive, gt_mask),
            "iou":  compute_iou(pred_adaptive, gt_mask),
        },
        "marker_watershed": {
            "mask": pred_watershed,
            "dice": compute_dice(pred_watershed, gt_mask),
            "iou":  compute_iou(pred_watershed, gt_mask),
        },
    }


# ------------------------------------------------------------
# Visualization: red predicted contour, green GT contour
# ------------------------------------------------------------
def visualize_segmentation(original_img, pred_mask, gt_mask):
    vis = cv2.cvtColor(original_img, cv2.COLOR_GRAY2BGR)

    gt_contours, _ = cv2.findContours(gt_mask.astype(np.uint8),
                                      cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, gt_contours, -1, (0, 255, 0), 2)     # green = GT

    pred_contours, _ = cv2.findContours(pred_mask.astype(np.uint8),
                                        cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, pred_contours, -1, (0, 0, 255), 2)   # red = prediction

    return vis


# ------------------------------------------------------------
# Main driver
# ------------------------------------------------------------
def main(df):
    train_df = df[df["set"] == "train"].reset_index(drop=True)
    print(f"\nLoaded {len(df)} rows, {len(train_df)} training slices")

    os.makedirs("outputs/enhanced", exist_ok=True)
    os.makedirs("outputs/vis", exist_ok=True)

    all_rows = []

    for _, row in train_df.iterrows():
        image_id = row["image_id"]
        print(f"\nProcessing {image_id} (case {row['case']}, slice {row['slice']}, axis {row['slice_axis']})")

        img_orig, gt_tumor = load_slice_from_row(row)

        if gt_tumor.sum() == 0:
            print("  -> no tumor label in this slice; skipping")
            continue

        # Sanity check against CSV tumor_px
        expected_px = int(row["tumor_px"])
        actual_px   = int(gt_tumor.sum())
        if expected_px != actual_px:
            print(f"  WARNING: CSV tumor_px={expected_px} but loaded={actual_px}")

        # Phase 1
        best_name, best_img, all_enhanced, scores = run_phase1(img_orig, gt_tumor)
        print(f"  Phase 1 best: {best_name} "
              f"(CNR={scores[best_name]['cnr']:.3f}, PSNR={scores[best_name]['psnr']:.2f})")

        cv2.imwrite(f"outputs/enhanced/{image_id}_{best_name}.png", best_img)

        # Phase 2
        seg_results = run_phase2(best_img, gt_tumor)

        for strategy, res in seg_results.items():
            all_rows.append({
                "image_id":         image_id,
                "case":             int(row["case"]),
                "slice":            int(row["slice"]),
                "best_enhancement": best_name,
                "strategy":         strategy,
                "dice":             res["dice"],
                "iou":              res["iou"],
                "gt_tumor_px":      int(gt_tumor.sum()),
                "pred_px":          int(res["mask"].sum()),
            })

            vis = visualize_segmentation(img_orig, res["mask"], gt_tumor)
            cv2.imwrite(f"outputs/vis/{image_id}_{strategy}.png", vis)

    results_df = pd.DataFrame(all_rows)
    results_df.to_csv("outputs/phase2_results.csv", index=False)

    print("\n===== Average Dice / IoU per strategy =====")
    print(results_df.groupby("strategy")[["dice", "iou"]].mean())

    print("\n===== Average Dice / IoU per enhancement =====")
    print(results_df.groupby("best_enhancement")[["dice", "iou"]].mean())

    print("\n===== Strategy meeting >=75% avg Dice =====")
    for strategy, grp in results_df.groupby("strategy"):
        m = grp["dice"].mean()
        print(f"  {strategy}: {m*100:.2f}% -> {'PASS' if m >= 0.75 else 'FAIL'}")


if __name__ == "__main__":
    df = pd.read_csv(CSV_PATH)
    main(df)