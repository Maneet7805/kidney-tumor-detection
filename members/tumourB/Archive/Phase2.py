"""
TUMOR B - PHASE 2: SEGMENTATION (two methods, inside the automatic ROI)

    Method A : adaptive local thresholding
    Method B : marker-controlled watershed

Both work on ONE enhanced image from Phase 1 (default: anisotropic diffusion) and only
inside the ROI that AutoROI.py finds from the image alone.

The ground truth is NEVER used to segment. It is used only at the end, to measure
Dice / IoU and to draw the green outline.

Run this file to see one image: red outline = predicted, green outline = ground truth.

Needs: numpy, opencv-python, scikit-image, matplotlib, and the other main files.
"""
import numpy as np
import cv2
from skimage.filters import threshold_multiotsu
import matplotlib.pyplot as plt

from LoadDataAndNormalise import list_images, load_image
from Phase1 import run_phase1
from AutoROI import find_roi

# =====================================================================
#                              SETTINGS
# =====================================================================
IMAGE_ID = "case00044_z031"                    # None = the first training image. Or e.g. "case00040_z066"
SEGMENTATION_INPUT = "Anisotropic diffusion"   # which Phase 1 output is segmented
                                   # (or "Median filter", "CLAHE", ...)

# "darker" = the tumour is darker than the kidney, "brighter" = the opposite.
# It was darker in 37 of 48 images and brighter in 11, so no setting suits every image.
TUMOR_POLARITY = "darker"

SKIP_FAT = True                    # remove the very dark fat from the ROI before segmenting
FAT_CLASSES = 2                    # Otsu classes for the fat cut: 2 = ordinary Otsu (the first version),
                                   # 3 or 4 = Multi-Otsu, cut = the LOWEST threshold (fat only)

ADAPTIVE_BLOCK_SIZE, ADAPTIVE_C = 31, 2   # window size (must be an odd number) and the offset
ADAPTIVE_OPEN_KERNEL = 3                  # removes tiny specks

WATERSHED_OPEN_KERNEL, WATERSHED_OPEN_ITERATIONS = 3, 1
WATERSHED_FG_FRACTION = 0.4        # a blob's "sure core" = pixels deeper than 40% of its max depth

CLOSE_KERNEL = 3                   # final cleanup: closing
MIN_COMPONENT_SIZE = 30            # blobs smaller than this many pixels are deleted


# =====================================================================
#                 STEP 0: the pixels we are allowed to look at
# =====================================================================
def candidate_area(image, roi):
    """Pixels of the ROI that are worth looking at.
    Fat is very dark and would fool the thresholds, so (if SKIP_FAT) the darkest group
    of pixels inside the ROI is removed. 'Darkest group' = below the lowest Otsu cut computed
    on the ROI pixels only (FAT_CLASSES says how many classes). Uses the image only."""
    area = roi.copy()
    if SKIP_FAT and area.sum() > 50:
        if FAT_CLASSES == 2:
            level, _ = cv2.threshold(image[area].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            level = threshold_multiotsu(image[area], classes=FAT_CLASSES)[0]     # lowest cut = fat
        area = area & (image > level)
    return area


# =====================================================================
#                 METHOD A: adaptive local thresholding
# =====================================================================
def adaptive_local_threshold(image, area):
    """Each pixel is compared with the (Gaussian-weighted) mean of its own neighbourhood.
    'darker' keeps pixels that are darker than their surroundings by more than C."""
    kind = cv2.THRESH_BINARY_INV if TUMOR_POLARITY == "darker" else cv2.THRESH_BINARY
    mask = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 kind, ADAPTIVE_BLOCK_SIZE, ADAPTIVE_C)
    mask[~area] = 0                                   # only inside the allowed area
    kernel = np.ones((ADAPTIVE_OPEN_KERNEL, ADAPTIVE_OPEN_KERNEL), np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)     # opening removes tiny specks


# =====================================================================
#                 METHOD B: marker-controlled watershed
# =====================================================================
def marker_watershed(image, area):
    """1. Otsu threshold on the allowed pixels -> candidate blobs.
    2. Sure background = candidates made bigger. Sure foreground = the core of each blob.
    3. Watershed grows the cores until they meet the background."""
    pixels = image[area].reshape(-1, 1)
    if pixels.size < 50:
        return np.zeros_like(image)
    level, _ = cv2.threshold(pixels, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if TUMOR_POLARITY == "darker":
        binary = np.uint8(image <= level) * 255
    else:
        binary = np.uint8(image > level) * 255
    binary[~area] = 0

    kernel = np.ones((WATERSHED_OPEN_KERNEL, WATERSHED_OPEN_KERNEL), np.uint8)
    opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel,
                               iterations=WATERSHED_OPEN_ITERATIONS)
    if not opening.any():
        return np.zeros_like(image)

    sure_bg = cv2.dilate(opening, np.ones((3, 3), np.uint8), iterations=3)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)

    # core of EVERY blob, measured against that blob's own thickest point
    count, blob_labels = cv2.connectedComponents(opening)
    sure_fg = np.zeros_like(opening)
    for blob in range(1, count):
        region = blob_labels == blob
        sure_fg[region & (dist > WATERSHED_FG_FRACTION * dist[region].max())] = 255

    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1                  # 1 = background, 2,3,... = one label per core
    markers[unknown == 255] = 0            # 0 = "let the watershed decide"

    markers = cv2.watershed(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), markers)
    mask = np.uint8(markers > 1) * 255
    mask[~area] = 0
    return mask


# =====================================================================
#                 CLEANUP (shape only, no ground truth)
# =====================================================================
def clean_mask(mask):
    """closing -> fill holes -> delete tiny blobs. Returns a boolean mask."""
    kernel = np.ones((CLOSE_KERNEL, CLOSE_KERNEL), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(mask)
    cv2.drawContours(mask, contours, -1, 255, thickness=cv2.FILLED)       # fill holes
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    out = np.zeros(mask.shape, bool)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= MIN_COMPONENT_SIZE:
            out[labels == i] = True
    return out


def segment(enhanced, roi):
    """Run both methods. Returns {"Adaptive threshold": bool mask, "Watershed": bool mask}."""
    area = candidate_area(enhanced, roi)
    return {
        "Adaptive threshold": clean_mask(adaptive_local_threshold(enhanced, area)),
        "Watershed": clean_mask(marker_watershed(enhanced, area)),
    }


# =====================================================================
#                 EVALUATION (ground truth used here ONLY)
# =====================================================================
def dice(pred, truth):
    total = pred.sum() + truth.sum()
    return 1.0 if total == 0 else 2.0 * np.logical_and(pred, truth).sum() / total


def iou(pred, truth):
    union = np.logical_or(pred, truth).sum()
    return 1.0 if union == 0 else np.logical_and(pred, truth).sum() / union


def overlay(normalized, pred, truth):
    """Normalized image with the predicted outline in RED and the ground truth in GREEN."""
    picture = cv2.cvtColor(normalized, cv2.COLOR_GRAY2RGB)
    for mask, colour in ((pred, (255, 0, 0)), (truth, (0, 255, 0))):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(picture, contours, -1, colour, 1)
    return picture


# =====================================================================
#                 DEMO: one image
# =====================================================================
if __name__ == "__main__":
    images = list_images("train")
    chosen = images[0]
    if IMAGE_ID is not None:
        chosen = [i for i in list_images() if i["image_id"] == IMAGE_ID][0]

    data = load_image(chosen["case"], chosen["slice"])
    normalized = data["normalized"]
    truth = data["tumor_gt"]

    enhanced = run_phase1(normalized)[SEGMENTATION_INPUT]     # Phase 1 output
    roi = find_roi(normalized)["roi"]                          # automatic ROI
    results = segment(enhanced, roi)

    print(f"Image {chosen['image_id']}   input = {SEGMENTATION_INPUT}   polarity = {TUMOR_POLARITY}")
    print(f"ROI pixels {roi.sum()}   tumour pixels (ground truth) {truth.sum()}")
    print(f"{'method':20s} {'pred px':>8s} {'Dice':>6s} {'IoU':>6s}")
    for name, mask in results.items():
        print(f"{name:20s} {mask.sum():8d} {dice(mask, truth):6.2f} {iou(mask, truth):6.2f}")

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes[0, 0].imshow(enhanced, cmap="gray", vmin=0, vmax=255)
    axes[0, 0].set_title(f"Input: {SEGMENTATION_INPUT}")
    axes[0, 1].imshow(candidate_area(enhanced, roi), cmap="gray")
    axes[0, 1].set_title("Pixels allowed (ROI, fat removed)")
    axes[0, 2].imshow(truth, cmap="gray")
    axes[0, 2].set_title("Ground truth (evaluation only)")
    for col, (name, mask) in enumerate(results.items()):
        axes[1, col].imshow(overlay(normalized, mask, truth))
        axes[1, col].set_title(f"{name}  Dice {dice(mask, truth):.2f}  IoU {iou(mask, truth):.2f}\nred = predicted, green = ground truth")
    axes[1, 2].imshow(np.zeros_like(normalized), cmap="gray")
    axes[1, 2].axis("off")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    plt.show()