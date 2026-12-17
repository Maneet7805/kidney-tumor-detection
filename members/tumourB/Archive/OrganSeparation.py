"""
TUMOR B - CAN TOUCHING ORGANS BE SEPARATED? (Steps 6 and 7, measurement only)

Idea: fat is dark, so removing fat leaves "tissue" (kidney, tumour, muscle, bowel ...). Organs that
touch each other stay joined. An OPENING (erosion, then dilation) with a structuring element
(SE) we design can cut thin bridges between them. Then connected-component labelling gives the
separate PIECES.

For each fat rule, SE shape and SE size this script measures, on the training images:
    - how many pieces appear
    - how much of the tumour survives the opening
    - how much of the tumour sits in its best piece, and how big that piece is compared with
      the tumour (1 = same size)
    - "best-piece Dice": the Dice we would get IF we chose exactly the right piece.
      This is a ceiling for any piece-choosing rule, not a method. The ground truth is used
      ONLY as a ruler here. Nothing is selected with it.
    - how often the best piece is the largest one (for information only; we do not keep the
      largest piece automatically)

Fat rules:  "otsu2"  = the Otsu cut of Phase2.py (2 classes)
            "valley" = our own rule: the valley between the first two peaks of the ROI histogram

Needs: numpy, opencv-python, scipy, and the other main files. Writes organ_separation.csv.
"""
import csv
import numpy as np
import cv2
from scipy.signal import find_peaks

import Phase2
from LoadDataAndNormalise import list_images, load_image
from Phase1 import run_phase1
from AutoROI import find_roi

# ---------------- SETTINGS ----------------
IMAGES_TO_RUN = "train"                   # adjust settings on TRAIN only
SEGMENTATION_INPUT = "Anisotropic diffusion"
FAT_RULES = ["otsu2", "valley"]
SE_SHAPES = ["square", "ellipse", "cross"]   # the structuring-element shapes we try
SE_SIZES = [3, 5, 9, 15]                     # width of the SE in pixels (odd numbers)
VALLEY_SMOOTH = 9                            # histogram smoothing (bins) for the valley rule
MIN_PEAK = 0.10                              # a histogram peak must be at least 10% of the tallest


def make_se(shape, size):
    """Structuring element: a square, an ellipse (disk) or a cross, size x size pixels."""
    kinds = {"square": cv2.MORPH_RECT, "ellipse": cv2.MORPH_ELLIPSE, "cross": cv2.MORPH_CROSS}
    return cv2.getStructuringElement(kinds[shape], (size, size))


def fat_cut_valley(image, roi):
    """Pixels of the ROI that are not fat. Fat is the first (darkest) histogram peak and soft tissue
    the next one; the cut is the lowest point between them. If two peaks are not found,
    the Otsu cut is used instead. Uses the image only."""
    pixels = image[roi]
    hist = np.bincount(pixels, minlength=256).astype(float)
    hist[0] = 0                                                   # black = outside the body
    smooth = np.convolve(hist, np.ones(VALLEY_SMOOTH) / VALLEY_SMOOTH, mode="same")
    peaks, _ = find_peaks(smooth, height=MIN_PEAK * smooth.max())
    if len(peaks) >= 2:
        valley = peaks[0] + int(np.argmin(smooth[peaks[0]:peaks[1] + 1]))
        return roi & (image > valley), True
    level, _ = cv2.threshold(pixels.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return roi & (image > level), False


def tissue_area(image, roi, rule):
    """The pixels left after the fat cut, and whether the rule worked without falling back."""
    if rule == "valley":
        return fat_cut_valley(image, roi)
    Phase2.SKIP_FAT, Phase2.FAT_CLASSES = True, 2
    return Phase2.candidate_area(image, roi), True


if __name__ == "__main__":
    # ---------------- run ----------------
    images = list_images(None if IMAGES_TO_RUN == "all" else IMAGES_TO_RUN)
    rows = []
    for n, info in enumerate(images, start=1):
        print(f"[{n}/{len(images)}] {info['image_id']}")
        data = load_image(info["case"], info["slice"])
        roi = find_roi(data["normalized"])["roi"]
        image = run_phase1(data["normalized"])[SEGMENTATION_INPUT]
        tumor = data["tumor_gt"]                                      # RULER ONLY
        for rule in FAT_RULES:
            tissue, worked = tissue_area(image, roi, rule)
            kept = 100 * (tumor & tissue).sum() / max(tumor.sum(), 1)
            for shape in SE_SHAPES:
                for size in SE_SIZES:
                    opened = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, make_se(shape, size))
                    count, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=4)
                    sizes = stats[1:, cv2.CC_STAT_AREA]               # piece areas (label 0 = background)
                    inside = np.bincount(labels[tumor], minlength=count)[1:]   # tumour pixels per piece
                    if len(sizes) and inside.sum() > 0:
                        dice_each = 2.0 * inside / (sizes + tumor.sum())
                        best = int(np.argmax(dice_each))                   # the piece that fits the tumour best
                        best_dice = float(dice_each[best])
                        share = inside[best] / tumor.sum()
                        ratio = sizes[best] / tumor.sum()
                        is_largest = bool(sizes[best] == sizes.max())
                    else:
                        best_dice, share, ratio, is_largest = 0.0, 0.0, 0.0, False
                    rows.append({"image_id": info["image_id"], "fat_rule": rule, "rule_worked": worked,
                                 "se_shape": shape, "se_size": size, "tumor_px": int(tumor.sum()),
                                 "tumor_kept_after_fat_cut": round(float(kept), 1),
                                 "tumor_kept_after_opening": round(100 * (tumor & (labels > 0)).sum() / max(tumor.sum(), 1), 1),
                                 "pieces": int(len(sizes)), "tumor_in_best_piece": round(100 * float(share), 1),
                                 "best_piece_over_tumor": round(float(ratio), 2),
                                 "best_piece_dice": round(best_dice, 4), "best_is_largest": is_largest})

    with open("organ_separation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # ---------------- summary: one line per fat rule / SE ----------------
    print(f"\n{'fat rule':8s} {'SE':>8s} {'size':>4s} {'fat cut':>7s} {'opened':>7s} {'pieces':>6s} {'in best':>7s} "
          f"{'piece/tum':>9s} {'bestDice':>8s} {'>=0.5':>5s} {'>=0.75':>6s} {'largest':>7s}")
    for rule in FAT_RULES:
        for shape in SE_SHAPES:
            for size in SE_SIZES:
                r = [x for x in rows if x["fat_rule"] == rule and x["se_shape"] == shape and x["se_size"] == size]
                d = np.array([x["best_piece_dice"] for x in r])
                print(f"{rule:8s} {shape:>8s} {size:4d} {np.mean([x['tumor_kept_after_fat_cut'] for x in r]):6.1f}% "
                      f"{np.mean([x['tumor_kept_after_opening'] for x in r]):6.1f}% {np.mean([x['pieces'] for x in r]):6.1f} "
                      f"{np.mean([x['tumor_in_best_piece'] for x in r]):6.1f}% "
                      f"{np.median([x['best_piece_over_tumor'] for x in r]):9.1f} {d.mean():8.2f} "
                      f"{(d >= 0.5).sum():5d} {(d >= 0.75).sum():6d} {sum(x['best_is_largest'] for x in r):4d}/{len(r)}")
    print("\nrule_worked = False means the valley rule found fewer than two peaks and used Otsu instead.")
    print("images where it fell back:", sorted({x["image_id"] for x in rows if x["fat_rule"] == "valley" and not x["rule_worked"]}))