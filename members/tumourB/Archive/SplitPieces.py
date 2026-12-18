"""
TUMOR B - CAN A WATERSHED SPLIT THE PIECES? (Step 9 idea, measurement only)

OrganSeparation.py showed that after the fat cut and an opening the piece that holds the tumour
is still several times too big: the organs are still joined. Here every piece is split again with a
MARKER-CONTROLLED WATERSHED on its distance transform (the distance of each pixel to the nearest
background pixel). Thin necks between two blobs are shallow, so the watershed cuts there.

    1. tissue = ROI after the fat cut, then an opening (square SE)        (OrganSeparation.py)
    2. distance transform of the opened tissue
    3. markers = the deep cores of every piece (two rules, see MARKER_SETTINGS)
    4. watershed on -distance, inside the tissue  ->  sub-pieces
    5. measure, with the ground truth only as a RULER, the Dice of the sub-piece that fits the
       tumour best ("best-piece Dice"), and compare it with the same number before the split.
       This is a ceiling for any rule that picks a sub-piece, not a method.

Marker rules:  ("fraction", f) = pixels deeper than f x the deepest point of their piece
                                  (the rule of Phase2.py, with f = 0.4)
               ("peaks", d)    = local maxima of the distance transform at least d pixels apart

Needs: numpy, opencv-python, scipy, scikit-image, and the other main files. Writes split_pieces.csv.
"""
import csv
import numpy as np
import cv2
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import label
from skimage.segmentation import watershed

from LoadDataAndNormalise import list_images, load_image
from Phase1 import run_phase1
from AutoROI import find_roi
from OrganSeparation import make_se, tissue_area      # same fat rules and structuring elements

# ---------------- SETTINGS ----------------
IMAGES_TO_RUN = "train"                   # adjust settings on TRAIN only
SEGMENTATION_INPUT = "Anisotropic diffusion"
FAT_RULES = ["otsu2", "valley"]
SE_SHAPE = "square"
SE_SIZES = [5, 9]                         # 15 removed tumour in OrganSeparation, so it is not used
MARKER_SETTINGS = [("fraction", 0.4), ("peaks", 7), ("peaks", 15)]
MIN_DEPTH = 3                             # a "peak" must be at least 3 pixels from the background


def split_pieces(opened, marker_rule, value):
    """Cut the pieces of a 0/1 picture with a marker-controlled watershed. Returns a label picture."""
    count, pieces = cv2.connectedComponents(opened, connectivity=4)
    dist = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
    markers = np.zeros(opened.shape, np.int32)
    if marker_rule == "fraction":
        deepest = ndi.maximum(dist, pieces, index=np.arange(count))          # deepest point of each piece
        core = (dist > value * deepest[pieces]) & (pieces > 0)
        markers = label(core, connectivity=1).astype(np.int32)
    else:
        peaks = peak_local_max(dist, min_distance=int(value), threshold_abs=MIN_DEPTH,
                               labels=pieces, exclude_border=False)
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    split = watershed(-dist, markers, mask=opened > 0)                       # flood from the markers
    rest = label((opened > 0) & (split == 0), connectivity=1)                # pieces that got no marker
    split[rest > 0] = rest[rest > 0] + split.max()                           # stay as pieces of their own
    return split


def best_piece(labels, tumor):
    """The piece that fits the tumour best (ruler only): its Dice, its share of the tumour, its size / tumour."""
    sizes = np.bincount(labels.ravel())[1:]
    inside = np.bincount(labels[tumor], minlength=len(sizes) + 1)[1:]
    if len(sizes) == 0 or inside.sum() == 0:
        return 0.0, 0.0, 0.0, len(sizes)
    dice_each = 2.0 * inside / (sizes + tumor.sum())
    k = int(np.argmax(dice_each))
    return float(dice_each[k]), float(inside[k] / tumor.sum()), float(sizes[k] / tumor.sum()), len(sizes)


if __name__ == "__main__":
    images = list_images(None if IMAGES_TO_RUN == "all" else IMAGES_TO_RUN)
    rows = []
    for n, info in enumerate(images, start=1):
        print(f"[{n}/{len(images)}] {info['image_id']}")
        data = load_image(info["case"], info["slice"])
        roi = find_roi(data["normalized"])["roi"]
        image = run_phase1(data["normalized"])[SEGMENTATION_INPUT]
        tumor = data["tumor_gt"]                                  # RULER ONLY
        for rule in FAT_RULES:
            tissue, _ = tissue_area(image, roi, rule)
            for size in SE_SIZES:
                opened = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, make_se(SE_SHAPE, size))
                unsplit_dice, _, _, pieces_before = best_piece(label(opened, connectivity=1), tumor)
                for marker_rule, value in MARKER_SETTINGS:
                    split = split_pieces(opened, marker_rule, value)
                    dice, share, ratio, pieces_after = best_piece(split, tumor)
                    rows.append({"image_id": info["image_id"], "fat_rule": rule, "se_size": size,
                                 "markers": f"{marker_rule} {value}", "tumor_px": int(tumor.sum()),
                                 "pieces_before": pieces_before, "pieces_after": pieces_after,
                                 "tumor_in_best_piece": round(100 * share, 1),
                                 "best_piece_over_tumor": round(ratio, 2),
                                 "unsplit_best_dice": round(unsplit_dice, 4), "best_piece_dice": round(dice, 4)})

    with open("split_pieces.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'fat rule':8s} {'SE':>3s} {'markers':>14s} {'pieces':>11s} {'in best':>7s} {'piece/tum':>9s} "
          f"{'before':>6s} {'after':>6s} {'>=0.5':>5s} {'>=0.75':>6s} {'better':>6s} {'worse':>5s}")
    for rule in FAT_RULES:
        for size in SE_SIZES:
            for marker_rule, value in MARKER_SETTINGS:
                r = [x for x in rows if x["fat_rule"] == rule and x["se_size"] == size
                     and x["markers"] == f"{marker_rule} {value}"]
                after = np.array([x["best_piece_dice"] for x in r])
                before = np.array([x["unsplit_best_dice"] for x in r])
                print(f"{rule:8s} {size:3d} {marker_rule + ' ' + str(value):>14s} "
                      f"{np.mean([x['pieces_before'] for x in r]):4.1f}->{np.mean([x['pieces_after'] for x in r]):4.1f} "
                      f"{np.mean([x['tumor_in_best_piece'] for x in r]):6.1f}% "
                      f"{np.median([x['best_piece_over_tumor'] for x in r]):9.1f} {before.mean():6.2f} {after.mean():6.2f} "
                      f"{(after >= 0.5).sum():5d} {(after >= 0.75).sum():6d} "
                      f"{(after > before + 0.05).sum():6d} {(after < before - 0.05).sum():5d}")
    best = {}
    for x in rows:
        best[x["image_id"]] = max(best.get(x["image_id"], 0.0), x["best_piece_dice"])
    d = np.array(list(best.values()))
    print(f"\nbest of all settings for each image (reference only, it uses the ground truth): mean {d.mean():.2f}, "
          f"{(d >= 0.5).sum()} images at 0.5 or more, {(d >= 0.75).sum()} at 0.75 or more")
    print("better / worse = images where the split raised / lowered the best-piece Dice by more than 0.05.")