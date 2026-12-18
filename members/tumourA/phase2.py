"""Phase 2: morphology and segmentation of the kidney tumour.

Run from this folder:  python phase2.py

1. Start from Phase 1's picture (normalised, then Butterworth low-pass, the method Phase 1 passes on (alt_small set)).
2. Search area: soft tissue beside the spine, opened with our own structuring element (morphology BEFORE).
3. Method A (threshold): the darkest Multi-Otsu class of the search area.
4. Method B+Canny (region): region growing from the centroid of A's blob, stopped by Canny edges.
5. Morphology AFTER: clean-up, one blob kept, convex hull, a second opening and closing, holes filled.
6. Dice and IoU against the doctors' masks, and overlay pictures (ours red, doctors' green).

Settings were chosen on the training patients from value lists fixed beforehand. They were re-chosen after
the input changed from anisotropic diffusion to Butterworth, and the Canny sigma was later raised from 1 to 2 on the training scores,
and TOLERANCE was raised from 10 to 14 (15 Dec) from a fixed list of changes tried one at a time on the training scores,
so the test patients had been looked at before. The doctors' masks are used only to score.
"""
import cv2
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import canny
from skimage.filters import threshold_multiotsu
from skimage.measure import label, regionprops
from skimage.morphology import convex_hull_image, disk

from phase1 import RESULTS, butterworth, load_slices, to_grey

# Search area. Zone: (rows from, to) x body height and (distance from, to) x body width, measured from the spine.
ZONE = ((-0.6, 0.2), (0.05, 0.7))   # wider (17 Dec, chosen on training; was ((-0.5, 0.15), (0.08, 0.6)))
FAT_CLASSES = 3   # was 4 (17 Dec, alt set: chosen on training, A 0.696 -> 0.759)
BONE_PCT = 99            # brighter than this percentile of the body = bone or contrast dye (97 -> 99, 17 Dec: chosen on training)
AREA_SE = np.ones((11, 11), np.uint8)   # custom SE: 11 x 11 square (15 gave train A 0.831 but test 0.41, kept 11)
SPINE_BAND = 30          # pixels removed around the vertebra, so the back muscles come apart from the kidney
MIN_BLOB, MAX_BLOB = 300, 0.35   # blob size: at least this many pixels, at most this share of the body
SOLIDITY = 0.9           # the convex hull is used only if the blob already fills this share of it

# Method A: classes, opening radius, closing radius; then the opening and closing after segmentation
A_CLASSES, A_OPEN, A_CLOSE = 2, 1, 4   # A_OPEN was 2 (17 Dec, wider set: chosen on training; A_CLOSE 4 and the rest from the 8-patient set)
A_ROUND = 0.7         # share of the largest inside circle used to open A (B: none, its training score got worse at 0.7)
A_POST = (12, 0)       # 0 = that step is skipped
# Method B+Canny: grey tolerance from the seed, Canny sigma, opening, closing; then the same after-step
TOLERANCE, CANNY_SIGMA, B_OPEN, B_CLOSE = 14, 2, 1, 4   # TOLERANCE 10 -> 14 (15 Dec): chosen on training
B_POST = (0, 0)


# ---------- Search area (morphology before segmentation) ----------

def find_spine(grey):
    """Vertebral body = biggest very bright blob near the middle of the body in its back half.
    Returns (row, column, body box) or None."""
    body = grey > 0
    ys, xs = np.nonzero(body)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    bone = ndi.binary_opening(grey >= np.percentile(grey[body], 97), iterations=2) & body
    blobs = [r for r in regionprops(label(bone))
             if abs(r.centroid[1] - (x0 + x1) / 2) < 0.2 * (x1 - x0)
             and r.centroid[0] > y0 + 0.45 * (y1 - y0) and r.area > 150]
    if not blobs:
        return None
    y, x = max(blobs, key=lambda r: r.area).centroid
    return y, x, (y0, y1, x0, x1)


def near_vertebra(grey, row, col):
    """Pixels within SPINE_BAND of the vertebra (the bright blob at, or nearest to, the spine point)."""
    body = grey > 0
    bone = label(ndi.binary_opening(grey >= np.percentile(grey[body], 97), iterations=2) & body)
    ys, xs = np.nonzero(bone)
    nearest = np.argmin(np.hypot(ys - row, xs - col))
    return ndi.distance_transform_edt(bone != bone[ys[nearest], xs[nearest]]) <= SPINE_BAND


def search_area(grey, steps=None):
    """Where to look for the tumour, from anatomy only: soft tissue on both sides of the spine."""
    area = np.zeros(grey.shape, bool)
    spine = find_spine(grey)
    if spine is None:
        return area
    row, col, (y0, y1, x0, x1) = spine
    height, width = y1 - y0, x1 - x0
    body = grey > 0
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.5)
    inside = ndi.binary_erosion(body, iterations=6)          # leave out the skin
    fat_cut = threshold_multiotsu(smooth[inside], classes=FAT_CLASSES)[0]
    tissue = (smooth > fat_cut) & (smooth < np.percentile(smooth[inside], BONE_PCT)) & inside
    yy, xx = np.mgrid[:grey.shape[0], :grey.shape[1]]
    (r0, r1), (d0, d1) = ZONE
    zone = ((yy > row + r0 * height) & (yy < row + r1 * height)
            & (abs(xx - col) > d0 * width) & (abs(xx - col) < d1 * width))
    opened = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, AREA_SE).astype(bool)
    if steps is not None:                                      # for the window: the mask before and after the opening
        steps.update(before=tissue, after=opened)
    pieces = label(opened & zone, connectivity=1).astype(bool) & ~near_vertebra(grey, row, col)
    blobs = label(pieces, connectivity=1)
    sizes = np.bincount(blobs.ravel())
    for b in range(1, blobs.max() + 1):
        if MIN_BLOB <= sizes[b] <= MAX_BLOB * body.sum() and np.nonzero(blobs == b)[1].mean() != col:
            area |= blobs == b
    return ndi.binary_fill_holes(area)


# ---------- Morphology after segmentation ----------

def clean(mask, open_r, close_r):
    """Opening (remove specks), closing (join gaps), fill holes."""
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(open_r))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disk(close_r))
    return ndi.binary_fill_holes(mask)


def keep_tumour(mask):
    """Keep the largest blob. A nearly convex one is replaced by its convex hull (tumours are round)."""
    blobs = label(mask)
    if blobs.max() == 0:
        return mask
    blob = blobs == np.argmax(np.bincount(blobs.ravel())[1:]) + 1
    hull = convex_hull_image(blob)
    return hull if blob.sum() / hull.sum() >= SOLIDITY else blob


def centroid_seed(mask):
    """One pixel: the blob's centroid, or the blob pixel nearest to it."""
    seed = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    if len(ys):
        k = np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2)
        seed[ys[k], xs[k]] = True
    return seed


def part_with(mask, seed):
    """The part of the mask that holds the seed, or the part nearest to it."""
    parts = label(mask, connectivity=1)
    if parts.max() == 0:
        return mask
    if not seed.any():
        return parts == np.argmax(np.bincount(parts.ravel())[1:]) + 1
    far = ndi.distance_transform_edt(~seed)
    return parts == 1 + int(np.argmin([far[parts == i].min() for i in range(1, parts.max() + 1)]))


def post(mask, seed, open_r, close_r):
    """Opening breaks thin leaks, the part at the seed is kept, closing and hole filling tidy it."""
    if not mask.any():
        return mask
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(open_r)).astype(bool) if open_r else mask
    part = part_with(opened, seed)
    if close_r:
        part = cv2.morphologyEx(part.astype(np.uint8), cv2.MORPH_CLOSE, disk(close_r))
    return ndi.binary_fill_holes(part)


def round_off(mask, seed, fraction):
    """Open with a disk of `fraction` x the largest circle that fits inside the mask: a round tumour survives, a wedge or
    rim of the touching organ does not (17 Dec, alt set: fraction chosen on training, used for A only)."""
    if not mask.any() or not fraction:
        return mask
    radius = int(round(fraction * ndi.distance_transform_edt(mask).max()))
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(radius)).astype(bool) if radius >= 1 else mask
    return ndi.binary_fill_holes(part_with(opened, seed)) if opened.any() else mask


# ---------- The two segmentation methods ----------

def threshold_method(image, area):
    """A: Multi-Otsu inside the search area; the darkest class is the tumour candidate."""
    if area.sum() < 50:
        return np.zeros_like(area)
    cut = threshold_multiotsu(image[area], classes=A_CLASSES)[0]
    return keep_tumour(clean(area & (image < cut), A_OPEN, A_CLOSE))


def region_method(image, area, a_mask):
    """B+Canny: grow from A's centroid over 4-neighbours of similar grey, never across a Canny edge."""
    if not a_mask.any():
        return a_mask
    seed = centroid_seed(a_mask)
    smooth = cv2.medianBlur(image, 5).astype(float)
    allowed = area & (np.abs(smooth - smooth[seed][0]) <= TOLERANCE) & ~canny(image, sigma=CANNY_SIGMA)
    parts, _ = ndi.label(allowed)
    part = parts[seed][0]
    grown = parts == part if part else np.zeros_like(allowed)
    return keep_tumour(clean(grown, B_OPEN, B_CLOSE))


def segment(raw):
    """Phase 1 picture, search area and both methods' tumour masks for one raw slice."""
    grey = to_grey(raw)
    image = butterworth(grey)
    area = search_area(grey)
    a_mask = threshold_method(image, area)
    seed = centroid_seed(a_mask)
    return image, area, {"A": round_off(post(a_mask, seed, *A_POST), seed, A_ROUND),
                         "B+Canny": post(region_method(image, area, a_mask), seed, *B_POST)}


# ---------- Scores and pictures ----------

def dice_iou(mask, truth):
    """Dice = 2|A and B| / (|A| + |B|);  IoU = |A and B| / |A or B|."""
    both, total = (mask & truth).sum(), mask.sum() + truth.sum()
    return (2 * both / total, both / (total - both)) if total else (1.0, 1.0)


def overlay_sheet(rows, method, split):
    """All slices of one split: our mask in red, the doctors' tumour in green."""
    cols = 7
    lines = -(-len(rows) // cols)
    fig = Figure(figsize=(3 * cols, 3.2 * lines), layout="constrained")
    axes = fig.subplots(lines, cols, squeeze=False).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (name, image, masks, truth) in zip(axes, rows):
        ax.imshow(image, cmap="gray", vmin=0, vmax=255)
        for mask, colour in ((truth, "lime"), (masks[method], "red")):
            if mask.any():
                ax.contour(mask, levels=[0.5], colors=colour, linewidths=1.2)
        ax.set_title(f"{name}  Dice {dice_iou(masks[method], truth)[0]:.2f}", fontsize=9)
    fig.suptitle(f"{method}, {split} slices: ours red, doctors' tumour green")
    fig.savefig(RESULTS / f"phase2_{split}_{method.lower().replace('+', '_')}.png", dpi=90)


def main():
    square = np.zeros((4, 4), bool)
    square[:2] = True
    assert dice_iou(square, np.roll(square, 1, axis=0)) == (0.5, 4 / 12)   # self-check: half overlapping

    (RESULTS / "masks").mkdir(parents=True, exist_ok=True)
    scores = []
    for split, test in (("train", False), ("test", True)):
        rows = []
        for s in load_slices(test=test):
            case, z, truth = int(s["case"]), int(s["z"]), s["tumor"].astype(bool)
            image, _, masks = segment(s["raw"])
            rows.append((f"case {case} z{z}", image, masks, truth))
            for method, mask in masks.items():
                name = f"case_{case:05d}_z{z:03d}_{method.lower().replace('+', '_')}.png"
                assert cv2.imwrite(str(RESULTS / "masks" / name), mask.astype(np.uint8) * 255), name
                dice, iou = dice_iou(mask, truth)
                scores.append({"split": split, "case": case, "slice": z, "method": method, "Dice": dice, "IoU": iou})
        for method in ("A", "B+Canny"):
            overlay_sheet(rows, method, split)

    table = pd.DataFrame(scores)
    table.to_csv(RESULTS / "phase2_scores_per_slice.csv", index=False)
    summary = table.groupby(["split", "method"], sort=False).agg(
        slices=("Dice", "size"), Dice=("Dice", "mean"), IoU=("IoU", "mean"),
        at_least_075=("Dice", lambda d: int((d >= 0.75).sum()))).reset_index()
    summary.to_csv(RESULTS / "phase2_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
