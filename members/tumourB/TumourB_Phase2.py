"""Tumour B: soft-tissue pieces -> pick the round piece -> marker watershed on the edges.
Put this file in the same folder as her TumourB_Load_Normalise.py, TumourB_Phase1.py, TumourB_ROI.py. No ground truth is used for segmenting."""
import cv2
import numpy as np
from pathlib import Path
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.morphology import disk
from skimage.segmentation import watershed

import TumourB_ROI
from TumourB_Phase1 import anisotropic_diffusion

# ---- settings (all chosen on the 40 training images, see HANDOVER.md) ----
SIGMA = 1.5            # blur before looking for edges
FAT_PERCENT = 15       # the darkest 15% of the ROI pixels are fat / air, the rest is soft tissue
GRADIENT_SIZE = 3      # her morphological gradient: dilation - erosion with a 3x3 ellipse
EDGE_PERCENT = 60      # pixels with gradient above this percentile cut the soft tissue into pieces
OPEN_RADIUS = 7        # opening that separates a tumour from muscle / liver it touches
MIN_PIECE = 300        # pixels
SIDE = (0.10, 0.35)    # tumour centre must be this far from the spine (fraction of body width)
FRONT = (0.0, 0.30)    # ... and this far in front of the spine (fraction of body height)
MARKER_DISTANCE = 12   # background marker = this many pixels outside the chosen piece
CLEAN_RADIUS = 3


def soft_tissue(norm, aniso):
    """Everything brighter than the darkest FAT_PERCENT of the ROI (her TumourB_ROI window)."""
    roi = TumourB_ROI.find_roi(norm)
    smooth = cv2.GaussianBlur(aniso, (0, 0), SIGMA).astype(float)
    soft = roi["roi"] & (smooth > np.percentile(smooth[roi["roi"]], FAT_PERCENT))
    return smooth, soft, roi


def make_pieces(smooth, soft):
    """Cut the soft tissue where the gradient is strong, open it, and describe every remaining piece."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GRADIENT_SIZE, GRADIENT_SIZE))
    edges = cv2.morphologyEx(smooth.astype(np.float32), cv2.MORPH_GRADIENT, kernel).astype(float)
    if soft.sum() < 100:
        return edges, []
    keep = soft & (edges <= np.percentile(edges[soft], EDGE_PERCENT))
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_OPEN, disk(OPEN_RADIUS)).astype(bool)
    labels = label(keep, connectivity=1)
    pieces = [dict(mask=labels == r.label, area=r.area, solidity=r.solidity, ecc=r.eccentricity, centre=r.centroid)
              for r in regionprops(labels) if r.area >= MIN_PIECE]
    return edges, pieces


def pick_piece(pieces, norm, spine):
    """Among pieces beside the spine, take the one with the biggest area x solidity x (1 - eccentricity)."""
    body = TumourB_ROI.find_body(norm)
    rows, cols = np.where(body.any(1))[0], np.where(body.any(0))[0]
    height, width = rows[-1] - rows[0], cols[-1] - cols[0]
    good = []
    for p in pieces:
        side = abs(p["centre"][1] - spine[1]) / width
        front = (spine[0] - p["centre"][0]) / height
        if SIDE[0] <= side <= SIDE[1] and FRONT[0] <= front <= FRONT[1]:
            good.append(p)
    return max(good, key=lambda p: p["area"] * p["solidity"] * (1 - p["ecc"])) if good else None


def grow(piece, edges):
    """Marker-controlled watershed on the morphological-gradient image: inside core of the piece = tumour, far outside = background."""
    mask = piece["mask"]
    dist = ndi.distance_transform_edt(mask)
    markers = np.zeros(mask.shape, int)
    markers[~ndi.binary_dilation(mask, iterations=MARKER_DISTANCE)] = 2
    markers[dist > 0.4 * dist.max()] = 1
    out = watershed(edges, markers) == 1
    out = cv2.morphologyEx(out.astype(np.uint8), cv2.MORPH_OPEN, disk(CLEAN_RADIUS)).astype(bool)   # morphology after segmentation
    out = ndi.binary_fill_holes(out)
    labels = label(out)
    if labels.max() > 1:                                    # keep the biggest blob only
        out = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
    return out


def segment(norm, aniso=None):
    """norm = normalised slice (her load_image()['normalized']). Returns a True/False tumour mask."""
    if aniso is None:
        aniso = anisotropic_diffusion(norm)
    smooth, soft, roi = soft_tissue(norm, aniso)
    edges, pieces = make_pieces(smooth, soft)
    piece = pick_piece(pieces, norm, roi["spine"]) if roi["spine"] is not None else None
    return np.zeros(norm.shape, bool) if piece is None else grow(piece, edges)


# ---- Method 2: her adaptive threshold, inside the same search area / fat cut ----
ADAPT_BLOCK = 301      # size of the neighbourhood for the local mean (pixels)
ADAPT_C = -3           # pixel counts if it is brighter than (local mean + C)
ADAPT_PRE_OPEN = 2     # morphology BEFORE the threshold: opening of the soft-tissue mask
ADAPT_OPEN = 11        # morphology AFTER the threshold: opening, then the same piece choice as method 1


def segment_adaptive(norm, aniso=None):
    """Before: opening of the soft tissue. Method: adaptive threshold. After: opening, round piece, fill holes. No watershed."""
    if aniso is None:
        aniso = anisotropic_diffusion(norm)
    smooth, soft, roi = soft_tissue(norm, aniso)
    soft = cv2.morphologyEx(soft.astype(np.uint8), cv2.MORPH_OPEN, disk(ADAPT_PRE_OPEN)).astype(bool)   # before
    local_mean = cv2.GaussianBlur(smooth, (ADAPT_BLOCK, ADAPT_BLOCK), 0)
    mask = soft & (smooth > local_mean + ADAPT_C)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(ADAPT_OPEN)).astype(bool)
    labels = label(mask, connectivity=1)
    pieces = [dict(mask=labels == r.label, area=r.area, solidity=r.solidity, ecc=r.eccentricity, centre=r.centroid)
              for r in regionprops(labels) if r.area >= MIN_PIECE]
    piece = pick_piece(pieces, norm, roi["spine"]) if roi["spine"] is not None else None
    return np.zeros(norm.shape, bool) if piece is None else ndi.binary_fill_holes(piece["mask"])


def dice(pred, truth):
    total = pred.sum() + truth.sum()
    return 1.0 if total == 0 else 2.0 * (pred & truth).sum() / total


def iou(pred, truth):
    union = (pred | truth).sum()
    return 1.0 if union == 0 else (pred & truth).sum() / union


if __name__ == "__main__":
    import csv, sys
    from TumourB_Load_Normalise import load_image
    which = sys.argv[1] if len(sys.argv) > 1 else "train"       # "train" only; the test images are run by the team, once
    method = segment_adaptive if (len(sys.argv) > 2 and sys.argv[2] == "adaptive") else segment
    scores, ious = [], []
    for row in csv.DictReader(open(Path(__file__).resolve().parent / "TumourB_Selected_Slices.csv", newline="")):
        if row["set"] != which:
            continue
        for z in row["slices"].split():
            data = load_image(int(row["case"]), int(z))
            mask = method(data["normalized"])
            d = dice(mask, data["tumor_gt"])
            scores.append(d)
            ious.append(iou(mask, data["tumor_gt"]))
            print(f"case {row['case']} slice {z}: Dice {d:.2f}")
    print(f"mean IoU {np.mean(ious):.3f}")
    print(f"mean Dice {np.mean(scores):.3f} over {len(scores)} images; >= 0.75 on {sum(s >= .75 for s in scores)}")