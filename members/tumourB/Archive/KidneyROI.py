"""
TUMOR B - SECOND, SMALLER ROI AROUND THE KIDNEY (image only)

AutoROI.py gives a big box (about 39% of the body) that holds liver, bowel and muscle too.
This file makes it smaller:
  1. Inside the big box, throw away fat (the darkest pixels).
  2. Of what is left, keep the BRIGHTER half (the kidney takes up contrast, so it is one
     of the brightest soft organs)  -> "bright tissue".
  3. Look for blobs of bright tissue of the right SIZE that lie BESIDE the spine, behind
     the belly. At most one blob per side of the spine is kept = the kidney "seeds".
  4. Grow the seeds outwards by GROW_PIXELS, so a tumour that bulges out of the kidney is
     still inside. That grown area (inside the big box) is the new ROI.
  5. If no seed is found, the big box from AutoROI.py is used instead (flagged FALLBACK).

Uses NO ground truth, NO other member's masks, NO Hounsfield Units, NO learning.
The ground truth appears only in the diagnostic at the bottom, to MEASURE the result.

ASSUMPTION to check on the pictures: the kidney is brighter than liver, bowel and muscle.

Needs: numpy, opencv-python, scipy, matplotlib, AutoROI.py, LoadDataAndNormalise.py
"""
import numpy as np
import cv2

from AutoROI import find_roi

# =====================================================================
#                              SETTINGS
# =====================================================================
SMOOTH_KERNEL = 5          # median blur before looking for blobs (removes noise)
OPEN_KERNEL = 5            # opening: removes thin bright lines (vessels, bowel wall)
MIN_AREA = 0.003           # a kidney blob covers at least 0.3% of the body area ...
MAX_AREA = 0.06            # ... and at most 6%
SIDE_MIN = 0.05            # blob centre is at least 5% of the body width away from the spine ...
SIDE_MAX = 0.32            # ... and at most 32% (sideways)
ROWS_IN_FRONT = 0.25       # blob centre is at most 25% of the body height in front of the spine
GROW_PIXELS = 40           # seeds are grown by this many pixels (about 3 cm)


def otsu(values):
    """Otsu threshold of a list of 8-bit pixel values."""
    level, _ = cv2.threshold(values.reshape(-1, 1).astype(np.uint8), 0, 255,
                             cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return level


def find_kidney_roi(normalized):
    """Returns a dictionary: roi (smaller mask), big_roi (AutoROI), seeds, spine, fallback."""
    found = find_roi(normalized)
    big, body, spine = found["roi"], found["body"], found["spine"]
    result = {"roi": big, "big_roi": big, "seeds": np.zeros_like(big),
              "spine": spine, "fallback": True}
    if big.sum() < 100:
        return result

    smooth = cv2.medianBlur(normalized, SMOOTH_KERNEL)

    # 1. remove fat, 2. keep the brighter half of what is left
    soft = big & (smooth > otsu(smooth[big]))
    if soft.sum() < 100:
        return result
    bright = soft & (smooth > otsu(smooth[soft]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    bright = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, kernel)

    # 3. blobs of the right size, beside the spine
    rows = np.where(body.any(axis=1))[0]
    cols = np.where(body.any(axis=0))[0]
    height, width = rows[-1] - rows[0], cols[-1] - cols[0]
    body_area = body.sum()
    count, labels, stats, centres = cv2.connectedComponentsWithStats(bright, connectivity=8)

    best = {"left": None, "right": None}            # (area, blob number) for each side
    for blob in range(1, count):
        area = stats[blob, cv2.CC_STAT_AREA]
        col, row = centres[blob]
        sideways = (col - spine[1]) / width         # negative = left of the spine in the picture
        in_front = (spine[0] - row) / height        # positive = towards the belly
        if not (MIN_AREA * body_area <= area <= MAX_AREA * body_area):
            continue
        if not (SIDE_MIN <= abs(sideways) <= SIDE_MAX) or in_front > ROWS_IN_FRONT:
            continue
        side = "left" if sideways < 0 else "right"
        if best[side] is None or area > best[side][0]:
            best[side] = (area, blob)

    seeds = np.zeros_like(big)
    for side in best:
        if best[side] is not None:
            seeds |= labels == best[side][1]
    if not seeds.any():
        return result                               # no kidney found -> keep the big box

    # 4. grow the seeds (so a tumour on the kidney surface is inside) and stay inside the big box
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * GROW_PIXELS + 1, 2 * GROW_PIXELS + 1))
    grown = cv2.dilate(seeds.astype(np.uint8), grow) > 0
    result.update({"roi": grown & big, "seeds": seeds, "fallback": False})
    return result