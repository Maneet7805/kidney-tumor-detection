"""
TUMOR B - AUTOMATIC REGION OF INTEREST (ROI)

Finds a search region for the kidney area from the normalized image ALONE.
It uses NO ground truth, NO other member's kidney masks, NO Hounsfield Units, no learning.

Idea (anatomy, in simple steps)
  1. Body      : everything that is not air (gray level above 10), largest blob, holes filled.
  2. Spine     : the vertebra is the biggest very bright (bone) blob in the back-centre of the body.
  3. Window    : the kidneys lie beside the spine, at about the same height or a bit in front of it.
                 So we take a window anchored on the spine: wide to both sides, mostly in front of the
                 spine (towards the belly) and only a little behind it.
  4. Cleanup   : remove the outer layer of the body (skin and fat) and the bone itself.

The result is a MASK (True = search here). Phase 2 may only look inside this mask.
This is a coarse region, not an exact kidney outline. To measure how much of the tumour it
covers, see Archive/ROIDiagnostic.py (it uses the ground truth, for EVALUATION ONLY).

Needs: numpy, opencv-python, scikit-image, scipy
"""
import numpy as np
import cv2
from scipy import ndimage
from skimage.measure import label, regionprops

# =====================================================================
#                              SETTINGS
# =====================================================================
BODY_LEVEL = 10              # gray level above which a pixel counts as body (air is 0)
BONE_LEVEL = 250             # gray level at or above which a pixel counts as bone
SPINE_ROWS_FROM = 0.45       # the spine is searched in the lower part of the body ...
SPINE_COLS_HALF_WIDTH = 0.20 # ... and in the middle fifth of the width on each side of the centre

# Window around the spine, as a fraction of the body height / width:
ROWS_IN_FRONT_OF_SPINE = 0.35    # how far the window reaches towards the belly (up in the picture)
ROWS_BEHIND_SPINE = 0.08         # how far it reaches towards the back (down in the picture)
COLS_EACH_SIDE = 0.40            # how far it reaches left and right of the spine
SKIN_MARGIN = 0.05               # outer layer of the body (fraction of body width) that is cut away
BONE_DILATE = 7                  # bone mask is made this many pixels bigger before it is removed


def find_body(normalized):
    """The body: pixels above BODY_LEVEL, the largest blob only (drops the CT table), holes filled."""
    mask = normalized > BODY_LEVEL
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    labels = label(mask)
    if labels.max() == 0:
        return mask
    biggest = 1 + int(np.argmax(np.bincount(labels.ravel())[1:]))
    return ndimage.binary_fill_holes(labels == biggest)


def find_spine(normalized, body, rows, cols):
    """Centre (row, column) of the vertebra, or None if no bone blob is found."""
    top, bottom = rows
    left, right = cols
    height, width = bottom - top, right - left
    search = np.zeros_like(body)
    r0 = int(top + SPINE_ROWS_FROM * height)
    c0 = int(left + (0.5 - SPINE_COLS_HALF_WIDTH) * width)
    c1 = int(left + (0.5 + SPINE_COLS_HALF_WIDTH) * width)
    search[r0:bottom, c0:c1] = True
    bone = (normalized >= BONE_LEVEL) & body & search
    labels = label(bone)
    if labels.max() == 0:
        return None
    areas = np.bincount(labels.ravel())[1:]
    if areas.max() < 100:                     # too small to be a vertebra
        return None
    biggest = 1 + int(np.argmax(areas))
    row, col = regionprops((labels == biggest).astype(np.uint8))[0].centroid
    return int(row), int(col)


def find_roi(normalized):
    """Return a dictionary: roi (True/False mask), body (mask), spine (row, col), box, fallback."""
    body = find_body(normalized)
    rows_with_body = np.where(body.any(axis=1))[0]
    cols_with_body = np.where(body.any(axis=0))[0]
    if rows_with_body.size == 0:
        return {"roi": np.zeros_like(body), "body": body, "spine": None, "box": None, "fallback": True}
    top, bottom = int(rows_with_body[0]), int(rows_with_body[-1])
    left, right = int(cols_with_body[0]), int(cols_with_body[-1])
    height, width = bottom - top, right - left

    spine = find_spine(normalized, body, (top, bottom), (left, right))
    fallback = spine is None
    if fallback:                              # no bone found: use the back-centre of the body instead
        spine = (int(top + 0.80 * height), int(left + 0.5 * width))

    # the window around the spine (rows go DOWN in a picture, so "in front" means smaller row numbers)
    r0 = max(int(spine[0] - ROWS_IN_FRONT_OF_SPINE * height), 0)
    r1 = min(int(spine[0] + ROWS_BEHIND_SPINE * height), normalized.shape[0])
    c0 = max(int(spine[1] - COLS_EACH_SIDE * width), 0)
    c1 = min(int(spine[1] + COLS_EACH_SIDE * width), normalized.shape[1])
    window = np.zeros_like(body)
    window[r0:r1, c0:c1] = True

    # cut away the outer layer of the body (skin and fat) ...
    inner = ndimage.distance_transform_edt(body) > SKIN_MARGIN * width
    # ... and the bone itself
    bone = cv2.dilate(((normalized >= BONE_LEVEL) & body).astype(np.uint8),
                      np.ones((BONE_DILATE, BONE_DILATE), np.uint8)) > 0

    roi = window & inner & ~bone
    return {"roi": roi, "body": body, "spine": spine, "box": (r0, r1, c0, c1), "fallback": fallback}