"""Round 9 grey picture (extra/ only; submission/phase1.py is NOT changed).

Step 0 (training only) showed that phase1.to_grey's 1st percentile is set by air inside the body mask, so the
same tissue came out grey 21-189 between slices, and that patient 56's body mask was too small on 4 slices.
  body_mask9: phase1.body_mask, second threshold pass only for a padded circle (touches all 4 edges), with a closing (disk `close_r`) + hole fill BEFORE the largest part is kept,
              so gas cannot split the body into pieces. close_r = 0 is the original mask.
  to_grey9:   contrast stretch over body pixels ABOVE the body mask's Otsu air/tissue threshold (air ignored), from the `lo`-th to
              the `hi`-th percentile, to 0-255, outside the body 0. Same rule for every slice, no HU values.
Lists fixed before any round 9 result:
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.morphology import disk

BODY_CLOSE = [0, 5, 10, 20]
LOW = [1, 2, 5]
HIGH = [99, 99.5, 99.7]


def body_mask9(raw, close_r, with_threshold=False):
    values = raw.ravel()
    for _ in range(2):
        threshold = threshold_otsu(values)
        m = ndi.binary_opening(raw > threshold, iterations=3)
        if close_r:
            m = ndi.binary_fill_holes(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, disk(close_r)).astype(bool))
        parts = label(m)
        body = ndi.binary_fill_holes(parts == np.bincount(parts.ravel())[1:].argmax() + 1)
        # phase1.body_mask redoes the threshold when the body covers >= pi/4 of the image (a padded scanner circle).
        # Step 0: a large patient (56) covers 0.79 and lost its fat that way. A padded circle touches all four
        # image edges; a body does not, so that is the test here.
        if not (body[0].any() and body[-1].any() and body[:, 0].any() and body[:, -1].any()):
            break
        values = values[values > threshold]
    return (body, threshold) if with_threshold else body


def to_grey9(raw, close_r, lo, hi):
    body, air_cut = body_mask9(raw, close_r, with_threshold=True)
    inside = raw[body]
    tissue = inside[inside > air_cut]          # air / gas below the body mask's own air/tissue threshold is ignored
    low, high = np.percentile(tissue, [lo, hi])
    stretched = np.clip((raw - low) / (high - low), 0, 1) * 255
    return np.round(stretched * body).astype(np.uint8)


def self_check():
    raw = np.full((64, 64), -1000.0)
    raw[8:56, 8:56] = 40.0
    raw[20:30, 20:30] = -900.0                                 # gas pocket inside the body
    raw[40:44, 40:44] = 300.0
    g = to_grey9(raw, 5, 1, 99.7)
    assert g[0, 0] == 0 and g[12, 12] < g[41, 41] and g[25, 25] == 0, "air below the tissue range maps to 0"
    assert body_mask9(raw, 5)[25, 25], "gas pocket is inside the body"


if __name__ == "__main__":
    self_check()
    print("ok")
