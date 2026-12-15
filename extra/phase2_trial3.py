"""Phase 2 trial 3: OUR OWN kidney+tumour search area (no ground truth), then H, K, A and H-with-K combos.

Run from the project root:  python extra/phase2_trial3.py <set> [doctors]
  <set>    an image set from phase2_trial2.load_set, e.g. cnr15more (written by phase2_more_cases.py)
  doctors  REFERENCE ONLY: the doctors' kidney+tumour mask is the search area (upper bound, uses ground truth)

Search area (all value lists below were written before any result):
  1. find_spine (old/segment.py) gives the spine and the body box.
  2. Soft tissue = smoothed grey above the fat cut (Multi-Otsu, 3 classes) and below a bright cut (bone,
     contrast); kidney and tumour are one bright soft-tissue object against dark fat.
  3. Seed: the bright enhanced kidney in a zone beside the spine (one blob per side, by size or position).
  4. The soft-tissue object connected to the seed, no zone limit, so the tumour bulge is kept; an object
     over the size limit leaked into liver/spleen/muscle and is opened harder until it is under the limit.
  5. Fill holes, optional small dilation. (See own_areas; version 1 is described there too.)
The area setting is chosen together with A's settings on TRAINING patients by mean Dice; H, K and the
combinations use that area and A's seed. Ties go to the first (milder) value. Test patients: once, to report.
The ground truth is used only for the image-selection rule, for choosing on training, and for scoring
(including the area's tumour coverage, which is measured, not used).
"""
import json
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu
from skimage.measure import label, regionprops
from skimage.morphology import convex_hull_image
from skimage.morphology import disk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase2_trial2 as t2  # noqa: E402  (also puts submission/ and old/ on the path)
from phase2_trial import CLASSES, CLOSE_R, OPEN_R, ZONES, TYPICAL, self_check  # noqa: E402
from segment import find_spine  # noqa: E402
import phase1  # noqa: E402

OUT = t2.OUT
REF = "doctors" in sys.argv[1:]
# Version 2 (version 1 = soft-tissue blob nearest a typical spot covered a median 0% of the tumour on the
# TRAINING slices; this version was designed after looking at training slices only, before any new result):
SEED_PCT = [90, 95]                 # enhanced kidney seed: brighter than this percentile of the body
AREA_ZONE = ["wide", "wider"]       # the seed must lie in this zone beside the spine (wide = trial 1's)
ZONES = {**ZONES, "wider": ((-0.45, 0.35), (0.04, 0.55))}
SEED_PICK = ["largest", "nearest"]  # per side: the largest bright blob, or the one nearest the typical spot
AREA_OPEN = [2, 3, 5]               # first opening radius; raised by 2 until the object is under the size limit
AREA_MAXFRAC = [0.05, 0.10]         # size limit, share of the body (bigger = it leaked into liver/spleen/muscle)
AREA_DILATE = [0, 3, 6]             # final dilation, pixels
UPPER = 99.5                        # above this body percentile = bone / dense contrast, not tissue
# Version 3, added after looking at TRAINING slices only (no test result seen for this set): on these
# high-visibility slices the tumour is mostly a big round mass that has taken the kidney's place, so the
# kidney seed finds the healthy kidney. "Mass" areas: per side, the compact soft-tissue mass beside the spine.
MASS_ZONE = ((-0.5, 0.15), (0.08, 0.6))   # rows and |dx| from the spine, in body units (fixed)
MASS_OPEN = [3, 5, 8]               # opening disk radius: cuts bowel loops and thin links off the mass
MASS_UPPER = [97, 99.5]             # bright cut (body percentile)
MASS_MAXFRAC = [0.25, 0.35]         # bigger than this share of the body = liver, rejected
MASS_PICK = ["nearest", "largest", "circular", "area_circ", "all"]   # per side (shape: round 2; all: round 3)
# Round 3 (Track 2): "all" keeps EVERY qualifying mass on both sides (size and liver rules as before), so the
# tumour is not lost when another blob is nearer the kidney spot; the final blob rule then picks the tumour.
MASS_DILATE = [0, 5, 10, 15]        # round 2: was [0, 6]
BLOB = ["contact", "largest", "circular", "area_circ"]   # final "keep one blob" rule (shape rules: round 2)
CLEANUP = ["fill", "hull"]          # after the blob choice: holes filled only, or the convex hull (round 2)
MIN_SHAPE_PX = 500                  # "circular": only blobs at least this big compete (tiny specks look round)
# Round 2 (after the error analysis on TRAINING only, phase2_trial3_errors.py: most misses were the area
# missing the tumour, e.g. back muscle kept instead of the round tumour): shape description, Ch. 10-11.
#   circularity = 4 pi area / perimeter^2 (1 for a disc, small for long or ragged shapes)
#   circular  = most circular blob of >= MIN_SHAPE_PX;  area_circ = largest area x circularity
# The kidney-seeded areas (version 2) lost on training in round 1 and are not searched again.
TRAINONLY = "trainonly" in sys.argv[1:]     # choose and print training results only; test patients not loaded
COMBO = ["and", "or"]               # H with K: intersection or union, then fill holes + keep the kidney-touching blob
MARGIN = 15
# Round 4 (brief Phase 2 step 1 and docs/rules.md, lists written before any round 4 result):
#  - custom structuring elements (SE) for the search area: opening with the SE disconnects touching organs
#    at thin necks; optional closing with the same SE + hole filling fills voids inside the mass.
#  - region growing (K, H) is seeded at the spatial CENTROID of A's blob (brief: "seeded region growing
#    initialised via spatial centroids"); if the centroid falls outside the blob, the blob pixel nearest to it.
#  - bright cut 97, size limit 35% and no dilation are fixed: training chose them in rounds 1-3.
SE_SHAPE = ["disk", "ellipse_h", "ellipse_v", "rect"]   # disk; ellipse 1.5x wider or taller; square
SE_SIZE = [3, 5, 8]                                     # half-size r in pixels (ellipse long half-axis 1.5 r)
AREA_CLOSE = ["none", "close"]                          # no closing, or closing with the same SE, before hole fill
MASS_UPPER, MASS_MAXFRAC, MASS_DILATE = [97], [0.35], [0]
# Round 5 (after the training-only area diagnosis, phase2_trial3_area_errors.py: 12 of 14 area misses were dark /
# cystic tumours below the fat cut). Lists written before any round 5 result:
FAT_CLASSES = [3, 4, 5]     # Multi-Otsu classes for the fat cut (lowest threshold); more classes = lower cut
DARK = ["off", "on"]        # "on": round, uniform blobs BELOW the fat cut also compete as candidate masses
DARK_CIRC, DARK_STD = 0.7, 8.0   # fixed: circularity >= 0.7 (round) and grey std <= 8 (uniform), >= MIN_SHAPE_PX
# Shrunk to what training chose in rounds 1-4, to keep the area count (and memory) near round 4's:
MASS_PICK, AREA_CLOSE = ["nearest", "all"], ["none"]


def make_se(shape, r):
    long = int(round(1.5 * r))
    if shape == "disk":
        return disk(r).astype(np.uint8)
    if shape == "rect":
        return np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    size = (2 * long + 1, 2 * r + 1) if shape == "ellipse_h" else (2 * r + 1, 2 * long + 1)   # (width, height)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, size)


def centroid_seed(mask):
    """One-pixel seed at the blob's centroid (mean row, mean column), or the blob pixel nearest to it."""
    seed = np.zeros_like(mask)
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return seed
    k = int(np.argmin((ys - ys.mean()) ** 2 + (xs - xs.mean()) ** 2))
    seed[ys[k], xs[k]] = True
    return seed


t2.deepest = centroid_seed          # every seeded method in trial 2's code now starts at the centroid


def area_key(sp, z, pk, o, f, d):
    return f"s{sp}|{z}|{pk}|o{o}|f{f}|d{d}"


# Round 10 (prepared, not run until the parent reviews the round 9 sheets). Lists written before any round 10 result.
# Training failures showed the ROI taking the spleen/liver edge and the psoas beside the spine:
R12 = "r12" in sys.argv[1:]       # round 12 = round 11's wider areas, with step A's threshold taken from round 10's area
R11 = "r11" in sys.argv[1:] or R12   # round 11 builds on round 10's area lists
R10 = "r10" in sys.argv[1:] or R11
WALL_FRAC = [1.0]                 # reject a blob if more than this share of its outline lies on the outer body wall
SPINE_BAND = [0]                  # remove a band of this width (px) around the vertebral body box first
WALL_PX = 5                       # outer body wall = body minus body eroded by this many px (fixed)
SET_NAME = next((a for a in sys.argv[1:] if not a.startswith(("r", "doctors", "trainonly"))), None)
R9_FILE = OUT / f"r9_choice_{SET_NAME}.json"     # round 9's training choices on this image set (cnr15more: below)
R9_SAVED = json.loads(R9_FILE.read_text()) if R9_FILE.exists() else None
if R10:                           # round 9's chosen area, plus the round 10 lists
    MASS_MAXFRAC = [0.35, 0.25, 0.20, 0.15, 0.10]   # organ size limit, share of the body; mildest first (ties)
    WALL_FRAC = [1.0, 0.5, 0.3, 0.2]                # 1.0 = no wall rule
    SPINE_BAND = [0, 10, 20, 30]                    # 0 = no band
    FAT_CLASSES, SE_SHAPE, SE_SIZE, DARK, MASS_PICK, AREA_CLOSE = [4], ["ellipse_h"], [8], ["off"], ["nearest"], ["none"]
    if R9_SAVED:                  # this image set's round 9 area: mass|<shape><size>|<close>|<pick>|fc<n>|dark<on/off>
        _, se, cl, pk, fc, dk = R9_SAVED["jobs"]["A"][2][1].split("|")
        SE_SHAPE, SE_SIZE = [se.rstrip("0123456789")], [int(se[len(se.rstrip("0123456789")):])]
        AREA_CLOSE, MASS_PICK, FAT_CLASSES, DARK = [cl], [pk], [int(fc[2:])], [dk[4:]]


def mass_key(sh, r, c, pk, fc, dk, f, wf, sb):
    return f"mass|{sh}{r}|{c}|{pk}|fc{fc}|dark{dk}" + (f"|f{f}|w{wf}|s{sb}" if R10 else "")


MASS_KEYS = [mass_key(sh, r, c, pk, fc, dk, f, wf, sb) for sh, r, c, pk, fc, dk, f, wf, sb in
             product(SE_SHAPE, SE_SIZE, AREA_CLOSE, MASS_PICK, FAT_CLASSES, DARK, MASS_MAXFRAC, WALL_FRAC, SPINE_BAND)]
AREA_KEYS = [area_key(*p) for p in product(SEED_PCT, AREA_ZONE, SEED_PICK, AREA_OPEN, AREA_MAXFRAC, AREA_DILATE)]


def mass_areas(grey):
    """Version 3 search areas, as {key: mask}. No ground truth."""
    empty = np.zeros(grey.shape, bool)
    spine = find_spine(grey)
    if spine is None:
        return {k: empty for k in MASS_KEYS}
    sy, sx, (y0, y1, x0, x1) = spine
    h, w = y1 - y0, x1 - x0
    body = grey > 0
    wall = body & ~ndi.binary_erosion(body, iterations=WALL_PX)
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.5)
    inside = ndi.binary_erosion(body, iterations=6)
    yy, xx = np.mgrid[:grey.shape[0], :grey.shape[1]]
    (r0, r1), (d0, d1) = MASS_ZONE
    zone = (yy > sy + r0 * h) & (yy < sy + r1 * h) & (abs(xx - sx) > d0 * w) & (abs(xx - sx) < d1 * w)
    out = {}
    u, = MASS_UPPER
    top = np.percentile(smooth[inside], u)
    for fc, sh, r, dk in product(FAT_CLASSES, SE_SHAPE, SE_SIZE, DARK):
        fat_cut = threshold_multiotsu(smooth[inside], classes=fc)[0]
        tissue = ((smooth > fat_cut) & (smooth < top) & inside).astype(np.uint8)
        se = make_se(sh, r)
        blobs = label(cv2.morphologyEx(tissue, cv2.MORPH_OPEN, se).astype(bool) & zone, connectivity=1)
        if dk == "on":                   # dark candidates, kept only if round and uniform
            dark = label(cv2.morphologyEx(((smooth <= fat_cut) & inside).astype(np.uint8), cv2.MORPH_OPEN,
                                          se).astype(bool) & zone, connectivity=1)
            for reg in regionprops(dark, intensity_image=smooth):
                pix = smooth[tuple(reg.coords.T)]
                if (reg.area >= MIN_SHAPE_PX and 4 * np.pi * reg.area / max(reg.perimeter, 1) ** 2 >= DARK_CIRC
                        and pix.std() <= DARK_STD):
                    blobs[tuple(reg.coords.T)] = blobs.max() + 1
        raw_blobs = blobs
        for sb, wf in product(SPINE_BAND, WALL_FRAC):
            if sb:                           # round 10: drop a band around the vertebral body box first
                blobs = label(raw_blobs.astype(bool) & ~spine_band(grey, body, sy, sx, sb), connectivity=1)
            else:
                blobs = raw_blobs
            sizes = np.bincount(blobs.ravel())
            circ = {r.label: 4 * np.pi * r.area / max(r.perimeter, 1) ** 2 for r in regionprops(blobs)}
            for f, pk in product(MASS_MAXFRAC, MASS_PICK):
                area = empty.copy()
                for side in (-1, 1):
                    ty, tx = sy + TYPICAL[0] * h, sx + side * TYPICAL[1] * w
                    best = None
                    for b in range(1, blobs.max() + 1):
                        if sizes[b] < 300 or sizes[b] > f * body.sum():
                            continue
                        if wf < 1 and wall_share(blobs == b, wall) > wf:
                            continue
                        rows, cols = np.nonzero(blobs == b)
                        if side * (cols.mean() - sx) <= 0:
                            continue
                        score = {"largest": -sizes[b], "circular": -circ[b] if sizes[b] >= MIN_SHAPE_PX else np.inf,
                                 "area_circ": -sizes[b] * circ[b]}.get(pk)
                        if score is None:
                            score = np.hypot(rows - ty, cols - tx).min()
                        if best is None or score < best[0]:
                            best = (score, b)
                        if pk == "all":
                            area |= blobs == b
                    if best and np.isfinite(best[0]) and pk != "all":
                        area |= blobs == best[1]
                for c in AREA_CLOSE:
                    closed = cv2.morphologyEx(area.astype(np.uint8), cv2.MORPH_CLOSE, se).astype(bool) if c == "close" else area
                    out[mass_key(sh, r, c, pk, fc, dk, f, wf, sb)] = ndi.binary_fill_holes(closed)
    return out


def spine_band(grey, body, sy, sx, width):
    """Round 10: pixels within `width` px of the vertebral body (find_spine's bright blob, rebuilt the same way)."""
    bone = label(ndi.binary_opening(grey >= np.percentile(grey[body], 97), iterations=2) & body)
    if not bone.any():
        return np.zeros(grey.shape, bool)
    ys, xs = np.nonzero(bone)
    k = np.argmin(np.hypot(ys - sy, xs - sx))                    # the blob at (or nearest to) the spine centroid
    return ndi.distance_transform_edt(bone != bone[ys[k], xs[k]]) <= width


def wall_share(blob, wall):
    """Round 10: share of the blob's outline lying on the outer body wall."""
    edge = blob & ~ndi.binary_erosion(blob)
    return (edge & wall).sum() / max(edge.sum(), 1)


# Round 7 (anatomy): in contrast CT the kidney cortex is the brightest soft tissue, and a renal tumour touches its
# kidney. ROI = kidney-sized blobs of the top Multi-Otsu class (3 classes) in the zone beside the spine, dilated
# to take in the attached tumour (dark ones too). The final blob must touch the bright kidney blob ("contact").
# Lists fixed before any round 7 result:
R7 = "r7" in sys.argv[1:]
KID_UPPER = [99.5, 100]           # bright cap (body percentile); 100 = no cap
KID_CLASSES = [2, 3]              # Multi-Otsu classes on the SOFT-TISSUE pixels only; kidney = the top class
# (fixed after a 7-slice training smoke test, before any choice: the top class of the WHOLE body is bone/contrast,
#  above the kidney's grey, so the ROI came out empty)
KID_OPEN = [2, 4]                 # opening disk radius on the bright mask: cuts vessels / bowel contrast specks off
KID_MAXFRAC = [0.04, 0.08]        # kidney-sized: >= 300 px and <= this share of the body
KID_DILATE = [10, 20, 30, 40]     # ROI = bright kidney blob(s) dilated by this disk radius
KID_KEYS = [f"kid|c{c}|u{u}|o{o}|f{f}|d{d}" for c, u, o, f, d in
            product(KID_CLASSES, KID_UPPER, KID_OPEN, KID_MAXFRAC, KID_DILATE)]


def kidney_areas(grey):
    """Round 7 ROIs {key: mask} and their bright kidney blobs {key: mask}. No ground truth."""
    empty = np.zeros(grey.shape, bool)
    spine = find_spine(grey)
    if spine is None:
        return {k: empty for k in KID_KEYS}, {k: empty for k in KID_KEYS}
    sy, sx, (y0, y1, x0, x1) = spine
    h, w = y1 - y0, x1 - x0
    body = grey > 0
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.5)
    inside = ndi.binary_erosion(body, iterations=6)
    fat_cut = threshold_multiotsu(smooth[inside], classes=3)[0]
    yy, xx = np.mgrid[:grey.shape[0], :grey.shape[1]]
    (r0, r1), (d0, d1) = MASS_ZONE
    zone = (yy > sy + r0 * h) & (yy < sy + r1 * h) & (abs(xx - sx) > d0 * w) & (abs(xx - sx) < d1 * w)
    areas, kidneys = {}, {}
    for c, u, o in product(KID_CLASSES, KID_UPPER, KID_OPEN):
        top = np.percentile(smooth[inside], u) if u < 100 else np.inf
        soft = inside & (smooth > fat_cut) & (smooth < top)
        bright_cut = threshold_multiotsu(smooth[soft], classes=c)[-1]
        bright = ((smooth > bright_cut) & (smooth < top) & inside).astype(np.uint8)
        blobs = label(cv2.morphologyEx(bright, cv2.MORPH_OPEN, disk(o)).astype(bool) & zone, connectivity=1)
        sizes = np.bincount(blobs.ravel())
        for f in KID_MAXFRAC:
            ok = [b for b in range(1, len(sizes)) if 300 <= sizes[b] <= f * body.sum()]
            kid = ndi.binary_fill_holes(np.isin(blobs, ok))
            for d in KID_DILATE:
                key = f"kid|c{c}|u{u}|o{o}|f{f}|d{d}"
                kidneys[key] = kid
                areas[key] = cv2.dilate(kid.astype(np.uint8), disk(d)).astype(bool) & body
    return areas, kidneys


def own_areas(grey):
    """Every search-area variant, as {key: mask}. No ground truth.
    Kidney + tumour = one soft-tissue object (above the fat cut) that holds the bright enhanced kidney.
    1 seed: bright pixels (SEED_PCT..UPPER) in the zone beside the spine, one blob per side.
    2 object: the opened soft tissue connected to the seed, with NO zone limit, so a tumour bulge is kept;
      if it is over the size limit, it leaked into another organ: open harder (+2) and try again.
    3 fill holes, dilate."""
    empty = np.zeros(grey.shape, bool)
    spine = find_spine(grey)
    if spine is None:
        return {k: empty for k in AREA_KEYS}
    sy, sx, (y0, y1, x0, x1) = spine
    h, w = y1 - y0, x1 - x0
    body = grey > 0
    limit_px = body.sum()
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.5)
    inside = ndi.binary_erosion(body, iterations=6)
    fat_cut = threshold_multiotsu(smooth[inside], classes=3)[0]
    top = np.percentile(smooth[inside], UPPER)
    tissue = ((smooth > fat_cut) & (smooth < top) & inside).astype(np.uint8)
    opened = {}

    def opened_parts(r):
        if r not in opened:
            opened[r] = label(cv2.morphologyEx(tissue, cv2.MORPH_OPEN, disk(r)).astype(bool), connectivity=1)
        return opened[r]

    yy, xx = np.mgrid[:grey.shape[0], :grey.shape[1]]
    out = {}
    for sp, z in product(SEED_PCT, AREA_ZONE):
        (r0, r1), (d0, d1) = ZONES[z]
        in_zone = (yy > sy + r0 * h) & (yy < sy + r1 * h) & (abs(xx - sx) > d0 * w) & (abs(xx - sx) < d1 * w)
        bright = (smooth > np.percentile(smooth[inside], sp)) & (smooth < top) & in_zone
        blobs = label(ndi.binary_opening(bright, iterations=1), connectivity=1)
        sizes = np.bincount(blobs.ravel())
        for pk in SEED_PICK:
            seeds = []
            for side in (-1, 1):
                ty, tx = sy + TYPICAL[0] * h, sx + side * TYPICAL[1] * w
                best = None
                for b in range(1, blobs.max() + 1):
                    if sizes[b] < 100:
                        continue
                    rows, cols = np.nonzero(blobs == b)
                    if side * (cols.mean() - sx) <= 0:
                        continue
                    score = -sizes[b] if pk == "largest" else np.hypot(rows - ty, cols - tx).min()
                    if best is None or score < best[0]:
                        best = (score, b)
                if best:
                    seeds.append(blobs == best[1])
            for o, f in product(AREA_OPEN, AREA_MAXFRAC):
                area = empty.copy()
                for seed in seeds:
                    obj = seed
                    for r in range(o, o + 9, 2):                   # at most 5 tries
                        parts = opened_parts(r)
                        ids = np.unique(parts[seed])[1:]
                        grown = np.isin(parts, ids) if len(ids) else seed
                        if grown.sum() <= f * limit_px:
                            obj = grown | seed
                            break
                    area |= obj
                area = ndi.binary_fill_holes(area)
                for d in AREA_DILATE:
                    out[area_key(sp, z, pk, o, f, d)] = (cv2.dilate(area.astype(np.uint8), disk(d)).astype(bool)
                                                         & body) if d else area
    return out


def shape_pick(mask, how):
    parts = label(mask)
    if parts.max() == 0:
        return mask
    props = regionprops(parts)
    circ = [4 * np.pi * r.area / max(r.perimeter, 1) ** 2 for r in props]
    if how == "circular":
        score = [c if r.area >= MIN_SHAPE_PX else -1 for c, r in zip(circ, props)]
    else:
        score = [r.area * c for c, r in zip(circ, props)]
    return parts == props[int(np.argmax(score))].label


def keep_one(mask, kidney_bright):
    """Blob rule and clean-up are packed in PICK["how"] as "rule+cleanup", e.g. "circular+hull"."""
    rule, cleanup = (t2.PICK["how"].split("+") + ["fill"])[:2]
    if rule in ("circular", "area_circ"):
        m = shape_pick(mask, rule)
    else:
        t2.PICK["how"] = rule
        m = _keep_one(mask, kidney_bright)
        t2.PICK["how"] = f"{rule}+{cleanup}"
    return hull_cleanup(m, cleanup)


# Round 10 (d): the hull drew big triangles from the tumour down to the psoas. Options, mildest (= round 9) first:
HULL_OPTIONS = ["hull", "hull_s0.8", "hull_s0.9", "hull_o3", "hull_o5", "fill"]
#   hull_sX: hull only if the blob's solidity (area / hull area) >= X, else the blob as is
#   hull_oR: opening with a disk of radius R first (cuts thin necks), keep the largest part, then the hull
#   fill:    no hull


def hull_cleanup(m, cleanup):
    if not cleanup.startswith("hull") or not m.any():
        return m
    if cleanup.startswith("hull_s"):
        hull = convex_hull_image(m)
        return hull if m.sum() / hull.sum() >= float(cleanup[6:]) else m
    if cleanup.startswith("hull_o"):
        opened = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, make_se("disk", int(cleanup[6:]))).astype(bool)
        if opened.any():
            parts = label(opened)
            m = parts == np.argmax(np.bincount(parts.ravel())[1:]) + 1
    return convex_hull_image(m)


_keep_one = t2.__dict__.setdefault("_keep_one_trial2", t2.keep_one)    # trial 2's rule, saved once
t2.keep_one = t2.phase2_trial.keep_one = keep_one                       # every method's last step uses it


# Round 9 (step 0 found the grey stretch set by air in the body, and a too-small body mask for patient 56):
# the picture is made by phase2_grey9.to_grey9 (extra/ only; submission/phase1.py unchanged), then Phase 1's
# anisotropic diffusion as before. Stage A chooses (closing, low %, high %) on training with round 8's settings
# held fixed; stage B re-chooses area, A and round 8's lists on the chosen picture.
R9 = "r9" in sys.argv[1:]
GREY = None                       # (close_r, low %, high %) for to_grey9; None = phase1.to_grey


FULL_LISTS = dict(FAT_CLASSES=FAT_CLASSES, SE_SHAPE=SE_SHAPE, SE_SIZE=SE_SIZE, DARK=DARK, MASS_PICK=MASS_PICK,
                  AREA_CLOSE=AREA_CLOSE, MASS_KEYS=MASS_KEYS)
FAST_LISTS = dict(FAT_CLASSES=[4], SE_SHAPE=["disk"], SE_SIZE=[5], DARK=["on"], MASS_PICK=["nearest"],
                  AREA_CLOSE=["none"], MASS_KEYS=["mass|disk5|none|nearest|fc4|darkon"])   # = R5_AREA


def prepare9(args):
    """prepare() with a given grey rule; `fast` keeps only round 5's chosen area (stage A)."""
    s, grey, fast = args
    globals()["GREY"] = grey
    globals().update(FAST_LISTS if fast else FULL_LISTS)     # workers are reused: always set one or the other
    return prepare(s)


def prepare(s):
    if GREY:
        import phase2_grey9
        grey = phase2_grey9.to_grey9(s["raw"], *GREY)
    else:
        grey = phase1.to_grey(s["raw"])
    picture = phase1.anisotropic(grey)
    tumor, kidney = s["tumor"].astype(bool), s["kidney"].astype(bool)
    kidneys = {}
    if REF:
        areas = {"doctors": kidney}
    elif R7:
        areas, kidneys = kidney_areas(grey)
    else:
        areas = mass_areas(grey)
    if R11:                          # round 11: round 10's area UNION the picked kidney blobs dilated by d px
        kid = np.logical_or.reduce([np.zeros(grey.shape, bool)] + list(pick_kidneys(grey)[R11_PICK].values()))
        for d in R11_DILATE[1:]:
            areas[f"{R10_KEY}|kd{d}"] = areas[R10_KEY] | (cv2.dilate(kid.astype(np.uint8), disk(d)).astype(bool) & (grey > 0))
            if R12:                  # same area; "|fixed" tells step A to take its threshold from round 10's area
                areas[f"{R10_KEY}|kd{d}|fixed"] = areas[f"{R10_KEY}|kd{d}"]
    cover = {k: ((a & tumor).sum() / tumor.sum(), a.sum() / tumor.sum()) for k, a in areas.items()}
    union = np.logical_or.reduce(list(areas.values()))
    ys, xs = np.nonzero(union)
    box = (np.s_[max(ys.min() - MARGIN, 0):ys.max() + MARGIN, max(xs.min() - MARGIN, 0):xs.max() + MARGIN]
           if len(ys) else np.s_[0:1, 0:1])
    return {"case": int(s["case"]), "z": int(s["z"]), "tumor": tumor[box], "kidney_gt": kidney[box], "tumour_px": int(tumor.sum()),
            "images": {"none": picture[box]}, "grey": grey[box], "local": {}, "cover": cover,
            "areas": {k: a[box] for k, a in areas.items()}, "kidneys": {k: a[box] for k, a in kidneys.items()},
            "bright": (picture > np.percentile(picture[grey > 0], t2.KIDNEY_PCT))[box]}


# Round 6 (user decision: the texture helper of K is dropped, it is not one of the lecture's four segmentation
# categories). Region growing from the centroid seed, with an EDGE stop from the edge category. Teammates use LoG,
# split-and-merge, adaptive-local thresholding and watershed, so those are avoided. Lists fixed before round 6 results:
#   B  plain: grow over pixels within `tolerance` of the seed's grey (median 5), connected to the seed
#   J  B + Canny stop: growth cannot cross a Canny edge (sigma from trial 2's SIGMA list)
#   S  B + Sobel stop: growth cannot cross pixels whose Sobel magnitude is above this percentile of the area's
SOBEL_PCT = [80, 90, 95]
R6 = "r6" in sys.argv[1:]


def grow(image, area, bright, a_mask, tolerance, open_r, close_r, stop=None):
    if not a_mask.any():
        return a_mask
    smooth = cv2.medianBlur(image, 5).astype(float)
    allowed = area & (np.abs(smooth - smooth[centroid_seed(a_mask)][0]) <= tolerance)
    if stop is not None:
        allowed &= ~stop
    return t2.keep_one(t2.clean(t2.seed_component(allowed, a_mask), open_r, close_r), bright)


def sobel_stop(image, area, pct):
    smooth = cv2.medianBlur(image, 5).astype(float)
    mag = np.hypot(cv2.Sobel(smooth, cv2.CV_64F, 1, 0), cv2.Sobel(smooth, cv2.CV_64F, 0, 1))
    return mag > np.percentile(mag[area], pct) if area.any() else np.zeros_like(area)


# Round 8 (against leaking, the main training error after round 6): lists fixed before any round 8 result.
#  post-segmentation morphology: opening with a disk of POST_OPEN (0 = none) breaks thin leak bridges, then the
#  part holding A's centroid seed is kept (or the nearest part), then closing with POST_CLOSE (0 = none) + hole fill.
#  AE = A cut along Canny edges (sigma from SIGMA), the part with the centroid kept (threshold + edge).
#  J  = B + Canny with a stricter grey tolerance; its own sigma / open / close stay at round 6's choice.
R8 = "r8" in sys.argv[1:]
POST_OPEN = [0, 3, 5, 8, 12]
POST_CLOSE = [0, 3]
STRICT_TOL = [4, 6, 8, 10]


def part_with(mask, seed):
    parts = label(mask, connectivity=1)
    if parts.max() == 0:
        return mask
    if seed.any() and parts[seed].max():
        return parts == parts[seed].max()
    far = ndi.distance_transform_edt(~seed) if seed.any() else None
    if far is None:
        return parts == np.argmax(np.bincount(parts.ravel())[1:]) + 1
    return parts == 1 + int(np.argmin([far[parts == i].min() for i in range(1, parts.max() + 1)]))


def post(mask, seed, ro, rc):
    if not mask.any():
        return mask
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(ro)).astype(bool) if ro else mask
    m = part_with(m, seed)
    if rc:
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, disk(rc)).astype(bool)
    return ndi.binary_fill_holes(m)


def strategy_a(d, a):
    """Step A (trial 1's strategy_a). Round 12: for a "|fixed" area the Multi-Otsu threshold comes from round 10's
    area, so round 10's candidate blobs stay as they were and the wider area only adds new ones."""
    sm, key, classes, open_r, close_r = a
    image, area = d["images"][sm], d["areas"][key]
    if not key.endswith("|fixed"):
        return t2.strategy_a(image, area, d["bright"], classes, open_r, close_r)
    base = d["areas"][key.split("|kd")[0]]
    if area.sum() < 50:
        return np.zeros_like(area)
    cut = threshold_multiotsu(image[base if base.sum() >= 50 else area], classes=classes)[0]
    return t2.keep_one(t2.clean(area & (image < cut), open_r, close_r), d["bright"])


def segment(d, job, cache):
    a = job[2]
    if job[0] == "A" and job[1][1].endswith("|fixed"):
        return strategy_a(d, job[1])
    if job[0] in ("P", "AE"):
        if a not in cache:
            cache[a] = strategy_a(d, a)
        seed = centroid_seed(cache[a])
        if job[0] == "AE":
            return part_with(cache[a] & ~t2.canny(d["images"][a[0]], sigma=job[1]), seed)
        inner, ro, rc = job[1]
        return post(segment(d, inner, cache), seed, ro, rc)
    key = job[1][1] if job[0] == "A" else a[1] if a else None
    if key in d["kidneys"]:                 # round 7: "contact" means touching this ROI's bright kidney blob
        d = {**d, "bright": d["kidneys"][key]}
    if job[0] in ("B6", "S"):
        if a not in cache:
            cache[a] = strategy_a(d, a)
        sm, value, o, c = job[1]
        image, area = d["images"][sm], d["areas"][a[1]]
        if job[0] == "B6":
            return grow(image, area, d["bright"], cache[a], value, o, c)
        t, pct = value
        return grow(image, area, d["bright"], cache[a], t, o, c, sobel_stop(image, area, pct))
    if job[0] not in ("A", "HK") and a is not None and a not in cache:   # A's seed with the chosen blob rule
        cache[a] = strategy_a(d, a)
    if job[0] != "HK":
        return t2.segment(d, job, cache)
    op, jh, jk = job[1]
    mh, mk = t2.segment(d, jh, cache), t2.segment(d, jk, cache)
    m = ndi.binary_fill_holes(mh & mk if op == "and" else mh | mk)
    return t2.keep_one(m, d["bright"]) if m.any() else m


def run_slice(args):
    d, jobs, how = args
    t2.PICK.update(how=how, tumor=d["tumor"])
    cache, out = {}, []
    for job in jobs:
        m = segment(d, job, cache)
        both = (m & d["tumor"]).sum()
        out.append((2 * both / (m.sum() + d["tumour_px"]), both / (m.sum() + d["tumour_px"] - both)))
    return out


def run(pool, data, jobs, how):
    return np.array(pool.map(run_slice, [(d, jobs, how) for d in data]))


def overlays(tag, data, final, how, scores):
    """Brief deliverable: our mask in RED, the doctors' tumour in GREEN, on the Phase 1 picture. One file per
    method of the final pair (A, K), every test slice, Dice in each title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for k, name in enumerate(final):
        if name in ("H", "H+K"):
            continue
        cols = 7
        fig, axes = plt.subplots(-(-len(data) // cols), cols, figsize=(3 * cols, 3.2 * -(-len(data) // cols)))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, d, sc in zip(axes.ravel(), data, scores[:, k]):
            t2.PICK.update(how=how, tumor=d["tumor"])
            m = segment(d, final[name], {})
            ax.imshow(d["images"]["none"], cmap="gray", vmin=0, vmax=255)
            for mask, colour in ((d["tumor"], "lime"), (m, "red")):
                if mask.any():
                    ax.contour(mask, levels=[0.5], colors=colour, linewidths=1.2)
            ax.set_title(f"case {d['case']} z{d['z']}  Dice {sc[0]:.2f}", fontsize=9)
        fig.suptitle(f"{name}: ours red, doctors' tumour green (test patients)")
        fig.tight_layout()
        fig.savefig(OUT / f"overlay_{tag}_{name}.png", dpi=90)
        plt.close(fig)


R5_AREA = "mass|disk5|none|nearest|fc4|darkon"
R5_A = ("A", ("none", R5_AREA, 2, 2, 2), None)   # round 5's choices, copied from its training-only run
R5_HOW = "area_circ+fill"
R5_K = ("K", ("none", (10, 5, 12), 1, 4), R5_A[1])     # round 5's chosen K, run only as the "dropped" reference row


def round6(pool, train, test_raw, tag, a_job=None, how=None, k_ref=None):
    a_job, how = a_job or R5_A, how or R5_HOW
    k_ref = R5_K if k_ref is None and not R7 else k_ref
    m = list(product(OPEN_R, CLOSE_R))
    a = a_job[1]
    g = {"B": [("B6", ("none", t, o, c), a) for t, (o, c) in product(t2.TOLERANCE, m)],
         "B+Canny": [("J", ("none", (t, sg), o, c), a) for t, sg, (o, c) in product(t2.TOLERANCE, t2.SIGMA, m)],
         "B+Sobel": [("S", ("none", (t, p), o, c), a) for t, p, (o, c) in product(t2.TOLERANCE, SOBEL_PCT, m)]}
    final = {"A": a_job}
    for name, jobs in g.items():
        final[name], _ = t2.first_best(jobs, run(pool, train, jobs, how))
        print(f"[{tag}] {name}: {final[name]}", flush=True)
    if k_ref:
        final["K (dropped)"] = k_ref
    train_final = run(pool, train, list(final.values()), how)
    print(pd.DataFrame({n: t2.stats(train_final[:, k]) for k, n in enumerate(final)}).T.to_string(), flush=True)
    if TRAINONLY:
        return
    test = pool.map(prepare, test_raw)
    test_final = run(pool, test, list(final.values()), how)
    rows = [{"algorithm": n, **{f"train {k}": v for k, v in t2.stats(train_final[:, i]).items()},
             **{f"test {k}": v for k, v in t2.stats(test_final[:, i]).items()}, "settings": str(j)}
            for i, (n, j) in enumerate(final.items())]
    pd.DataFrame(rows).to_csv(OUT / f"summary_{tag}.csv", index=False)
    print(pd.DataFrame(rows).drop(columns="settings").to_string(float_format=lambda v: f"{v:.3f}"), flush=True)
    best = max(("B", "B+Canny", "B+Sobel"), key=lambda n: t2.stats(train_final[:, list(final).index(n)])["mean Dice"])
    overlays(tag, test, {"A": final["A"], best: final[best]}, how, test_final[:, [0, list(final).index(best)]])
    return best


def round8(pool, train, test_raw, tag, a_job=None, how=None, extra=None, prep=None):
    a_job, how = a_job or R5_A, how or R5_HOW
    a = a_job[1]
    pc = list(product(POST_OPEN, POST_CLOSE))
    g = {"A": [("P", (a_job, ro, rc), a) for ro, rc in pc],
         "A+Canny cut": [("P", (("AE", sg, a), ro, rc), a) for sg, (ro, rc) in product(t2.SIGMA, pc)],
         "B+Canny": [("P", (("J", ("none", (t, 1), 1, 4), a), ro, rc), a) for t, (ro, rc) in product(STRICT_TOL, pc)]}
    final = dict(extra) if extra is not None else {"A (round 5)": R5_A, "B+Canny (round 6)": ("J", ("none", (10, 1), 1, 4), a)}
    for name, jobs in g.items():
        final[name], _ = t2.first_best(jobs, run(pool, train, jobs, how))
        print(f"[{tag}] {name}: {final[name]}", flush=True)
    train_final = run(pool, train, list(final.values()), how)
    print(pd.DataFrame({n: t2.stats(train_final[:, k]) for k, n in enumerate(final)}).T.to_string(), flush=True)
    if TRAINONLY:
        return final
    test = pool.map(prep or prepare, test_raw)
    test_final = run(pool, test, list(final.values()), how)
    rows = [{"algorithm": n, **{f"train {k}": v for k, v in t2.stats(train_final[:, i]).items()},
             **{f"test {k}": v for k, v in t2.stats(test_final[:, i]).items()}, "settings": str(j)}
            for i, (n, j) in enumerate(final.items())]
    pd.DataFrame(rows).to_csv(OUT / f"summary_{tag}.csv", index=False)
    print(pd.DataFrame(rows).drop(columns="settings").to_string(float_format=lambda v: f"{v:.3f}"), flush=True)
    names = list(final)
    pick = {n: final[n] for n in ("A", "A+Canny cut", "B+Canny")}
    overlays(tag, test, pick, how, test_final[:, [names.index(n) for n in pick]])


def round9(pool, train_raw, test_raw, tag):
    import phase2_grey9 as g9
    a = R5_A[1]
    fixed = [("P", (R5_A, 0, 3), a), ("P", (("J", ("none", (10, 1), 1, 4), a), 5, 3), a)]   # round 8's A and B+Canny
    greys = list(product(g9.BODY_CLOSE, g9.LOW, g9.HIGH))
    means = []
    for gp in greys:                                         # stage A: the grey rule, round 8 settings fixed
        data = pool.map(prepare9, [(s, gp, True) for s in train_raw])
        sc = run(pool, data, fixed, R5_HOW)
        means.append(sc[:, 1, 0].mean())
        print(f"[{tag}] grey {gp}: A {sc[:, 0, 0].mean():.3f}  B+Canny {sc[:, 1, 0].mean():.3f}", flush=True)
    grey = greys[int(np.argmax(means))]                      # first of equal maxima = the milder (listed first)
    print(f"[{tag}] grey chosen: close {grey[0]}, low {grey[1]}%, high {grey[2]}%", flush=True)
    train = pool.map(prepare9, [(s, grey, False) for s in train_raw])     # stage B: full lists again
    a_jobs = [("A", p, None) for p in product(["none"], MASS_KEYS, CLASSES, OPEN_R, CLOSE_R)]
    best = []
    for rule in BLOB:
        job, m = t2.first_best(a_jobs, run(pool, train, a_jobs, rule + "+fill"))
        best.append((m.max(), -BLOB.index(rule), rule, job))
        print(f"[{tag}] blob rule {rule}: A {t2.describe(job)} ({m.max():.3f})", flush=True)
    _, _, rule, a_job = max(best, key=lambda b: b[:2])
    hows = [f"{rule}+{c}" for c in CLEANUP]
    how, _ = t2.first_best(hows, np.concatenate([run(pool, train, [a_job], h) for h in hows], axis=1))
    print(f"[{tag}] clean-up chosen: {how}", flush=True)
    final = round8(pool, train, [(s, grey, False) for s in test_raw], tag, a_job, how, extra={}, prep=prepare9)
    if TRAINONLY and final:     # round 10 on this image set starts from these training choices
        R9_FILE.write_text(json.dumps({"grey": grey, "how": how, "jobs": final}))
        print(f"[{tag}] choices saved to {R9_FILE.name}", flush=True)


# Round 11: kidney anchor. Per side, the kidney = a top-class blob (3-class Multi-Otsu over soft tissue: above the
# fat cut, below the 97th-percentile bone cap; opening disk 2) that passes fixed rules; the closest to the spine wins.
# Lists written before any round 11 result. The first area lists (min {1, 2} %, max {8, 12} %) were sized for the
# whole kidney; only its bright cortex is in the top class, so step A found the kidney on 21 % of sides and stopped.
# Second lists (fixed before the second step A), with a closing that joins the cortex into one kidney shape:
KID11_CLOSE = [0, 5, 10]          # closing disk radius on the top-class mask, before measuring blobs
KID11_LATERAL = [20, 30, 40]      # centroid at least this many px left/right of the spine centre (drops aorta / IVC)
KID11_FRONT = [20, 40]            # centroid at most this many px in front of the vertebral body's front edge
KID11_MIN = [0.001, 0.0025, 0.005]   # blob area at least this share of the body
KID11_MAX = [0.03, 0.05]          # and at most this share
KID11_KEYS = list(product(KID11_CLOSE, KID11_LATERAL, KID11_FRONT, KID11_MIN, KID11_MAX))


def pick_kidneys(grey):
    """{(close, lateral, front, min, max): {side: mask}} with side -1 / +1 = image left / right of the spine. No ground truth."""
    body = grey > 0
    spine = find_spine(grey)
    if spine is None:
        return {k: {} for k in KID11_KEYS}
    sy, sx, _ = spine
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.5)
    inside = ndi.binary_erosion(body, iterations=6)
    fat_cut = threshold_multiotsu(smooth[inside], classes=3)[0]
    soft = inside & (smooth > fat_cut) & (smooth < np.percentile(smooth[inside], 97))
    bright = soft & (smooth > threshold_multiotsu(smooth[soft], classes=3)[-1])
    opened = cv2.morphologyEx(bright.astype(np.uint8), cv2.MORPH_OPEN, disk(2))
    vertebra = spine_band(grey, body, sy, sx, 0)
    front_edge = np.nonzero(vertebra)[0].min() if vertebra.any() else sy
    out, found = {}, {}
    for c in KID11_CLOSE:
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, disk(c)) if c else opened
        blobs = label(ndi.binary_fill_holes(closed.astype(bool)), connectivity=1)
        found[c] = (blobs, [(r.label, r.area / body.sum(), *r.centroid) for r in regionprops(blobs)])
    for key in KID11_KEYS:
        c, lat, front, lo, hi = key
        blobs, props = found[c]
        out[key] = {}
        for side in (-1, 1):
            ok = [(np.hypot(cy - sy, cx - sx), b) for b, frac, cy, cx in props
                  if side * (cx - sx) >= lat and cy >= front_edge - front and lo <= frac <= hi]
            if ok:
                out[key][side] = blobs == min(ok)[1]
    return out


R10_KEY, R10_HOW = "mass|ellipse_h8|none|nearest|fc4|darkoff|f0.35|w1.0|s20", "area_circ+hull_o5"   # round 10's choices
# Round 11 step B. Step A (training only) found the healthy kidney on 51 % of sides at best, below the 75 % gate; the
# parent ran step B anyway because a union can only add candidates and "off" (= round 10) is in the list:
R11_PICK = (5, 40, 40, 0.001, 0.05)   # step A's best kidney-pick setting (closing, lateral, front, min, max)
R11_DILATE = ["off", 10, 20, 30]


R9_GREY, R9_HOW = (20, 1, 99.7), "area_circ+hull"   # round 9's training choices (trial3r9_train.log)
if R9_SAVED:
    R9_GREY, R9_HOW = tuple(R9_SAVED["grey"]), R9_SAVED["how"]


def swap_key(job, old, new):
    """`job` (nested lists/tuples) with the area key `old` replaced by `new`, as tuples."""
    if isinstance(job, (list, tuple)):
        return tuple(swap_key(j, old, new) for j in job)
    return new if job == old else job


def round10(pool, train_raw, test_raw, tag):
    """Round 10: round 9's picture, area settings and methods. Choose (a) organ size limit, (b) body-wall rule,
    (c) spine band [the area key] and (d) the hull option [the clean-up] together on training by B+Canny mean Dice
    (first of equal maxima = mildest, lists are ordered mildest first). Then a training-only ablation read off the
    same grid, then one test run."""
    def jobs(key):
        if R9_SAVED:                                          # this image set's round 9 methods, area swapped
            old = R9_SAVED["jobs"]["A"][2][1]
            return {n: swap_key(R9_SAVED["jobs"][n], old, key) for n in ("A", "A+Canny cut", "B+Canny")}
        a = ("none", key, 2, 3, 4)
        return {"A": ("P", (("A", a, None), 5, 0), a), "A+Canny cut": ("P", (("AE", 1, a), 5, 3), a),
                "B+Canny": ("P", (("J", ("none", (10, 1), 1, 4), a), 5, 0), a)}
    rule = R9_HOW.split("+")[0]
    train = pool.map(prepare9, [(s, R9_GREY, False) for s in train_raw])
    b_jobs = [jobs(k)["B+Canny"] for k in MASS_KEYS]
    grid = {}                                                 # (key, hull option) -> training mean Dice
    for opt in HULL_OPTIONS:
        sc = run(pool, train, b_jobs, f"{rule}+{opt}")[:, :, 0].mean(axis=0)
        grid.update({(k, opt): m for k, m in zip(MASS_KEYS, sc)})
        print(f"[{tag}] {opt}: best {sc.max():.3f} ({MASS_KEYS[int(np.argmax(sc))]})", flush=True)
    key, opt = max(grid, key=lambda c: (round(grid[c], 12), -list(grid).index(c)))
    how = f"{rule}+{opt}"
    print(f"[{tag}] chosen: area {key}, clean-up {how}", flush=True)
    f, w, sb = key.split("|")[-3:]
    base = "|".join(key.split("|")[:-3])
    c9 = R9_HOW.split("+")[1]                                 # round 9's clean-up on this image set
    r9 = (f"{base}|f0.35|w1.0|s0", c9)
    rows = {"round 9": r9, "+ (a) organ size": (f"{base}|{f}|w1.0|s0", c9),
            "+ (b) body wall": (f"{base}|f0.35|{w}|s0", c9), "+ (c) spine band": (f"{base}|f0.35|w1.0|{sb}", c9),
            "+ (d) hull option": (r9[0], opt), "all four": (key, opt)}
    print(f"[{tag}] ablation, training only, B+Canny mean Dice:", flush=True)
    for name, c in rows.items():
        print(f"[{tag}]   {name:20s} {c[0].split('|', 6)[-1]} {c[1]}: {grid[c]:.3f}", flush=True)
    final = jobs(key)
    train_final = run(pool, train, list(final.values()), how)
    table = {f"train {n}": t2.stats(train_final[:, i]) for i, n in enumerate(final)}
    if not TRAINONLY:
        test = pool.map(prepare9, [(s, R9_GREY, False) for s in test_raw])     # test patients: once
        test_final = run(pool, test, list(final.values()), how)
        overlays(tag, test, final, how, test_final)
        table.update({f"test {n}": t2.stats(test_final[:, i]) for i, n in enumerate(final)})
    out = pd.DataFrame(table).T
    out.to_csv(OUT / f"summary_{tag}.csv")
    print(out.to_string(float_format=lambda v: f"{v:.3f}"), flush=True)


def round11(pool, train_raw, test_raw, tag):
    """Choose the kidney dilation (off first = round 10) on training by B+Canny mean Dice, then test once."""
    def jobs(key):
        a = ("none", key, 2, 3, 4)
        return {"A": ("P", (("A", a, None), 5, 0), a), "A+Canny cut": ("P", (("AE", 1, a), 5, 3), a),
                "B+Canny": ("P", (("J", ("none", (10, 1), 1, 4), a), 5, 0), a)}
    keys = [R10_KEY] + [f"{R10_KEY}|kd{d}" for d in R11_DILATE[1:]]
    train = pool.map(prepare9, [(s, R9_GREY, False) for s in train_raw])
    sc = run(pool, train, [jobs(k)["B+Canny"] for k in keys], R10_HOW)[:, :, 0].mean(axis=0)
    for d, m in zip(R11_DILATE, sc):
        print(f"[{tag}] kidney dilation {d}: B+Canny {m:.3f}", flush=True)
    key = keys[int(np.argmax(sc))]
    print(f"[{tag}] chosen: {key}", flush=True)
    err = pd.read_csv(OUT / "errors_trial3r10_train.csv")
    miss = {(r.case, r.z) for r in err[(err.method == "B+Canny") & (err.kind == "area misses")].itertuples()}
    for k, d in zip(keys, R11_DILATE):
        held = sum(dd["cover"][k][0] >= 0.5 for dd in train if (dd["case"], dd["z"]) in miss)
        print(f"[{tag}] dilation {d}: {held}/{len(miss)} round 10 area-miss slices hold >= 50% of the tumour", flush=True)
    final = jobs(key)
    train_final = run(pool, train, list(final.values()), R10_HOW)
    table = {f"train {n}": t2.stats(train_final[:, i]) for i, n in enumerate(final)}
    if not TRAINONLY:
        test = pool.map(prepare9, [(s, R9_GREY, False) for s in test_raw])     # test patients: once
        test_final = run(pool, test, list(final.values()), R10_HOW)
        overlays(tag, test, final, R10_HOW, test_final)
        table.update({f"test {n}": t2.stats(test_final[:, i]) for i, n in enumerate(final)})
    out = pd.DataFrame(table).T
    out.to_csv(OUT / f"summary_{tag}.csv")
    print(out.to_string(float_format=lambda v: f"{v:.3f}"), flush=True)


def round12(pool, train_raw, test_raw, tag):
    """Check first (training only): rule and best-blob ceiling per dilation. Full choice + test only if the rule
    beats round 10 (0.638) at a wider area."""
    def jobs(key):
        a = ("none", key, 2, 3, 4)
        return {"A": ("P", (("A", a, None), 5, 0), a), "A+Canny cut": ("P", (("AE", 1, a), 5, 3), a),
                "B+Canny": ("P", (("J", ("none", (10, 1), 1, 4), a), 5, 0), a)}
    dil = ["off", 10, 20]
    keys = [R10_KEY] + [f"{R10_KEY}|kd{d}|fixed" for d in dil[1:]]
    train = pool.map(prepare9, [(s, R9_GREY, False) for s in train_raw])
    b_jobs = [jobs(k)["B+Canny"] for k in keys]
    rule = run(pool, train, b_jobs, R10_HOW)[:, :, 0].mean(axis=0)
    best = run(pool, train, b_jobs, "best+" + R10_HOW.split("+")[1])[:, :, 0].mean(axis=0)
    err = pd.read_csv(OUT / "errors_trial3r10_train.csv")
    miss = {(r.case, r.z) for r in err[(err.method == "B+Canny") & (err.kind == "area misses")].itertuples()}
    for d, k, r, b in zip(dil, keys, rule, best):
        held = sum(dd["cover"][k][0] >= 0.5 for dd in train if (dd["case"], dd["z"]) in miss)
        print(f"[{tag}] dilation {d}: rule {r:.3f}  best-blob ceiling {b:.3f}  area-miss slices >= 50% inside {held}/{len(miss)}",
              flush=True)
    if rule[1:].max() <= rule[0]:
        print(f"[{tag}] the rule does not beat round 10 at any wider area: stop (no test run)", flush=True)
        return
    key = keys[int(np.argmax(rule))]
    print(f"[{tag}] chosen: {key}", flush=True)
    final = jobs(key)
    train_final = run(pool, train, list(final.values()), R10_HOW)
    table = {f"train {n}": t2.stats(train_final[:, i]) for i, n in enumerate(final)}
    if not TRAINONLY:
        test = pool.map(prepare9, [(s, R9_GREY, False) for s in test_raw])     # test patients: once
        test_final = run(pool, test, list(final.values()), R10_HOW)
        overlays(tag, test, final, R10_HOW, test_final)
        table.update({f"test {n}": t2.stats(test_final[:, i]) for i, n in enumerate(final)})
    out = pd.DataFrame(table).T
    out.to_csv(OUT / f"summary_{tag}.csv")
    print(out.to_string(float_format=lambda v: f"{v:.3f}"), flush=True)


def main():
    self_check()
    set_name = next(a for a in sys.argv[1:] if a not in ("doctors", "trainonly", "r6", "r7", "r8", "r9", "r10", "r11", "r12"))
    tag = f"trial3r{12 if R12 else 11 if R11 else 10 if R10 else 9 if R9 else 8 if R8 else 7 if R7 else 6 if R6 else 5}_{set_name}" + ("_doctors" if REF else "")
    train_raw, test_raw = t2.load_set(set_name)
    with Pool(12) as pool:
        if R9:                                                   # its own grey rule, so its own prepare
            return round9(pool, train_raw, test_raw, tag)
        if R12:
            return round12(pool, train_raw, test_raw, tag)
        if R11:
            return round11(pool, train_raw, test_raw, tag)
        if R10:
            return round10(pool, train_raw, test_raw, tag)
        train = pool.map(prepare, train_raw)
        keys = ["doctors"] if REF else KID_KEYS if R7 else MASS_KEYS
        if R6:
            return round6(pool, train, test_raw, tag)
        if R8:
            return round8(pool, train, test_raw, tag)
        a_jobs = [("A", p, None) for p in product(["none"], keys, CLASSES, OPEN_R, CLOSE_R)]
        best = []
        for rule in (["contact"] if R7 else BLOB):              # stage 1: blob rule + A (with its area), holes filled
            job, means = t2.first_best(a_jobs, run(pool, train, a_jobs, rule + "+fill"))
            best.append((means.max(), -BLOB.index(rule), rule, job))
            print(f"[{tag}] blob rule {rule}: A {t2.describe(job)} ({means.max():.3f})", flush=True)
        _, _, rule, a_job = max(best, key=lambda b: b[:2])        # tie: the first rule
        hows = [f"{rule}+{c}" for c in CLEANUP]                  # stage 2: clean-up, with A fixed
        how, _ = t2.first_best(hows, np.concatenate([run(pool, train, [a_job], h) for h in hows], axis=1))
        print(f"[{tag}] clean-up chosen: {how}", flush=True)
        print(f"[{tag}] {len(train)} training slices; chosen blob rule {how}", flush=True)
        if R7:                                                   # A fixed; region-growing variants as in round 6
            return round6(pool, train, test_raw, tag, a_job, how)
        g = t2.grids(a_job[1], ["none"])
        hk_scores = run(pool, train, g["H"] + g["K"], how)
        h_job, _ = t2.first_best(g["H"], hk_scores[:, :len(g["H"])])
        k_job, _ = t2.first_best(g["K"], hk_scores[:, len(g["H"]):])
        combos = [("HK", (op, h_job, k_job), a_job[1]) for op in COMBO]
        c_job, _ = t2.first_best(combos, run(pool, train, combos, how))
        final = {"A": a_job, "H": h_job, "K": k_job, "H+K": c_job}
        train_final = run(pool, train, list(final.values()), how)
        if TRAINONLY:
            print(pd.DataFrame({n: t2.stats(train_final[:, k]) for k, n in enumerate(final)}).T.to_string())
            print({n: t2.describe(j) if n != "H+K" else j[1][0] for n, j in final.items()}, how)
            return
        test = pool.map(prepare, test_raw)                       # test patients: once, chosen settings only
        test_final = run(pool, test, list(final.values()), how)
    overlays(tag, test, final, how, test_final)
    area = a_job[1][1]
    rows, per_slice = [], []
    for k, (name, job) in enumerate(final.items()):
        rows.append({"search area": "doctors' mask (reference)" if REF else "ours", "algorithm": name,
                     **{f"train {m}": v for m, v in t2.stats(train_final[:, k]).items()},
                     **{f"test {m}": v for m, v in t2.stats(test_final[:, k]).items()},
                     "settings (chosen on training)": (f"combo={job[1][0]}" if name == "H+K" else t2.describe(job))
                     + f" | blob rule={how}"})
        for split, data, sc in (("train", train, train_final), ("test", test, test_final)):
            per_slice += [{"algorithm": name, "split": split, "case": d["case"], "z": d["z"],
                           "dice": sc[i, k, 0], "iou": sc[i, k, 1],
                           "area covers tumour": d["cover"][area][0], "area / tumour size": d["cover"][area][1]}
                          for i, d in enumerate(data)]
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"summary_{tag}.csv", index=False)
    pd.DataFrame(per_slice).to_csv(OUT / f"per_slice_{tag}.csv", index=False)
    if not REF:                                                  # coverage of every area variant, training only
        cov = pd.DataFrame([{"area": k, "covers tumour": d["cover"][k][0], "area / tumour": d["cover"][k][1]}
                            for d in train for k in MASS_KEYS]).groupby("area").median()
        cov.assign(chosen=cov.index == area).to_csv(OUT / f"area_coverage_{tag}_train.csv")
    for split, data in (("train", train), ("test", test)):
        c = np.array([d["cover"][area] for d in data])
        print(f"area {area} {split}: median covers {np.median(c[:, 0]):.2f} of tumour, "
              f"median area/tumour {np.median(c[:, 1]):.1f}", flush=True)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(table.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
