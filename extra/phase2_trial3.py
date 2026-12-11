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


MASS_KEYS = [f"mass|{sh}{r}|{c}|{pk}" for sh, r, c, pk in product(SE_SHAPE, SE_SIZE, AREA_CLOSE, MASS_PICK)]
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
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.5)
    inside = ndi.binary_erosion(body, iterations=6)
    fat_cut = threshold_multiotsu(smooth[inside], classes=3)[0]
    yy, xx = np.mgrid[:grey.shape[0], :grey.shape[1]]
    (r0, r1), (d0, d1) = MASS_ZONE
    zone = (yy > sy + r0 * h) & (yy < sy + r1 * h) & (abs(xx - sx) > d0 * w) & (abs(xx - sx) < d1 * w)
    out = {}
    u, = MASS_UPPER
    tissue = ((smooth > fat_cut) & (smooth < np.percentile(smooth[inside], u)) & inside).astype(np.uint8)
    for sh, r in product(SE_SHAPE, SE_SIZE):
        se = make_se(sh, r)
        blobs = label(cv2.morphologyEx(tissue, cv2.MORPH_OPEN, se).astype(bool) & zone, connectivity=1)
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
                out[f"mass|{sh}{r}|{c}|{pk}"] = ndi.binary_fill_holes(closed)
    return out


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
    return convex_hull_image(m) if cleanup == "hull" and m.any() else m


_keep_one = t2.__dict__.setdefault("_keep_one_trial2", t2.keep_one)    # trial 2's rule, saved once
t2.keep_one = t2.phase2_trial.keep_one = keep_one                       # every method's last step uses it


def prepare(s):
    grey = phase1.to_grey(s["raw"])
    picture = phase1.anisotropic(grey)
    tumor, kidney = s["tumor"].astype(bool), s["kidney"].astype(bool)
    areas = {"doctors": kidney} if REF else mass_areas(grey)
    cover = {k: ((a & tumor).sum() / tumor.sum(), a.sum() / tumor.sum()) for k, a in areas.items()}
    union = np.logical_or.reduce(list(areas.values()))
    ys, xs = np.nonzero(union)
    box = (np.s_[max(ys.min() - MARGIN, 0):ys.max() + MARGIN, max(xs.min() - MARGIN, 0):xs.max() + MARGIN]
           if len(ys) else np.s_[0:1, 0:1])
    return {"case": int(s["case"]), "z": int(s["z"]), "tumor": tumor[box], "tumour_px": int(tumor.sum()),
            "images": {"none": picture[box]}, "local": {}, "cover": cover,
            "areas": {k: a[box] for k, a in areas.items()},
            "bright": (picture > np.percentile(picture[grey > 0], t2.KIDNEY_PCT))[box]}


def segment(d, job, cache):
    a = job[2]
    if job[0] not in ("A", "HK") and a is not None and a not in cache:   # A's seed with the chosen blob rule
        cache[a] = t2.strategy_a(d["images"][a[0]], d["areas"][a[1]], d["bright"], *a[2:])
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
        if name not in ("A", "K"):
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


def main():
    self_check()
    set_name = next(a for a in sys.argv[1:] if a not in ("doctors", "trainonly"))
    tag = f"trial3r4_{set_name}" + ("_doctors" if REF else "")
    train_raw, test_raw = t2.load_set(set_name)
    with Pool(12) as pool:
        train = pool.map(prepare, train_raw)
        keys = ["doctors"] if REF else MASS_KEYS
        a_jobs = [("A", p, None) for p in product(["none"], keys, CLASSES, OPEN_R, CLOSE_R)]
        best = []
        for rule in BLOB:                                        # stage 1: blob rule + A (with its area), holes filled
            job, means = t2.first_best(a_jobs, run(pool, train, a_jobs, rule + "+fill"))
            best.append((means.max(), -BLOB.index(rule), rule, job))
            print(f"[{tag}] blob rule {rule}: A {t2.describe(job)} ({means.max():.3f})", flush=True)
        _, _, rule, a_job = max(best, key=lambda b: b[:2])        # tie: the first rule
        hows = [f"{rule}+{c}" for c in CLEANUP]                  # stage 2: clean-up, with A fixed
        how, _ = t2.first_best(hows, np.concatenate([run(pool, train, [a_job], h) for h in hows], axis=1))
        print(f"[{tag}] clean-up chosen: {how}", flush=True)
        print(f"[{tag}] {len(train)} training slices; chosen blob rule {how}", flush=True)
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
