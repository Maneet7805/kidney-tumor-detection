"""Phase 2 TRIAL 2: three levers against the low Dice of trial 1, each measured on its own.

Run from the project root (after extra/phase2_visibility.py):  python extra/phase2_trial2.py

Lever 1, IMAGES: the current 12 patients vs the new image set (visible tumours, CNR >= 1; see
         phase2_visibility.py). Both sets are run with the same code; settings chosen per set.
Lever 2, SMOOTHING inside segmentation: a stronger smoothing of the Phase 1 picture is the first step of
         each algorithm (value list SMOOTH). Reported as "no extra smoothing" vs "chosen smoothing".
Lever 3, MORE ALGORITHMS (all in Gonzalez & Woods ch. 10 / the lecture slides):
         A Multi-Otsu (threshold, baseline)          B seeded region growing vs the seed (region, baseline)
         C marker-controlled watershed on the gradient (region/edge)
         D adaptive local-mean threshold (threshold)  E region growing vs the running region mean (region)
         F texture: local standard deviation, then Otsu (texture-based, Ch. 7)
         G edges: Canny edges, then fill the closed region around A's seed (edge-based + region filling, Lab 10)
         H region splitting and merging: quadtree split, then merge neighbour blocks from A's seed (region)
         Combinations that keep A and B as the core, each with one taught helper:
         I = A + texture (A's dark class AND F's texture class), J = B + edge stop (growth cannot cross Canny
         edges), K = B + texture (a pixel joins if close to the seed in grey AND in local texture)
         L Chan-Vese active contour: NOT taught - needs the lecturer's approval; tested only as a check
         C is used by teammates (Tumor B, Kidney 2): reported only as a fallback, not tuned further.
Every setting is chosen on the TRAINING patients by mean Dice; the lists below were written before any
result, ordered mild -> strong, and the first best wins (an exact tie goes to the milder value).
Test patients are run once, with the chosen settings only. Ground truth is only used to score.
"""
import sys
from itertools import product
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import canny     # 8-bit input: its default thresholds are 10%/20% of 255
from skimage.filters import sobel, threshold_otsu
from skimage.segmentation import watershed

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase2_trial  # noqa: E402
from phase2_trial import (AREAS, CLASSES, CLOSE_R, KIDNEY_PCT, OPEN_R, TOLERANCE, clean,  # noqa: E402
                          phase1, search_area, self_check, strategy_a, strategy_b)
from skimage.measure import label  # noqa: E402

# Which blob every method keeps at its last step. "contact" is the real rule (longest border with bright
# kidney). The others are a DIAGNOSTIC only, run after the settings are chosen: "nearest" = the blob nearest
# A's seed, "largest" = the biggest blob, "best" = the blob that matches the doctors' tumour best (uses the
# ground truth, so it is an upper limit, never a method).
# Kept on the phase2_trial module so every copy of this file in a worker process shares the same one.
PICK = phase2_trial.__dict__.setdefault("PICK", {"how": "contact", "seed": None, "tumor": None})


def keep_one(mask, kidney_bright):
    how = PICK["how"]
    if how == "contact" or (how == "nearest" and PICK["seed"] is None):
        return _contact(mask, kidney_bright)
    parts = label(mask)
    if parts.max() == 0:
        return mask
    ids = range(1, parts.max() + 1)
    if how == "largest":
        best = np.argmax(np.bincount(parts.ravel())[1:])
    elif how == "nearest":
        far = ndi.distance_transform_edt(~PICK["seed"])
        best = np.argmin([far[parts == i].min() for i in ids])
    else:
        best = np.argmax([(parts == i)[PICK["tumor"]].sum() / ((parts == i).sum() + PICK["tumor"].sum()) for i in ids])
    return parts == best + 1


_contact = phase2_trial.__dict__.setdefault("_contact", phase2_trial.keep_one)   # the original rule, saved once
phase2_trial.keep_one = keep_one                                                  # A and B (trial 1 code) use it too

OUT = HERE / "phase2_trial2_results"
CACHE = HERE / "raw_downloads" / "trial2_candidates"

# Lever 2: extra smoothing of the Phase 1 picture, mild -> strong.
SMOOTH = ["none", "median5", "gauss2", "aniso25", "median9", "gauss4"]
# Lever 3 settings (morphology OPEN_R / CLOSE_R and B's TOLERANCE are the trial 1 lists).
RING = [5, 10, 20]            # C: background marker starts this many pixels outside A's candidate
BLOCK = [51, 101, 201]        # D: local-mean window, pixels
OFFSET = [0, 5, 10]           # D: a pixel is tumour if darker than its local mean by more than this
GROW_TOL = TOLERANCE          # E: grey levels a pixel may differ from the region's running mean
LEVELS = (("no extra smoothing", ["none"]), ("chosen smoothing", SMOOTH))
WINDOW = [5, 9, 15]           # F: texture window, pixels (added after the first run, before its results)
SIDE = ["high", "low"]        # F: tumour = the uneven (high) or the smooth (low) Otsu class
SIGMA = [1, 2, 3]             # G: Canny's Gaussian sigma (skimage default hysteresis thresholds)
SPLIT_STD = [5, 10, 20]       # H: a block is split while its grey spread is above this (added before H's results)
MERGE_DIFF = [10, 20, 30]     # H: a neighbour block joins if its mean is this close to the region's mean
TEX_TOL = [3, 6, 12]          # K: local-std difference allowed from the seed (added before I-K results)
# doctorsarea: DIAGNOSTIC that uses ground truth - the search area is the doctors' kidney+tumour mask, to see
# the best a perfect search area could give. Never a method.
DOCTORS = "doctorsarea" in sys.argv
FLAGS = ("nosmooth", "doctorsarea")
MU = [0.1, 0.25, 0.5]         # L: Chan-Vese length weight (smoother outline when larger); lists fixed before L's results
PHASE = ["dark", "bright"]    # L: tumour = the Chan-Vese phase with the lower / higher mean grey in the area
EXCLUDE = [107]               # new set: 107 is a test patient of the current set, so it is left out
LEVELS = LEVELS[:1] if "nosmooth" in sys.argv else LEVELS    # nosmooth: only "no extra smoothing"
ONLY = next((a[5:] for a in sys.argv if a.startswith("only=")), "")
MARGIN = 15                   # crop around the search area (speed only; the result is the same)


def smoothed(picture, grey, name):
    if name == "none":
        return picture
    if name.startswith("median"):
        return cv2.medianBlur(picture, int(name[6:]))
    if name.startswith("gauss"):
        return phase1.to_uint8(cv2.GaussianBlur(picture, (0, 0), int(name[5:])), picture)
    return phase1.anisotropic(grey, iterations=int(name[5:]))       # Phase 1 diffusion run longer


def prepare(s):
    """Everything an algorithm needs, cut to the wide search area's box (+ margin)."""
    grey = phase1.to_grey(s["raw"])
    picture = phase1.anisotropic(grey)
    areas = {z: search_area(grey, z) for z in AREAS}
    if DOCTORS:
        areas["doctors"] = s["kidney"].astype(bool)
    ys, xs = np.nonzero(areas["wide"] | areas.get("doctors", False))
    box = (np.s_[max(ys.min() - MARGIN, 0):ys.max() + MARGIN, max(xs.min() - MARGIN, 0):xs.max() + MARGIN]
           if len(ys) else np.s_[0:1, 0:1])
    images = {n: smoothed(picture, grey, n) for n in SMOOTH}
    local = {(n, b): cv2.blur(images[n].astype(np.float32), (b, b))[box] for n in SMOOTH for b in BLOCK}
    tumor = s["tumor"].astype(bool)
    return {"case": int(s["case"]), "z": int(s["z"]), "tumor": tumor[box], "tumour_px": int(tumor.sum()),
            "images": {n: im[box] for n, im in images.items()}, "local": local,
            "areas": {z: a[box] for z, a in areas.items()},
            "bright": (picture > np.percentile(picture[grey > 0], KIDNEY_PCT))[box]}


# ---------- New algorithms ----------

def deepest(mask):
    seed = np.zeros_like(mask)
    seed[np.unravel_index(np.argmax(ndi.distance_transform_edt(mask)), mask.shape)] = True
    return seed


def strategy_c(image, area, bright, a_mask, ring, open_r, close_r):
    """Marker-controlled watershed on the gradient (Sobel). Tumour marker = A's candidate shrunk by 3 px
    (its deepest point if that empties it); background marker = everything `ring` px outside the
    candidate and outside the search area. The watershed puts the border on the strongest edge between."""
    if not a_mask.any():
        return a_mask
    inner = ndi.binary_erosion(a_mask, iterations=3)
    markers = np.zeros(a_mask.shape, np.int32)
    markers[~ndi.binary_dilation(a_mask, iterations=ring) | ~area] = 1
    markers[inner if inner.any() else deepest(a_mask)] = 2
    grown = watershed(sobel(image.astype(float)), markers) == 2
    return keep_one(clean(grown & area, open_r, close_r), bright)


def strategy_d(image, local_mean, area, bright, offset, open_r, close_r):
    """Adaptive threshold: tumour candidate = pixels darker than the mean of their own window by > offset."""
    return keep_one(clean(area & (image < local_mean - offset), open_r, close_r), bright)


def strategy_e(image, area, bright, a_mask, tol, open_r, close_r):
    """Region growing from A's deepest point; a 4-neighbour joins if within `tol` of the region's
    CURRENT mean (updated after every ring of new pixels), so the region adapts as it grows."""
    if not a_mask.any():
        return a_mask
    f = image.astype(float)
    region = deepest(a_mask)
    total, n = f[region].sum(), 1
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    while True:
        ring = (cv2.dilate(region.astype(np.uint8), cross) > 0) & ~region & area
        add = ring & (np.abs(f - total / n) <= tol)
        if not add.any():
            break
        region |= add
        total, n = total + f[add].sum(), n + add.sum()
    return keep_one(clean(region, open_r, close_r), bright)


def strategy_f(image, area, bright, window, side, open_r, close_r):
    """Texture: local standard deviation in a window x window square, split in two by Otsu inside the area."""
    if area.sum() < 50:
        return np.zeros_like(area)
    return keep_one(clean(texture_class(image, area, window, side), open_r, close_r), bright)


def local_std(image, window):
    f = image.astype(np.float32)
    return np.sqrt(np.maximum(cv2.blur(f * f, (window, window)) - cv2.blur(f, (window, window)) ** 2, 0))


def texture_class(image, area, window, side):
    std = local_std(image, window)
    cut = threshold_otsu(std[area])
    return area & ((std > cut) if side == "high" else (std <= cut))


def strategy_i(image, area, bright, classes, window, side, open_r, close_r):
    """A + texture: A's darkest Multi-Otsu class, kept only where F's texture class agrees."""
    if area.sum() < 50:
        return np.zeros_like(area)
    from skimage.filters import threshold_multiotsu
    dark = area & (image < threshold_multiotsu(image[area], classes=classes)[0])
    return keep_one(clean(dark & texture_class(image, area, window, side), open_r, close_r), bright)


def seed_component(allowed, a_mask):
    """The connected (4-neighbour) part of `allowed` that holds A's deepest point."""
    parts, _ = ndi.label(allowed)
    seed = parts[deepest(a_mask)][0]
    return parts == seed if seed else np.zeros_like(allowed)


def strategy_j(image, area, bright, a_mask, tolerance, sigma, open_r, close_r):
    """B + edge stop: B's growth (median 5, within `tolerance` of the seed) on the mask 'not a Canny edge'."""
    if not a_mask.any():
        return a_mask
    smooth = cv2.medianBlur(image, 5).astype(float)
    seed_grey = smooth[deepest(a_mask)][0]
    allowed = area & (np.abs(smooth - seed_grey) <= tolerance) & ~canny(image, sigma=sigma)
    return keep_one(clean(seed_component(allowed, a_mask), open_r, close_r), bright)


def strategy_k(image, area, bright, a_mask, tolerance, window, tex_tol, open_r, close_r):
    """B + texture: grow over pixels close to the seed in grey (median 5) AND in local std."""
    if not a_mask.any():
        return a_mask
    smooth = cv2.medianBlur(image, 5).astype(float)
    std = local_std(image, window)
    seed = deepest(a_mask)
    allowed = area & (np.abs(smooth - smooth[seed][0]) <= tolerance) & (np.abs(std - std[seed][0]) <= tex_tol)
    return keep_one(clean(seed_component(allowed, a_mask), open_r, close_r), bright)


def strategy_g(image, area, bright, a_mask, sigma, open_r, close_r):
    """Edges: Canny edge map, then region filling - the edge-free pixels connected to A's deepest point,
    inside the area. Closed edges stop the fill at the tumour border."""
    if not a_mask.any():
        return a_mask
    free = area & ~canny(image, sigma=sigma)
    parts, _ = ndi.label(free)
    seed = parts[deepest(a_mask)][0]
    return keep_one(clean(parts == seed, open_r, close_r), bright) if seed else np.zeros_like(area)


def strategy_h(image, area, bright, a_mask, split_std, merge_diff, open_r, close_r):
    """Region splitting and merging. Split: cut the area's box into 4 while a block's grey spread (std, area
    pixels only) is above split_std, down to 2 x 2. Merge: from the block holding A's deepest point, add
    touching blocks whose mean is within merge_diff of the merged region's current mean."""
    if not a_mask.any():
        return a_mask
    f = image.astype(float)
    leaves, count = np.zeros(f.shape, np.int32), [0]

    def split(y0, y1, x0, x1):
        inside = area[y0:y1, x0:x1]
        if not inside.any():
            return
        if max(y1 - y0, x1 - x0) > 2 and f[y0:y1, x0:x1][inside].std() > split_std:
            ym, xm = (y0 + y1) // 2, (x0 + x1) // 2
            for a, b, c, d in ((y0, ym, x0, xm), (y0, ym, xm, x1), (ym, y1, x0, xm), (ym, y1, xm, x1)):
                if b > a and d > c:
                    split(a, b, c, d)
        else:
            count[0] += 1
            leaves[y0:y1, x0:x1][inside] = count[0]

    split(0, f.shape[0], 0, f.shape[1])
    sums = np.bincount(leaves.ravel(), f.ravel(), count[0] + 1)
    sizes = np.bincount(leaves.ravel(), minlength=count[0] + 1)
    pairs = np.concatenate([np.stack([leaves[:, :-1].ravel(), leaves[:, 1:].ravel()], 1),
                            np.stack([leaves[:-1].ravel(), leaves[1:].ravel()], 1)])
    pairs = np.unique(pairs[(pairs[:, 0] != pairs[:, 1]) & (pairs > 0).all(1)], axis=0)
    touching = {}
    for a, b in pairs:
        touching.setdefault(a, set()).add(b)
        touching.setdefault(b, set()).add(a)
    start = leaves[deepest(a_mask)][0]
    if not start:
        return np.zeros_like(area)
    region, queue, total, n = {start}, [start], sums[start], sizes[start]
    while queue:
        for nb in touching.get(queue.pop(0), ()):
            if nb not in region and abs(sums[nb] / sizes[nb] - total / n) <= merge_diff:
                region.add(nb)
                queue.append(nb)
                total, n = total + sums[nb], n + sizes[nb]
    return keep_one(clean(np.isin(leaves, list(region)), open_r, close_r), bright)


def strategy_l(image, area, bright, mu, phase, open_r, close_r, cache):
    """Chan-Vese (two-phase level set, skimage) on the area's box; then the darker or brighter phase in the area."""
    if area.sum() < 50:
        return np.zeros_like(area)
    ys, xs = np.nonzero(area)
    box = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    key = (id(image), id(area), mu)
    if key not in cache:
        from skimage.segmentation import chan_vese
        cache[key] = chan_vese(image[box] / 255.0, mu=mu, max_num_iter=100)
    full = np.zeros_like(area)
    full[box] = cache[key]
    inside, outside = full & area, ~full & area
    if not inside.any() or not outside.any():
        return np.zeros_like(area)
    darker = inside if image[inside].mean() < image[outside].mean() else outside
    pick = darker if phase == "dark" else (outside if darker is inside else inside)
    return keep_one(clean(pick, open_r, close_r), bright)


# ---------- Running one list of jobs on one slice ----------

def segment(d, job, a_cache):
    """job = (algorithm, settings, A settings for the seed/markers/zone or None)."""
    algo, p, a = job
    PICK["seed"] = None                                   # no seed left over from the previous job or slice
    if algo == "A":
        sm, zone, k, o, c = p
        return strategy_a(d["images"][sm], d["areas"][zone], d["bright"], k, o, c)
    a_sm, zone, a_k, a_o, a_c = a
    area = d["areas"][zone]
    if algo == "D":
        sm, b, off, o, c = p
        return strategy_d(d["images"][sm], d["local"][(sm, b)], area, d["bright"], off, o, c)
    if algo == "I":                                       # A + texture: A's own classes, F's texture settings
        sm, (w, side), o, c = p
        return strategy_i(d["images"][sm], area, d["bright"], a_k, w, side, o, c)
    if algo == "L":
        sm, (mu, phase), o, c = p
        return strategy_l(d["images"][sm], area, d["bright"], mu, phase, o, c, a_cache)
    if algo == "F":
        sm, w, side, o, c = p
        return strategy_f(d["images"][sm], area, d["bright"], w, side, o, c)
    if a not in a_cache:                                  # A's own seed always uses the real rule
        how, PICK["how"] = PICK["how"], "contact"
        a_cache[a] = strategy_a(d["images"][a_sm], area, d["bright"], a_k, a_o, a_c)
        PICK["how"] = how
    PICK["seed"] = deepest(a_cache[a]) if a_cache[a].any() else None
    sm, value, o, c = p
    fn = {"B": strategy_b, "C": strategy_c, "E": strategy_e, "G": strategy_g, "H": strategy_h, "J": strategy_j, "K": strategy_k}[algo]
    if algo in "HJK":                                    # two settings packed in one tuple
        return fn(d["images"][sm], area, d["bright"], a_cache[a], *value, o, c)
    return fn(d["images"][sm], area, d["bright"], a_cache[a], value, o, c)


def run_slice(args):
    d, jobs, how = args
    PICK.update(how=how, tumor=d["tumor"])
    a_cache = {}
    out = []
    for job in jobs:
        m = segment(d, job, a_cache)
        both = (m & d["tumor"]).sum()                    # full tumour size, so tumour outside the crop counts
        out.append((2 * both / (m.sum() + d["tumour_px"]), both / (m.sum() + d["tumour_px"] - both)))
    return out


def run(pool, data, jobs, how="contact"):
    """Dice and IoU array, shape (slices, jobs, 2)."""
    return np.array(pool.map(run_slice, [(d, jobs, how) for d in data]))


def first_best(jobs, scores):
    """Job with the highest mean training Dice; the first of equal maxima (milder) wins."""
    means = scores[:, :, 0].mean(axis=0)
    return jobs[int(np.argmax(means))], means


def grids(a_choice, smooth_list):
    m = list(product(OPEN_R, CLOSE_R))
    return {"B": [("B", (s, t, o, c), a_choice) for s, t, (o, c) in product(smooth_list, TOLERANCE, m)],
            "C": [("C", (s, r, o, c), a_choice) for s, r, (o, c) in product(smooth_list, RING, m)],
            "D": [("D", (s, b, f, o, c), a_choice) for s, b, f, (o, c) in product(smooth_list, BLOCK, OFFSET, m)],
            "E": [("E", (s, t, o, c), a_choice) for s, t, (o, c) in product(smooth_list, GROW_TOL, m)],
            "F": [("F", (s, w, side, o, c), a_choice) for s, w, side, (o, c) in product(smooth_list, WINDOW, SIDE, m)],
            "G": [("G", (s, g, o, c), a_choice) for s, g, (o, c) in product(smooth_list, SIGMA, m)],
            "H": [("H", (s, (t, md), o, c), a_choice)
                  for s, t, md, (o, c) in product(smooth_list, SPLIT_STD, MERGE_DIFF, m)],
            "I": [("I", (s, (w, side), o, c), a_choice) for s, w, side, (o, c) in product(smooth_list, WINDOW, SIDE, m)],
            "L": [("L", (s, (mu, ph), o, c), a_choice) for s, mu, ph, (o, c) in product(smooth_list, MU, PHASE, m)],
            "J": [("J", (s, (t, g), o, c), a_choice) for s, t, g, (o, c) in product(smooth_list, TOLERANCE, SIGMA, m)],
            "K": [("K", (s, (t, w, tt), o, c), a_choice)
                  for s, t, w, tt, (o, c) in product(smooth_list, TOLERANCE, WINDOW, TEX_TOL, m)]}


def load_set(name):
    if name == "current":                                   # dict(): npz files cannot go to worker processes
        return [dict(s) for s in phase1.load_slices()], [dict(s) for s in phase1.load_slices(test=True)]
    picked = pd.read_csv(OUT / ("new_image_set.csv" if name == "new" else f"new_image_set_{name}.csv"))
    picked = picked[~picked["case"].isin(EXCLUDE)]
    load = lambda split: [dict(np.load(CACHE / f"case_{r.case:05d}_z{r.z:03d}.npz"))
                          for r in picked[picked["split"] == split].itertuples()]
    return load("train"), load("test")


def describe(job):
    algo, p, a = job
    keys = {"A": "smooth zone classes open close", "B": "smooth tolerance open close",
            "C": "smooth ring open close", "D": "smooth block offset open close", "E": "smooth tolerance open close",
            "F": "smooth window side open close", "G": "smooth sigma open close",
            "H": "smooth split_std,merge_diff open close", "I": "smooth window,side open close",
            "J": "smooth tolerance,sigma open close", "K": "smooth tolerance,window,tex_tol open close",
            "L": "smooth mu,phase open close"}
    text = ", ".join(f"{k}={v}" for k, v in zip(keys[algo].split(), p))
    return text + ("" if a is None else f" | seed/zone from A({a[0]}, {a[1]}, {a[2]}, {a[3]}, {a[4]})")


def stats(scores):
    d, i = scores[:, 0], scores[:, 1]
    return {"mean Dice": d.mean(), "median Dice": np.median(d), "mean IoU": i.mean(),
            ">=0.75": f"{(d >= 0.75).sum()}/{len(d)}"}


def diagnostic(pool, set_name, chosen, train, test, train_final, test_final):
    """Same chosen settings, only the last 'keep one blob' step changed (see PICK). Mean Dice per rule."""
    final = list(chosen.values())
    rows = {"kept by kidney contact (the method)": (train_final, test_final)}
    for how, name in (("nearest", "blob nearest A's seed"), ("largest", "largest blob"),
                      ("best", "best blob [uses ground truth: upper limit]")):
        rows[name] = (run(pool, train, final, how), run(pool, test, final, how))
    table = pd.DataFrame({f"{algo} {split}": {name: sc[i][:, k, 0].mean() for name, sc in rows.items()}
                          for k, (_, algo) in enumerate(chosen) for i, split in enumerate(("train", "test"))})
    table.to_csv(OUT / f"blob_diagnostic_{set_name}.csv")
    print(table.round(3).to_string())


def montage(set_name, chosen, train_final, test):
    """Every 3rd test slice (fixed rule), for the method with the best mean TRAINING Dice."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = int(np.argmax(train_final[:, :, 0].mean(axis=0)))
    (level, algo), job = list(chosen.items())[k]
    picks = list(range(0, len(test), 3))
    fig, axes = plt.subplots(1, len(picks), figsize=(3.2 * len(picks), 3.6))
    PICK["how"] = "contact"
    for ax, i in zip(np.atleast_1d(axes), picks):
        d = test[i]
        m = segment(d, job, {})
        score = 2 * (m & d["tumor"]).sum() / (m.sum() + d["tumour_px"])
        ax.imshow(d["images"]["none"], cmap="gray", vmin=0, vmax=255)
        for mask, colour in ((d["areas"][job[2][1] if job[2] else job[1][1]], "yellow"), (d["tumor"], "lime"), (m, "red")):
            if mask.any():
                ax.contour(mask, levels=[0.5], colors=colour, linewidths=1)
        ax.set_title(f"case {d['case']} z{d['z']}  Dice {score:.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle(f"{set_name} set, test slices, method {algo}: ours red, doctors' tumour green, search area yellow")
    fig.tight_layout()
    fig.savefig(OUT / f"montage_test_{set_name}.png", dpi=110)


def main():
    self_check()
    OUT.mkdir(exist_ok=True)
    summary, per_slice = [], []
    with Pool(12) as pool:
        for set_name in [a for a in sys.argv[1:] if "=" not in a and a not in FLAGS] or ["current"]:   # "new" only if the current set fails (user's order)
            train_raw, test_raw = load_set(set_name)
            train = pool.map(prepare, train_raw)
            print(f"[{set_name}] {len(train)} training slices prepared", flush=True)
            smooths = sorted({s for _, lst in LEVELS for s in lst}, key=SMOOTH.index)
            a_jobs = [("A", p, None) for p in product(smooths, ["doctors"] if DOCTORS else AREAS,
                                                          CLASSES, OPEN_R, CLOSE_R)]
            a_scores = run(pool, train, a_jobs)
            chosen, other = {}, {}
            for level, smooth_list in LEVELS:
                keep = [k for k, j in enumerate(a_jobs) if j[1][0] in smooth_list]
                chosen[(level, "A")], _ = first_best([a_jobs[k] for k in keep], a_scores[:, keep])
                for algo, jobs in grids(chosen[(level, "A")][1], smooth_list).items():
                    if ONLY and algo not in ONLY:                   # e.g. only=H: run a late-added method alone
                        continue
                    other[(level, algo)] = jobs
            flat = sum(other.values(), [])                          # one pass, so the data is sent once
            scores, start = run(pool, train, flat), 0
            for key, jobs in other.items():
                chosen[key], _ = first_best(jobs, scores[:, start:start + len(jobs)])
                start += len(jobs)
            print(f"[{set_name}] settings chosen", flush=True)
            final = list(chosen.values())
            train_final = run(pool, train, final)
            test = pool.map(prepare, test_raw)                      # test patients: once, chosen settings only
            test_final = run(pool, test, final)
            for k, ((level, algo), job) in enumerate(chosen.items()):
                summary.append({"image set": set_name, "smoothing": level, "algorithm": algo,
                                **{f"train {m}": v for m, v in stats(train_final[:, k]).items()},
                                **{f"test {m}": v for m, v in stats(test_final[:, k]).items()},
                                "settings (chosen on training)": describe(job)})
                for split, data, sc in (("train", train, train_final), ("test", test, test_final)):
                    per_slice += [{"image set": set_name, "smoothing": level, "algorithm": algo, "split": split,
                                   "case": d["case"], "z": d["z"], "dice": sc[i, k, 0], "iou": sc[i, k, 1]}
                                  for i, d in enumerate(data)]
            if set_name != "current" and not DOCTORS:            # keep the files of the real-area run
                diagnostic(pool, set_name, chosen, train, test, train_final, test_final)
                montage(set_name, chosen, train_final, test)
    tag = "".join(f"_{a}" for a in sys.argv[1:] if a not in ("current",)).replace("only=", "").replace("=", "")
    table = pd.DataFrame(summary)
    table.to_csv(OUT / f"summary{tag}.csv", index=False)
    pd.DataFrame(per_slice).to_csv(OUT / f"per_slice{tag}.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        print(table.to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
