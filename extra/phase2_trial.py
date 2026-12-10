"""Phase 2 TRIAL: tumour segmentation without ground truth as input, and an honest Dice score.

Run from the project root:  python extra/phase2_trial.py
Per slice: Phase 1 picture -> anisotropic diffusion -> our own kidney search area ->
Strategy A (Multi-Otsu, threshold) or Strategy B (seeded region growing, region) -> morphology.
Settings are chosen on the 48 training slices only; the 24 test slices are scored once, at the end.
The doctors' masks are used only to score (and in one clearly labelled diagnostic).
"""
import sys
from itertools import product
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu
from skimage.measure import label
from skimage.morphology import disk
from skimage.segmentation import flood

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "submission"))
sys.path.insert(0, str(HERE / "old"))
import phase1  # noqa: E402
from segment import find_spine  # noqa: E402  (works on 47 of 48 training slices)

OUT = HERE / "phase2_trial_results"

# Value lists, written BEFORE any result was seen, each ordered mild/small -> strong/large,
# so an exact tie in mean training Dice goes to the earlier (milder) value.
AREAS = ["tight", "wide"]          # search zone around the spine (see ZONES)
CLASSES = [2, 3, 4]                # Multi-Otsu classes inside the search area
OPEN_R = [1, 2, 3]                 # opening disk radius: removes specks and thin bridges
CLOSE_R = [2, 4]                   # closing disk radius: fills small gaps in the tumour
TOLERANCE = [10, 20, 30, 40]       # region growing: grey levels a pixel may differ from the seed

# Zone in body units relative to the spine: (row from, row to) x height, (|dx| from, |dx| to) x width.
# wide = the earlier 90%-coverage zone; tight = training tumour-centre range (-0.26..+0.18, 0.09..0.33) + a small margin.
ZONES = {"tight": ((-0.30, 0.22), (0.06, 0.38)), "wide": ((-0.35, 0.25), (0.05, 0.45))}
TYPICAL = (-0.10, 0.21)            # median tumour centre on training slices (rows, |dx|), in body units
KIDNEY_PCT = 80                    # healthy enhanced kidney sits at the body's 85-95th percentile on training slices


# ---------- Scores ----------

def dice(pred, truth):
    """2|A and B| / (|A| + |B|). Two empty masks count as perfect."""
    total = pred.sum() + truth.sum()
    return 1.0 if total == 0 else 2 * (pred & truth).sum() / total


def iou(pred, truth):
    """|A and B| / |A or B|."""
    union = (pred | truth).sum()
    return 1.0 if union == 0 else (pred & truth).sum() / union


def self_check():
    a = np.zeros((4, 4), bool); a[:2] = True          # 8 pixels
    b = np.zeros((4, 4), bool); b[1:3] = True         # 8 pixels, 4 shared
    assert dice(a, b) == 0.5 and iou(a, b) == 4 / 12
    assert dice(a, a) == 1 and iou(a, ~a) == 0 and dice(~a & a, ~a & a) == 1


# ---------- Step 2: our own kidney search area (no ground truth) ----------

def search_area(grey, zone):
    """Soft tissue (not fat, not bone) in a zone beside the spine; on each side keep the blob nearest
    the typical tumour spot. Both sides are kept: we cannot tell from one slice which kidney is ill."""
    spine = find_spine(grey)
    if spine is None:
        return np.zeros(grey.shape, bool)
    sy, sx, (y0, y1, x0, x1) = spine
    h, w = y1 - y0, x1 - x0
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.5)
    inside = ndi.binary_erosion(grey > 0, iterations=6)                   # skip skin and the body edge
    fat_cut = threshold_multiotsu(smooth[inside], classes=3)[0]           # fat / soft tissue / bright
    tissue = (smooth > fat_cut) & (smooth < np.percentile(smooth[inside], 97)) & inside  # 97th+ = bone, contrast
    (r0, r1), (d0, d1) = ZONES[zone]
    yy, xx = np.mgrid[:grey.shape[0], :grey.shape[1]]
    in_zone = (yy > sy + r0 * h) & (yy < sy + r1 * h) & (abs(xx - sx) > d0 * w) & (abs(xx - sx) < d1 * w)
    blobs = label(ndi.binary_opening(tissue & in_zone, iterations=5))   # 5: cuts thin links to liver/bowel
    area = np.zeros(grey.shape, bool)
    for side in (-1, 1):
        ty, tx = sy + TYPICAL[0] * h, sx + side * TYPICAL[1] * w
        best = None
        for b in range(1, blobs.max() + 1):
            rows, cols = np.nonzero(blobs == b)
            if len(rows) < 200 or side * (cols.mean() - sx) <= 0:        # < 200 px: specks, not a kidney
                continue
            distance = np.hypot(rows - ty, cols - tx).min()
            if best is None or distance < best[0]:
                best = (distance, b)
        if best:
            area |= blobs == best[1]
    return area


# ---------- Shared morphology and component choice ----------

def clean(mask, open_r, close_r):
    """Opening (remove specks), closing (join gaps), fill holes."""
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, disk(open_r))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disk(close_r))
    return ndi.binary_fill_holes(mask)


def keep_one(mask, kidney_bright):
    """Keep the component with the longest border against bright (enhanced kidney) tissue.
    Reason: a renal tumour grows out of the kidney, so it touches enhanced kidney; dark muscle
    or bowel in the search area mostly does not. Counting ring pixels (not a fraction) favours
    a big tumour over a small dark medulla spot that is also ringed by cortex."""
    parts = label(mask)
    if parts.max() == 0:
        return mask
    contact = [(ndi.binary_dilation(parts == p, iterations=3) & ~(parts == p) & kidney_bright).sum()
               for p in range(1, parts.max() + 1)]
    return parts == int(np.argmax(contact)) + 1


# ---------- Step 3 and 4: the two strategies ----------

def strategy_a(image, area, kidney_bright, classes, open_r, close_r):
    """Multi-Otsu inside the area; the DARKEST class is the tumour candidate (darker than kidney on 25 of
    45 training slices, about the same on 19, brighter on 1)."""
    if area.sum() < 50:
        return np.zeros_like(area)
    cut = threshold_multiotsu(image[area], classes=classes)[0]
    return keep_one(clean(area & (image < cut), open_r, close_r), kidney_bright)


def strategy_b(image, area, kidney_bright, seed_mask, tolerance, open_r, close_r):
    """Seeded region growing. Seed = the pixel of Strategy A's component farthest from its border
    (its 'deepest' point, so the seed is tumour, not edge). Grows over 4-neighbours whose grey is within
    `tolerance` of the seed, inside the search area. Reason: A finds WHERE, growing decides HOW FAR
    by connectivity instead of one global cut."""
    if not seed_mask.any():
        return seed_mask
    seed = np.unravel_index(np.argmax(ndi.distance_transform_edt(seed_mask)), seed_mask.shape)
    smooth = cv2.medianBlur(image, 5)                     # one noisy pixel must not stop the growth
    grown = flood(smooth, seed, tolerance=tolerance, connectivity=1) & area
    return keep_one(clean(grown, open_r, close_r), kidney_bright)


# ---------- Running ----------

def prepare(slices):
    """Per slice: enhanced picture (Phase 1 winner), bright-kidney mask, and both search areas."""
    out = []
    for s in slices:
        grey = phase1.to_grey(s["raw"])
        image = phase1.anisotropic(grey)
        body = grey > 0
        out.append({"s": s, "image": image,
                    "bright": image > np.percentile(image[body], KIDNEY_PCT),
                    "area": {z: search_area(grey, z) for z in AREAS}})
    return out


def mean_dice_a(data, area_name, classes, open_r, close_r):
    """Mean training Dice of Strategy A for one combination of settings."""
    return np.mean([dice(strategy_a(d["image"], d["area"][area_name], d["bright"], classes, open_r, close_r),
                         d["s"]["tumor"]) for d in data])


def choose(data):
    """A: best (area, classes, open, close) by mean training Dice. B: then best (tolerance, open, close),
    with the seed from the chosen A. First best wins, and lists are ordered mild -> strong."""
    a_rows = [dict(area=z, classes=k, open_r=o, close_r=c, dice=mean_dice_a(data, z, k, o, c))
              for z, k, o, c in product(AREAS, CLASSES, OPEN_R, CLOSE_R)]
    a_table = pd.DataFrame(a_rows)
    best_a = a_table.loc[a_table["dice"].idxmax()]          # idxmax returns the first of equal maxima
    b_rows = []
    for t, o, c in product(TOLERANCE, OPEN_R, CLOSE_R):
        rows = []
        for d in data:
            area = d["area"][best_a["area"]]
            seed = strategy_a(d["image"], area, d["bright"], best_a["classes"], best_a["open_r"], best_a["close_r"])
            rows.append(dice(strategy_b(d["image"], area, d["bright"], seed, t, o, c), d["s"]["tumor"]))
        b_rows.append(dict(tolerance=t, open_r=o, close_r=c, dice=np.mean(rows)))
    b_table = pd.DataFrame(b_rows)
    return a_table, best_a, b_table, b_table.loc[b_table["dice"].idxmax()]


def evaluate(data, best_a, best_b, region="ours"):
    """Both strategies with the chosen settings (B's seed from A with A's own settings)."""
    rows = []
    for d in data:
        s = d["s"]
        area = d["area"][best_a["area"]] if region == "ours" else s["kidney"]
        a = strategy_a(d["image"], area, d["bright"], best_a["classes"], best_a["open_r"], best_a["close_r"])
        b = strategy_b(d["image"], area, d["bright"], a, best_b["tolerance"], best_b["open_r"], best_b["close_r"])
        t = s["tumor"]
        rows.append({"case": int(s["case"]), "z": int(s["z"]), "tumour_px": int(t.sum()), "area_px": int(area.sum()),
                     "area_covers_tumour": (area & t).sum() / t.sum(),
                     "dice_A": dice(a, t), "iou_A": iou(a, t), "dice_B": dice(b, t), "iou_B": iou(b, t),
                     "_a": a, "_b": b, "_area": area})
    return pd.DataFrame(rows)


def summary(table, label_):
    out = {}
    for m in "AB":
        out[f"{label_} {m}"] = {"mean Dice": table[f"dice_{m}"].mean(), "median Dice": table[f"dice_{m}"].median(),
                                "mean IoU": table[f"iou_{m}"].mean(), "median IoU": table[f"iou_{m}"].median(),
                                "slices >= 0.75": f"{(table[f'dice_{m}'] >= 0.75).sum()}/{len(table)}"}
    return out


def montage(data, table, path):
    """Every 4th test slice (a fixed rule, not picked by score): A and B, ours red, doctors' green."""
    picks = list(range(0, len(data), 4))
    fig, axes = plt.subplots(2, len(picks), figsize=(3.2 * len(picks), 6.6))
    for col, i in enumerate(picks):
        d, row = data[i], table.iloc[i]
        ys, xs = np.nonzero(row["_area"] | d["s"]["tumor"])
        crop = np.s_[max(ys.min() - 30, 0):ys.max() + 30, max(xs.min() - 30, 0):xs.max() + 30] if len(ys) else np.s_[:, :]
        for r, m in enumerate("AB"):
            ax = axes[r, col]
            ax.imshow(d["image"][crop], cmap="gray", vmin=0, vmax=255)
            ax.contour(row["_area"][crop], levels=[0.5], colors="yellow", linewidths=0.6)
            ax.contour(d["s"]["tumor"][crop], levels=[0.5], colors="lime", linewidths=1.2)
            ax.contour(row[f"_{m.lower()}"][crop], levels=[0.5], colors="red", linewidths=1.2)
            ax.set_title(f"case {row['case']} z{row['z']}  {m}: Dice {row[f'dice_{m}']:.2f}", fontsize=8)
            ax.axis("off")
    fig.suptitle("Test slices: ours red, doctors' tumour green, our search area yellow")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def main():
    self_check()
    OUT.mkdir(exist_ok=True)
    train = prepare(phase1.load_slices())
    a_table, best_a, b_table, best_b = choose(train)
    a_table.to_csv(OUT / "settings_A_training.csv", index=False)
    b_table.to_csv(OUT / "settings_B_training.csv", index=False)
    print("Chosen on training: A", best_a.to_dict(), "| B", best_b.to_dict())

    test = prepare(phase1.load_slices(test=True))          # used once, only to report
    results = {"training": evaluate(train, best_a, best_b), "test": evaluate(test, best_a, best_b),
               "training [diag: doctors' kidney]": evaluate(train, best_a, best_b, "doctors"),
               "test [diag: doctors' kidney]": evaluate(test, best_a, best_b, "doctors")}
    table = {}
    for name, r in results.items():
        table.update(summary(r, name))
    print(pd.DataFrame(table).T.to_string(float_format=lambda v: f"{v:.3f}"))
    for name in ("training", "test"):
        c = results[name]["area_covers_tumour"]
        print(f"Search area ({name}): covers mean {c.mean():.2f} of the tumour, >= 90% on {(c >= 0.9).sum()}/{len(c)} "
              f"slices, median size {results[name]['area_px'].median():.0f} px")

    per_slice = pd.concat([r.drop(columns=["_a", "_b", "_area"]).assign(split=n) for n, r in results.items()])
    per_slice.to_csv(OUT / "per_slice.csv", index=False)
    pd.DataFrame(table).T.to_csv(OUT / "summary.csv")
    montage(test, results["test"], OUT / "montage_test.png")
    print("Saved in", OUT)


if __name__ == "__main__":
    main()
