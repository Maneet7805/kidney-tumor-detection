"""HU-free Phase 1 + Phase 2 for Tumor A. Writes results/phase12_*.csv/png/json.

Phase 1: six algorithms run independently on the original grey image, PSNR + CNR averaged over all
         slices, best one picked by mean rank.
Phase 2: automatic kidney region (no ground truth) -> Multi-Otsu and seeded region growing on the
         best enhanced image -> morphology -> Dice / IoU. Ground truth is only used to score and to draw.
Run: python run_phase12.py
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import preprocess
import segment

SLICE_DIR, OUT = "data/slices", "results"
METHODS = ["otsu", "region_growing"]
MIN_SCORE = 0.75  # lecturer's minimum Dice or IoU


def phase1(slices, bases, outputs):
    """Mean PSNR (vs the original grey image, body pixels) and CNR (tumor vs healthy kidney) per algorithm."""
    rows = []
    for d, base, outs in zip(slices, bases, outputs):
        body = base > 0
        healthy = d["kidney"] & ~ndi.binary_dilation(d["tumor"], iterations=3)
        for name, img in {"original": base, **outs}.items():
            ok = d["tumor"].sum() >= 100 and healthy.sum() >= 100
            rows.append({"algorithm": name,
                         "psnr": np.nan if name == "original" else preprocess.psnr(base[body], img[body]),
                         "cnr": preprocess.cnr(img, d["tumor"], healthy) if ok else np.nan})
    table = pd.DataFrame(rows).groupby("algorithm").mean().round(3)
    best = preprocess.select_best(table.drop("original"))
    table["rank_mean"] = table.drop("original")[["psnr", "cnr"]].rank().mean(axis=1)
    table.to_csv(f"{OUT}/phase12_phase1_table.csv")
    return table, best


def phase2(slices, bases, enhanced):
    rows = []
    for d, base, enh in zip(slices, bases, enhanced):
        region = segment.find_kidney_region(base)
        t = d["tumor"]
        for m in METHODS:
            pred = segment.segment_tumor(enh, region, m) if region.sum() >= segment.MIN_TUMOR_PIXELS else np.zeros_like(t)
            rows.append({"case": int(d["case"]), "z": int(d["z"]), "method": m, "tumor_px": int(t.sum()),
                         "region_covers_tumor": (region & t).sum() / t.sum(),
                         "dice": segment.dice(pred, t), "iou": segment.iou(pred, t)})
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/phase12_phase2_per_slice.csv", index=False)
    return table


def boundary(ax, mask, color):
    """Thin, slightly transparent contour."""
    ax.contour(mask.astype(float), [0.5], colors=color, linewidths=0.9, alpha=0.75)


def save_six(slices, bases, outputs):
    k = int(np.argmax([d["tumor"].sum() for d in slices]))
    panels = {"original (grey)": bases[k], **outputs[k]}
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (name, img) in zip(axes.ravel(), panels.items()):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255); ax.set_title(name); ax.axis("off")
    axes.ravel()[-1].imshow(preprocess.log_spectrum(bases[k]), cmap="gray"); axes.ravel()[-1].set_title("log spectrum"); axes.ravel()[-1].axis("off")
    fig.savefig(f"{OUT}/phase12_six_algorithms.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def save_overlays(slices, bases, enhanced, table, method):
    sub = table[table.method == method].reset_index(drop=True)
    order = np.argsort(sub.dice.values)
    pick = list(order[::-1][:4]) + list(order[:4])  # 4 best, 4 worst
    fig, axes = plt.subplots(2, 4, figsize=(15, 8))
    for ax, i in zip(axes.ravel(), pick):
        d, base = slices[i], bases[i]
        pred = segment.segment_tumor(enhanced[i], segment.find_kidney_region(base), method)
        ax.imshow(base, cmap="gray", vmin=0, vmax=255)
        boundary(ax, d["tumor"], "lime"); boundary(ax, pred, "red")
        ys, xs = np.where(d["kidney"])
        ax.set_xlim(xs.min() - 40, xs.max() + 40); ax.set_ylim(ys.max() + 40, ys.min() - 40)
        ax.set_title(f"case {int(d['case'])} z{int(d['z'])}  Dice {sub.dice[i]:.2f}"); ax.axis("off")
    fig.suptitle("Top row: best 4, bottom row: worst 4. Red = result, green = ground truth")
    fig.savefig(f"{OUT}/phase12_overlays_{method}.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    slices = [dict(np.load(p)) for p in sorted(glob.glob(f"{SLICE_DIR}/*.npz"))]
    bases = [preprocess.to_grey(d["hu"]) for d in slices]  # "hu" is just the stored raw array; only its own range is used
    outputs = [preprocess.enhance_six(b) for b in bases]
    print(f"{len(slices)} slices, {len({int(d['case']) for d in slices})} cases")

    t1, best = phase1(slices, bases, outputs)
    print(t1.to_string()); print("best Phase 1 algorithm:", best)
    enhanced = [o[best] for o in outputs]

    t2 = phase2(slices, bases, enhanced)
    per_case = t2.groupby(["method", "case"])[["dice", "iou"]].mean().round(3)
    per_case.to_csv(f"{OUT}/phase12_phase2_per_case.csv")
    summary = {"best_phase1": best, "n_slices": len(slices)}
    for m in METHODS:
        s = t2[t2.method == m]
        summary[m] = {"mean_dice": s.dice.mean(), "mean_iou": s.iou.mean(), "median_dice": s.dice.median(),
                      "slices_dice_ge_75": int((s.dice >= MIN_SCORE).sum()), "slices_iou_ge_75": int((s.iou >= MIN_SCORE).sum()),
                      "region_covers_tumor_mean": s.region_covers_tumor.mean(),
                      "dice_by_tumor_size": s.groupby(pd.qcut(s.tumor_px, 3, labels=["small", "medium", "large"]), observed=True).dice.mean().to_dict()}
    print(json.dumps(summary, indent=2, default=float))
    print(per_case.unstack(0).round(2).to_string())
    json.dump(summary, open(f"{OUT}/phase12_summary.json", "w"), indent=2, default=float)

    save_six(slices, bases, outputs)
    best_method = max(METHODS, key=lambda m: summary[m]["mean_dice"])
    save_overlays(slices, bases, enhanced, t2, best_method)


if __name__ == "__main__":
    main()
