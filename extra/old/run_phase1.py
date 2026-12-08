"""HU-free Phase 1 only: six algorithms, PSNR/CNR tables, settings sweep, figures. Writes results/phase1_*.

  python run_phase1.py            # table + figures with the current defaults
  python run_phase1.py --sweep    # also the settings sweep (a few minutes)

Metrics (ground truth is used only to place the regions, never as an input to an algorithm):
  psnr  vs the original grey image, body pixels only (higher = changed less)
  cnr   |mean tumor - mean healthy kidney| / std of healthy kidney (higher = tumor stands out)
  edge  Sobel gradient on the tumor border relative to the original (1 = border as sharp as before)
"""
import glob
import itertools
import os
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

import preprocess

SLICE_DIR, OUT = "data/slices", "results"


def load():
    slices = [dict(np.load(p)) for p in sorted(glob.glob(f"{SLICE_DIR}/*.npz"))]
    bases = [preprocess.to_grey(d["hu"]) for d in slices]  # "hu" is only the stored raw array; its own range is used
    return slices, bases


def measure(slices, bases, outputs):
    """Per-slice psnr, cnr, edge for one set of outputs (list of images)."""
    rows = []
    for d, base, img in zip(slices, bases, outputs):
        tumor = d["tumor"]
        healthy = d["kidney"] & ~ndi.binary_dilation(tumor, iterations=3)
        border = ndi.binary_dilation(tumor, iterations=2) & ~ndi.binary_erosion(tumor, iterations=2)
        grad = lambda im: np.hypot(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))[border].mean()
        ok = tumor.sum() >= 100 and healthy.sum() >= 100  # tiny tumors give an unreliable CNR
        rows.append({"case": int(d["case"]), "psnr": preprocess.psnr(base[base > 0], img[base > 0]),
                     "cnr": preprocess.cnr(img, tumor, healthy) if ok else np.nan,
                     "edge": grad(img) / grad(base) if ok else np.nan})
    return pd.DataFrame(rows).replace(np.inf, np.nan)


def six_table(slices, bases, outs):
    """Final table: the six algorithms (+ the unfiltered image for reference), averaged over all slices."""
    parts = {"original": measure(slices, bases, bases)}
    for name in outs[0]:
        parts[name] = measure(slices, bases, [o[name] for o in outs])
    mean = pd.DataFrame({k: v.drop(columns="case").mean() for k, v in parts.items()}).T.round(3)
    ranked = mean.drop("original")
    mean["rank_mean"] = ranked[["psnr", "cnr"]].rank().mean(axis=1)
    mean.loc["original", "psnr"] = np.nan
    mean.to_csv(f"{OUT}/phase1_table.csv")
    per_case = pd.concat({k: v.groupby("case").mean() for k, v in parts.items()}, names=["algorithm"]).round(3)
    per_case.to_csv(f"{OUT}/phase1_per_case.csv")
    return mean, preprocess.select_best(ranked)


SWEEPS = {  # algorithm -> (function(base, **kw), parameter grid)
    "anisotropic": (lambda b, **k: preprocess.anisotropic_diffusion(b, **k), {"kappa": [10, 20, 30, 40], "iterations": [5, 10, 20]}),
    "gaussian": (lambda b, **k: cv2.GaussianBlur(b, (0, 0), k["sigma"]), {"sigma": [0.5, 1, 1.5, 2, 3]}),
    "clahe": (lambda b, **k: cv2.createCLAHE(clipLimit=k["clip"], tileGridSize=(k["tiles"],) * 2).apply(b),
              {"clip": [1, 2, 3, 4], "tiles": [4, 8, 16]}),
    "butterworth": (lambda b, **k: preprocess.butterworth_lowpass(b, **k), {"cutoff": [30, 60, 90, 120], "order": [1, 2, 3]}),
    "homomorphic": (lambda b, **k: preprocess.homomorphic_filter(b, **k),
                    {"gamma_low": [0.3, 0.5, 0.7], "gamma_high": [1.5, 2.0, 3.0], "cutoff": [6, 15, 30]}),
}


def sweep(slices, bases):
    rows = []
    for algo, (fn, grid) in SWEEPS.items():
        for values in itertools.product(*grid.values()):
            kw = dict(zip(grid, values))
            m = measure(slices, bases, [fn(b, **kw) for b in bases]).drop(columns="case").mean()
            rows.append({"algorithm": algo, **kw, **m.to_dict()})
            print(rows[-1], flush=True)
    table = pd.DataFrame(rows).round(3)
    table["rank_mean"] = table.groupby("algorithm")[["psnr", "cnr"]].rank().mean(axis=1)
    table.to_csv(f"{OUT}/phase1_sweep.csv", index=False)
    return table


def save_six(slices, bases, outs):
    k = int(np.argmax([d["tumor"].sum() for d in slices]))
    panels = {"original (grey)": bases[k], **outs[k], "log spectrum (original)": preprocess.log_spectrum(bases[k])}
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (name, img) in zip(axes.ravel(), panels.items()):
        ax.imshow(img, cmap="gray"); ax.set_title(name); ax.axis("off")
    fig.savefig(f"{OUT}/phase1_six_algorithms.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def save_histograms(slices, bases, outs):
    k = int(np.argmax([d["tumor"].sum() for d in slices]))
    panels = {"original": bases[k], "HE": outs[k]["he"], "CLAHE": outs[k]["clahe"]}
    fig, axes = plt.subplots(3, 3, figsize=(13, 10))
    for col, (name, img) in enumerate(panels.items()):
        counts = np.bincount(img[bases[k] > 0].ravel(), minlength=256)  # body pixels only
        axes[0, col].imshow(img, cmap="gray"); axes[0, col].set_title(name); axes[0, col].axis("off")
        axes[1, col].bar(range(256), counts, width=1.0); axes[1, col].set_ylabel("histogram (body pixels)")
        axes[2, col].plot(np.cumsum(counts) / counts.sum()); axes[2, col].set_ylabel("cumulative histogram")
        for row in (1, 2):
            axes[row, col].set_xlabel("grey level"); axes[row, col].set_xlim(-1, 256); axes[row, col].grid(alpha=0.3)
    fig.savefig(f"{OUT}/phase1_histograms.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def save_spectra(slices, bases, outs):
    k = int(np.argmax([d["tumor"].sum() for d in slices]))
    panels = {"original": bases[k], "after Butterworth low-pass": outs[k]["butterworth"], "after homomorphic": outs[k]["homomorphic"]}
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for col, (name, img) in enumerate(panels.items()):
        axes[0, col].imshow(img, cmap="gray"); axes[0, col].set_title(name); axes[0, col].axis("off")
        axes[1, col].imshow(preprocess.log_spectrum(img), cmap="gray"); axes[1, col].set_title("log-magnitude spectrum"); axes[1, col].axis("off")
    fig.savefig(f"{OUT}/phase1_spectra.png", dpi=110, bbox_inches="tight"); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    slices, bases = load()
    outs = [preprocess.enhance_six(b) for b in bases]
    table, best = six_table(slices, bases, outs)
    print(table.to_string()); print("best:", best)
    save_six(slices, bases, outs); save_histograms(slices, bases, outs); save_spectra(slices, bases, outs)
    if "--sweep" in sys.argv:
        sweep(slices, bases)


if __name__ == "__main__":
    main()
