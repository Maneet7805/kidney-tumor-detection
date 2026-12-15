"""Diagnosis: does the Phase 1 normalisation squeeze kidney and tumour into too few grey levels?

Run from the project root:  python extra/phase2_greylevels.py
Current 72 slices. Kidney and tumour masks are used only to MEASURE here (a diagnosis, not a method).
Per slice: distinct grey levels inside kidney+tumour (raw scan values vs the 8-bit picture), and the
tumour / healthy-kidney mean and spread on the Phase 1 picture. Plus a montage of 6 training slices
(every 8th, a fixed rule) with the doctors' tumour and the results of B and K (settings chosen in trial 2).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase2_trial2 as t  # noqa: E402

OUT = HERE / "phase2_trial2_results"
A = ("none", "tight", 3, 2, 2)                                   # chosen in trial 2 (no extra smoothing)
JOBS = {"B": ("B", ("none", 10, 3, 4), A), "K": ("K", ("none", (40, 5, 12), 2, 2), A)}


def main():
    rows = []
    for split, slices in (("train", t.phase1.load_slices()), ("test", t.phase1.load_slices(test=True))):
        for s in slices:
            kidney, tumor = s["kidney"].astype(bool), s["tumor"].astype(bool)
            healthy = kidney & ~tumor
            grey = t.phase1.to_grey(s["raw"])
            pic = t.phase1.anisotropic(grey)
            rows.append({"split": split, "case": int(s["case"]), "z": int(s["z"]),
                         "raw levels in kidney": len(np.unique(s["raw"][kidney])),
                         "grey levels in kidney": len(np.unique(grey[kidney])),
                         "grey range in kidney": int(np.ptp(grey[kidney])),
                         "tumour mean": pic[tumor].mean(), "tumour std": pic[tumor].std(),
                         "healthy mean": pic[healthy].mean() if healthy.any() else np.nan,
                         "healthy std": pic[healthy].std() if healthy.any() else np.nan})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "greylevels_current_12.csv", index=False)
    print(table.drop(columns=["case", "z", "split"]).describe().round(1).to_string())
    print(table.groupby("case")[["grey levels in kidney", "grey range in kidney", "tumour mean", "healthy mean",
                                 "healthy std"]].median().round(1).to_string())

    train = t.phase1.load_slices()
    picks = list(range(0, len(train), 8))
    fig, axes = plt.subplots(3, len(picks), figsize=(3.2 * len(picks), 9.6))
    for col, i in enumerate(picks):
        d = t.prepare(dict(train[i]))
        masks = {"doctors' tumour (green)": d["tumor"]}
        for name, job in JOBS.items():
            masks[name] = t.segment(d, job, {})
        for row, (name, colour) in enumerate((("image", None), ("B", "red"), ("K", "red"))):
            ax = axes[row, col]
            ax.imshow(d["images"]["none"], cmap="gray", vmin=0, vmax=255)
            ax.contour(d["areas"]["tight"], levels=[0.5], colors="yellow", linewidths=0.6)
            ax.contour(d["tumor"], levels=[0.5], colors="lime", linewidths=1)
            title = f"case {d['case']} z{d['z']}"
            if colour and masks[name].any():
                ax.contour(masks[name], levels=[0.5], colors=colour, linewidths=1)
            if colour:
                m = masks[name]
                title = f"{name}: Dice {2 * (m & d['tumor']).sum() / (m.sum() + d['tumour_px']):.2f}"
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    fig.suptitle("Training slices: Phase 1 picture; doctors' tumour green, search area yellow, B / K red")
    fig.tight_layout()
    fig.savefig(OUT / "montage_train_current_B_K.png", dpi=110)


if __name__ == "__main__":
    main()
