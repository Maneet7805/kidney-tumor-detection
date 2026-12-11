"""Picture sheets of every TRAINING slice with Dice < 0.75 for round 8's B+Canny (test patients are not loaded).

Run from the project root, after phase2_trial3_errors.py r8:  python extra/phase2_trial3_failure_sheets.py
Per slice, cropped around our search area (ROI): (1) Phase 1 picture; (2) ROI outline, yellow;
(3) our mask red, doctors' tumour green, doctors' kidney blue; (4) Canny edges (sigma 1, as B+Canny uses).
Ground truth is drawn for diagnosis only.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_trial2 as t2  # noqa: E402
import phase2_trial3 as t3  # noqa: E402
A = t3.R5_A[1]                                                   # round 5 search area and A

JOB = ("P", (("J", ("none", (10, 1), 1, 4), A), 5, 3), A)       # round 8's B+Canny
PER_SHEET, PAD = 8, 20
DIR = t2.OUT / "train_failures"


def panel(d):
    t2.PICK.update(how=t3.R5_HOW, tumor=d["tumor"])
    m = t3.segment(d, JOB, {})
    roi = d["areas"][A[1]]
    ys, xs = np.nonzero(roi | d["tumor"])
    if not len(ys):
        ys, xs = np.nonzero(np.ones_like(roi))
    box = np.s_[max(ys.min() - PAD, 0):ys.max() + PAD, max(xs.min() - PAD, 0):xs.max() + PAD]
    img = d["images"]["none"]
    return {"img": img[box], "roi": roi[box], "mask": m[box], "tumor": d["tumor"][box],
            "kidney": d["kidney_gt"][box], "edges": t2.canny(img, sigma=1)[box]}


def main():
    errors = pd.read_csv(t2.OUT / "errors_trial3r8_train.csv")
    bad = errors[(errors.method == "B+Canny") & (errors.kind != "ok")].sort_values("dice")
    train_raw, _ = t2.load_set("cnr15more")
    want = {(c, z) for c, z in zip(bad.case, bad.z)}
    raw = [s for s in train_raw if (int(s["case"]), int(s["z"])) in want]
    with Pool(6) as pool:
        data = {(d["case"], d["z"]): d for d in pool.map(t3.prepare, raw)}
        pics = dict(zip(data, pool.map(panel, data.values())))
    DIR.mkdir(exist_ok=True)
    rows = list(bad.itertuples())
    for n in range(0, len(rows), PER_SHEET):
        chunk = rows[n:n + PER_SHEET]
        fig, axes = plt.subplots(len(chunk), 4, figsize=(13, 3.3 * len(chunk)), squeeze=False)
        for ax_row, r in zip(axes, chunk):
            p = pics[(r.case, r.z)]
            for ax in ax_row:
                ax.imshow(p["img"], cmap="gray", vmin=0, vmax=255)
                ax.axis("off")
            ax_row[1].contour(p["roi"], [0.5], colors="yellow", linewidths=1)
            for mask, colour in ((p["kidney"], "blue"), (p["tumor"], "lime"), (p["mask"], "red")):
                if mask.any():
                    ax_row[2].contour(mask, [0.5], colors=colour, linewidths=1.1)
            ax_row[3].imshow(p["edges"], cmap="gray")
            ax_row[0].set_title(f"case {r.case} z{r.z}  Dice {r.dice:.2f}  {r.kind}", fontsize=9, loc="left")
            for ax, t in zip(ax_row[1:], ("ROI (yellow)", "ours red, tumour green, kidney blue", "Canny sigma 1")):
                ax.set_title(t, fontsize=8)
        fig.tight_layout()
        out = DIR / f"train_failures_{n // PER_SHEET + 1}.png"
        fig.savefig(out, dpi=80)
        plt.close(fig)
        print(out)


if __name__ == "__main__":
    main()
