"""Error analysis of trial 3, TRAINING patients only (test patients are not loaded).

Run from the project root:  python extra/phase2_trial3_errors.py   (needs phase2_trial3.py as of commit 145c228)
For each training slice with Dice < 0.75 (chosen H and K settings of commit 4d6be58, blob rule "largest"):
  area misses  our search area holds less than half of the tumour (no blob choice inside it can fix this)
  empty        nothing was segmented
  wrong blob   keeping the best blob instead (uses ground truth, diagnosis only) raises Dice by more than 0.05
  partial      right blob, but it covers less of the tumour than its own share of tumour pixels (too small)
  leaking      right blob, but it is mostly too big (spills into other tissue)
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_trial2 as t2  # noqa: E402
import phase2_trial3 as t3  # noqa: E402

A = ("none", "mass|o5|u97|f0.35|nearest|d0", 2, 1, 4)
JOBS = {"H": ("H", ("none", (5, 10), 3, 2), A), "K": ("K", ("none", (10, 15, 12), 1, 2), A)}


def masks(args):
    d, how = args
    t2.PICK.update(how=how, tumor=d["tumor"])
    return [t3.segment(d, job, {}) for job in JOBS.values()]


def main():
    train_raw, _ = t2.load_set("cnr15more")
    with Pool(12) as pool:
        train = pool.map(t3.prepare, train_raw)
        chosen = pool.map(masks, [(d, "largest") for d in train])
        oracle = pool.map(masks, [(d, "best") for d in train])
    rows = []
    for d, ms, bs in zip(train, chosen, oracle):
        for (name, _), m, b in zip(JOBS.items(), ms, bs):
            t = d["tumor"]
            both = (m & t).sum()
            dice = 2 * both / (m.sum() + d["tumour_px"])
            best = 2 * (b & t).sum() / (b.sum() + d["tumour_px"])
            if dice >= 0.75:
                kind = "ok"
            elif d["cover"][A[1]][0] < 0.5:
                kind = "area misses"
            elif not m.any():
                kind = "empty"
            elif best > dice + 0.05:
                kind = "wrong blob"
            else:
                kind = "partial" if both / d["tumour_px"] < both / m.sum() else "leaking"
            rows.append({"method": name, "case": d["case"], "z": d["z"], "dice": dice, "best blob dice": best,
                         "kind": kind})
    table = pd.DataFrame(rows)
    table.to_csv(t2.OUT / "errors_trial3_train.csv", index=False)
    print(table.groupby(["method", "kind"]).size().unstack(fill_value=0).to_string())
    print(table[table.kind != "ok"].groupby(["method", "case"])["kind"].agg(lambda k: ",".join(sorted(set(k)))).to_string())


if __name__ == "__main__":
    main()
