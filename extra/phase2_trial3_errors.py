"""Error analysis of trial 3, TRAINING patients only (test patients are not loaded).

Run from the project root:  python extra/phase2_trial3_errors.py   (round 5/6 pair; rounds 1-2 used commit 145c228)
For each training slice with Dice < 0.75 (round 5 area and A, round 6 B+Canny, blob rule "area_circ+fill"):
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

A = t3.R5_A[1]
HOW = t3.R5_HOW
JOBS = {"A": t3.R5_A, "B+Canny": ("J", ("none", (10, 1), 1, 4), A)}
TAG = "r6"
if "r8" in sys.argv[1:]:          # round 8 choices (post-segmentation morphology), from its training-only run
    JOBS = {"A+Canny cut": ("P", (("AE", 3, A), 0, 3), A),
            "B+Canny": ("P", (("J", ("none", (10, 1), 1, 4), A), 5, 3), A)}
    TAG = "r8"
PREP = None                       # None = Phase 1 grey; round 9 = (close, low %, high %) for phase2_grey9.to_grey9
if "r9" in sys.argv[1:]:          # round 9 choices, from its training-only run (trial3r9_train.log)
    A = ("none", "mass|ellipse_h8|none|nearest|fc4|darkoff", 2, 3, 4)
    HOW = "area_circ+hull"
    JOBS = {"A+Canny cut": ("P", (("AE", 1, A), 5, 3), A),
            "B+Canny": ("P", (("J", ("none", (10, 1), 1, 4), A), 5, 0), A)}
    TAG, PREP = "r9", (20, 1, 99.7)
if "r10" in sys.argv[1:]:         # round 10 choices (trial3r10_full.log): spine band 20 px, hull after opening r5
    A = ("none", "mass|ellipse_h8|none|nearest|fc4|darkoff|f0.35|w1.0|s20", 2, 3, 4)
    HOW = "area_circ+hull_o5"
    JOBS = {"A+Canny cut": ("P", (("AE", 1, A), 5, 3), A),
            "B+Canny": ("P", (("J", ("none", (10, 1), 1, 4), A), 5, 0), A)}
    TAG, PREP = "r10", (20, 1, 99.7)

SET = "cnr15more"
if "cnr18" in sys.argv[1:]:       # CNR >= 1.8 image set: round 10 re-chosen on it (trial3r10_cnr18_full.log)
    import json
    saved = json.loads((t2.OUT / "r9_choice_cnr18.json").read_text())
    KEY, HOW = "mass|ellipse_v5|none|all|fc4|darkoff|f0.35|w1.0|s30", "area_circ+hull_o3"
    old = saved["jobs"]["A"][2][1]
    JOBS = {n: t3.swap_key(saved["jobs"][n], old, KEY) for n in ("A", "A+Canny cut", "B+Canny")}
    A, SET, TAG, PREP = JOBS["A"][2], "cnr18", "r10_cnr18", tuple(saved["grey"])
    if "c8" in sys.argv[1:]:      # settings re-chosen on the 50-slice set (trial3r10_cnr18c8_full.log)
        saved = json.loads((t2.OUT / "r9_choice_cnr18c8.json").read_text())
        KEY, HOW = "mass|ellipse_v5|none|all|fc4|darkoff|f0.35|w1.0|s30", "area_circ+hull"
        old = saved["jobs"]["A"][2][1]
        JOBS = {n: t3.swap_key(saved["jobs"][n], old, KEY) for n in ("A", "A+Canny cut", "B+Canny")}
        A, SET, TAG, PREP = JOBS["A"][2], "cnr18c8", "r10_cnr18c8", tuple(saved["grey"])
    if "cap8" in sys.argv[1:]:    # same frozen settings; training set = up to 8 slices per patient
        SET, TAG = "cnr18_cap8", "r10_cnr18_cap8"


def prepared(pool, raw):
    if PREP is None:
        return pool.map(t3.prepare, raw)
    return pool.map(t3.prepare9, [(s, PREP, False) for s in raw])


def masks(args):
    d, how = args
    t2.PICK.update(how=how, tumor=d["tumor"])
    return [t3.segment(d, job, {}) for job in JOBS.values()]


def main():
    train_raw, _ = t2.load_set(SET)
    with Pool(12) as pool:
        train = prepared(pool, train_raw)
        chosen = pool.map(masks, [(d, HOW) for d in train])
        oracle = pool.map(masks, [(d, "best+fill") for d in train])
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
    table.to_csv(t2.OUT / f"errors_trial3{TAG}_train.csv", index=False)
    print(table.groupby(["method", "kind"]).size().unstack(fill_value=0).to_string())
    print(table[table.kind != "ok"].groupby(["method", "case"])["kind"].agg(lambda k: ",".join(sorted(set(k)))).to_string())


if __name__ == "__main__":
    main()
