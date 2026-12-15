"""Stricter visibility sets from the 48 downloaded cases (no new downloads). Run after phase2_visibility.py.

Rule, written before any result: for threshold T in THRESHOLDS, a slice passes if CNR >= T (Phase 1 picture,
see phase2_visibility.py). Per patient take up to 6 passing slices with the existing rule (largest tumour,
gap 5 relaxed to 3, 2, 1). Keep a patient with at least 4. Case 107 is left out (a current test patient).
Split by patient: passing patients sorted by case number, every 4th is a test patient (about 75/25).
The ground truth is used here only for this openly stated image selection.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "submission"))
from prepare_data import pick_slices  # noqa: E402

OUT = HERE / "phase2_trial2_results"
THRESHOLDS = [1.5, 2.0]
MIN_SLICES, EXCLUDE, TEST_EVERY = 4, [107], 4


def main():
    table = pd.read_csv(OUT / "visibility_48_cases.csv")
    for t in THRESHOLDS:
        picked = []
        for case, g in table[~table["case"].isin(EXCLUDE)].groupby("case"):
            ok = g[g["cnr"] >= t]
            area = np.zeros(int(g["z"].max()) + 1)
            area[ok["z"].to_numpy()] = ok["tumour_px"].to_numpy()
            zs = pick_slices(area)
            if len(zs) >= MIN_SLICES:
                picked += [{"case": case, "z": z} for z in zs]
        if not picked:
            print(f"CNR >= {t}: 0 patients with {MIN_SLICES}+ passing slices")
            continue
        picked = pd.DataFrame(picked)
        cases = sorted(picked["case"].unique())
        test = cases[TEST_EVERY - 1::TEST_EVERY]
        picked["split"] = np.where(picked["case"].isin(test), "test", "train")
        name = f"cnr{int(t * 10)}"
        picked.to_csv(OUT / f"new_image_set_{name}.csv", index=False)
        n = picked.groupby("split")
        print(f"CNR >= {t}: {len(cases)} patients, {len(picked)} slices; train {n.size().get('train', 0)} slices "
              f"({picked[picked.split == 'train'].case.nunique()} patients), test {n.size().get('test', 0)} slices "
              f"({len(test)} patients: {test})")
        print("   patients:", cases)


if __name__ == "__main__":
    main()
