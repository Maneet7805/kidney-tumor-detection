"""Phase 2 trial 2, lever 1 (IMAGES): how VISIBLE is the tumour on the Phase 1 picture?

Run from the project root:  python extra/phase2_visibility.py

For each of the 48 KiTS23 cases in ../data/kits23 (and the current 72 saved slices):
  Phase 1 picture = phase1.anisotropic(phase1.to_grey(raw)); visibility = phase1.cnr(picture, tumour, kidney)
  = |mean tumour - mean healthy kidney| / spread (std) of healthy kidney.
Tumour = labels 2 + 3 (tumour + cyst), kidney = labels 1-3, exactly as submission/prepare_data.py.

RULE (fixed BEFORE any Dice was computed on these slices; the ground truth is used here only for this
openly stated image-selection rule, never as an input to the segmentation):
  A slice is "visible" if CNR >= 1.0, i.e. the tumour's mean grey differs from the healthy kidney's
  mean by at least one healthy-kidney spread (a difference you can see by eye on the picture).
  Per patient, the existing rule is kept: the 6 largest-tumour slices at least 5 apart in z
  (gap relaxed to 3, 2, 1 if needed) - but picked only from the visible slices.
  A patient with fewer than 6 visible slices is not used.
  Split BY PATIENT: passing patients sorted by case number, every 4th (4th, 8th, ...) is a test patient.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "submission"))
import phase1  # noqa: E402
from prepare_data import load_upright, pick_slices  # noqa: E402

DATA = HERE.parent.parent / "data" / "kits23"
CACHE = HERE / "raw_downloads" / "trial2_candidates"     # git-ignored; candidate slices saved once
OUT = HERE / "phase2_trial2_results"
CANDIDATES = 30          # largest-tumour slices per patient that are measured (enough for 6 at gap 5)
MIN_CNR = 1.0            # the visibility rule (see above)
TEST_EVERY = 4           # every 4th passing patient is a test patient


def visibility(raw, kidney, tumor):
    return phase1.cnr(phase1.anisotropic(phase1.to_grey(raw)), tumor, kidney)


def measure_case(path):
    case = int(path.name[5:10])
    seg = load_upright(DATA / "segmentations" / path.name).astype(np.uint8)
    area = (seg >= 2).sum(axis=(0, 1))
    zs = [int(z) for z in np.argsort(area)[::-1][:CANDIDATES] if area[z] > 0]
    cached = [CACHE / f"case_{case:05d}_z{z:03d}.npz" for z in zs]
    if all(f.exists() for f in cached):                   # measured before: skip the big CT volume
        return [{"case": case, "z": z, "tumour_px": int(s["tumor"].sum()), "shape": str(s["raw"].shape),
                 "cnr": visibility(s["raw"], s["kidney"], s["tumor"])} for z, s in zip(zs, map(np.load, cached))]
    raw = load_upright(path)
    rows = []
    for z in zs:
        kidney, tumor = seg[:, :, z] > 0, seg[:, :, z] >= 2
        np.savez_compressed(CACHE / f"case_{case:05d}_z{z:03d}.npz", raw=raw[:, :, z], kidney=kidney,
                            tumor=tumor, case=case, z=z)
        rows.append({"case": case, "z": z, "tumour_px": int(tumor.sum()), "shape": str(raw.shape[:2]),
                     "cnr": visibility(raw[:, :, z], kidney, tumor)})
    print(case, "done", flush=True)
    return rows


def select(table):
    """Apply the rule: 6 largest visible slices per patient (existing gap rule), then split by patient."""
    picked = []
    for case, g in table.groupby("case"):
        ok = g[g["cnr"] >= MIN_CNR]
        area = np.zeros(int(g["z"].max()) + 1)
        area[ok["z"].to_numpy()] = ok["tumour_px"].to_numpy()
        zs = pick_slices(area)
        if len(zs) == 6:
            picked += [{"case": case, "z": z} for z in zs]
    picked = pd.DataFrame(picked)
    cases = sorted(picked["case"].unique())
    test = cases[TEST_EVERY - 1::TEST_EVERY]
    return picked.assign(split=np.where(picked["case"].isin(test), "test", "train"))


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    with Pool(2) as pool:                                  # 2: each worker may hold a whole volume (4 ran out of memory)
        rows = sum(pool.map(measure_case, sorted((DATA / "images").glob("case_*.nii.gz"))), [])
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "visibility_48_cases.csv", index=False)

    current = pd.DataFrame([{"case": int(s["case"]), "z": int(s["z"]),
                             "cnr": visibility(s["raw"], s["kidney"], s["tumor"])}
                            for s in phase1.load_slices() + phase1.load_slices(test=True)])
    current.to_csv(OUT / "visibility_current_12.csv", index=False)

    picked = select(table)
    picked.to_csv(OUT / "new_image_set.csv", index=False)
    print(f"current 72 slices: CNR median {current['cnr'].median():.2f}, visible (>= {MIN_CNR}) "
          f"{(current['cnr'] >= MIN_CNR).sum()}/72; per patient:\n"
          f"{current.groupby('case')['cnr'].agg(['median', lambda c: (c >= MIN_CNR).sum()]).to_string()}")
    print(f"48 cases, {len(table)} candidate slices: visible {(table['cnr'] >= MIN_CNR).sum()}")
    print(f"patients with 6 visible slices: {picked['case'].nunique()} -> {len(picked)} slices; "
          f"train {(picked['split'] == 'train').sum()}, test {(picked['split'] == 'test').sum()}")
    print(picked.groupby(["split", "case"]).size().to_string())


if __name__ == "__main__":
    main()
