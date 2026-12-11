"""Download more KiTS23 patients in batches and measure tumour visibility after each batch.

Run from the project root:  python extra/phase2_more_cases.py

Rules, written before any result:
- Candidates: every KiTS23 case with labels in extra/raw_downloads/dataset, except the 48 already in
  ../data/kits23, case 107 and the current Phase 1 cases 100-112.
- Order: largest tumours first, by the 6th-largest tumour area over the axial slices (the labels are
  used here only for this openly stated image selection, never as input to segmentation).
- Batches of BATCH cases. After each batch: measure CNR on the Phase 1 picture (phase2_visibility),
  then apply the CNR >= 1.5 set rule (phase2_visibility_sets: up to 6 slices, keep a patient with >= 4).
- Stop at TARGET passing patients in total (the 8 from the 48 cases included) or MAX_NEW new cases.
- Final set: passing patients sorted by case number, every 4th is a test patient.
"""
import shutil
import sys
import urllib.request
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "submission"))
sys.path.insert(0, str(HERE))
import prepare_data  # noqa: E402
from prepare_data import load_upright, pick_slices  # noqa: E402
import phase2_visibility as vis  # noqa: E402

LABELS = HERE / "raw_downloads" / "dataset"
DATA, OUT = vis.DATA, vis.OUT
URL = "https://huggingface.co/datasets/neheller/KiTS-Challenge-Imaging/resolve/main/images/case_{:05d}.nii.gz"
BATCH, TARGET, MAX_NEW = 20, 16, 80
MIN_CNR, MIN_SLICES, TEST_EVERY = 1.5, 4, 4
SLICES_CAP = 6                 # largest passing slices kept per patient
KIDNEY1 = [12, 16, 17, 18, 19, 20, 21, 22, 23, 36, 37, 38]     # teammates' cases: never in our selection
KIDNEY2 = [0, 1, 2, 3, 4, 6, 7, 9, 10, 11, 13, 14, 15]
EXCLUDE = [107] + KIDNEY1 + KIDNEY2                            # Tumor B's cases: add when known
SKIP = set(range(100, 113)) | {107}
RANKING = OUT / "more_cases_ranking.csv"
NEW_TABLE = OUT / "visibility_more_cases.csv"


def tumour_size(folder):
    seg = load_upright(folder / "segmentation.nii.gz")
    area = np.sort((seg >= 2).sum(axis=(0, 1)))[::-1]
    return {"case": int(folder.name[5:10]), "area6": int(area[5]) if len(area) > 5 else 0}


def ranking():
    if RANKING.exists():
        return pd.read_csv(RANKING)
    have = {int(p.name[5:10]) for p in (DATA / "images").glob("case_*.nii.gz")}
    folders = [f for f in sorted(LABELS.glob("case_*")) if (f / "segmentation.nii.gz").exists()
               and int(f.name[5:10]) not in have | SKIP]
    with Pool(3) as pool:
        table = pd.DataFrame(pool.map(tumour_size, folders))
    table = table.sort_values(["area6", "case"], ascending=[False, True])
    table.to_csv(RANKING, index=False)
    return table


def fetch(case):
    name = f"case_{case:05d}.nii.gz"
    img, seg = DATA / "images" / name, DATA / "segmentations" / name
    if not seg.exists():
        shutil.copy(LABELS / f"case_{case:05d}" / "segmentation.nii.gz", seg)
    if not img.exists():
        tmp = img.with_name(".partial." + name)
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(URL.format(case), tmp)
                shutil.move(tmp, img)
                break
            except Exception as e:  # noqa: BLE001 - retry, then give up on this case only
                print(f"case {case} download failed ({e}), attempt {attempt + 1}", flush=True)
                tmp.unlink(missing_ok=True)
    print(f"case {case} {'ok' if img.exists() else 'MISSING'}", flush=True)
    return case if img.exists() else None


def passing(table):
    """CNR >= 1.5 rule from phase2_visibility_sets: {case: chosen z list} for patients with >= 4 slices."""
    out = {}
    prepare_data.SLICES_PER_CASE = SLICES_CAP          # submission/ unchanged; its default is 6
    for case, g in table[~table["case"].isin(EXCLUDE)].groupby("case"):
        ok = g[g["cnr"] >= MIN_CNR]
        area = np.zeros(int(g["z"].max()) + 1)
        area[ok["z"].to_numpy(int)] = ok["tumour_px"].to_numpy()
        zs = pick_slices(area)
        if len(zs) >= MIN_SLICES:
            out[case] = zs
    return out


def main():
    vis.CACHE.mkdir(parents=True, exist_ok=True)
    order = ranking()["case"].tolist()[:MAX_NEW]
    old = pd.read_csv(OUT / "visibility_48_cases.csv")
    new = pd.read_csv(NEW_TABLE) if NEW_TABLE.exists() else pd.DataFrame(columns=old.columns)
    for start in range(0, len(order), BATCH):
        batch = [c for c in order[start:start + BATCH] if c not in set(new["case"])]
        if batch:
            with ThreadPool(3) as tp:
                got = [c for c in tp.map(fetch, batch) if c is not None]
            with Pool(2) as pool:      # 2: each worker holds a whole CT volume
                rows = sum(pool.map(vis.measure_case, [DATA / "images" / f"case_{c:05d}.nii.gz" for c in got]), [])
            new = pd.concat([new, pd.DataFrame(rows)], ignore_index=True)
            new.to_csv(NEW_TABLE, index=False)
        sets = passing(pd.concat([old, new], ignore_index=True))
        print(f"after {start + BATCH} new cases: {len(sets)} passing patients {sorted(sets)}", flush=True)
        if len(sets) >= TARGET:
            break
    cases = sorted(sets)
    test = cases[TEST_EVERY - 1::TEST_EVERY]
    picked = pd.DataFrame([{"case": c, "z": z, "split": "test" if c in test else "train"}
                           for c in cases for z in sets[c]])
    picked.to_csv(OUT / "new_image_set_cnr15more.csv", index=False)
    print(f"FINAL: {len(cases)} patients, {len(picked)} slices; test patients {test}", flush=True)


if __name__ == "__main__":
    main()
