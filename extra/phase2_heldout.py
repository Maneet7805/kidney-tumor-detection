"""Fresh HELD-OUT test set: never segmented until the very final frozen method.

Run from the project root:  python extra/phase2_heldout.py
Same rules as phase2_more_cases.py (same ranking, CNR >= 1.5 on the Phase 1 picture, up to 6 slices,
keep a patient with >= 4). Takes the next cases in the ranking after the first 20, a batch of BATCH at a time,
until KEEP patients pass or MAX_NEW cases were downloaded. Only visibility is measured here, no Dice.
Output: new_image_set_heldout.csv (all rows split "test").
"""
import sys
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_more_cases as mc  # noqa: E402

FIRST, BATCH, KEEP, MAX_NEW = 20, 6, 4, 30
TABLE = mc.OUT / "visibility_heldout.csv"


def main():
    order = mc.ranking()["case"].tolist()[FIRST:FIRST + MAX_NEW]
    table = pd.read_csv(TABLE) if TABLE.exists() else pd.DataFrame()
    for start in range(0, len(order), BATCH):
        batch = [c for c in order[start:start + BATCH] if table.empty or c not in set(table["case"])]
        if batch:
            with ThreadPool(3) as tp:
                got = [c for c in tp.map(mc.fetch, batch) if c is not None]
            with Pool(2) as pool:
                rows = sum(pool.map(mc.vis.measure_case, [mc.DATA / "images" / f"case_{c:05d}.nii.gz" for c in got]), [])
            table = pd.concat([table, pd.DataFrame(rows)], ignore_index=True)
            table.to_csv(TABLE, index=False)
        sets = mc.passing(table)
        print(f"after {start + BATCH} held-out candidates: {len(sets)} pass {sorted(sets)}", flush=True)
        if len(sets) >= KEEP:
            break
    pd.DataFrame([{"case": c, "z": z, "split": "test"} for c in sorted(sets) for z in sets[c]]).to_csv(
        mc.OUT / "new_image_set_heldout.csv", index=False)
    print(f"HELD-OUT: {sorted(sets)}", flush=True)


if __name__ == "__main__":
    main()
