"""Are each member's results unchanged inside this project? Run: python check.py kidney1 (etc.)"""
import importlib
import sys

import numpy as np
import pandas as pd

from adapters import common


def dice(mask, truth):
    total = mask.sum() + truth.sum()
    return 1.0 if total == 0 else 2 * (mask & truth).sum() / total


name = sys.argv[1]
m = importlib.import_module(f"adapters.{name}")
rows = []
for it in m.items():
    d = it["load"]()
    truth = d["tumor"] if m.ORGAN != "kidney" else d["kidney"]
    mask = m.segment(d)
    rows.append({"id": it["label"], "split": it["split"], "dice": dice(mask, truth), "has": bool(truth.any()), "mask": mask, "d": d})
got = pd.DataFrame(rows)

if name == "kidney1":
    ref = pd.read_csv(common.MEMBERS / name / "results/tables/final_segmentation_per_slice.csv").query("algorithm == 'canny'")
    ref["id"] = [f"case_{c:05d}_slice_{z:03d}" for c, z in zip(ref.case_id, ref.slice_index)]
    ref = ref[["id", "dice"]]
elif name == "kidney2":
    ref = pd.read_csv(common.MEMBERS / name / "outputs/phase2_per_image.csv")[["image_id", "dice_log"]]
    ref.columns = ["id", "dice"]
elif name == "tumourA":
    ref = pd.read_csv(common.MEMBERS / name / "results/phase2_scores_per_slice.csv").query("method == 'A'")
    ref["id"] = [f"case_{c:05d}_z{z:03d}" for c, z in zip(ref.case, ref.slice)]
    ref = ref[["id", "Dice"]].rename(columns={"Dice": "dice"})
else:                                   # Stephie uploaded features, not Dice: compare the 30 numbers
    import TumourB_Phase3 as p3
    table = p3.read_rows(p3.MEMBER)                 # Stephie's rows of data/shared/group_features.csv
    bad, n = [], 0
    for r in rows:
        case, z = int(r["id"][5:10]), int(r["id"][-3:])
        line = table[(table.case == case) & (table.slice == z)]
        if len(line):
            values = p3.feature_values(m._grey(r["d"])[0], r["mask"])      # Tumour B slices are no longer mirrored
            n += 1
            if not np.allclose(line.iloc[0][p3.FEATURES].to_numpy(float), [values[c] for c in p3.FEATURES], atol=1e-6):
                bad.append(r["id"])
    print(f"{name}: {len(rows)} slices run, {n} compared with their feature table, {len(bad)} differ {bad[:8]}")
    print(got.groupby("split").dice.agg(["size", "mean"]).round(3).to_string())
    sys.exit(bool(bad))

both = got.merge(ref, on="id", suffixes=("", "_ref"))
diff = both[~np.isclose(both.dice, both.dice_ref, atol=1e-3)]
print(f"{name}: {len(got)} slices run, {len(both)} compared with their own table, {len(diff)} differ")
print(both.groupby("split")[["dice", "dice_ref"]].mean().round(4).to_string())
if len(diff):
    print(diff[["id", "split", "dice", "dice_ref"]].head(10).to_string(index=False))
sys.exit(bool(len(diff)))
