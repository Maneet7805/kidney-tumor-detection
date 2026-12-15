"""Why does our search area miss the tumour? TRAINING patients only (test patients are not loaded).

Run from the project root:  python extra/phase2_trial3_area_errors.py
Area checked: mass|disk3|close|all (the best-covering round 4 area on training). For each training slice where
it covers < 50% of the doctors' tumour, the area's steps are replayed and the FIRST step after which less than
half of the tumour is left gives the cause:
  (a) zone       the tumour lies outside the zone beside the spine
  (b) grey       the tumour's grey is outside the soft-tissue band (below the Multi-Otsu fat cut = dark/cystic,
                 or above the 97th percentile = bright)
  (d) opening    the opening with the structuring element removed it
  (c) size       its blob was rejected as bigger than 35% of the body (merged with liver/spleen)
  (e) other      spine not found, blob too small (< 300 px), or blob's centre on the other side of the spine
The ground truth is used here only for this diagnosis.
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu
from skimage.measure import label

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase2_trial2 as t2  # noqa: E402
import phase2_trial3 as t3  # noqa: E402
import phase1  # noqa: E402

KEY, SHAPE, SIZE = "mass|disk3|close|all", "disk", 3


def diagnose(s):
    grey = phase1.to_grey(s["raw"])
    tumor = s["tumor"].astype(bool)
    n = tumor.sum()
    row = {"case": int(s["case"]), "z": int(s["z"]),
           "covers": (t3.mass_areas(grey)[KEY] & tumor).sum() / n}
    if row["covers"] >= 0.5:
        return row
    spine = t3.find_spine(grey)
    if spine is None:
        return {**row, "cause": "(e) other: spine not found"}
    sy, sx, (y0, y1, x0, x1) = spine
    h, w = y1 - y0, x1 - x0
    body = grey > 0
    smooth = cv2.GaussianBlur(grey, (0, 0), 1.5)
    inside = ndi.binary_erosion(body, iterations=6)
    fat_cut = threshold_multiotsu(smooth[inside], classes=3)[0]
    top = np.percentile(smooth[inside], t3.MASS_UPPER[0])
    yy, xx = np.mgrid[:grey.shape[0], :grey.shape[1]]
    (r0, r1), (d0, d1) = t3.MASS_ZONE
    zone = (yy > sy + r0 * h) & (yy < sy + r1 * h) & (abs(xx - sx) > d0 * w) & (abs(xx - sx) < d1 * w)
    tissue = (smooth > fat_cut) & (smooth < top) & inside
    opened = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, t3.make_se(SHAPE, SIZE)).astype(bool) & zone
    blobs = label(opened, connectivity=1)
    sizes = np.bincount(blobs.ravel())
    limit = t3.MASS_MAXFRAC[0] * body.sum()
    big = np.isin(blobs, np.nonzero(sizes > limit)[0][1:]) if len(sizes) > 1 else np.zeros_like(opened)
    frac = lambda m: (m & tumor).sum() / n
    row.update({"in zone": frac(zone), "in zone+grey": frac(zone & tissue), "after opening": frac(opened),
                "in a too-big blob": frac(big), "tumour mean grey": smooth[tumor].mean(),
                "fat cut": fat_cut, "bright cut": top})
    if row["in zone"] < 0.5:
        row["cause"] = "(a) zone"
    elif row["in zone+grey"] < 0.5:
        dark = (smooth[tumor & zone] <= fat_cut).mean() > (smooth[tumor & zone] >= top).mean()
        row["cause"] = "(b) grey: " + ("dark / cystic" if dark else "bright")
    elif row["after opening"] < 0.5:
        row["cause"] = "(d) opening"
    elif row["in a too-big blob"] >= 0.5:
        row["cause"] = "(c) size: merged with a big organ"
    else:
        row["cause"] = "(e) other: blob too small or centre on the other side"
    return row


def main():
    train_raw, _ = t2.load_set("cnr15more")
    with Pool(6) as pool:                                   # 6: memory
        table = pd.DataFrame(pool.map(diagnose, train_raw))
    table.to_csv(t2.OUT / "area_errors_trial3r4_train.csv", index=False)
    miss = table[table["covers"] < 0.5]
    print(f"{len(miss)} of {len(table)} training slices: area covers < 50% of the tumour")
    print(miss.groupby("cause").apply(lambda g: f"{len(g)}: " + ", ".join(f"{c} z{z}" for c, z in zip(g.case, g.z)),
                                      include_groups=False).to_string())
    print(miss.drop(columns=["case", "z"]).groupby("cause").median().round(2).to_string())


if __name__ == "__main__":
    main()
