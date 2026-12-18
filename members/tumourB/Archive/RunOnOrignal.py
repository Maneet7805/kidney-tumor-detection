"""RunOnOriginal.py
Runs the friend's TumorB_Segment.py on YOUR ORIGINAL 40 training images (selected_slices.csv),
so we can see whether the gain comes from the method or from the new, easier image set.

Put this file in the same folder as TumorB_Segment.py, LoadDataAndNormalise.py, Phase1.py, AutoROI.py
and selected_slices.csv. Set KITS23_DATASET as usual.

Safety: it only runs the TRAIN images. The test images are never touched.
The ground truth is used only to score the result, never inside the method.
"""
import csv
import numpy as np

import TumorB_Segment as T
from LoadDataAndNormalise import load_image

SET = "train"                    # never change this to "test" until the settings are final
METHODS = {"gradient pieces + watershed": T.segment,
           "adaptive threshold": T.segment_adaptive}
BIG = 4000                       # the friend's tumour-size rule, used here only to split the results

rows = [r for r in csv.DictReader(open("selected_slices.csv")) if r["set"] == SET]
print(f"{len(rows)} {SET} images from selected_slices.csv")

results = []                     # one dict per image and method
for r in rows:
    data = load_image(int(r["case"]), int(r["slice"]))
    truth = data["tumor_gt"]
    for name, method in METHODS.items():
        mask = method(data["normalized"])
        results.append({"image_id": r["image_id"], "case": r["case"], "method": name,
                        "tumor_px": int(truth.sum()), "pred_px": int(mask.sum()),
                        "dice": T.dice(mask, truth), "iou": T.iou(mask, truth)})
    print(r["image_id"], " ".join(f"{x['dice']:.2f}" for x in results[-len(METHODS):]))

with open("run_on_original.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    writer.writerows(results)

print("\nmethod                          images  meanDice  meanIoU  >=0.75  empty mask")
for name in METHODS:
    for label, keep in [("all", lambda x: True),
                        (f"tumour >= {BIG}px", lambda x: x["tumor_px"] >= BIG),
                        (f"tumour < {BIG}px", lambda x: x["tumor_px"] < BIG)]:
        sub = [x for x in results if x["method"] == name and keep(x)]
        if not sub:
            continue
        print(f"{name:28s} {label:16s} {len(sub):3d}   {np.mean([x['dice'] for x in sub]):.3f}   "
              f"{np.mean([x['iou'] for x in sub]):.3f}   {sum(x['dice'] >= 0.75 for x in sub):3d}   "
              f"{sum(x['pred_px'] == 0 for x in sub):3d}")
print("\nSaved run_on_original.csv")