"""Change one setting or step of the submitted pipeline at a time and score it. Training slices only.

Run from the repo folder:  python extra/check_settings.py
Writes extra/check_settings.csv (mean Dice of Method A and B+Canny for every change).
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))

import cv2
import numpy as np
import pandas as pd
import phase1
import phase2

ORIGINAL = {(m, k): v for m in (phase1, phase2) for k, v in vars(m).items()}


def change(**values):
    return [(phase2, k, v) for k, v in values.items()]


def use_input(function):
    return change(butterworth=function)


def whole_body(grey):
    return grey > 0


def variants():
    yield "baseline", "submitted", []
    yield "input", "no enhancement", use_input(lambda g: g)
    for name, function in phase1.METHODS.items():
        if name != "Butterworth low-pass":
            yield "input", name, use_input(function)
    for cutoff, order in [(30, 1), (60, 1), (120, 1), (90, 2), (90, 3)]:
        yield "Butterworth", f"cutoff {cutoff} order {order}", use_input(
            lambda g, c=cutoff, n=order: phase1.butterworth(g, c, n))
    yield "search area", "whole body (no search area)", change(search_area=whole_body)
    yield "search area", "no spine band", change(SPINE_BAND=0)
    one = {
        "FAT_CLASSES": [3, 5], "BONE_PCT": [95, 99, 100], "SPINE_BAND": [15, 45], "MIN_BLOB": [0, 150, 600],
        "MAX_BLOB": [0.25, 0.5, 1.0], "SOLIDITY": [0, 0.8, 0.95, 1.01], "A_CLASSES": [3, 4], "A_OPEN": [0, 1, 3],
        "A_CLOSE": [0, 4], "TOLERANCE": [5, 15, 20, 30], "CANNY_SIGMA": [2, 3], "B_OPEN": [0, 3],
        "B_CLOSE": [0, 2, 8], "A_POST": [(0, 0), (8, 0), (16, 0), (12, 5)], "B_POST": [(5, 0), (12, 0), (0, 5)],
    }
    for key, values in one.items():
        for value in values:
            yield key, str(value), change(**{key: value})
    for size in [1, 5, 7, 15]:
        yield "AREA_SE", f"square {size}", change(AREA_SE=np.ones((size, size), np.uint8))
    yield "AREA_SE", "ellipse 11", change(AREA_SE=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    for label, zone in [("narrower", ((-0.4, 0.1), (0.1, 0.5))), ("wider", ((-0.6, 0.2), (0.05, 0.7)))]:
        yield "ZONE", label, change(ZONE=zone)
    yield "Canny", "no Canny stop", change(canny=lambda image, sigma: np.zeros(image.shape, bool))
    medians = cv2.medianBlur
    for size in [1, 3, 7]:
        yield "median", str(size), [(cv2, "medianBlur", lambda image, _, s=size: image if s == 1 else medians(image, s))]


def run(number):
    """Variant functions hold lambdas, so each worker rebuilds the list and takes one by number."""
    group, value, changes = list(variants())[number]
    cv2.setNumThreads(1)
    for (module, name), original in ORIGINAL.items():
        setattr(module, name, original)
    keep = [(module, name, getattr(module, name)) for module, name, _ in changes]
    for module, name, new in changes:
        setattr(module, name, new)
    dice = {"A": [], "B+Canny": []}
    for s in phase1.load_slices():
        for method, mask in phase2.segment(s["raw"])[2].items():
            dice[method].append(phase2.dice_iou(mask, s["tumor"])[0])
    for module, name, old in keep:
        setattr(module, name, old)
    return {"setting": group, "value": value, **{k: round(float(np.mean(v)), 4) for k, v in dice.items()}}


if __name__ == "__main__":
    with ProcessPoolExecutor(14) as pool:
        table = pd.DataFrame(pool.map(run, range(len(list(variants())))))
    base = table.iloc[0]
    assert (round(base["A"], 3), round(base["B+Canny"], 3)) == (0.744, 0.808)   # matches the submitted result
    table.to_csv(Path(__file__).with_suffix(".csv"), index=False)
    print(table.to_string(index=False))
