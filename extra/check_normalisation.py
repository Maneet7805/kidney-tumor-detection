"""Re-test the normalisation values with the final pipeline, training slices only."""
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submission"))
import cv2, numpy as np
import phase1, phase2

def run(values):
    cv2.setNumThreads(1)
    phase1.BODY_CLOSE, phase1.LOW_PCT, phase1.HIGH_PCT = values
    dice, tumour = {"A": [], "B+Canny": []}, []
    for s in phase1.load_slices():
        _, _, masks = phase2.segment(s["raw"])
        for k, m in masks.items():
            dice[k].append(phase2.dice_iou(m, s["tumor"])[0])
        tumour.append(np.median(phase1.to_grey(s["raw"])[s["tumor"]]))
    return (*values, np.mean(dice["A"]), np.mean(dice["B+Canny"]), np.std(tumour))

if __name__ == "__main__":
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(run, product([0, 5, 10, 20], [1, 2, 5], [99, 99.5, 99.7])))
    print("close low high diceA diceB tumourGreyStd")
    for r in sorted(rows, key=lambda r: -r[4]):
        print(r[0], r[1], r[2], round(r[3], 3), round(r[4], 3), round(r[5], 1))

    chosen = next(r for r in rows if r[:3] == (10, 1, 99.5))
    assert round(chosen[4], 3) == 0.793   # self-check against the submitted result
    print("min-max", run((10, 0, 100))[3:])

    def stretch_with_gas(raw):
        body = phase1.body_mask(raw)
        return (body, *np.percentile(raw[body], [phase1.LOW_PCT, phase1.HIGH_PCT]))

    phase1.stretch_limits = stretch_with_gas
    print("gas included", run((10, 1, 99.5))[3:])
