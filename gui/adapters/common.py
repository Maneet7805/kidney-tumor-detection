"""Shared helpers for the adapters. Every slice here is in ONE orientation: front at the top,
patient's right on the image's right. An adapter only calls its member's own functions."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]      # the repo root
MEMBERS, DATA = ROOT / "members", ROOT / "data"
for name in ("kidney1", "kidney2", "tumourA", "tumourB"):
    sys.path.append(str(MEMBERS / name))     # no two members have a module of the same name
cv2.setNumThreads(2)


def read_png(path):
    """Any PNG as a 2D array, or None."""
    path = Path(path)
    return cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED) if path.exists() else None


def mask_png(path):
    image = read_png(path)
    return None if image is None else image > 127


def data(raw, kidney=None, tumor=None, **extra):
    return {"raw": np.asarray(raw, np.float32), "kidney": kidney, "tumor": tumor, **extra}


def item(label, split, load):
    return {"label": label, "split": split, "load": lambda: {**load(), "split": split}}


# ---------- panels: (kind, title, values, extra) ----------

# one spelling for every member (display only: the names inside their code and files stay theirs)
ALGORITHMS = {"histogram_equalisation": "Histogram equalisation", "histogram equalization": "Histogram equalisation",
              "he": "Histogram equalisation", "clahe": "CLAHE", "bilateral": "Bilateral", "median": "Median",
              "median filter": "Median", "gaussian": "Gaussian", "gaussian_lowpass": "Gaussian low-pass",
              "gaussian_hpf": "Gaussian high-pass", "butterworth": "Butterworth low-pass", "homomorphic": "Homomorphic",
              "homomorphic filter": "Homomorphic", "normalised_input": "Original (baseline)",
              "global_threshold": "Global threshold", "canny": "Canny", "log": "LoG", "split_merge": "Split and merge"}


def pretty(value):
    text = str(value)
    return ALGORITHMS.get(text.lower(), text)


def grey_table(before, after):
    """P1-1: the same three rows for every member."""
    return table(["Value", "Before", "After"], [[n, float(f(before)), float(f(after))]
                 for n, f in (("Min", np.min), ("Max", np.max), ("Mean", np.mean))])


def img(title, array, truth=None, mask=None):
    """A picture with thin outlines: green = doctor, red = ours."""
    return ("img", title, array, [(m, c) for m, c in ((truth, "lime"), (mask, "red")) if m is not None and m.any()])


def hist(title, values, lines=()):
    return ("hist", title, np.ravel(values), lines)


def bar(title, labels, values):
    return ("bar", title, ([pretty(x) for x in labels], list(values)), None)


def close_up(title, array, truth):
    """120 x 120 window around the doctor's mask (display only); the middle if there is none."""
    r, c = (int(v) for v in ndi.center_of_mass(truth)) if truth is not None and truth.any() else np.array(array.shape) // 2
    return img(title, array[max(r - 60, 0):r + 60, max(c - 60, 0):c + 60])


def fmt(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    if not isinstance(value, (float, np.floating)):
        return str(value)
    if float(value).is_integer():                    # counts and pixel values, not 77.000
        return f"{value:.0f}"
    return f"{value:.1f}" if abs(value) >= 100 else f"{value:.3f}"


def table(headers, rows):
    return (list(headers), [[pretty(fmt(v)) for v in row] for row in rows])


def csv_table(path, columns=None):
    """A member's own result file, shown as it is."""
    if not Path(path).exists():
        return table(["missing"], [[Path(path).name]])
    frame = pd.read_csv(path)
    if columns:
        frame = frame[columns]
    return table(frame.columns, frame.itertuples(index=False))


def page(*rows, tables=(), note=""):
    return {"panels": [list(r) for r in rows], "tables": list(tables), "note": note}


def scores(mask, truth, dice_iou):
    """(Dice, IoU) by the member's own functions, or (None, None) when there is nothing to compare with."""
    if truth is None or not (truth.any() or mask.any()):
        return None, None
    return dice_iou(mask, truth)


def phase1_pages(grey, organ, methods, psnr, cnr, spectrum):
    """P1-2a, P1-2b, P1-3. methods = {page: [(name, output), (name, output)]}."""
    pages = {}
    for tab, pair in methods.items():
        pics = [("Input (grey)", grey)] + pair
        top = [img(name, out) for name, out in pics]
        if tab == "P1-2a":
            below = [close_up(f"{name}: zoom", out, organ) for name, out in pics]
        elif tab == "P1-2b":
            below = [hist(f"{name}: histogram", out[out > 0]) for name, out in pics]
        else:
            below = [img(f"{name}: spectrum", spectrum(out)) for name, out in pics]
        rows = [["PSNR (this image)", None] + [psnr(grey, out) for _, out in pair],
                ["CNR (this image)"] + [cnr(out) for _, out in pics]]
        pages[tab] = page(top, below, tables=[table(["Score"] + [n for n, _ in pics], rows)])
    return pages


def feature_page(picture, features, pred, truth):
    """P3-1: this image."""
    rows = [(k, float(v)) for k, v in features.items()]
    answers = [(label, "yes" if p else "no", "-" if truth.get(label) is None else ("yes" if truth[label] else "no"),
                "-" if truth.get(label) is None else ("correct" if bool(p) == bool(truth[label]) else "WRONG"))
               for label, p in pred.items()]
    note = "" if pred else "No classifier uploaded yet, so there is no prediction."
    return page([picture], tables=[table(["Label", "Prediction", "Truth", ""], answers), table(["Feature", "Value"], rows)],
                note=note)
