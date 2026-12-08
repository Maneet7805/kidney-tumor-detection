"""Phase 1: image enhancement of kidney CT slices (KiTS23).

Run from this folder:  python phase1.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TEST_CASES = (104, 107, 111, 112)   # patients kept for testing; no setting is chosen on them


def load_slices(test=False):
    """The saved slices of the training patients, or of the test patients."""
    slices = [np.load(f) for f in sorted((ROOT / "data" / "slices").glob("*.npz"))]
    return [s for s in slices if (int(s["case"]) in TEST_CASES) == test]


def body_mask(raw):
    """True where the patient is, found from the picture's own values (Otsu threshold)."""
    values = raw.ravel()
    for _ in range(2):
        threshold = threshold_otsu(values)
        # Opening cuts off the scanner table. 3 steps: using 5 changes at most 0.03% of a training picture.
        parts = label(ndi.binary_opening(raw > threshold, iterations=3))
        body = ndi.binary_fill_holes(parts == np.bincount(parts.ravel())[1:].argmax() + 1)  # largest part
        # Some scanners pad everything outside a circle, and a circle covers pi/4 of its square.
        # A "body" that big is the circle itself, so threshold again inside it.
        if body.mean() < np.pi / 4:
            break
        values = values[values > threshold]
    return body


def to_grey(raw):
    """8-bit picture: the body's 1st to 99.7th percentile is stretched to 0-255, outside is black.

    The limits come from each scan itself, so no fixed scanner units are needed.
    1 and 99.7 are common choices that ignore a few extreme pixels; they were not tuned.
    """
    body = body_mask(raw)
    low, high = np.percentile(raw[body], [1, 99.7])
    stretched = np.clip((raw - low) / (high - low), 0, 1) * 255
    return np.round(stretched * body).astype(np.uint8)


def show_normalisation(slices):
    """One slice of each training patient, before and after normalisation."""
    first = {}
    for s in slices:
        first.setdefault(int(s["case"]), s["raw"])
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for (case, raw), before, after in zip(first.items(), axes.flat[0::2], axes.flat[1::2]):
        before.imshow(raw, cmap="gray")
        before.set_title(f"Case {case}: raw")
        after.imshow(to_grey(raw), cmap="gray", vmin=0, vmax=255)
        after.set_title(f"Case {case}: normalised")
    for ax in axes.flat:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "normalisation.png", dpi=100)


def main():
    RESULTS.mkdir(exist_ok=True)
    training = load_slices()
    print(f"Training slices: {len(training)} | Test slices: {len(load_slices(test=True))}")
    show_normalisation(training)
    plt.show()


if __name__ == "__main__":
    main()
