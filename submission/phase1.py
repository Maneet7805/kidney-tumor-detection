"""Phase 1: image enhancement of kidney CT slices (KiTS23).

Run from this folder:  python phase1.py
"""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TEST_CASES = (104, 107, 111, 112)   # patients kept for testing; no setting is chosen on them

# Gaussian filter
SIGMA = 1.5    # starting value; the settings comparison has not chosen it yet
WINDOW = 9     # at sigma 1.5, same output as 11x11 on all training slices (7x7 differs by up to 4 levels)

# Anisotropic diffusion
KAPPA = 20        # grey-level step treated as an edge; starting value, not chosen yet
ITERATIONS = 10   # rounds of smoothing; starting value, not chosen yet
GAMMA = 0.2       # share of change applied per round; stable up to 0.25 with 4 neighbours (Perona & Malik 1990)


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
    Known limit: a lot of bowel gas lowers the 1st percentile, which makes the tissue paler.
    """
    body = body_mask(raw)
    low, high = np.percentile(raw[body], [1, 99.7])
    stretched = np.clip((raw - low) / (high - low), 0, 1) * 255
    return np.round(stretched * body).astype(np.uint8)


def keep_background_black(output, image):
    """Filtering can smear grey into the black background; blank it again (gas inside the body is kept)."""
    return output * ndi.binary_fill_holes(image > 0)


def gaussian(image):
    """Remove noise with a weighted average: nearby pixels count more than far ones."""
    return keep_background_black(cv2.GaussianBlur(image, (WINDOW, WINDOW), SIGMA), image)


def anisotropic(image):
    """Perona-Malik diffusion: smooth flat areas but hardly smooth across edges.

    Written here because neither scikit-image nor our OpenCV build provides it.
    Each round, every pixel moves towards its 4 neighbours. A neighbour's weight is
    exp(-(difference / KAPPA) ** 2): near 1 for noise, near 0 across an edge.
    """
    output = image.astype(float)
    for _ in range(ITERATIONS):
        padded = np.pad(output, 1, mode="edge")   # border pixels see themselves, not the other side
        neighbours = (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:])
        change = sum((n - output) * np.exp(-((n - output) / KAPPA) ** 2) for n in neighbours)
        output = output + GAMMA * change
    return keep_background_black(np.round(output).astype(np.uint8), image)


def show_method(name, method, sample):
    """One slice before and after a method, with a close-up around the tumor (mask used for display only)."""
    before = to_grey(sample["raw"])
    after = method(before)
    row, col = (int(i) for i in ndi.center_of_mass(sample["tumor"]))
    zoom = np.s_[max(row - 60, 0):row + 60, max(col - 60, 0):col + 60]
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    panels = [(before, "Original"), (after, name), (before[zoom], "Original, close-up"), (after[zoom], f"{name}, close-up")]
    for ax, (picture, title) in zip(axes.flat, panels):
        ax.imshow(picture, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name.lower().replace(' ', '_')}.png", dpi=100)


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
    show_method("Gaussian", gaussian, training[0])
    show_method("Anisotropic", anisotropic, training[0])
    plt.show()


if __name__ == "__main__":
    main()
