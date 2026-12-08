"""Phase 1: image enhancement of kidney CT slices (KiTS23), tumor.

Run from this folder:  python phase1.py              (results and figures, about 2 minutes)
                       python phase1.py --settings   (also redo the settings comparison, about 20 minutes)

1. Normalise each raw slice to an 8-bit picture.
2. Six enhancement methods, each applied to that picture on its own (not one after another).
3. Choose each method's settings on the training patients.
4. Compare the six on the test patients with PSNR and CNR; the best one goes to Phase 2.

The tumor and kidney masks are only used to measure results, never as an input to a method.
"""
import sys
from itertools import product
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
TEST_CASES = (104, 107, 111, 112)   # patients kept for testing; no setting is chosen on them

# Settings. Unless a comment says otherwise, each value is the winner of compare_settings().
SIGMA = 0.5          # Gaussian: spread of the weights
WINDOW = 3            # Gaussian: smallest window within 1 grey level of a 25 x 25 one on training slices
KAPPA = 20           # anisotropic: grey-level step treated as an edge
ITERATIONS = 5      # anisotropic: rounds of smoothing
GAMMA = 0.2          # anisotropic: fixed, stable up to 0.25 with 4 neighbours (Perona & Malik 1990)
CLIP = 1.0           # CLAHE: limit on how strongly a tile's contrast is stretched
TILES = 8            # CLAHE: the picture is cut into TILES x TILES tiles
BW_CUTOFF = 120      # Butterworth: frequency kept at half strength, in cycles per picture width
BW_ORDER = 1         # Butterworth: how sharply it cuts
LOW_GAIN = 0.7       # homomorphic: gain for slow changes (shading)
HIGH_GAIN = 1.5      # homomorphic: gain for fast changes (detail)
HM_CUTOFF = 6        # homomorphic: where slow turns into fast, in cycles per picture width

MIN_PIXELS = 100     # CNR is skipped for smaller regions (their spread means little); not tuned


# ---------- Loading and normalisation ----------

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


def body_of(image):
    """Body area of a normalised picture (gas holes inside the body count as body)."""
    return ndi.binary_fill_holes(image > 0)


def to_uint8(values, image):
    """Round a method's result to 8 bits and keep the background of the input picture black."""
    return np.round(np.clip(values, 0, 255)).astype(np.uint8) * body_of(image)


# ---------- Spatial filters ----------

def gaussian(image, sigma=SIGMA, window=WINDOW):
    """Weighted average: nearby pixels count more than far ones. window=0 means 3 sigma each side."""
    return to_uint8(cv2.GaussianBlur(image, (window, window), sigma), image)


def anisotropic(image, kappa=KAPPA, iterations=ITERATIONS):
    """Perona-Malik diffusion: smooth flat areas but hardly smooth across edges.

    Written here because neither scikit-image nor our OpenCV build provides it.
    Each round, every pixel moves towards its 4 neighbours. A neighbour's weight is
    exp(-(difference / kappa) ** 2): near 1 for noise, near 0 across an edge.
    """
    output = image.astype(float)
    for _ in range(iterations):
        padded = np.pad(output, 1, mode="edge")   # border pixels see themselves, not the other side
        neighbours = (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:])
        output = output + GAMMA * sum((n - output) * np.exp(-((n - output) / kappa) ** 2) for n in neighbours)
    return to_uint8(output, image)


# ---------- Histogram methods ----------

def equalise(image):
    """Histogram equalisation of the body pixels only (the black background would dominate)."""
    inside = body_of(image)
    output = np.zeros_like(image)
    output[inside] = cv2.equalizeHist(image[inside].reshape(-1, 1)).ravel()
    return output


def clahe(image, clip=CLIP, tiles=TILES):
    """Equalisation tile by tile, with a limit on the stretch so noise is not blown up."""
    return to_uint8(cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(image), image)


# ---------- Frequency-domain filters ----------

def frequency_filter(image, transfer):
    """Take the 2D DFT, multiply by transfer(distance from zero frequency), transform back.

    The picture is first mirrored to twice its size, so one edge cannot wrap round onto
    the opposite edge. distance is in cycles per picture width.
    """
    rows, cols = image.shape
    mirrored = np.pad(image.astype(float), ((0, rows), (0, cols)), mode="symmetric")
    distance = np.hypot(np.fft.fftfreq(2 * rows)[:, None] * rows, np.fft.fftfreq(2 * cols) * cols)
    return np.real(np.fft.ifft2(np.fft.fft2(mirrored) * transfer(distance)))[:rows, :cols]


def butterworth(image, cutoff=BW_CUTOFF, order=BW_ORDER):
    """Butterworth low-pass, H = 1 / (1 + (D / cutoff) ** (2 * order)): removes fine grain."""
    return to_uint8(frequency_filter(image, lambda d: 1 / (1 + (d / cutoff) ** (2 * order))), image)


def homomorphic(image, low=LOW_GAIN, high=HIGH_GAIN, cutoff=HM_CUTOFF):
    """Reduce slow shading and boost detail, working on the logarithm of the picture.

    H = (high - low) * (1 - exp(-D^2 / cutoff^2)) + low.  Our one change from the textbook:
    the average (D = 0) keeps gain 1, so the picture does not become much darker.
    """
    def transfer(distance):
        gain = (high - low) * (1 - np.exp(-(distance / cutoff) ** 2)) + low
        gain[0, 0] = 1
        return gain
    return to_uint8(np.expm1(frequency_filter(np.log1p(image.astype(float)), transfer)), image)


def log_spectrum(image):
    """Log-magnitude of the 2D DFT with zero frequency in the centre."""
    return np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(image))))


METHODS = {
    "Gaussian": gaussian,
    "Anisotropic diffusion": anisotropic,
    "Histogram equalisation": equalise,
    "CLAHE": clahe,
    "Butterworth low-pass": butterworth,
    "Homomorphic": homomorphic,
}


# ---------- Measuring ----------

def psnr(original, output):
    """10 log10(255^2 / mean squared change), over the body. Higher = changed less."""
    inside = body_of(original)
    error = np.mean((original[inside].astype(float) - output[inside]) ** 2)
    return 10 * np.log10(255**2 / error) if error else np.inf


def cnr(output, tumor, kidney):
    """|mean tumor - mean healthy kidney| / spread of healthy kidney. Higher = tumor stands out more."""
    healthy = kidney & ~tumor
    if min(tumor.sum(), healthy.sum()) < MIN_PIXELS:
        return np.nan
    return abs(output[tumor].mean() - output[healthy].mean()) / output[healthy].std()


def evaluate(slices, images, method, **settings):
    """PSNR and CNR of one method on every slice."""
    rows = []
    for s, image in zip(slices, images):
        output = method(image, **settings)
        rows.append({"case": int(s["case"]), "slice": int(s["z"]),
                     "PSNR": psnr(image, output), "CNR": cnr(output, s["tumor"], s["kidney"])})
    return pd.DataFrame(rows)


def best_first(table):
    """Rank on PSNR and on CNR, average the two ranks; a tie goes to the higher PSNR (change less)."""
    score = (table["PSNR"].rank() + table["CNR"].rank()) / 2
    return table.assign(Score=score).sort_values(["Score", "PSNR"], ascending=False)


# ---------- Choosing the settings (training patients only) ----------

# Values tried: from mild to strong around commonly used ones. Not every possible value.
CHOICES = {
    "Gaussian": {"sigma": [0.5, 1, 1.5, 2, 3]},
    "Anisotropic diffusion": {"kappa": [10, 20, 30, 40], "iterations": [5, 10, 20]},
    "CLAHE": {"clip": [1.0, 2.0, 3.0, 4.0], "tiles": [4, 8, 16]},
    "Butterworth low-pass": {"cutoff": [30, 60, 90, 120], "order": [1, 2, 3]},
    "Homomorphic": {"low": [0.3, 0.5, 0.7], "high": [1.5, 2.0, 3.0], "cutoff": [6, 15, 30]},
}


def compare_settings(slices, images):
    """Try every combination of CHOICES; return the tables (best first) and the winners."""
    tables, winners = [], {}
    for name, choices in CHOICES.items():
        extra = {"window": 0} if name == "Gaussian" else {}   # window follows sigma while comparing
        rows = []
        for values in product(*choices.values()):
            settings = dict(zip(choices, values))
            scores = evaluate(slices, images, METHODS[name], **settings, **extra)
            rows.append({**settings, "PSNR": scores["PSNR"].mean(), "CNR": scores["CNR"].mean()})
        table = best_first(pd.DataFrame(rows))
        winners[name] = {key: table[key].iloc[0].item() for key in choices}
        print(f"\n{name}: settings on the training slices, best first")
        print(table.round(4).to_string(index=False))
        tables.append(table.assign(Method=name))
    return pd.concat(tables), winners


# ---------- Comparing the six methods (test patients) ----------

def compare_methods(slices, images):
    """Mean PSNR and CNR of the six methods, best first, with the unchanged picture as baseline."""
    per_slice = pd.concat([evaluate(slices, images, method).assign(Method=name)
                           for name, method in METHODS.items()])
    table = best_first(per_slice.groupby("Method")[["PSNR", "CNR"]].mean()).reset_index()
    original = evaluate(slices, images, lambda image: image)
    table.loc[len(table)] = ["Original (baseline)", np.nan, original["CNR"].mean(), np.nan]
    return table, per_slice


# ---------- Figures ----------

def save(fig, name, show=False):
    fig.tight_layout()
    fig.savefig(RESULTS / f"{name}.png", dpi=100)
    if not show:
        plt.close(fig)


def show_pictures(rows, name, show=False):
    """A grid of grey pictures; rows is a list of lists of (picture, title)."""
    fig, axes = plt.subplots(len(rows), max(map(len, rows)), squeeze=False,
                             figsize=(3.2 * max(map(len, rows)), 3.4 * len(rows)))
    for ax in axes.flat:
        ax.axis("off")
    for axes_row, row in zip(axes, rows):
        for ax, (picture, title) in zip(axes_row, row):
            ax.imshow(picture, cmap="gray", **({"vmin": 0, "vmax": 255} if picture.dtype == np.uint8 else {}))
            ax.set_title(title, fontsize=10)
    save(fig, name, show)


def close_up(sample):
    """A 120 x 120 window around the tumor (the mask only decides where to look)."""
    row, col = (int(i) for i in ndi.center_of_mass(sample["tumor"]))
    return np.s_[max(row - 60, 0):row + 60, max(col - 60, 0):col + 60]


def file_name(text):
    return text.lower().replace(" ", "_").replace("-", "_")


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
    save(fig, "normalisation")


def show_settings(sample):
    """Close-ups showing what each setting does, changing one at a time from the values in use."""
    image, zoom = to_grey(sample["raw"]), close_up(sample)
    for name, choices in CHOICES.items():
        rows = [[(image[zoom], "Original")] +
                [(METHODS[name](image, **{key: v}, **({"window": 0} if key == "sigma" else {}))[zoom], f"{key} = {v}")
                 for v in values]
                for key, values in choices.items()]
        show_pictures(rows, f"settings_{file_name(name)}")


def show_methods(slices, images):
    """Before and after for every method, then all six side by side for each test patient."""
    sample, image = slices[0], images[0]
    zoom = close_up(sample)
    for name, method in METHODS.items():
        output = method(image)
        show_pictures([[(image, "Original"), (output, name)],
                       [(image[zoom], "Original, close-up"), (output[zoom], f"{name}, close-up")]],
                      file_name(name))
    rows, seen = [], set()
    for s, image in zip(slices, images):
        if int(s["case"]) not in seen:
            seen.add(int(s["case"]))
            rows.append([(image, f"Case {int(s['case'])}: original")] +
                        [(method(image), name) for name, method in METHODS.items()])
    show_pictures(rows, "six_methods", show=True)


def show_histograms(image):
    """Histogram of the body pixels before and after every method."""
    inside = body_of(image)
    outputs = {"Original": image, **{name: method(image) for name, method in METHODS.items()}}
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
    for ax, (name, output) in zip(axes.flat, outputs.items()):
        ax.bar(range(256), np.bincount(output[inside], minlength=256), width=1)
        ax.set_title(name)
        ax.set_xlabel("Grey level")
        ax.set_ylabel("Pixels")
    axes.flat[-1].axis("off")
    save(fig, "histograms")


def show_spectra(image):
    """The picture and its log spectrum: original and after the two frequency filters."""
    pictures = [(image, "Original"), (butterworth(image), "Butterworth low-pass"), (homomorphic(image), "Homomorphic")]
    show_pictures([pictures, [(log_spectrum(p), f"Spectrum: {title}") for p, title in pictures]], "spectra")


def show_scores(table):
    """Bar charts of the comparison table."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, score in zip(axes, ["PSNR", "CNR"]):
        rows = table.dropna(subset=[score])
        ax.bar(rows["Method"], rows[score])
        ax.set_title(f"Mean {score} on the test slices (higher is better)")
        ax.set_ylabel("PSNR (dB)" if score == "PSNR" else "CNR")
        ax.tick_params(axis="x", rotation=35)
        plt.setp(ax.get_xticklabels(), ha="right")
    save(fig, "scores", show=True)


def save_test_images(slices, images):
    """The test slices as ordinary PNG files, each with its true tumor mask."""
    folder = ROOT / "test_images"
    folder.mkdir(exist_ok=True)
    for s, image in zip(slices, images):
        name = f"case{int(s['case'])}_z{int(s['z']):03d}"
        cv2.imwrite(str(folder / f"{name}.png"), image)
        cv2.imwrite(str(folder / f"{name}_tumor_mask.png"), s["tumor"].astype(np.uint8) * 255)


def main():
    RESULTS.mkdir(exist_ok=True)
    training, test = load_slices(), load_slices(test=True)
    training_images = [to_grey(s["raw"]) for s in training]
    test_images = [to_grey(s["raw"]) for s in test]
    print(f"Training slices: {len(training)} | Test slices: {len(test)}")

    if "--settings" in sys.argv:
        settings_table, winners = compare_settings(training, training_images)
        settings_table.to_csv(RESULTS / "settings_comparison.csv", index=False)
        print("\nWinning settings:", winners)

    table, per_slice = compare_methods(test, test_images)
    table.to_csv(RESULTS / "method_comparison.csv", index=False)
    per_slice.to_csv(RESULTS / "scores_per_slice.csv", index=False)
    print("\nThe six methods on the test slices, best first")
    print(table.round(4).to_string(index=False))
    print("\nBest method:", table["Method"].iloc[0])

    save_test_images(test, test_images)
    show_normalisation(training)
    show_settings(training[0])
    show_methods(test, test_images)
    show_histograms(test_images[0])
    show_spectra(test_images[0])
    show_scores(table)
    plt.show()


if __name__ == "__main__":
    main()
