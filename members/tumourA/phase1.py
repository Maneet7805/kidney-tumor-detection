"""Phase 1: image enhancement of kidney CT slices (KiTS23), tumor.

Run from this folder:  python phase1.py              (results, then a window with one tab per step)
                       python phase1.py --settings   (also redo the settings comparison, about 20 minutes)

1. Normalise each raw slice to an 8-bit picture.
2. Six enhancement methods, each applied to that picture on its own (not one after another).
3. Choose each method's settings on the training patients.
4. Measure the six with PSNR and CNR. The one passed to Phase 2 is chosen on the training patients
   slices: highest CNR among those with PSNR of at least the grain level (35 on these slices) (pick_method); the test patients only report scores.

The tumor and kidney masks are only used to measure results, never as an input to a method.
"""
import sys
import tkinter as tk
from itertools import product
from pathlib import Path
from tkinter import ttk

import cv2
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label
from skimage.morphology import disk

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data" / "tumourA"   # the slices and masks: data/tumourA/ at the top of the repo
RESULTS = ROOT / "results"
TEST_CASES = (135, 274, 427)           # patients kept for testing; no setting is chosen on them

# Settings. Unless a comment says otherwise, each value is the winner of compare_settings().
SIGMA = 0.5          # Gaussian: spread of the weights
WINDOW = 3            # Gaussian: smallest window within 1 grey level of a 25 x 25 one on training slices
KAPPA = 10           # anisotropic: grey-level step treated as an edge
ITERATIONS = 5      # anisotropic: rounds of smoothing
GAMMA = 0.2          # anisotropic: fixed, stable up to 0.25 with 4 neighbours (Perona & Malik 1990)
CLIP = 1.0           # CLAHE: limit on how strongly a tile's contrast is stretched
TILES = 8            # CLAHE: the picture is cut into TILES x TILES tiles
BW_CUTOFF = 120    # Butterworth: frequency kept at half strength, in cycles per picture width
BW_ORDER = 1         # Butterworth: how sharply it cuts
LOW_GAIN = 0.7       # homomorphic: gain for slow changes (shading)
HIGH_GAIN = 1.5      # homomorphic: gain for fast changes (detail)
HM_CUTOFF = 6        # homomorphic: where slow turns into fast, in cycles per picture width

BODY_CLOSE = 10      # normalisation: closing radius that repairs the body mask
LOW_PCT, HIGH_PCT = 1, 99.5   # normalisation: tissue percentiles that become 0 and 255
MIN_PSNR = 35  # a method may not change the picture more than the grain in it; see grain_psnr() (32 on the first image set)
PNG_OFFSET = 2048    # added by prepare_data.py so raw values fit in a 16-bit PNG
MIN_PIXELS = 100     # CNR is skipped for smaller regions (their spread means little); not tuned


# ---------- Loading and normalisation ----------

def load_slices(test=False):
    """The saved slices of the training patients, or of the test patients."""
    slices = []
    for path in sorted((DATA / "slices").glob("case_*_z???.png")):
        case, z = int(path.stem[5:10]), int(path.stem[-3:])
        if (case in TEST_CASES) != test:
            continue
        image, kidney, tumor = (cv2.imread(str(path.with_name(f"{path.stem}{part}.png")), cv2.IMREAD_UNCHANGED)
                                for part in ("", "_kidney", "_tumor"))
        slices.append({"raw": image.astype(np.float32) - PNG_OFFSET, "kidney": kidney > 0,
                       "tumor": tumor > 0, "case": case, "z": z})
    return slices


def body_mask(raw, with_threshold=False):
    """True where the patient is, found from the picture's own values (Otsu threshold)."""
    values = raw.ravel()
    for _ in range(2):
        threshold = threshold_otsu(values)
        # Opening cuts off the scanner table. 3 steps: using 5 changes at most 0.03% of a training picture.
        mask = ndi.binary_opening(raw > threshold, iterations=3)
        # Closing + hole fill, so bowel gas cannot split the body into pieces.
        mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, disk(BODY_CLOSE))
        parts = label(ndi.binary_fill_holes(mask))
        body = ndi.binary_fill_holes(parts == np.bincount(parts.ravel())[1:].argmax() + 1)  # largest part
        # Some scanners pad everything outside a circle. That circle touches all four picture edges,
        # which a body does not, so in that case threshold again inside it.
        if not (body[0].any() and body[-1].any() and body[:, 0].any() and body[:, -1].any()):
            break
        values = values[values > threshold]
    return (body, threshold) if with_threshold else body


def stretch_limits(raw):
    """The body and the two raw values that become 0 and 255 (air and gas are not counted)."""
    body, air_cut = body_mask(raw, with_threshold=True)
    inside = raw[body]
    low, high = np.percentile(inside[inside > air_cut], [LOW_PCT, HIGH_PCT])
    return body, low, high


def to_grey(raw):
    """8-bit picture: the body tissue's 1st to 99.5th percentile is stretched to 0-255, outside is black.

    The limits come from each scan itself, so no fixed scanner units are needed. Air and gas inside the
    body are left out of the percentiles, otherwise the same tissue gets a different grey on each slice.
    The percentiles and the closing size were chosen on the training slices.
    """
    body, low, high = stretch_limits(raw)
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
    """|mean tumor - mean healthy kidney| / spread of healthy kidney. Higher = tumor stands out more.

    The brief's "soft tissue vs surrounding background" read as tumor vs the kidney around it: body vs
    outside air would score every method high and say nothing about whether the tumor is easier to see.
    """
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


def grain_psnr(slices, images):
    """The PSNR of a change as big as the grain: grey spread in 5 x 5 windows inside the tumour, median over slices."""
    grain = []
    for s, image in zip(slices, images):
        inside = ndi.binary_erosion(s["tumor"], iterations=3)   # leave out the tumour's edge
        if inside.sum() > 100:
            g = image.astype(float)
            spread = np.sqrt(np.maximum(ndi.uniform_filter(g * g, 5) - ndi.uniform_filter(g, 5) ** 2, 0))
            grain.append(np.median(spread[inside]))
    return 20 * np.log10(255 / np.median(grain))


def pick_method(table):
    """Which method goes to Phase 2: the highest CNR among those with PSNR of at least MIN_PSNR."""
    ok = table["PSNR"] >= MIN_PSNR
    return table.assign(Allowed=ok.map({True: "yes", False: "no"})).sort_values(["Allowed", "CNR"], ascending=False)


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
    """Try every combination of CHOICES; return the tables and the winners: the highest CNR among settings that
    pass the PSNR line (17 Dec, alt set: the same line as for the methods, so every method is judged at its best allowed setting)."""
    tables, winners = [], {}
    for name, choices in CHOICES.items():
        extra = {"window": 0} if name == "Gaussian" else {}   # window follows sigma while comparing
        rows = []
        for values in product(*choices.values()):
            settings = dict(zip(choices, values))
            scores = evaluate(slices, images, METHODS[name], **settings, **extra)
            rows.append({**settings, "PSNR": scores["PSNR"].mean(), "CNR": scores["CNR"].mean()})
        table = pd.DataFrame(rows).assign(Allowed=lambda t: t["PSNR"] >= MIN_PSNR).sort_values(["Allowed", "CNR"], ascending=False)
        winners[name] = {key: table[key].iloc[0].item() for key in choices}
        print(f"\n{name}: settings on the training slices, best first")
        print(table.round(4).to_string(index=False))
        tables.append(table.assign(Method=name))
    return pd.concat(tables), winners


# ---------- Comparing the six methods (test patients) ----------

def compare_methods(slices, images):
    """Mean PSNR and CNR of the six methods in the brief's order, with the unchanged picture as baseline."""
    per_slice = pd.concat([evaluate(slices, images, method).assign(Method=name)
                           for name, method in METHODS.items()])
    table = per_slice.groupby("Method")[["PSNR", "CNR"]].mean().reindex(list(METHODS)).reset_index()
    original = evaluate(slices, images, lambda image: image)
    table.loc[len(table)] = ["Original (baseline)", np.nan, original["CNR"].mean()]
    return table, per_slice


# ---------- The Phase 1 window: one tab per step of the brief ----------

def picture(ax, image, title, scale=None):
    """A grey picture; 8-bit pictures use the fixed 0-255 scale so they can be compared."""
    scale = scale or ((0, 255) if image.dtype == np.uint8 else (None, None))
    ax.imshow(image, cmap="gray", vmin=scale[0], vmax=scale[1])
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def histogram(ax, values, title, unit="Grey level"):
    ax.hist(values, bins=256)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(unit)
    ax.set_ylabel("Pixels")


def close_up(sample):
    """A 120 x 120 window around the tumor (the mask only decides where to look)."""
    row, col = (int(i) for i in ndi.center_of_mass(sample["tumor"]))
    return np.s_[max(row - 60, 0):row + 60, max(col - 60, 0):col + 60]


def scores_text(per_slice, sample, name):
    """This slice's PSNR and CNR for one method, as a short line."""
    row = per_slice[(per_slice["case"] == int(sample["case"])) & (per_slice["slice"] == int(sample["z"]))
                    & (per_slice["Method"] == name)].iloc[0]
    contrast = "n/a (region too small)" if np.isnan(row["CNR"]) else f"{row['CNR']:.2f}"
    return f"PSNR {row['PSNR']:.1f} dB, CNR {contrast}"


def normalisation_tab(fig, sample, image):
    """Step 1: the raw slice, the body the stretch is measured in, and the result."""
    raw = sample["raw"]
    body, low, high = stretch_limits(raw)
    axes = fig.subplots(2, 3)
    picture(axes[0, 0], raw, "Raw slice (scanner values)")
    picture(axes[0, 1], body, "Body, found with Otsu")
    picture(axes[0, 2], image, "Normalised to 0-255")
    histogram(axes[1, 0], raw[body], "Raw values inside the body", "Raw value (scanner units)")
    for value in (low, high):
        axes[1, 0].axvline(value, color="red")
    axes[1, 1].axis("off")
    histogram(axes[1, 2], image[body], "Normalised values inside the body")
    fig.suptitle(f"Step 1, normalisation: the body tissue's {LOW_PCT}st percentile ({low:.0f}) becomes 0 and its "
                 f"{HIGH_PCT}th ({high:.0f}) becomes 255 (red lines)")


def comparison_tab(fig, sample, image, per_slice, names, below, question):
    """Steps 2 and 3: the normalised input and two methods on top; below, what they are judged by."""
    pictures = [(image, "Normalised (input)", "")] + [
        (METHODS[name](image), name, "\n" + scores_text(per_slice, sample, name)) for name in names]
    spectrum = log_spectrum(image)
    same_scale = (spectrum.min(), spectrum.max())   # one scale for all three, so darker = removed
    axes = fig.subplots(2, 3)
    for top, bottom, (output, name, scores) in zip(axes[0], axes[1], pictures):
        picture(top, output, name + scores)
        if below == "close-up":
            picture(bottom, output[close_up(sample)], f"{name}: tumor close-up")
        elif below == "histogram":
            histogram(bottom, output[body_of(image)], f"{name}: histogram")
        else:
            picture(bottom, log_spectrum(output), f"{name}: log spectrum", same_scale)
    fig.suptitle(question)


def results_tab(fig, sample, image, table):
    """Step 4: where CNR is measured on this slice, and the scores over all test slices."""
    axes = fig.subplot_mosaic([["regions", "PSNR", "CNR"], ["table", "table", "table"]], height_ratios=[3, 1.4])
    picture(axes["regions"], image, "Where CNR is measured (doctors' masks):\ntumor (green) vs healthy kidney (blue)")
    axes["regions"].contour(sample["kidney"] & ~sample["tumor"], levels=[0.5], colors="blue")
    # green = ground truth, as in brief 7.2 (red is for detected masks); drawn last so its border is complete
    axes["regions"].contour(sample["tumor"], levels=[0.5], colors="green")
    for score in ("PSNR", "CNR"):
        rows = table.dropna(subset=[score])
        ax = axes[score]
        ax.bar_label(ax.bar(rows["Method"], rows[score]), fmt="%.2f", fontsize=8)
        ax.set_title(f"Mean {score} on the test slices (higher is better)", fontsize=10)
        ax.set_ylabel("PSNR (dB)" if score == "PSNR" else "CNR")
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        for label in ax.get_xticklabels():
            label.set_horizontalalignment("right")
    axes["table"].axis("off")
    cells = axes["table"].table(cellText=table.round(3).astype(object).fillna("-").values, cellLoc="center",
                                colLabels=table.columns, loc="center")
    cells.auto_set_font_size(False)   # otherwise matplotlib shrinks the text until it is unreadable
    cells.set_fontsize(10)
    fig.suptitle(f"Step 4, validation: mean PSNR and CNR over all {table.attrs['slices']} test slices. "
                 f"Passed to Phase 2: {table.attrs['winner']} (chosen on the training slices)")


def make_tabs(table, per_slice):
    """Tab name -> function that draws it for one slice. In the brief's order."""
    return {
        "1. Normalisation": normalisation_tab,
        "2a. Noise filtering": lambda fig, s, image: comparison_tab(
            fig, s, image, per_slice, ["Gaussian", "Anisotropic diffusion"], "close-up",
            "Step 2a, noise filtering: which removes noise without blurring the tumor edge?"),
        "2b. Contrast": lambda fig, s, image: comparison_tab(
            fig, s, image, per_slice, ["Histogram equalisation", "CLAHE"], "histogram",
            "Step 2b, contrast: how histogram equalisation and CLAHE spread the greys"),
        "3. Frequency": lambda fig, s, image: comparison_tab(
            fig, s, image, per_slice, ["Butterworth low-pass", "Homomorphic"], "spectrum",
            "Step 3, frequency domain: the log spectrum before and after each filter"),
        "4. Validation": lambda fig, s, image: results_tab(fig, s, image, table),
    }


def save_tabs(tabs, sample, image):
    """Every tab as a PNG for the report, always for the first test slice (a fixed rule)."""
    for name, draw in tabs.items():
        fig = Figure(figsize=(16, 9), layout="constrained")
        draw(fig, sample, image)
        step, title = name.split(". ")
        fig.savefig(RESULTS / f"step{step}_{title.lower().replace(' ', '_')}.png", dpi=100)


def show_window(tabs, slices, images):
    """One window, one tab per step; Previous/Next moves every tab to another test slice."""
    root = tk.Tk()
    root.title("Phase 1: image enhancement (tumor)")
    root.state("zoomed")
    bar = ttk.Frame(root)
    bar.pack(fill="x")
    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True)
    canvases = []
    for name in tabs:
        frame = ttk.Frame(notebook)
        notebook.add(frame, text=name)
        canvas = FigureCanvasTkAgg(Figure(layout="constrained"), frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvases.append(canvas)
    caption = ttk.Label(bar)
    current, outdated = [0], set()

    def draw_open_tab(event=None):
        """Only the tab on screen is drawn; the others wait until they are opened."""
        number = notebook.index("current")
        if number in outdated:
            canvas = canvases[number]
            canvas.figure.clear()
            list(tabs.values())[number](canvas.figure, slices[current[0]], images[current[0]])
            canvas.draw()
            outdated.discard(number)

    def show(step):
        current[0] = (current[0] + step) % len(slices)
        sample = slices[current[0]]
        caption.config(text=f"Test image {current[0] + 1} of {len(slices)}: "
                            f"case {int(sample['case'])}, slice {int(sample['z'])}")
        outdated.update(range(len(canvases)))
        draw_open_tab()

    notebook.bind("<<NotebookTabChanged>>", draw_open_tab)

    ttk.Button(bar, text="< Previous image", command=lambda: show(-1)).pack(side="left")
    caption.pack(side="left", padx=20)
    ttk.Button(bar, text="Next image >", command=lambda: show(1)).pack(side="left")
    show(0)
    root.mainloop()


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

    # the method passed to Phase 2, chosen on training slices so the test slices stay unseen
    assert round(grain_psnr(training, training_images)) == MIN_PSNR   # self-check: the line matches the data
    choice = pick_method(compare_methods(training, training_images)[0].dropna(subset=["PSNR"]))
    choice.to_csv(RESULTS / "method_choice_training.csv", index=False)
    winner = choice["Method"].iloc[0]
    print("\nThe six methods on the training slices, best first")
    print(choice.round(4).to_string(index=False))
    print(f"Passed to Phase 2: {winner}")

    table, per_slice = compare_methods(test, test_images)
    table.to_csv(RESULTS / "method_comparison.csv", index=False)
    per_slice.to_csv(RESULTS / "scores_per_slice.csv", index=False)
    print("\nThe six methods on the test slices (mean over all test slices)")
    print(table.round(4).to_string(index=False))

    save_test_images(test, test_images)
    table.attrs.update(slices=len(test), winner=winner)
    tabs = make_tabs(table, per_slice)
    save_tabs(tabs, test[0], test_images[0])
    print(f"\nSaved: tables, test images and one PNG per tab in {RESULTS}")
    show_window(tabs, test, test_images)

if __name__ == "__main__":
    main()
