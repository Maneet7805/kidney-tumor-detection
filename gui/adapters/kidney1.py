"""Kidney 1 (Abdul): contrast stretch + bilateral, global threshold vs Canny, k-NN."""
import numpy as np
import pandas as pd

from .common import DATA, MEMBERS, bar, csv_table, data, feature_page, img, grey_table, item, page, phase1_pages, pretty, table
import config
from src import metrics, pipeline, phase1_enhancement

NAME = "Kidney 1 (Abdul)"
ORGAN = "kidney"
HOME = MEMBERS / "kidney1"
TABLES = HOME / "results" / "tables"
PICTURES = DATA / "kidney1"          # train/ and test/: case_XXXXX_zNNN.npz, already in the shared orientation


def _load(path):
    """One slice as the window's Open image reads it: raw values, kidney truth, tumour truth (label 2 or 3)."""
    def load():
        with np.load(path) as z:
            return data(z["hu"], z["kidney_mask"] > 0, z["label_map"] >= 2)
    return load


def items():
    """Every slice in data/kidney1/test and train. Labelled with my own slice number (slice_index inside the
    file), as in my result tables, so check.py can compare them; the file names use the shared slice number."""
    found = []
    for split in ("test", "train"):
        for p in sorted((PICTURES / split).glob("case_*_z???.npz")):
            with np.load(p) as z:
                label = f"case_{int(z['case_id']):05d}_slice_{int(z['slice_index']):03d}"
            found.append(item(label, split, _load(p)))
    return found


def _run(d):
    return pipeline.run_in_shared_orientation(d["raw"], d["kidney"])     # mirrors in and out itself


def segment(d):
    return _run(d)["mask"]


def pages(d):
    r = _run(d)
    truth, raw, grey, mask = d["kidney"], d["raw"], r["normalised"], r["mask"]
    p1 = r["phase1"]
    low, high = r["normalisation_limits"]
    seg = r["segmentation"]
    a, b = seg["global_threshold"], seg["canny"]
    ring = None if truth is None or not truth.any() else metrics.make_background_ring(truth, config.CNR_BACKGROUND_RING_PX)

    out = {"P1-1": page([img("Raw CT slice", raw), img("Body area", r["body"]), img("Grey (0-255)", grey)],
                        [hist_raw(raw, low, high), hist_grey(grey)],
                        tables=[grey_table(raw, grey)])}
    out.update(phase1_pages(grey, truth, {
        "P1-2a": [("Median", p1["median"]), ("Bilateral", p1["bilateral"])],
        "P1-2b": [("Histogram equalisation", p1["histogram_equalisation"]), ("CLAHE", p1["clahe"])],
        "P1-3": [("Gaussian low-pass", p1["gaussian_lowpass"]), ("Homomorphic", p1["homomorphic"])]},
        metrics.psnr, lambda x: None if ring is None else metrics.cnr(x, truth, ring),
        phase1_enhancement.dft_log_magnitude_spectrum))

    means = pd.read_csv(TABLES / "step2_phase1_comparison.csv").query("split == 'all' and algorithm != 'normalised_input'")
    out["P1-4"] = page([img("Original grey", grey), img(f"Winner: {pretty(r['phase1_choice'])}", p1[r["phase1_choice"]])],
                       [bar("Mean PSNR (all images)", means.algorithm, means.psnr_mean),
                        bar("Mean CNR (all images)", means.algorithm, means.cnr_mean)],
                       tables=[table(["All images", "PSNR", "CNR"], means[["algorithm", "psnr_mean", "cnr_mean"]].itertuples(index=False))],
                       note="Averages of all images. The winner was picked earlier on the training images only.")

    out["P2-1"] = page([img("Grey image", grey), img("Global threshold (body)", r["body_before_cleanup"]),
                        img("Background removed", r["body"])])
    out["P2-2"] = page([img("Input (bilateral)", p1["bilateral"]),
                        img("A: global threshold", a["final_without_morphology"], truth),
                        img("B: Canny", b["final_without_morphology"], truth)])
    out["P2-3"] = page(*[[img(f"{name}: {step}", m) for step, m in s["steps"].items()]
                         for name, s in (("A", a), ("B", b))])

    rows, result_rows = [], []
    for name, key, s in (("A (threshold)", "global_threshold", a), ("B (Canny, final)", "canny", b)):
        sc = None if r["scores"] is None else r["scores"]["segmentation"][key]
        rows.append([name] + ([None, None] if sc is None else [sc["dice"], sc["iou"]]))
        result_rows.append(img(name, grey, truth, s["final"]))
    out["P2-4"] = page(result_rows + [img("Final mask", mask)],
                       tables=[table(["This image", "Dice", "IoU"], rows),
                               csv_table(TABLES / "final_segmentation_summary.csv",
                                         ["algorithm", "split", "n_slices", "dice_mean", "iou_mean"])])

    out["P3-1"] = feature_page(img("Our mask (red), doctor (green)", grey, truth, mask), r["features"],
                               r["predictions"], {"has_kidney": None if truth is None else truth.any(),
                                                  "has_tumor": None if d["tumor"] is None else d["tumor"].any()})
    rank = pd.read_csv(TABLES / "phase3_feature_ranking.csv").head(10)
    out["P3-2"] = page([bar("Random Forest importance (top 10)", rank.feature, rank.rf_importance)],
                       tables=[csv_table(TABLES / "phase3_classification_results.csv",
                                         ["target", "evaluation", "true_negatives", "false_positives", "false_negatives",
                                          "true_positives", "accuracy", "sensitivity", "specificity", "f1"])])
    out["P3-3"] = page(tables=[csv_table(TABLES / "phase3_classifier_comparison.csv",
                                         ["Target", "Evaluation", "Model", "Accuracy", "Sensitivity", "Specificity", "F1"])])
    return out


def hist_raw(raw, low, high):
    return ("hist", "Raw values (red = limits used)", raw.ravel(), (low, high))


def hist_grey(grey):
    return ("hist", "After", grey.ravel(), ())
