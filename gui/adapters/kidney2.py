"""Kidney 2 (Suhail): bilateral, LoG vs split-and-merge, SVM."""
import joblib
import numpy as np
import pandas as pd

from .common import (MEMBERS, bar, csv_table, data, feature_page, hist, img, item, mask_png, page, phase1_pages,
                     read_png, scores, table, grey_table, pretty)
import phase1_enhance as p1
import phase2_segment as p2
import phase3_classify as p3
from predict import load_settings

NAME = "Kidney 2 (Suhail)"
ORGAN = "kidney"
HOME = MEMBERS / "kidney2"
OUT = HOME / "outputs"
SETTINGS = load_settings()
# joblib files can run code when loaded: these are our own teammates' models from their repos, nothing else
MODELS = joblib.load(OUT / "phase3_svm_models.joblib")


def _load(path):
    def load():
        grey = read_png(path)
        return data(grey, mask_png(path.parent.parent / "masks" / path.name),
                    mask_png(HOME / "dataset" / "tumor_masks" / path.name), grey=grey)
    return load


def items():
    return [item(p.stem, split, _load(p))
            for split in ("test", "train")
            for p in sorted((HOME / "dataset" / split / "images").glob("*.png"))]


def _grey(d):
    """Own PNGs are used as they are; other slices are scaled the way get_my_images.to_grey does it."""
    if d.get("grey") is not None:
        return d["grey"]
    lo, hi = np.percentile(d["raw"], [0.5, 99.5])
    return (np.clip((d["raw"] - lo) / (hi - lo + 1e-8), 0, 1) * 255).astype(np.uint8)


def segment(d):
    enhanced = p1.enhance(_grey(d), SETTINGS["enhancement"])
    return p2.segment(enhanced, SETTINGS["segmentation"], **SETTINGS["params"])[0]


def _dice_iou(mask, truth):
    return p2.dice(mask, truth), p2.iou(mask, truth)


def pages(d):
    grey, truth = _grey(d), d["kidney"]
    body = p1.body_mask(grey)
    outputs = {name: p1.enhance(grey, name) for name in p1.FUNCTIONS}
    enhanced = outputs[SETTINGS["enhancement"]]
    ring = None if truth is None or not truth.any() else p1.surrounding_ring(truth, body)
    cnr = lambda x: None if ring is None else p1.cnr(x, truth, ring)

    lo, hi = np.percentile(d["raw"], [0.5, 99.5])
    out = {"P1-1": page([img("Input slice", d["raw"]), img("Body area", body), img("Grey (0-255)", grey)],
                        [hist("Input values (red = 0.5 / 99.5 percentile)", d["raw"], (lo, hi)), hist("Grey", grey)],
                        tables=[grey_table(d["raw"], grey)],
                        note="Suhail's own images are saved already scaled to 0-255, so input and grey look the same.")}
    out.update(phase1_pages(grey, truth, {
        "P1-2a": [("Bilateral", outputs["bilateral"]), ("Gaussian", outputs["gaussian"])],
        "P1-2b": [("Histogram equalisation", outputs["he"]), ("CLAHE", outputs["clahe"])],
        "P1-3": [("Butterworth low-pass", outputs["butterworth"]), ("Gaussian high-pass", outputs["gaussian_hpf"])]},
        p1.psnr, cnr, p1.log_spectrum))

    means = pd.read_csv(OUT / "phase1_psnr_cnr.csv")
    out["P1-4"] = page([img("Original grey", grey), img(f"Winner: {pretty(SETTINGS['enhancement'])}", enhanced)],
                       [bar("Mean PSNR", means.algorithm, means.psnr), bar("Mean CNR", means.algorithm, means.cnr)],
                       tables=[csv_table(OUT / "phase1_psnr_cnr.csv", ["algorithm", "psnr", "cnr", "rank_sum"])],
                       note="Suhail's choice: the winner saved in outputs/settings.json (lowest rank_sum is best).")

    results = {}
    for method in ("log", "split_merge"):
        params = SETTINGS["params"] if method == SETTINGS["segmentation"] else {}
        results[method] = p2.segment(enhanced, method, **params)
    anatomy = results["log"][2]
    zone = p2.kidney_zone(grey.shape, anatomy)
    final = results[SETTINGS["segmentation"]][0]
    out["P2-1"] = page([img("Input (Phase 1 winner)", enhanced), img("Body", body), img("Kidney search zone", zone)])
    note = "" if SETTINGS["segmentation"] == "log" else "B uses the default settings."
    out["P2-2"] = page([img("Input", enhanced), img("A: LoG, before the position rule", results["log"][1], truth),
                        img("B: split and merge", results["split_merge"][1], truth)],
                       note=note or "Method B runs with the defaults in Suhail's code (only A's tuned settings were saved).")
    out["P2-3"] = page(*[[img(f"{name}: candidates", results[m][1]), img(f"{name}: after the rule", results[m][0])]
                         for name, m in (("A", "log"), ("B", "split_merge"))])
    rows, pictures = [], []
    for name, m in (("A (LoG)", "log"), ("B (split and merge)", "split_merge")):
        rows.append([name, *scores(results[m][0], truth, _dice_iou)])
        pictures.append(img(name, grey, truth, results[m][0]))
    out["P2-4"] = page(pictures + [img("Final mask", final)],
                       tables=[table(["This image", "Dice", "IoU"], rows), csv_table(OUT / "phase2_dice_iou.csv")])

    features = p3.feature_values(grey, final)
    vector = np.array([features[c] for c in p3.FEATURES])[None]
    pred = {f"has_{k.lower().replace('has_', '')}": int(m.predict(vector)[0]) for k, m in MODELS.items()}
    out["P3-1"] = feature_page(img("Our mask (red), doctor (green)", grey, truth, final), features, pred,
                               {"has_kidney": None if truth is None else truth.any(),
                                "has_tumor": None if d["tumor"] is None else d["tumor"].any()})
    out["P3-2"] = page(tables=[csv_table(OUT / "phase3_metrics.csv",
                                         ["target", "accuracy", "recall", "specificity", "f1", "cv_accuracy"])],
                       note="Suhail uploaded no feature ranking.")
    out["P3-3"] = page(note="Suhail uploaded one classifier (SVM), so there is nothing to compare here yet.")
    return out
