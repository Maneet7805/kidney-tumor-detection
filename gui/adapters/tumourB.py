"""Tumour B (Stephie): Phase 1 winner chosen by CNR + PSNR, adaptive local threshold (A) vs marker-controlled
watershed (B) inside spine-based search boxes, Lab 13 classifiers compared.

Stephie's slices are read straight from the scan (no flip), so they are already in the group's orientation."""
import numpy as np
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio

from .common import (DATA, MEMBERS, bar, data, feature_page, grey_table, hist, img, item, page, phase1_pages, scores,
                     table)
import TumourB_Load_Normalise as load
import TumourB_Phase1 as p1
import TumourB_Phase2 as p2
import TumourB_Phase3 as p3

NAME = "Tumour B (Stephie)"
ORGAN = "tumor"
HOME = MEMBERS / "tumourB"
RESULTS = HOME / "TumourB_Output"
NAMES = {"A": "Adaptive local threshold", "B": "Marker-controlled watershed"}   # plain names for the window
CV_F1, TEST_F1 = "CV F1 (train, 5-fold)", "Test F1"
_model = []


def _load(path):
    def read():
        with np.load(path) as z:
            return data(z["original"], z["kidney"], z["tumor"])
    return read


def items():
    """Only for the self-check and check.py: the window itself preloads nothing."""
    return [item(p.stem, split, _load(p)) for split in ("train", "test")
            for p in sorted((DATA / "tumourB" / split).glob("case_*_z???.npz"))]


def _grey(d):
    """0-255 image by Stephie's normaliser (body percentiles of this slice), plus its limits."""
    grey, (low, high) = load.normalise_slice(d["raw"], return_limits=True)
    return grey, low, high


def segment(d):
    enhanced = p1.enhance(_grey(d)[0], p1.read_winner())
    return p2.segment(enhanced, p2.read_winner())[0]


def model():
    """The Phase 3 winner, refitted on the training rows of the saved feature table (as TumourB_Phase3.py does)."""
    if not _model:
        best = pd.read_csv(RESULTS / "05_phase3/phase3_model_comparison.csv").Model.iloc[0]
        train = p3.read_rows(p3.MEMBER).query("split == 'train'")      # my rows of data/shared/group_features.csv
        _model.append((best, p3.pipeline(p3.make_models()[best]).fit(train[p3.FEATURES], train.has_tumor)))
    return _model[0]


def _phase2_means():
    per = pd.read_csv(RESULTS / "04_phase2/phase2_dice_iou_per_image.csv")
    return per.groupby(["set", "strategy"])[["Dice", "IoU"]].mean()


def _counts(rows):
    """Confusion-matrix counts and scores of the chosen model (the window draws the matrix from TN FP FN TP)."""
    a, p = rows.Actual, rows.Predicted
    tn, fp, fn, tp = (int(((a == x) & (p == y)).sum()) for x, y in ((0, 0), (0, 1), (1, 0), (1, 1)))
    return [tn, fp, fn, tp, (tn + tp) / len(rows), tp / (tp + fn), tn / (tn + fp), 2 * tp / (2 * tp + fp + fn)]


def averages():
    """Training and test averages from the saved result files (bottom bar of the window)."""
    p1_all = pd.read_csv(RESULTS / "02_phase1/phase1_metrics_per_image.csv")
    winner = p1.read_winner()
    p1_mean = p1_all[p1_all.Method == winner].groupby("set")[["PSNR", "CNR"]].mean()
    p2_mean = _phase2_means()
    comp = pd.read_csv(RESULTS / "05_phase3/phase3_model_comparison.csv").iloc[0]
    rows = [[label.format(winner), p1_mean.loc[s, "PSNR"], p1_mean.loc[s, "CNR"],
             p2_mean.loc[(s, "A"), "Dice"], p2_mean.loc[(s, "A"), "IoU"],
             p2_mean.loc[(s, "B"), "Dice"], p2_mean.loc[(s, "B"), "IoU"], f1]
            for label, s, f1 in (("Training ({}; Phase 3 cross-validated)", "train", comp[CV_F1]),
                                 ("Test ({})", "test", comp[TEST_F1]))]
    return table(["Average over", "PSNR", "CNR", f"Dice {NAMES['A']}", f"IoU {NAMES['A']}",
                  f"Dice {NAMES['B']}", f"IoU {NAMES['B']}", f"F1 ({comp.Model})"], rows)


def pages(d):
    raw, truth, kidney = d["raw"], d["tumor"], d["kidney"]
    has = truth is not None and truth.any()
    grey, low, high = _grey(d)
    body = load.body_mask(grey)
    out = {"P1-1": page([img("Raw CT slice", raw), img("Body area", load.body_mask(raw, threshold=None)),
                         img("Grey (0-255)", grey)],
                        [hist("Raw values (red = limits)", raw, (low, high)), hist("After", grey[body])],
                        tables=[grey_table(raw, grey)],
                        note=f"Body pixels between the {load.BODY_PERCENTILES[0]}th and {load.BODY_PERCENTILES[1]}th "
                             f"percentile ({low:.0f} to {high:.0f}) are stretched to 0-255.")}

    ring = p1.background_ring(truth, body) if has else None
    cnr = lambda x: p1.cnr(x, truth, ring) if has else None
    psnr = lambda a, b: float(peak_signal_noise_ratio(a, b, data_range=255))
    outs = {name: p1.enhance(grey, name) for name in p1.METHODS}
    pair = lambda *names: [(n, outs[n]) for n in names]
    out.update(phase1_pages(grey, truth if has else kidney, {
        "P1-2a": pair("Anisotropic Diffusion", "Median"), "P1-2b": pair("Histogram Equalisation", "CLAHE"),
        "P1-3": pair("Butterworth LPF", "Homomorphic")}, psnr, cnr, p1.log_magnitude_spectrum))

    winner = p1.read_winner()
    enhanced = outs[winner]
    mine = [(n, psnr(grey, o), cnr(o)) for n, o in outs.items()]
    summary = pd.read_csv(RESULTS / "02_phase1/phase1_summary.csv")[["Rank", "Method", "CNR", "PSNR", "Score"]]
    out["P1-4"] = page([img("Original grey", grey), img(f"Winner: {winner}", enhanced)],
                       [bar("PSNR (this image)", [m[0] for m in mine], [m[1] for m in mine]),
                        bar("CNR (this image)", [m[0] for m in mine], [m[2] or 0 for m in mine])],
                       tables=[table(["This image", "PSNR", "CNR"], mine),
                               table(["Rank", "Method", "CNR (train mean)", "PSNR (train mean)", "Score"],
                                     summary.itertuples(index=False))],
                       note="Winner picked on the training averages: score = half scaled CNR + half scaled PSNR.")

    a, b = p2.segment_steps(enhanced, "A"), p2.segment_steps(enhanced, "B")
    steps_a, steps_b = dict(a["steps"]), dict(b["steps"])
    boxes = a["roi"]["mask"] & a["roi"]["body"]
    search = p2.search_area_a(a["roi"])
    out["P2-1"] = page([img(f"Input ({winner})", enhanced), img("Search boxes beside the spine", enhanced, truth, boxes),
                        img("Threshold: body eroded (disk r=5)", enhanced, truth, search)],
                       [img("Watershed: tissue mask", list(steps_b.values())[0]),
                        img("Watershed: opening + fill", list(steps_b.values())[1])],
                       tables=[table(["This image", "Value"], [
                           ("Search area (pixels)", int(search.sum())),
                           ("Doctor's tumour inside the search area",
                            f"{(truth & search).sum() / truth.sum():.0%}" if has else "no tumour marked")])],
                       note="Green = doctor, red = search area. Morphology before segmentation: the adaptive threshold "
                            "erodes the body mask so it never fires on the skin edge; the watershed opens its tissue mask.")

    watershed = b["regions"] > 0
    out["P2-2"] = page([img("Input", enhanced), img(NAMES["A"], enhanced, truth, a["raw"]),
                        img(NAMES["B"], enhanced, truth, watershed)],
                       tables=[table(["Before clean-up", "Dice", "IoU"],
                                     [[NAMES["A"], *scores(a["raw"], truth, load.dice_iou)],
                                      [NAMES["B"], *scores(watershed, truth, load.dice_iou)]])],
                       note="Green = doctor, red = ours (before clean-up and region selection).")

    rows = [[NAMES[k], *scores(r["raw"] if k == "A" else watershed, truth, load.dice_iou),
             *scores(r["final"], truth, load.dice_iou)] for k, r in (("A", a), ("B", b))]
    short = lambda t: t.split(" (")[0].replace(" per region", "")
    out["P2-3"] = page([img(short(t), enhanced, truth, m) for t, m in list(steps_a.items())[1:]],
                       [img(short(t), enhanced, truth, m > 0) for t, m in list(steps_b.items())[4:]],
                       tables=[table(["This image", "Dice before", "IoU before", "Dice after", "IoU after"], rows)],
                       note=f"Top: {NAMES['A']} ({a['structuring_elements']}). "
                            f"Bottom: {NAMES['B']} ({b['structuring_elements']}). Green = doctor, red = ours.")

    final_key = p2.read_winner()
    mask = (a if final_key == "A" else b)["final"]
    means = _phase2_means().reset_index()
    means["strategy"] = means.strategy.map(NAMES)
    out["P2-4"] = page([img(NAMES["A"], grey, truth, a["final"]), img(NAMES["B"], grey, truth, b["final"]),
                        img(f"Final mask ({NAMES[final_key]})", mask)],
                       tables=[table(["This image", "Dice", "IoU"],
                                     [[NAMES[k], *scores(r["final"], truth, load.dice_iou)] for k, r in (("A", a), ("B", b))]),
                               table(["Set", "Method", "Mean Dice", "Mean IoU"], means.itertuples(index=False))],
                       note=f"Final: {NAMES[final_key]}, the higher mean Dice on the training slices.")

    best, clf = model()
    features = p3.extract_features(grey, mask)
    prob = float(clf.predict_proba(pd.DataFrame([features])[p3.FEATURES])[0, 1])
    said = int(prob >= 0.5)
    out["P3-1"] = feature_page(img("Our mask (red), doctor (green)", grey, truth, mask), features,
                               {"has_tumor": said}, {"has_tumor": None if truth is None else has})
    this = table(["This image", "Value"], [("Model", best), ("Chance of tumour", f"{prob:.2f}"), ("Cut-off", "0.50"),
                                            ("Phase 3 says", "TUMOUR" if said else "no tumour"),
                                            ("Doctor's mask", "no mask" if truth is None else "TUMOUR" if has else "no tumour")])
    comp = pd.read_csv(RESULTS / "05_phase3/phase3_model_comparison.csv")
    imp = pd.read_csv(RESULTS / "05_phase3/phase3_feature_importance.csv").head(10)
    pred = pd.read_csv(RESULTS / "05_phase3/phase3_all_predictions.csv")
    counts = table(["model", "stage", "TN", "FP", "FN", "TP", "accuracy", "recall", "specificity", "F1"],
                   [[best, stage, *_counts(pred[pred.Set == s])] for s, stage in
                    (("train", "training CV"), ("test", "test (used once)"))])
    test_cols = ["Model", "Test Accuracy", "Test Precision", "Test Recall (Sensitivity)", "Test Specificity", TEST_F1]
    out["P3-2"] = page([bar("Random Forest: top 10 features", imp.Feature, imp.Importance)],
                       tables=[this, counts, table(test_cols, comp[test_cols].itertuples(index=False)),
                               table(["Wrong image", "Set", "Actual", "P(Tumour)"],
                                     pred[pred.Correct == 0][["Image", "Set", "Actual", "P(Tumour)"]].itertuples(index=False))],
                       note="Training rows: prediction from cross-validation with the patient left out. Test rows: used once.")
    cv_cols = ["Model", "CV Accuracy (train, 5-fold)", CV_F1]
    out["P3-3"] = page([bar("F1 (training cross-validation)", comp.Model, comp[CV_F1]),
                        bar("F1 (test)", comp.Model, comp[TEST_F1])],
                       tables=[this, table(cv_cols, comp[cv_cols].itertuples(index=False))],
                       note=f"Chosen: {best}, the highest F1 in training cross-validation (5 folds, patients kept together). The test set did not choose it.")

    dice_a, dice_b = scores(a["final"], truth, load.dice_iou), scores(b["final"], truth, load.dice_iou)
    show = lambda s: "N/A" if s[0] is None else f"{s[0]:.2f} / {s[1]:.2f}"
    out["INFO"] = [("Truth (mask)", "no mask" if truth is None else "TUMOUR" if has else "no tumour"),
                   ("Tumour size (doctor)", f"{int(truth.sum()):,} px" if has else "-"),
                   (f"PSNR ({winner})", f"{psnr(grey, enhanced):.1f}"),
                   (f"CNR ({winner})", "-" if not has else f"{cnr(enhanced):.2f}"),
                   (f"Dice / IoU: {NAMES['A']}", show(dice_a)), (f"Dice / IoU: {NAMES['B']}", show(dice_b)),
                   ("Phase 3 says", f"{'TUMOUR' if said else 'no tumour'} (chance {prob:.2f})")]
    if truth is not None:
        out["INFO"].append(("Phase 3 is", "correct" if said == int(has) else "WRONG"))
    return out
