"""Tumour A (Maneet): Butterworth, Multi-Otsu (A) vs region growing + Canny stop (B), Lab 13 classifiers compared."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import (DATA, MEMBERS, bar, csv_table, data, feature_page, hist, img, item, mask_png, page, phase1_pages,
                     read_png, scores, table, grey_table)
import phase1 as p1
import phase2 as p2
import phase3 as p3

NAME = "Tumour A (Maneet)"
ORGAN = "tumor"
HOME = MEMBERS / "tumourA"
RESULTS = HOME / "results"
FINAL = "A"                          # the Phase 2 mask Phase 3 reads (chosen in phase3.py)
OTSU, REGION = "Multi-Otsu", "Canny + seeded region growing"   # the names shown; the code calls them A and B+Canny
_model = []


def _load(path):
    def load():
        raw = read_png(path).astype(np.float32) - p1.PNG_OFFSET
        part = lambda name: mask_png(path.with_name(f"{path.stem}{name}.png"))
        kidney, tumor = part("_kidney"), part("_tumor")
        return data(raw, kidney, np.zeros(raw.shape, bool) if tumor is None else tumor)
    return load


def items():
    """Only for the self-check and check.py: the window itself preloads nothing."""
    found = []
    for folder in ("slices", "slices_no_tumour/train", "slices_no_tumour/test"):
        for p in sorted((DATA / "tumourA" / folder).glob("case_*_z???.png")):
            test = folder.endswith("test") or (folder == "slices" and int(p.stem[5:10]) in p1.TEST_CASES)
            found.append(item(p.stem, "test" if test else "train", _load(p)))
    return found


def all_slices():
    """Your two result files averaged together, each weighted by its number of slices."""
    cases = [int(p.stem[5:10]) for p in (DATA / "tumourA" / "slices").glob("case_*_z???.png")]
    n_test = sum(c in p1.TEST_CASES for c in cases)
    chose, tested = (pd.read_csv(RESULTS / f).set_index("Method")[["PSNR", "CNR"]]
                     for f in ("method_choice_training.csv", "method_comparison.csv"))
    return ((chose * (len(cases) - n_test) + tested.loc[chose.index] * n_test) / len(cases)).reset_index()


def segment(d):
    return p2.segment(d["raw"])[2][FINAL]


def chosen():
    """The Phase 3 winner and its cut-off, read from phase3_scores.csv (written by phase3.py)."""
    s = pd.read_csv(RESULTS / "phase3_scores.csv")
    row = s[s.stage.str.startswith("test (used once, cut-off")].iloc[0]
    family, label = row.model.rstrip(")").split(" (", 1)
    return row.model, family, label, float(row.stage.split("cut-off ")[1].rstrip(")"))


def model():
    """The chosen classifier, fitted on the training rows of the saved feature table (as phase3.py does)."""
    if not _model:
        _, family, label, _ = chosen()
        train = pd.read_csv(RESULTS / "phase3_features.csv").query("split == 'train'")
        _model.append(make_pipeline(StandardScaler(), p3.candidates()[family][label]).fit(train[p3.FEATURES], train.has_tumor))
    return _model[0]


def averages():
    """Training and test averages from the saved result files (shown at the bottom of the window)."""
    chose, tested = (pd.read_csv(RESULTS / f).set_index("Method") for f in ("method_choice_training.csv", "method_comparison.csv"))
    winner, phase2 = chose.index[0], pd.read_csv(RESULTS / "phase2_summary.csv")
    name, _, _, _ = chosen()
    s3 = pd.read_csv(RESULTS / "phase3_scores.csv")
    cv = s3[(s3.model == name) & s3.stage.str.startswith("CV")].iloc[0]
    test = s3[(s3.model == name) & s3.stage.str.startswith("test (used once")].iloc[0]
    dice = lambda split, method, col="Dice": phase2.query("split == @split and method == @method")[col].iloc[0]
    rows = [[f"Training ({winner}; Phase 3 cross-validated)", chose.loc[winner, "PSNR"], chose.loc[winner, "CNR"],
             dice("train", "A"), dice("train", "A", "IoU"), dice("train", "B+Canny"), dice("train", "B+Canny", "IoU"), cv.accuracy, cv.recall, cv.macro_F1],
            [f"Test ({winner})", tested.loc[winner, "PSNR"], tested.loc[winner, "CNR"],
             dice("test", "A"), dice("test", "A", "IoU"), dice("test", "B+Canny"), dice("test", "B+Canny", "IoU"), test.accuracy, test.recall, test.macro_F1]]
    return table(["Average over", "PSNR", "CNR", f"Dice {OTSU}", f"IoU {OTSU}", f"Dice {REGION}", f"IoU {REGION}", f"Accuracy ({name.split(' (')[0]})", f"Recall ({name.split(' (')[0]})", f"Macro F1 ({name.split(' (')[0]})"], rows)


def info(grey, image, truth, kidney, final, prob, cut):
    """The numbers for the left panel: this image only."""
    has = truth is not None and truth.any()
    cnr = p1.cnr(image, truth, kidney) if has and kidney is not None else None
    rows = [("Truth (mask file)", "no mask file" if truth is None else "TUMOUR" if has else "no tumour"),
            ("Tumour size (doctor)", f"{int(truth.sum()):,} px" if has else "-"),
            ("PSNR (winner)", f"{p1.psnr(grey, image):.1f}"), ("CNR (winner)", "-" if cnr is None else f"{cnr:.2f}")]
    for name, mask in ((OTSU, final["A"]), (REGION, final["B+Canny"])):
        dice, iou = scores(mask, truth, p2.dice_iou) if truth is not None else (None, None)
        rows.append((f"Dice / IoU: {name}", "N/A" if dice is None else f"{dice:.2f} / {iou:.2f}"))
    answer = "TUMOUR" if prob >= cut else "no tumour"
    rows.append(("Phase 3 says", f"{answer} (chance {prob:.2f}, cut-off {cut:.2f})"))
    if truth is not None:
        rows.append(("Phase 3 is", "correct" if (prob >= cut) == bool(has) else "WRONG"))
    return rows


def pages(d):
    raw, truth, kidney = d["raw"], d["tumor"], d["kidney"]
    grey = p1.to_grey(raw)
    body, low, high = p1.stretch_limits(raw)
    out = {"P1-1": page([img("Raw CT slice", raw), img("Body area", body), img("Grey (0-255)", grey)],
                        [hist("Raw values in the body (red = limits)", raw[body], (low, high)), hist("After", grey[body])],
                        tables=[grey_table(raw, grey)], note=f"Raw values clipped at {low:.0f} and {high:.0f}.")}
    both = truth is not None and kidney is not None and truth.any()
    cnr = lambda x: p1.cnr(x, truth, kidney) if both else None
    outs = {"Gaussian": p1.gaussian(grey), "Anisotropic diffusion": p1.anisotropic(grey),
            "Histogram equalisation": p1.equalise(grey), "CLAHE": p1.clahe(grey),
            "Butterworth low-pass": p1.butterworth(grey), "Homomorphic": p1.homomorphic(grey)}
    pair = lambda *names: [(n, outs[n]) for n in names]
    out.update(phase1_pages(grey, truth if truth is not None and truth.any() else kidney, {
        "P1-2a": pair("Gaussian", "Anisotropic diffusion"), "P1-2b": pair("Histogram equalisation", "CLAHE"),
        "P1-3": pair("Butterworth low-pass", "Homomorphic")}, p1.psnr, cnr, p1.log_spectrum))

    means = all_slices()
    image, area, final = p2.segment(raw)
    mine = [(n, p1.psnr(grey, o), cnr(o)) for n, o in outs.items()]
    out["P1-4"] = page([img("Original grey", grey), img("Winner: Butterworth low-pass", image)],
                       [bar("PSNR (this image)", [m[0] for m in mine], [m[1] for m in mine]),
                        bar("CNR (this image)", [m[0] for m in mine], [m[2] or 0 for m in mine])],
                       tables=[table(["This image", "PSNR", "CNR"], mine),
                               table(["Average over all tumour slices", "PSNR", "CNR"], means.itertuples(index=False))],
                       note=f"Numbers for this image. The winner (Butterworth) was picked on the training averages: highest CNR among methods with PSNR of at least {p1.MIN_PSNR}, the grain level.")

    has = truth is not None and truth.any()
    side = f"{p2.AREA_SE.shape[0]} x {p2.AREA_SE.shape[1]}"
    steps = {}
    p2.search_area(image, steps)
    out["P2-1"] = page([img("Input (Butterworth)", image), img("Soft tissue (before opening)", steps["before"]),
                        img(f"After opening ({side} square)", steps["after"]), img("Search area (beside the spine)", area)],
                       tables=[table(["This image", "Value"], [("Search area (pixels)", int(area.sum())),
                                                               ("Doctor's tumour inside the search area", f"{(truth & area).sum() / truth.sum():.0%}" if has else "no tumour marked")])])
    a_raw = p2.threshold_method(image, area)
    b_raw = p2.region_method(image, area, a_raw)
    out["P2-2"] = page([img("Input", image), img(OTSU, image, truth, a_raw), img(REGION, image, truth, b_raw)], tables=[table(["Before clean-up", "Dice", "IoU"], [[OTSU, *scores(a_raw, truth, p2.dice_iou)], [REGION, *scores(b_raw, truth, p2.dice_iou)]])],
                       note="Green = doctor, red = ours (before clean-up).")
    out["P2-3"] = page([img(f"{OTSU}: before", image, truth, a_raw), img(f"{OTSU}: after", image, truth, final["A"])],
                       [img(f"{REGION}: before", image, truth, b_raw), img(f"{REGION}: after", image, truth, final["B+Canny"])],
                       tables=[table(["This image", "Dice before", "Dice after", "IoU before", "IoU after"],
                                     [[name, *scores(b, truth, p2.dice_iou)[:1], *scores(a, truth, p2.dice_iou)[:1], *scores(b, truth, p2.dice_iou)[1:], *scores(a, truth, p2.dice_iou)[1:]]
                                      for name, b, a in ((OTSU, a_raw, final["A"]), (REGION, b_raw, final["B+Canny"]))])],
                       note=f"{OTSU} after-step: opening {p2.A_POST[0]}, then rounded off ({p2.A_ROUND} of the largest inside circle). Both: hole filling. Green = doctor, red = ours.")
    rows = [[f"{OTSU} (final)", *scores(final["A"], truth, p2.dice_iou)], [REGION, *scores(final["B+Canny"], truth, p2.dice_iou)]]
    summary = pd.read_csv(RESULTS / "phase2_summary.csv")
    summary["method"] = summary.method.map({"A": OTSU, "B+Canny": REGION})
    mask = final[FINAL]
    out["P2-4"] = page([img(OTSU, grey, truth, final["A"]), img(REGION, grey, truth, final["B+Canny"]), img(f"Final mask ({OTSU})", mask)],
                       tables=[table(["This image", "Dice", "IoU"], rows), table(summary.columns, summary.itertuples(index=False))],
                       note=f"Final: {OTSU}, the higher Dice on the training slices.")

    name, _, _, cut = chosen()
    features = p3.extract_features(grey, mask)
    prob = float(model().predict_proba(pd.DataFrame([features])[p3.FEATURES])[0, 1]) * bool(mask.any())   # nothing found = no tumour
    out["P3-1"] = feature_page(img("Our mask (red), doctor (green)", grey, truth, mask), features,
                               {"has_tumor": int(prob >= cut)}, {"has_tumor": None if truth is None else truth.any()})
    out["INFO"] = info(grey, image, truth, kidney, final, prob, cut)
    this = table(["This image", "Value"], [("Chance of tumour", f"{prob:.2f}"), ("Cut-off", f"{cut:.2f}"),
                                            ("Phase 3 says", "TUMOUR" if prob >= cut else "no tumour"),
                                            ("Doctor's mask", "no mask file" if truth is None else "TUMOUR" if truth.any() else "no tumour")])
    importance = pd.read_csv(RESULTS / "phase3_feature_importance.csv", index_col=0).head(10)
    scores_csv = pd.read_csv(RESULTS / "phase3_scores.csv")
    shown = ["model", "stage", "TN", "FP", "FN", "TP", "accuracy", "recall", "specificity", "macro_F1", "AUC"]
    is_cv = scores_csv.stage.str.startswith("CV")
    out["P3-2"] = page([bar(f"{name}: top 10 features", importance.index, importance.importance)],
                       tables=[this, table(shown, scores_csv[~is_cv][shown].itertuples(index=False)),
                               csv_table(RESULTS / "phase3_wrong_images.csv", ["stage", "case", "slice", "has_tumor", "p_tumour"])])
    cv = scores_csv[is_cv]
    out["P3-3"] = page([bar("AUC (training CV)", cv.model, cv.AUC)],
                       tables=[this, table(["model", "accuracy", "recall", "specificity", "macro_F1", "AUC"],
                                     cv[["model", "accuracy", "recall", "specificity", "macro_F1", "AUC"]].itertuples(index=False))],
                       note=f"Chosen: {name} (best mean AUC on training cross-validation).")
    return out
