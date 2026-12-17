"""Phase 3: features from our own predicted tumour mask, then all Lab 13 classifiers compared.

Run from this folder:  python phase3.py   (about a minute: it segments all slices once)

1. Every slice (tumour slices and no-tumour slices) goes through Phase 1 and Phase 2 (Method A mask).
2. extract_features(grey, mask) gives the group's shared columns. No mask found -> every feature is 0.
3. Label has_tumor comes from the doctors' mask (a label, never a feature). No HU anywhere.
4. Inspired by Lab 13 (not copied): data checks, scaling, all Lab 13 classifiers plus a dummy baseline,
   then confusion matrix, ROC/AUC, feature importance and the wrong images. Models are ranked by the MEAN AUC (17 Dec: was macro F1)
   of 5-fold cross-validation repeated over 20 shuffled fold arrangements on the training patients (folds never
   split a patient). The probability cut-off is the one with the best balanced accuracy in that training CV.
   The winner and its cut-off are then scored once on the test patients.
"""
import sys

import cv2
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from skimage.feature import graycoprops
from skimage.measure import label, regionprops
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from phase1 import DATA, PNG_OFFSET, RESULTS, TEST_CASES, load_slices, to_grey
from phase2 import segment

LEVELS = 32                       # GLCM grey levels, distance 1 (the group's rule)
ANGLES = {0: (0, 1), 45: (-1, 1), 90: (-1, 0), 135: (-1, -1)}   # (row step, column step)
PROPS = ("energy", "contrast", "homogeneity", "correlation", "entropy")
SHAPE = ("area", "perimeter_area_ratio", "compactness", "circularity", "eccentricity", "solidity")
STATS = ("mean", "variance", "skewness", "kurtosis")
GLCM = [f"{p}_{a}" for p in PROPS for a in ANGLES]
FEATURES = list(SHAPE) + GLCM + list(STATS)
ID_LABEL = ["member", "organ", "case", "slice", "split", "has_kidney", "has_tumor"]
SEED = 42
METHOD = "B+Canny" if "--b" in sys.argv else "A"   # which Phase 2 mask the features come from (chosen on training CV)
SHUFFLES = range(100, 120)        # fold-arrangement seeds, fixed before running


def glcm(levels, mask, dy, dx):
    """Symmetric, normalised GLCM of one direction, only pairs with BOTH pixels inside the mask."""
    h, w = levels.shape
    y0, y1, x0, x1 = max(0, -dy), h - max(0, dy), max(0, -dx), w - max(0, dx)
    a, b = levels[y0:y1, x0:x1], levels[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    both = mask[y0:y1, x0:x1] & mask[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
    m = np.zeros((LEVELS, LEVELS))
    np.add.at(m, (a[both], b[both]), 1)
    m = m + m.T
    return m / m.sum() if m.sum() else m


def piece_features(grey, blob, region):
    """The 30 values of one connected piece of the mask."""
    area, perimeter = float(region.area), float(region.perimeter) + 1e-8
    out = {"area": area, "perimeter_area_ratio": perimeter / area,
           "compactness": perimeter ** 2 / (4 * np.pi * area), "circularity": 4 * np.pi * area / perimeter ** 2,
           "eccentricity": region.eccentricity, "solidity": region.solidity}
    levels = grey.astype(int) * LEVELS // 256
    for angle, (dy, dx) in ANGLES.items():
        m = glcm(levels, blob, dy, dx)
        if not m.sum():                                    # piece too thin for this direction
            out.update({f"{p}_{angle}": 0.0 for p in PROPS})
            continue
        for prop in PROPS[:4]:
            out[f"{prop}_{angle}"] = float(np.nan_to_num(graycoprops(m[:, :, None, None], prop)[0, 0]))
        out[f"entropy_{angle}"] = float(-(m[m > 0] * np.log2(m[m > 0])).sum())
    v = grey[blob].astype(float)
    out.update(mean=v.mean(), variance=v.var(), skewness=float(np.nan_to_num(skew(v))),
               kurtosis=float(np.nan_to_num(kurtosis(v))))     # excess kurtosis: normal = 0
    return out


def extract_features(grey, mask):
    """The group's shared feature columns (30) for one 8-bit picture and one predicted mask.

    The formulas are Suhail's (github.com/suhaill7/kidney-segmentation, commit ae323f9), used by the group
    so each column means the same. Shape is in pixels. Each connected piece is measured on its own and the
    pieces are averaged. No piece -> every feature is 0.
    """
    parts = label(mask.astype(bool))
    rows = [piece_features(grey, parts == r.label, r) for r in regionprops(parts) if r.area >= 2]
    if not rows:
        return dict.fromkeys(FEATURES, 0.0)
    return {c: float(np.mean([row[c] for row in rows])) for c in FEATURES}


def load_folder(folder):
    """Slices saved by prepare_data.py in one folder (tumour-free ones: the tumour mask is empty)."""
    rows = []
    for path in sorted(folder.glob("case_*_z???.png")):
        raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) - PNG_OFFSET
        kidney = cv2.imread(str(path.with_name(f"{path.stem}_kidney.png")), cv2.IMREAD_UNCHANGED) > 0
        rows.append({"raw": raw, "case": int(path.stem[5:10]), "z": int(path.stem[-3:]),
                     "tumor": np.zeros_like(kidney), "kidney": kidney})
    return rows


def make_table():
    """One row per slice: ids, labels from the doctors' masks, features from our own mask."""
    free = DATA / "slices_no_tumour"
    sets = [("train", load_slices()), ("test", load_slices(test=True)),
            ("train", load_folder(free / "train")), ("test", load_folder(free / "test"))]
    rows = []
    for split, slices in sets:
        for s in slices:
            _, _, masks = segment(s["raw"])
            rows.append({"member": "Maneet", "organ": "tumor", "case": s["case"], "slice": s["z"], "split": split,
                         "has_kidney": int(s["kidney"].any()), "has_tumor": int(s["tumor"].any()),
                         **extract_features(to_grey(s["raw"]), masks[METHOD])})
    return pd.DataFrame(rows, columns=ID_LABEL + FEATURES)


def metrics(truth, pred):
    """Confusion matrix counts, the scores the brief asks for (tumour = positive) and macro scores."""
    tn, fp, fn, tp = confusion_matrix(truth, pred, labels=[0, 1]).ravel()
    return {"TN": tn, "FP": fp, "FN": fn, "TP": tp, "accuracy": (tp + tn) / len(truth),
            "recall": tp / (tp + fn), "specificity": tn / (tn + fp),
            "F1": f1_score(truth, pred, zero_division=0),
            "macro_precision": precision_score(truth, pred, average="macro", zero_division=0),
            "macro_recall": recall_score(truth, pred, average="macro", zero_division=0),
            "macro_F1": f1_score(truth, pred, average="macro", zero_division=0)}


def candidates():
    """Classifier families, each with a short list of settings fixed before running.
    Inside a family the best setting is picked by training CV (main); then the best family wins."""
    lr = lambda c: LogisticRegression(C=c, max_iter=2500, random_state=SEED)
    return {
        "Dummy baseline": {"": DummyClassifier(strategy="most_frequent")},
        "Logistic Regression": {f"C={c}": lr(c) for c in (0.1, 1, 10)},
        "K-Nearest Neighbours": {f"k={k}": KNeighborsClassifier(n_neighbors=k) for k in (3, 5, 7, 9, 15)},
        "Support Vector Machine": {f"C={c}": SVC(C=c, probability=True, random_state=SEED) for c in (0.1, 1, 10)},
        "Gaussian Naive Bayes": {f"smoothing={v}": GaussianNB(var_smoothing=v) for v in (1e-9, 1e-3, 1e-1)},
        "Decision Tree": {f"depth {d}": DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=SEED) for d in (2, 3, 5, 8)},
        "Random Forest": {f"depth {d}": RandomForestClassifier(n_estimators=200, max_depth=d, class_weight="balanced", random_state=SEED) for d in (3, 5, None)},
        "Extra Trees": {f"depth {d}": ExtraTreesClassifier(n_estimators=200, max_depth=d, class_weight="balanced", random_state=SEED) for d in (3, 5, None)},
        "Gradient Boosting": {f"rate {r}": HistGradientBoostingClassifier(learning_rate=r, class_weight="balanced", random_state=SEED) for r in (0.03, 0.1, 0.3)},
    }


def repeated_cv(pipe, train):
    """Out-of-fold probability of 'tumour' for every training row, one row per shuffled fold arrangement."""
    return found(train) * np.array([cross_val_predict(pipe, train[FEATURES], train.has_tumor, groups=train.case, method="predict_proba",
                                       cv=GroupKFold(n_splits=5, shuffle=True, random_state=s))[:, 1] for s in SHUFFLES])


def found(rows):
    """1 where Phase 2 found something, 0 where its mask is empty: with nothing found the answer is 'no tumour'
    (17 Dec, alt set: training never had an empty mask, so a model cannot learn this itself)."""
    return (rows.area.to_numpy() > 0).astype(float)


def pick_cutoff(truth, probs):
    """Cut-off with the best balanced accuracy, (recall + specificity) / 2, averaged over the shuffles.
    Ties give the middle cut-off. Training probabilities only: the test set must never reach this function."""
    grid = np.arange(0.05, 0.96, 0.01)
    bal = np.array([np.mean([(m["recall"] + m["specificity"]) / 2 for m in (metrics(truth, p >= c) for p in probs)]) for c in grid])
    return float(np.median(grid[np.isclose(bal, bal.max())]))


def save_charts(result, best, cut, truth, prob, cv_prob, importance):
    """The pictures: model comparison, confusion matrix, ROC curve, the chosen model's feature importance."""
    cv = result[result.stage == "CV"]
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    for i, col in enumerate(("accuracy", "macro_F1", "recall", "specificity")):
        ax.bar(np.arange(len(cv)) + i * 0.2 - 0.3, cv[col], 0.2, label=col)
    ax.set_xticks(range(len(cv)), cv.model, rotation=20, ha="right", fontsize=8)
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8); ax.set_title("Cross-validation on training: mean of 20 shuffles (no patient split)")
    fig.tight_layout(); fig.savefig(RESULTS / "phase3_comparison.png", dpi=100)

    fig = Figure(figsize=(12, 4))
    a, b, c = fig.subplots(1, 3)
    cm = confusion_matrix(truth, prob >= cut, labels=[0, 1])
    a.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        a.text(j, i, v, ha="center", va="center", fontsize=14)
    a.set_xticks([0, 1], ["no tumour", "tumour"]); a.set_yticks([0, 1], ["no tumour", "tumour"])
    a.set_xlabel("Predicted"); a.set_ylabel("Actual"); a.set_title(f"Test confusion matrix: {best}, cut-off {cut:.2f}", fontsize=9)
    for name, y, p in (("test", truth, prob), ("training CV (mean of shuffles)", cv_prob[0], cv_prob[1])):
        fpr, tpr, _ = roc_curve(y, p)
        b.plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y, p):.2f})")
    b.plot([0, 1], [0, 1], "k--", label="random"); b.legend(fontsize=8); b.set_title(f"ROC: {best}")
    b.set_xlabel("False positive rate"); b.set_ylabel("True positive rate")
    c.barh(importance.index[:10][::-1], importance.values[:10][::-1]); c.set_title(f"{best}: top 10 features", fontsize=9)
    fig.tight_layout(); fig.savefig(RESULTS / "phase3_test_charts.png", dpi=100)


def main():
    assert metrics([0, 0, 1, 1], [0, 1, 1, 1])["specificity"] == 0.5          # self-check
    assert 0.2 < pick_cutoff(np.array([0, 0, 1, 1]), np.array([[0.1, 0.2, 0.6, 0.7]])) <= 0.6   # inside the perfect range
    table = make_table()
    assert table.shape[1] == 37 and set(table["split"]) == {"train", "test"}
    assert not table.isna().any().any(), "missing values"                       # data-quality check
    table.to_csv(RESULTS / "phase3_features.csv", index=False)
    train, test = table[table.split == "train"], table[table.split == "test"]
    print(f"train {len(train)} rows ({train.has_tumor.sum()} tumour), test {len(test)} rows ({test.has_tumor.sum()} tumour)")
    print("always answering 'tumour' scores", round(train.has_tumor.mean(), 3), "on training and", round(test.has_tumor.mean(), 3), "on test")

    models, scores, cv_prob = {}, [], {}
    for family, variants in candidates().items():
        tried = []
        for label, model in variants.items():
            prob = repeated_cv(make_pipeline(StandardScaler(), model), train)
            per = pd.DataFrame([{**metrics(train.has_tumor, p >= 0.5), "AUC": roc_auc_score(train.has_tumor, p)} for p in prob])
            tried.append((per.AUC.mean(), f"{family} ({label})" if label else family, model, prob, per))
        _, name, model, prob, per = max(tried, key=lambda t: t[0])                # best setting, training only
        models[name], cv_prob[name] = model, prob
        scores.append({"model": name, "stage": "CV mean of 20 shuffles", **per.mean().to_dict(),
                       **{f"{c}_sd": per[c].std() for c in ("macro_F1", "specificity", "AUC")}})
    best = max(scores[1:], key=lambda s: s["AUC"])["model"]                # training only
    cut = pick_cutoff(train.has_tumor.to_numpy(), cv_prob[best])                # training only
    dummy_fit = make_pipeline(StandardScaler(), models["Dummy baseline"]).fit(train[FEATURES], train.has_tumor)
    fitted = make_pipeline(StandardScaler(), models[best]).fit(train[FEATURES], train.has_tumor)
    prob = fitted.predict_proba(test[FEATURES])[:, 1] * found(test)
    scores.append({"model": best, "stage": f"test (used once, cut-off {cut:.2f})", **metrics(test.has_tumor, prob >= cut),
                   "AUC": roc_auc_score(test.has_tumor, prob)})
    scores.append({"model": best, "stage": "test at 0.5 (shown for comparison, not used to choose)",
                   **metrics(test.has_tumor, prob >= 0.5), "AUC": roc_auc_score(test.has_tumor, prob)})
    scores.append({"model": "Dummy baseline", "stage": "test (used once)",
                   **metrics(test.has_tumor, dummy_fit.predict(test[FEATURES])), "AUC": 0.5})
    result = pd.DataFrame(scores)
    result.to_csv(RESULTS / "phase3_scores.csv", index=False)
    show = ["model", "stage", "TN", "FP", "FN", "TP", "accuracy", "recall", "specificity", "macro_F1", "AUC"]
    print(result[show + ["macro_F1_sd", "specificity_sd", "AUC_sd"]].round(3).to_string(index=False))
    print(f"\nbest by mean AUC in repeated cross-validation: {best}; cut-off from training CV: {cut:.2f}\n")
    print(classification_report(test.has_tumor, prob >= cut, target_names=["no tumour", "tumour"], zero_division=0))

    # Failed images (for the report): wrong answers of the best model, with its probability of "tumour".
    parts = ((train, cv_prob[best].mean(0), "CV"), (test, prob, "test"))
    wrong = pd.concat([d.assign(stage=s, p_tumour=p)[(p >= cut) != d.has_tumor.to_numpy()] for d, p, s in parts])
    wrong = wrong[["stage", "case", "slice", "has_tumor", "p_tumour", "area", "solidity", "mean"]]
    wrong.to_csv(RESULTS / "phase3_wrong_images.csv", index=False)
    print("wrong answers (has_tumor 0 = false alarm, 1 = missed tumour):")
    print(wrong.round(2).to_string(index=False))

    # importance of the CHOSEN model: how much the training macro F1 drops when one feature is shuffled
    shuffled = permutation_importance(fitted, train[FEATURES], train.has_tumor, scoring="f1_macro", n_repeats=20, random_state=SEED)
    importance = pd.Series(shuffled.importances_mean, FEATURES).sort_values(ascending=False)
    importance.rename("importance").to_csv(RESULTS / "phase3_feature_importance.csv")
    save_charts(result, best, cut, test.has_tumor.to_numpy(), prob, (train.has_tumor.to_numpy(), cv_prob[best].mean(0)), importance)


if __name__ == "__main__":
    main()
