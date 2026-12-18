"""
TumourB_Phase3.py - feature extraction and classification (Lab 13, adapted to run locally).
The group's 30 shape, GLCM and intensity features are measured on the Phase 2 mask of every
slice (on no-tumour slices this is the region wrongly picked) and saved in the group layout
(member, organ, case, slice, split, has_kidney, has_tumor, features) in the group table
data/shared/group_features.csv, plus an Excel copy.
The Lab 13 models classify Tumor 1/0: train/test split by patient from the slice CSVs,
plus 5-fold cross-validation grouped by patient.
Winner = highest training cross-validated F1; the test set is used once, to report it.
"""
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kurtosis, skew
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_curve)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # members/group_table.py
from group_table import read_rows, write_rows
from TumourB_Load_Normalise import OUT_DIR, load_gt, load_normalised, read_gray, read_manifest
from TumourB_Phase2 import MASK_DIR

PHASE3_DIR = OUT_DIR / "05_phase3"
EXCEL_FILE = OUT_DIR / "TumourB_Features.xlsx"
MODEL_FILE = PHASE3_DIR / "phase3_best_model.joblib"
MEMBER, ORGAN = "Stephie", "tumour"
SEED = 73
GLCM_LEVELS = 32
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GROUP_ANGLES = [0, 45, 90, 135]

LABEL_COLUMNS = ["member", "organ", "case", "slice", "split", "has_kidney", "has_tumor"]
FEATURES = (["area", "perimeter_area_ratio", "compactness", "circularity", "eccentricity", "solidity"]
            + [f"{p}_{a}" for p in ["energy", "contrast", "homogeneity", "correlation", "entropy"] for a in GROUP_ANGLES]
            + ["mean", "variance", "skewness", "kurtosis"])


# ----------------------------------------------------------------------------- features
def glcm_matrix(img, mask):
    """Normalised GLCM (32 levels, distance 1, 4 angles) of the masked pixels only."""
    ys, xs = np.nonzero(mask)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float64)
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    q = np.where(m, 1 + np.floor(crop / 256 * GLCM_LEVELS), 0).astype(np.uint8)   # 0 = outside the mask
    P = graycomatrix(q, distances=[1], angles=GLCM_ANGLES, levels=GLCM_LEVELS + 1, symmetric=True)
    P = P[1:, 1:, :, :].astype(np.float64)                                          # drop outside level
    return P / (P.sum(axis=(0, 1), keepdims=True) + 1e-12)


def glcm_entropy(P, angle_index):
    """GLCM entropy for one angle."""
    p = P[:, :, 0, angle_index]
    return -(p * np.log2(p + 1e-12)).sum()


def extract_features(img, mask):
    """The 30 group features of one region: contour shape, GLCM per angle, intensity (all 0 if empty)."""
    feats = dict.fromkeys(FEATURES, 0.0)
    if mask.sum() == 0:
        return feats
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)
    area, perim = cv2.contourArea(c), cv2.arcLength(c, True)
    if area > 0:
        feats.update({"area": area, "perimeter_area_ratio": perim / area,
                      "compactness": perim ** 2 / (4 * np.pi * area), "circularity": 4 * np.pi * area / perim ** 2})
    p = max(regionprops(mask.astype(np.uint8)), key=lambda r: r.area)
    feats["eccentricity"], feats["solidity"] = p.eccentricity, p.solidity
    P = glcm_matrix(img, mask)
    for prop in ["energy", "contrast", "homogeneity", "correlation"]:
        for a, value in zip(GROUP_ANGLES, graycoprops(P, prop)[0]):
            feats[f"{prop}_{a}"] = value
    for i, a in enumerate(GROUP_ANGLES):
        feats[f"entropy_{a}"] = glcm_entropy(P, i)
    values = img[mask].astype(np.float64)
    feats.update({"mean": values.mean(), "variance": values.var(),
                  "skewness": skew(values), "kurtosis": kurtosis(values)})
    return feats


feature_values = extract_features    # name used by the group's gui/check.py


def build_feature_table(manifest):
    """One row per slice in the group layout; labels from the ground truth."""
    rows = []
    for _, r in manifest.iterrows():
        name = r["name"]
        mask = read_gray(MASK_DIR / f"{name}.png") > 0
        row = {"member": MEMBER, "organ": ORGAN, "case": int(r["case"]), "slice": int(r["slice"]),
               "split": r["set"], "has_kidney": int(load_gt(name, "kidney").any()),
               "has_tumor": int(load_gt(name, "tumour").any())}
        row.update({k: round(float(v), 6) for k, v in extract_features(load_normalised(name), mask).items()})
        rows.append(row)
    return pd.DataFrame(rows, columns=LABEL_COLUMNS + FEATURES)


# ----------------------------------------------------------------------------- classification (Lab 13)
def make_models():
    """The nine Lab 13 classifiers, with fixed settings."""
    return {
        "Dummy baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2500, random_state=SEED),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=7),
        # SVC(probability=True) is deprecated, so the calibrator provides probabilities
        "Support Vector Machine": CalibratedClassifierCV(SVC(kernel="rbf", random_state=SEED), ensemble=False),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=SEED, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=250, random_state=SEED, class_weight="balanced"),
        "Extra Trees": ExtraTreesClassifier(n_estimators=250, random_state=SEED, class_weight="balanced"),
        "Gaussian Naive Bayes": GaussianNB(),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state=SEED),
    }


def pipeline(model):
    """Median imputation + standardisation, fitted on training data only."""
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)])


def specificity(y_true, y_pred):
    """Share of no-tumour slices correctly called no tumour."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return tn / (tn + fp) if (tn + fp) else 0.0


def save_model_details(clf, scores):
    """Readable copy of the saved model: settings and scores, and how each feature is treated."""
    model = clf.named_steps["model"]
    inner = model.calibrated_classifiers_[0].estimator if hasattr(model, "calibrated_classifiers_") else model
    rows = [("Model", scores["Model"])] + [(k, round(v, 4)) for k, v in scores.items() if k != "Model"]
    rows += [(f"Setting: {k}", v) for k, v in inner.get_params().items() if v is None or isinstance(v, (int, float, str))]
    if hasattr(inner, "n_support_"):
        rows += [("Support vectors (no tumour / tumour)", " / ".join(map(str, inner.n_support_))),
                 ("RBF gamma actually used", round(float(inner._gamma), 4))]
    if hasattr(model, "calibrated_classifiers_"):
        cal = model.calibrated_classifiers_[0].calibrators[0]
        rows.append(("Probability calibration (sigmoid a, b)", f"{cal.a_:.4f}, {cal.b_:.4f}"))
    pd.DataFrame(rows, columns=["Item", "Value"]).to_csv(PHASE3_DIR / "phase3_best_model_summary.csv", index=False)

    feats = pd.DataFrame({"Feature": FEATURES,
                          "Missing value filled with (training median)": clf.named_steps["imputer"].statistics_,
                          "Training mean (subtracted)": clf.named_steps["scaler"].mean_,
                          "Training std (divided by)": clf.named_steps["scaler"].scale_})
    if hasattr(inner, "feature_importances_"):
        feats["Importance"] = inner.feature_importances_
    if hasattr(inner, "coef_"):
        feats["Weight (after scaling)"] = inner.coef_[0]
    feats.round(6).to_csv(PHASE3_DIR / "phase3_best_model_features.csv", index=False)


def classify(table):
    """Train every classifier, pick the winner by training cross-validation, test it once."""
    table = table.assign(Image=[f"case{c:05d}_s{s:03d}" for c, s in zip(table["case"], table["slice"])])
    train, test = table[table["split"] == "train"], table[table["split"] == "test"]
    X_train, y_train = train[FEATURES], train["has_tumor"]
    X_test, y_test = test[FEATURES], test["has_tumor"]
    print(f"Training rows: {len(train)} (tumour {y_train.sum()}, no tumour {len(y_train) - y_train.sum()})")
    print(f"Test rows:     {len(test)} (tumour {y_test.sum()}, no tumour {len(y_test) - y_test.sum()})")
    print("has_kidney values:", table["has_kidney"].value_counts().to_dict(),
          "-> constant, so only has_tumor is used as the classification target.")

    # all slices of one patient stay in the same fold
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    patients = train["case"]
    results, predictions, probabilities, trained = [], {}, {}, {}
    for name, model in make_models().items():
        clf = pipeline(model)
        cv_scores = cross_validate(clf, X_train, y_train, groups=patients, cv=cv, scoring=["accuracy", "f1"])
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        trained[name], predictions[name] = clf, pred
        probabilities[name] = clf.predict_proba(X_test)[:, list(clf.classes_).index(1)] if 1 in clf.classes_ else np.zeros(len(pred))
        results.append({"Model": name,
                        "CV Accuracy (train, 5-fold)": cv_scores["test_accuracy"].mean(),
                        "CV F1 (train, 5-fold)": cv_scores["test_f1"].mean(),
                        "Test Accuracy": accuracy_score(y_test, pred),
                        "Test Precision": precision_score(y_test, pred, zero_division=0),
                        "Test Recall (Sensitivity)": recall_score(y_test, pred, zero_division=0),
                        "Test Specificity": specificity(y_test, pred),
                        "Test F1": f1_score(y_test, pred, zero_division=0),
                        "Test Macro F1": f1_score(y_test, pred, average="macro", zero_division=0)})
    # the winner is chosen on training data only: highest cross-validated F1; the dummy baseline is listed last
    res = pd.DataFrame(results)
    res = res.assign(baseline=res["Model"] == "Dummy baseline").sort_values(
        ["baseline", "CV F1 (train, 5-fold)", "CV Accuracy (train, 5-fold)"], ascending=[True, False, False])
    res = res.drop(columns="baseline").reset_index(drop=True)
    res.to_csv(PHASE3_DIR / "phase3_model_comparison.csv", index=False)
    print("\nModel comparison\n" + res.round(4).to_string(index=False))

    best = res.loc[0, "Model"]
    joblib.dump({"model": trained[best], "features": FEATURES, "name": best}, MODEL_FILE)
    save_model_details(trained[best], res.loc[0].to_dict())
    print(f"\nBest model: {best}")
    print(classification_report(y_test, predictions[best], labels=[0, 1],
                                target_names=["No tumour", "Tumour"], zero_division=0))

    plot = res.melt(id_vars="Model", value_vars=["Test Accuracy", "Test Recall (Sensitivity)",
                                                 "Test Specificity", "Test F1", "CV F1 (train, 5-fold)"],
                    var_name="Metric", value_name="Score")
    plt.figure(figsize=(14, 6))
    sns.barplot(data=plot, x="Model", y="Score", hue="Metric")
    plt.xticks(rotation=40, ha="right")
    plt.ylim(0, 1.05)
    plt.title("Classifier performance comparison (has_tumor 1/0)")
    plt.tight_layout()
    plt.savefig(PHASE3_DIR / "phase3_model_comparison.png", dpi=100)
    plt.close()

    cm = confusion_matrix(y_test, predictions[best], labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No tumour", "Tumour"],
                yticklabels=["No tumour", "Tumour"])
    plt.title(f"Confusion matrix (test): {best}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(PHASE3_DIR / "phase3_confusion_matrix.png", dpi=100)
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, probabilities[best])
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"{best} (AUC = {auc(fpr, tpr):.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC curve (test)")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(PHASE3_DIR / "phase3_roc.png", dpi=100)
    plt.close()
    pd.DataFrame({"FPR": fpr, "TPR": tpr}).to_csv(PHASE3_DIR / "phase3_roc_points.csv", index=False)

    rf = trained["Random Forest"].named_steps["model"]
    imp = pd.DataFrame({"Feature": FEATURES, "Importance": rf.feature_importances_}).sort_values("Importance", ascending=False)
    imp.to_csv(PHASE3_DIR / "phase3_feature_importance.csv", index=False)
    print("Random Forest feature importance\n" + imp.round(4).to_string(index=False))
    plt.figure(figsize=(8, 9))
    sns.barplot(data=imp, x="Importance", y="Feature")
    plt.title("Random Forest feature importance")
    plt.tight_layout()
    plt.savefig(PHASE3_DIR / "phase3_feature_importance.png", dpi=100)
    plt.close()

    # prediction for every image: training = out-of-fold CV prediction, test = normal prediction
    oof = cross_val_predict(pipeline(make_models()[best]), X_train, y_train, groups=patients, cv=cv,
                            method="predict_proba")[:, 1]
    every = pd.concat([
        pd.DataFrame({"Image": train["Image"].values, "Set": "train", "Actual": y_train.values,
                      "Predicted": (oof >= 0.5).astype(int), "P(Tumour)": oof.round(3),
                      "Source": "cross-validation (patient not seen)"}),
        pd.DataFrame({"Image": test["Image"].values, "Set": "test", "Actual": y_test.values,
                      "Predicted": predictions[best], "P(Tumour)": probabilities[best].round(3),
                      "Source": "test (model trained on all training rows)"})])
    every["Correct"] = (every["Actual"] == every["Predicted"]).astype(int)
    every.insert(1, "Model", best)
    every.to_csv(PHASE3_DIR / "phase3_all_predictions.csv", index=False)
    print("\nTest predictions\n" + every[every["Set"] == "test"].drop(columns=["Model", "Source"]).to_string(index=False))


def main():
    """Measure the features of every slice, save the table, then classify."""
    PHASE3_DIR.mkdir(parents=True, exist_ok=True)
    table = build_feature_table(read_manifest())
    with pd.ExcelWriter(EXCEL_FILE) as writer:
        table.to_excel(writer, sheet_name="Features", index=False)
    write_rows(table, MEMBER)                      # the group's one feature table, data/shared/group_features.csv
    print(f"Saved feature table ({len(table)} slices x {len(FEATURES)} features) -> {EXCEL_FILE} and the group table\n")
    classify(read_rows(MEMBER))                    # read back from the group table


if __name__ == "__main__":
    main()
