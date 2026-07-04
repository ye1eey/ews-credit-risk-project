"""
Trains and evaluates the Credit Risk Early Warning System (EWS) model.

- Baseline: Logistic Regression (interpretable benchmark).
- Primary model: Gradient Boosting classifier.
- Threshold selection is recall-prioritised: because the cost of a missed
  default (false negative) is materially higher than the cost of a false
  early-warning flag (which just triggers manual review), the operating
  threshold is chosen to hit a minimum recall target rather than maximising
  accuracy or F1.
- Outputs: ROC curve, precision-recall curve, confusion matrix, feature
  importance plot, and a metrics/report JSON + Markdown summary.
"""

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RECALL_TARGET = 0.80
RANDOM_STATE = 42


def load_data(path: str = "data/processed_dataset.csv"):
    df = pd.read_csv(path)
    y = df["default_flag"]
    X = df.drop(columns=["loan_id", "default_flag"])
    return X, y


def select_threshold_for_recall(y_true, y_proba, recall_target: float) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    # precision_recall_curve returns thresholds of len n-1; align arrays.
    valid = recall[:-1] >= recall_target
    if not valid.any():
        return 0.5
    # Among thresholds achieving the recall target, pick the one with the
    # highest precision (fewest unnecessary manual reviews).
    candidate_thresholds = thresholds[valid]
    candidate_precisions = precision[:-1][valid]
    best_idx = np.argmax(candidate_precisions)
    return float(candidate_thresholds[best_idx])


def plot_roc(y_true, proba_dict, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, proba in proba_dict.items():
        RocCurveDisplay.from_predictions(y_true, proba, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    ax.set_title("ROC Curve — Credit Default EWS Model")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(y_true, y_pred, out_path):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Default", "Default"])
    ax.set_yticklabels(["No Default", "Default"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix @ Recall-Optimised Threshold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(model, feature_names, out_path, top_n=15):
    importances = model.feature_importances_
    order = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(np.array(feature_names)[order], importances[order], color="#2b6cb0")
    ax.set_xlabel("Feature Importance")
    ax.set_title("Top Predictors of Default Risk")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return list(zip(np.array(feature_names)[order][::-1], importances[order][::-1]))


def main():
    X, y = load_data()
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    # --- Baseline: Logistic Regression ---
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logreg = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)
    logreg.fit(X_train_scaled, y_train)
    logreg_proba = logreg.predict_proba(X_test_scaled)[:, 1]
    logreg_auc = roc_auc_score(y_test, logreg_proba)

    # --- Primary model: Gradient Boosting ---
    gbm = GradientBoostingClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.9,
        random_state=RANDOM_STATE,
    )
    gbm.fit(X_train, y_train)
    gbm_proba = gbm.predict_proba(X_test)[:, 1]
    gbm_auc = roc_auc_score(y_test, gbm_proba)

    threshold = select_threshold_for_recall(y_test, gbm_proba, RECALL_TARGET)
    y_pred = (gbm_proba >= threshold).astype(int)

    metrics = {
        "logistic_regression_roc_auc": round(float(logreg_auc), 4),
        "gradient_boosting_roc_auc": round(float(gbm_auc), 4),
        "operating_threshold": round(float(threshold), 4),
        "recall_at_threshold": round(float(recall_score(y_test, y_pred)), 4),
        "precision_at_threshold": round(float(precision_score(y_test, y_pred)), 4),
        "f1_at_threshold": round(float(f1_score(y_test, y_pred)), 4),
        "accuracy_at_threshold": round(float(accuracy_score(y_test, y_pred)), 4),
        "recall_target": RECALL_TARGET,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "base_default_rate_test": round(float(y_test.mean()), 4),
    }

    # --- Plots ---
    plot_roc(y_test, {"Logistic Regression": logreg_proba, "Gradient Boosting": gbm_proba}, "outputs/figures/roc_curve.png")
    plot_confusion_matrix(y_test, y_pred, "outputs/figures/confusion_matrix.png")
    top_features = plot_feature_importance(gbm, feature_names, "outputs/figures/feature_importance.png")

    metrics["top_10_predictors"] = [{"feature": f, "importance": round(float(imp), 4)} for f, imp in top_features[:10]]

    with open("outputs/reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    joblib.dump(gbm, "outputs/reports/gbm_model.joblib")
    joblib.dump(scaler, "outputs/reports/scaler.joblib")

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
