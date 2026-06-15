"""
evaluation.py

All evaluation and plotting functions for the three models.
Every function returns a matplotlib Figure; main.py saves each one.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    confusion_matrix, roc_auc_score, roc_curve,
)
from sklearn import metrics


def _extract_model_and_feature_names(model, X_reference=None):
    """Return fitted estimator and feature names for plain or Pipeline models."""
    if isinstance(model, Pipeline):
        pre = model.named_steps["preprocessor"]
        est = model.named_steps["model"]
        return est, np.array(pre.get_feature_names_out())

    est = model
    if hasattr(model, "feature_names_in_"):
        return est, np.array(model.feature_names_in_)
    if X_reference is not None:
        return est, np.array(X_reference.columns)
    return est, np.array([])


# Decision Tree GridSearch heatmap
def plot_dt_gridsearch_heatmap(grid_results: pd.DataFrame):
    """
    grid_results must have columns: max_depth, min_samples_leaf, mean_cv_auc
    (as returned by training.train_decision_tree).
    """
    return plot_gridsearch_heatmap(
        grid_results,
        index_col="min_samples_leaf",
        columns_col="max_depth",
        title="GridSearch: Decision Tree CV AUC",
    )


# Generic GridSearch heatmap (works for DT, RF, XGBoost)
def plot_gridsearch_heatmap(
    cv_results: pd.DataFrame,
    index_col: str,
    columns_col: str,
    value_col: str = "mean_cv_auc",
    title: str = "GridSearch CV AUC",
):
    """
    Generic heatmap for any GridSearch cv_results DataFrame.
    index_col   : row axis (e.g. 'min_samples_leaf', 'learning_rate')
    columns_col : column axis (e.g. 'max_depth')
    value_col   : cell values (default 'mean_cv_auc')
    """
    pivot = cv_results.pivot(index=index_col, columns=columns_col, values=value_col)

    fig, ax = plt.subplots(figsize=(12, 4))
    sns.heatmap(pivot, annot=True, cmap="coolwarm", fmt=".3f", ax=ax)
    ax.set_title(title)
    plt.tight_layout()
    return fig


# Feature importances
def plot_importances(model, title="Feature Importances"):
    estimator, feature_names = _extract_model_and_feature_names(model)
    importances = estimator.feature_importances_
    top_idx = np.argsort(importances)[::-1][:15]

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.bar(feature_names[top_idx], importances[top_idx], color="#3498db", edgecolor="white")
    ax.set_xticks(range(15))
    ax.set_xticklabels(feature_names[top_idx], rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Importance")
    ax.set_title(title)
    plt.tight_layout()
    return fig


# ROC curve
def plot_roc_curve(model, X_data, Y_data, title="ROC Curve"):
    prob_pos = model.predict_proba(X_data)[:, 1]
    auc_score = roc_auc_score(Y_data, prob_pos)
    fpr, tpr, _ = roc_curve(Y_data, prob_pos, pos_label=1)

    print(f"ROC AUC ({title}): {auc_score:.2%}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc_score:.3f})", color="steelblue", lw=2)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random model", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    return fig


# Precision-recall vs threshold
def plot_recall_precision(model, X_data, Y_data, title="Precision-Recall vs Threshold"):
    """
    Should be called with VALIDATION data, not test data.
    The plot is for visual inspection only — no threshold is selected from it.
    """
    prob_pred = model.predict_proba(X_data)[:, 1]
    thresholds = np.arange(0.0, 1.0, step=0.01)
    recall_scores = [metrics.recall_score(Y_data, prob_pred > t) for t in thresholds]
    precis_scores = [metrics.precision_score(Y_data, prob_pred > t, zero_division=0) for t in thresholds]
    f1_scores = [metrics.f1_score(Y_data, prob_pred > t, zero_division=0) for t in thresholds]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(thresholds, recall_scores, label="Recall", color="steelblue", lw=2)
    ax.plot(thresholds, precis_scores, label="Precision", color="orange", lw=2)
    ax.plot(thresholds, f1_scores, label="F1", color="purple", lw=2, linestyle="--")
    ax.axvline(0.5, c="gray", linestyle="--", label="Default Threshold (0.5)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    return fig


# Confusion matrix
def plot_confusion_matrix(Y_data, preds, title="Confusion Matrix"):
    mat = confusion_matrix(Y_data, preds)
    mat_percent = mat.astype("float") / mat.sum(axis=1)[:, np.newaxis] * 100
    annotations = np.array(
        [[f"{count}\n({pct:.1f}%)" for count, pct in zip(row, pct_row)]
         for row, pct_row in zip(mat, mat_percent)]
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(mat, square=True, annot=annotations, fmt="", cbar=False,
                xticklabels=["Not Cancelled", "Cancelled"],
                yticklabels=["Not Cancelled", "Cancelled"],
                cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.tight_layout()
    return fig


# Combined ROC curve — all three models on the same axes
def plot_combined_roc(models_data):
    """
    Plot the validation ROC curves for all models on the same axes.

    models_data : list of (name, model, X_data, y_data, color) tuples
    Example:
        plot_combined_roc([
            ("Decision Tree", dt_model, X_val, y_val, "#3498db"),
            ("Random Forest", rf_model, X_val, y_val, "#323fb6"),
            ("XGBoost",       xgb_model, X_val, y_val, "#131b64"),
        ])
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model, X_data, y_data, color in models_data:
        prob_pos = model.predict_proba(X_data)[:, 1]
        auc_score = roc_auc_score(y_data, prob_pos)
        fpr, tpr, _ = roc_curve(y_data, prob_pos, pos_label=1)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC = {auc_score:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Combined ROC Curve for all 3 Models (Validation Set)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    return fig


# Model comparison bar chart
def compare_models(auc_dt: float, auc_rf: float, auc_xgb: float):
    """Bar chart comparing VALIDATION ROC-AUC of all three models."""
    categ = ["Decision Tree\n(GridSearch)", "Random Forest\n(GridSearch)", "XGBoost\n(GridSearch)"]
    values = [auc_dt, auc_rf, auc_xgb]
    colors = ["#3498db", "#323fb6", "#131b64"]

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(categ, values, color=colors, edgecolor="white")
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Validation ROC-AUC")
    ax.set_title("Model Comparison on the Validation Set (Primary Metric: ROC-AUC)")

    for i, v in enumerate(values):
        ax.text(i, v + 0.005, f"{v:.3f}", ha="center", fontsize=13, fontweight="bold")

    plt.tight_layout()
    return fig


# SHAP analysis
def shap_analysis(model, X_test):
    """
    Returns a dict of three figures:
      "bar": global mean |SHAP| importance
      "beeswarm": direction of each feature's effect
      "waterfall": per-booking explanation for the riskiest booking
    """
    print("Computing SHAP values...")

    if isinstance(model, Pipeline):
        pre = model.named_steps["preprocessor"]
        est = model.named_steps["model"]
        X_shap_arr = pre.transform(X_test)
        feat_names = pre.get_feature_names_out()
    else:
        est = model
        X_shap_arr = X_test.values if hasattr(X_test, "values") else X_test
        feat_names = X_test.columns.tolist() if hasattr(X_test, "columns") else []

    X_shap_df = pd.DataFrame(X_shap_arr, columns=feat_names)

    explainer = shap.TreeExplainer(est)
    shap_values_raw = explainer.shap_values(X_shap_df)

    # TreeExplainer returns a list [class0_array, class1_array] for RF/DT,
    # or a single 2-D array for XGBoost. Normalise to the positive-class (cancel) array.
    if isinstance(shap_values_raw, list):
        shap_values = shap_values_raw[1]   # index 1 = P(cancelled)
    else:
        shap_values = shap_values_raw

    # Scalar expected value: index 1 for list-style explainers.
    base_value = (
        explainer.expected_value[1]
        if isinstance(explainer.expected_value, (list, np.ndarray))
        else explainer.expected_value
    )

    print(f"SHAP values shape: {shap_values.shape}")
    print(f"Base value (prior log-odds / mean prediction): {base_value:.4f}")

    # Bar plot: global importance
    fig1, _ = plt.subplots()
    shap.summary_plot(shap_values, X_shap_df, plot_type="bar", show=False, color="#131b64")
    plt.title("Mean |SHAP| showcasing Global Feature Importance")
    plt.xlabel("Mean |SHAP value| (average impact on model output)")
    plt.tight_layout()

    # Beeswarm: direction of effects
    fig2, _ = plt.subplots()
    shap.summary_plot(shap_values, X_shap_df, max_display=15, show=False)
    plt.title("SHAP Beeswarm: How Each Feature Pushes the Cancellation Probability")
    plt.xlabel("SHAP value (positive = pushes toward cancellation)")
    plt.tight_layout()

    # Waterfall: explain the riskiest booking
    probs = model.predict_proba(X_test)[:, 1]
    riskiest_idx = int(np.argmax(probs))

    shap_exp = shap.Explanation(
        values=shap_values[riskiest_idx],
        base_values=base_value,
        data=X_shap_df.iloc[riskiest_idx].values,
        feature_names=list(feat_names),
    )
    fig3, _ = plt.subplots()
    shap.waterfall_plot(shap_exp, max_display=12, show=False)
    plt.title(f"SHAP Waterfall: Highest-Risk Booking, P(Cancel) = {probs[riskiest_idx]:.1%}")
    plt.tight_layout()

    return {"bar": fig1, "beeswarm": fig2, "waterfall": fig3}


# Revenue risk matrix
def revenue_risk_matrix(model, X_val, Y_val, X_test, Y_test):
    """
    Calibrate intervention thresholds on the VALIDATION set,
    then apply them to the TEST set for cleaner evaluation.

    Returns:
      fig : scatter plot (cancel prob x revenue at risk, coloured by tier)
      risk_df : the full risk table for the test set
    """

    # Compute revenue exposure (ADR × total nights) for both sets
    def revenue(X):
        return (X["adr"] * (X["stays_in_week_nights"] + X["stays_in_weekend_nights"])).clip(lower=0)

    rev_val = revenue(X_val)
    rev_test = revenue(X_test)

    # Calibrate thresholds on validation set
    prob_val = model.predict_proba(X_val)[:, 1]
    calib_df = pd.DataFrame({
        "cancel_prob": prob_val,
        "revenue_at_risk": rev_val.values,
    })
    calib_df["expected_revenue_loss"] = calib_df["cancel_prob"] * calib_df["revenue_at_risk"]

    loss_q50, loss_q75 = calib_df["expected_revenue_loss"].quantile([0.50, 0.75])
    prob_q60, prob_q80 = calib_df["cancel_prob"].quantile([0.60, 0.80])

    print(f"Calibrated loss thresholds (validation): q50=EUR {loss_q50:.0f}, q75=EUR {loss_q75:.0f}")
    print(f"Calibrated prob thresholds (validation): q60={prob_q60:.1%}, q80={prob_q80:.1%}")

    # Build risk table on test set using calibrated thresholds
    prob_test = model.predict_proba(X_test)[:, 1]

    risk_df = pd.DataFrame({
        "cancel_prob": prob_test,
        "revenue_at_risk": rev_test.values,
        "actual_cancel": Y_test.values,
        "lead_time": X_test["lead_time"].values,
    }, index=X_test.index)

    risk_df["expected_revenue_loss"] = risk_df["cancel_prob"] * risk_df["revenue_at_risk"]

    conditions = [
        (risk_df["expected_revenue_loss"] >= loss_q75) & (risk_df["cancel_prob"] >= prob_q80),
        (risk_df["expected_revenue_loss"] >= loss_q50) & (risk_df["cancel_prob"] >= prob_q60),
        risk_df["expected_revenue_loss"] >= loss_q50,
    ]
    choices = ["Critical - Request deposit", "High - Pre-stay engagement", "Medium - Add to overbook buffer"]
    risk_df["intervention"] = np.select(conditions, choices, default="Low - Monitor only")

    print("\nTop 15 bookings by expected revenue loss (test set):")
    top15 = risk_df.sort_values("expected_revenue_loss", ascending=False).head(15)[
        ["cancel_prob", "revenue_at_risk", "expected_revenue_loss", "lead_time", "intervention"]
    ].copy()
    top15["cancel_prob"] = top15["cancel_prob"].map("{:.1%}".format)
    top15["revenue_at_risk"] = top15["revenue_at_risk"].map("EUR {:.0f}".format)
    top15["expected_revenue_loss"] = top15["expected_revenue_loss"].map("EUR {:.0f}".format)
    print(top15.to_string())

    colors_map = {
        "Critical - Request deposit":"#e74c3c",
        "High - Pre-stay engagement":"#e67e22",
        "Medium - Add to overbook buffer":"#f1c40f",
        "Low - Monitor only":"#2ecc71",
    }

    y_cap = risk_df["revenue_at_risk"].quantile(0.99)

    fig, ax = plt.subplots(figsize=(12, 7))
    for tier, color in colors_map.items():
        mask = risk_df["intervention"] == tier
        ax.scatter(
            risk_df.loc[mask, "cancel_prob"],
            risk_df.loc[mask, "revenue_at_risk"].clip(0, y_cap),
            c=color, alpha=0.4, s=12, label=tier,
        )

    ax.axvline(prob_q60, color="gray", linestyle="--", alpha=0.45, label="Prob q60")
    ax.axvline(prob_q80, color="gray", linestyle="-.", alpha=0.45, label="Prob q80")
    ax.axhline(loss_q50, color="gray", linestyle="--", alpha=0.45, label="Loss q50")
    ax.axhline(loss_q75, color="gray", linestyle="-.", alpha=0.45, label="Loss q75")

    ax.set_xlabel("Cancellation Probability", fontsize=12)
    ax.set_ylabel(f"Revenue at Risk (EUR, capped at {y_cap:,.0f})", fontsize=12)
    ax.set_title(
        "Revenue Risk Matrix - Every Booking in the Test Set "
        "(Top-right = highest priority for intervention)",
        fontsize=13,
    )
    ax.legend(fontsize=9, loc="upper left")
    plt.tight_layout()

    return fig, risk_df
