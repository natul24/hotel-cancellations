"""
main.py
-------
Orchestrates the full Hotel Cancellation pipeline.
Saves every plot artifact and the trained model to disk.
"""

import copy
import warnings
from pathlib import Path
warnings.filterwarnings("ignore")

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    precision_score, recall_score, f1_score,
)

try:
    from src.data_load import load_data
    from src.data_clean import clean_data
    from src.feature_engineering import engineer_features, split_data
    from src.training import train_decision_tree, train_random_forest, train_xgboost
    from src.evaluation import (
        plot_dt_gridsearch_heatmap,
        plot_gridsearch_heatmap,
        plot_importances,
        plot_roc_curve,
        plot_recall_precision,
        plot_confusion_matrix,
        compare_models,
        plot_combined_roc,
        shap_analysis,
        revenue_risk_matrix,
    )
except ModuleNotFoundError:
    from data_load import load_data
    from data_clean import clean_data
    from feature_engineering import engineer_features, split_data
    from training import train_decision_tree, train_random_forest, train_xgboost
    from evaluation import (
        plot_dt_gridsearch_heatmap,
        plot_gridsearch_heatmap,
        plot_importances,
        plot_roc_curve,
        plot_recall_precision,
        plot_confusion_matrix,
        compare_models,
        plot_combined_roc,
        shap_analysis,
        revenue_risk_matrix,
    )


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_DIR = PROJECT_ROOT / "model"
DATA_DIR = PROJECT_ROOT / "data"


def save_fig(fig, path):
    """Save a matplotlib figure to disk and close it."""
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.clf()
    print(f"  Saved: {path}")


def main():

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)

    # 1. Load
    print("1. LOAD DATA")
    df_raw = load_data(DATA_DIR / "hotel_bookings.csv")
    print()

    # 2. Clean
    print("2. CLEAN DATA")
    df_clean = clean_data(df_raw)
    print()

    # 3. Feature engineering + split
    print("3. FEATURE ENGINEERING")
    df_feat = engineer_features(df_clean)
    print()

    print("4. TRAIN / VALIDATION / TEST SPLIT")
    X_train, X_val, X_test, Y_train, Y_val, Y_test = split_data(df_feat)
    print()

    # 4. Train three models on X_train only
    print("5a. DECISION TREE")
    dt_model, dt_grid_results = train_decision_tree(X_train, Y_train)

    print("\n5b. RANDOM FOREST")
    rf_model, rf_grid_results, rf_best_mf = train_random_forest(X_train, Y_train)

    print("\n5c. XGBOOST")
    xgb_model, xgb_grid_results, xgb_best_ne, xgb_best_ra = train_xgboost(X_train, Y_train)
    print()

    # 5. Validation metrics (used for model selection)
    print("6. VALIDATION METRICS")
    acc_dt_val = accuracy_score(Y_val, dt_model.predict(X_val))
    acc_rf_val = accuracy_score(Y_val, rf_model.predict(X_val))
    acc_xgb_val = accuracy_score(Y_val, xgb_model.predict(X_val))

    prob_dt_val = dt_model.predict_proba(X_val)[:, 1]
    prob_rf_val = rf_model.predict_proba(X_val)[:, 1]
    prob_xgb_val = xgb_model.predict_proba(X_val)[:, 1]

    auc_dt_val = roc_auc_score(Y_val, prob_dt_val)
    auc_rf_val = roc_auc_score(Y_val, prob_rf_val)
    auc_xgb_val = roc_auc_score(Y_val, prob_xgb_val)

    print(f"  Decision Tree val accuracy: {acc_dt_val:.2%} | val AUC: {auc_dt_val:.4f}")
    print(f"  Random Forest val accuracy: {acc_rf_val:.2%} | val AUC: {auc_rf_val:.4f}")
    print(f"  XGBoost val accuracy: {acc_xgb_val:.2%} | val AUC: {auc_xgb_val:.4f}")

    # Select the best model by validation ROC-AUC (threshold-agnostic ranking metric)
    val_auc_map = {"Decision Tree": auc_dt_val, "Random Forest": auc_rf_val, "XGBoost": auc_xgb_val}
    val_model_map = {"Decision Tree": dt_model, "Random Forest": rf_model, "XGBoost": xgb_model}

    selected_model_name = max(val_auc_map, key=val_auc_map.get)
    selected_model = val_model_map[selected_model_name]
    print(f"  Selected model: {selected_model_name} (val AUC={val_auc_map[selected_model_name]:.4f})")

    # 6. Save per-model evaluation plots (on validation set)
    print("7. SAVING EVALUATION PLOTS")

    # Decision Tree
    save_fig(plot_dt_gridsearch_heatmap(dt_grid_results), ARTIFACTS_DIR / "dt_gridsearch_heatmap.png")
    save_fig(plot_importances(dt_model, "Feature Importances for Decision Tree"), ARTIFACTS_DIR / "dt_feature_importances.png")
    save_fig(plot_roc_curve(dt_model, X_val, Y_val, "ROC Curve for Decision Tree (Validation)"), ARTIFACTS_DIR / "dt_roc_curve.png")
    save_fig(plot_recall_precision(dt_model, X_val, Y_val, "Precision-Recall for Decision Tree (Validation)"), ARTIFACTS_DIR / "dt_precision_recall.png")
    save_fig(plot_confusion_matrix(Y_val, dt_model.predict(X_val), "Confusion Matrix for Decision Tree (Validation)"), ARTIFACTS_DIR / "dt_confusion_matrix.png")

    # Random Forest
    save_fig(plot_gridsearch_heatmap(
        rf_grid_results,
        index_col="min_samples_leaf",
        columns_col="max_depth",
        title=f"GridSearch RF CV AUC (max_features={rf_best_mf})",
    ), ARTIFACTS_DIR / "rf_gridsearch_heatmap.png")
    save_fig(plot_importances(rf_model, "Feature Importances for Random Forest"), ARTIFACTS_DIR / "rf_feature_importances.png")
    save_fig(plot_roc_curve(rf_model, X_val, Y_val, "ROC Curve for Random Forest (Validation)"), ARTIFACTS_DIR / "rf_roc_curve.png")
    save_fig(plot_recall_precision(rf_model, X_val, Y_val, "Precision-Recall for Random Forest (Validation)"), ARTIFACTS_DIR / "rf_precision_recall.png")
    save_fig(plot_confusion_matrix(Y_val, rf_model.predict(X_val), "Confusion Matrix for Random Forest (Validation)"), ARTIFACTS_DIR / "rf_confusion_matrix.png")

    # XGBoost (validation)
    save_fig(plot_gridsearch_heatmap(
        xgb_grid_results,
        index_col="learning_rate",
        columns_col="max_depth",
        title=f"GridSearch XGBoost CV AUC (n_estimators={xgb_best_ne}, reg_alpha={xgb_best_ra})",
    ), ARTIFACTS_DIR / "xgb_gridsearch_heatmap.png")
    save_fig(plot_importances(xgb_model, "Feature Importances for XGBoost"), ARTIFACTS_DIR / "xgb_feature_importances.png")
    save_fig(plot_roc_curve(xgb_model, X_val, Y_val, "ROC Curve for XGBoost (Validation)"), ARTIFACTS_DIR / "xgb_roc_curve.png")
    save_fig(plot_recall_precision(xgb_model, X_val, Y_val, "Precision-Recall for XGBoost (Validation)"), ARTIFACTS_DIR / "xgb_precision_recall.png")
    save_fig(plot_confusion_matrix(Y_val, xgb_model.predict(X_val), "Confusion Matrix for XGBoost (Validation)"), ARTIFACTS_DIR / "xgb_confusion_matrix.png")

    # Model comparison + combined ROC (all three on one chart)
    save_fig(compare_models(auc_dt_val, auc_rf_val, auc_xgb_val), ARTIFACTS_DIR / "model_comparison.png")
    save_fig(plot_combined_roc([
        ("Decision Tree", dt_model, X_val, Y_val, "#3498db"),
        ("Random Forest", rf_model, X_val, Y_val, "#323fb6"),
        ("XGBoost", xgb_model, X_val, Y_val, "#131b64"),
    ]), ARTIFACTS_DIR / "combined_roc_curve.png")

    # ── 7. Refit selected model on train+val, evaluate ONCE on test ──────────
    print(f"\n7. FINAL TEST EVALUATION ({selected_model_name}, refit on train+val)")
    X_trainval = pd.concat([X_train, X_val], axis=0)
    Y_trainval = pd.concat([Y_train, Y_val], axis=0)
    final_model = copy.deepcopy(selected_model)
    final_model.fit(X_trainval, Y_trainval)

    prob_final_test = final_model.predict_proba(X_test)[:, 1]
    pred_test = final_model.predict(X_test)

    print(f"\n  {'Metric':<12} {'Score':>10}")
    print("  " + "-" * 22)
    for metric_name, fn in [("Accuracy", accuracy_score),
                            ("Precision", precision_score),
                            ("Recall", recall_score),
                            ("F1", f1_score)]:
        print(f"  {metric_name:<12} {fn(Y_test, pred_test):>10.2%}")
    print(f"  {'AUC':<12} {roc_auc_score(Y_test, prob_final_test):>10.4f}")

    save_fig(plot_confusion_matrix(Y_test, pred_test,
                                   f"Confusion Matrix - {selected_model_name} (Final Test)"),
             ARTIFACTS_DIR / "final_confusion_test.png")

    # 9. SHAP (on test set, using final refitted model)
    print("\n9. SHAP ANALYSIS")
    shap_figs = shap_analysis(final_model, X_test)
    save_fig(shap_figs["bar"], ARTIFACTS_DIR / "shap_bar.png")
    save_fig(shap_figs["beeswarm"], ARTIFACTS_DIR / "shap_beeswarm.png")
    save_fig(shap_figs["waterfall"], ARTIFACTS_DIR / "shap_waterfall.png")

    # 9. Revenue risk matrix (thresholds calibrated on val, applied to test)
    print("\n10. REVENUE RISK MATRIX")
    risk_fig, risk_df = revenue_risk_matrix(final_model, X_val, Y_val, X_test, Y_test)
    save_fig(risk_fig, ARTIFACTS_DIR / "revenue_risk_matrix.png")

    # 10. Save model and test predictions for app.py
    print("\n11. SAVING MODEL & DATA ARTIFACTS")

    joblib.dump(
        {
            "model": final_model,
            "raw_feature_names": X_train.columns.tolist(),
        },
        MODEL_DIR / "xgb_model.joblib",
    )
    print(f"  Saved: {MODEL_DIR / 'xgb_model.joblib'}")

    export = X_test.copy()
    export["cancel_prob"] = prob_final_test
    export["actual_cancel"] = Y_test.values
    export["revenue_at_risk"] = (X_test["adr"] * (X_test["stays_in_week_nights"] + X_test["stays_in_weekend_nights"])).clip(lower=0).values
    export["expected_loss"] = export["cancel_prob"] * export["revenue_at_risk"]
    export["intervention"] = risk_df["intervention"].values
    export.to_csv(DATA_DIR / "test_predictions.csv", index=False)
    print(f"  Saved: {DATA_DIR / 'test_predictions.csv'}")

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
