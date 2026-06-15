"""
training.py

Fits three models with GridSearchCV and returns the best estimators.
Preprocessing (imputation + OneHotEncoding) is done inside each Pipeline,
fitted on training folds only so no leakage from validation or test sets.

Models:
  train_decision_tree() --> fitted Pipeline + cv_results DataFrame for heatmap
  train_random_forest() --> fitted Pipeline
  train_xgboost() --> fitted Pipeline
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Optimise for AUC as better suited to imbalanced classification than accuracy
scoring = "roc_auc"


def _build_preprocessor(X_train):
    """Create shared preprocessing pipeline from raw feature dtypes of X_train."""

    num_cols = X_train.select_dtypes(exclude="object").columns.tolist()
    cat_cols = X_train.select_dtypes(include="object").columns.tolist()

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median"))]),
                num_cols,
            ),
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    )),
                ]),
                cat_cols,
            ),
        ]
    )


def train_decision_tree(X_train, Y_train):
    """
    Fit a Decision Tree with GridSearchCV.
    Returns:
      best_model : fitted Pipeline (preprocessor + DecisionTreeClassifier)
      cv_results : DataFrame of GridSearch results for the heatmap
    """

    preprocessor = _build_preprocessor(X_train)
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", DecisionTreeClassifier(criterion="entropy", random_state=123)),
    ])

    param_grid = {
        "model__max_depth": range(2, 10),
        "model__min_samples_leaf": [5, 10, 15],
    }

    grid = GridSearchCV(pipe, param_grid, scoring=scoring, cv=5, n_jobs=-1, verbose=1)
    grid.fit(X_train, Y_train)
    print("Best parameters:", grid.best_params_)

    best_model = grid.best_estimator_

    # Return cv_results so evaluation.py can build the GridSearch heatmap
    cv_results = pd.DataFrame(grid.cv_results_)[
        ["param_model__max_depth", "param_model__min_samples_leaf", "mean_test_score"]
    ]
    cv_results.columns = ["max_depth", "min_samples_leaf", "mean_cv_auc"]

    return best_model, cv_results


def train_random_forest(X_train, Y_train):
    """
    Fit a Random Forest with GridSearchCV.
    Returns:
      best_model  : fitted Pipeline (preprocessor + RandomForestClassifier)
      cv_results  : DataFrame[max_depth, min_samples_leaf, mean_cv_auc]
                    filtered to the best max_features slice (for heatmap)
      best_mf     : best max_features value (used as heatmap title annotation)
    """

    preprocessor = _build_preprocessor(X_train)
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=200, oob_score=True, random_state=123)),
    ])

    param_grid = {
        "model__max_depth": range(2, 15),
        "model__min_samples_leaf": [2, 3, 4, 5],
        "model__max_features": ["log2", "sqrt"],
    }

    grid = GridSearchCV(pipe, param_grid, scoring=scoring, cv=5, n_jobs=-1, verbose=0)
    grid.fit(X_train, Y_train)
    print("Best parameters:", grid.best_params_)

    best_model = grid.best_estimator_
    print(f"OOB Score: {best_model.named_steps['model'].oob_score_:.2%}")

    # Filter cv_results to best max_features slice so the heatmap mirrors legacy Section 7
    best_mf = grid.best_params_["model__max_features"]
    results = pd.DataFrame(grid.cv_results_)
    mask = results["param_model__max_features"] == best_mf
    cv_results = (
        results[mask][
            ["param_model__max_depth", "param_model__min_samples_leaf", "mean_test_score"]
        ]
        .rename(columns={
            "param_model__max_depth": "max_depth",
            "param_model__min_samples_leaf": "min_samples_leaf",
            "mean_test_score": "mean_cv_auc",
        })
    )

    return best_model, cv_results, best_mf


def train_xgboost(X_train, Y_train):
    """
    Fit an XGBoost classifier with GridSearchCV.
    reg_alpha (L1 regularisation) helps prevent overfitting on many features.
    Returns:
      best_model  : fitted Pipeline (preprocessor + XGBClassifier)
      cv_results  : DataFrame[max_depth, learning_rate, mean_cv_auc]
                    filtered to best n_estimators + reg_alpha slice (for heatmap)
      best_ne     : best n_estimators value (for heatmap title)
      best_ra     : best reg_alpha value (for heatmap title)
    """

    preprocessor = _build_preprocessor(X_train)
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(random_state=123)),
    ])

    param_grid = {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.01, 0.1, 0.2],
        "model__max_depth": [3, 5, 7, 10],
        "model__reg_alpha": [0.3, 0.5, 1],
    }

    grid = GridSearchCV(pipe, param_grid, scoring=scoring, cv=5, n_jobs=-1, verbose=0)
    grid.fit(X_train, Y_train)
    print("Best parameters:", grid.best_params_)

    # Filter cv_results to best n_estimators + reg_alpha slice to mirror legacy Section 8
    best_ne = grid.best_params_["model__n_estimators"]
    best_ra = grid.best_params_["model__reg_alpha"]
    results = pd.DataFrame(grid.cv_results_)
    mask = (
        (results["param_model__n_estimators"] == best_ne)
        & (results["param_model__reg_alpha"] == best_ra)
    )
    cv_results = (
        results[mask][
            ["param_model__max_depth", "param_model__learning_rate", "mean_test_score"]
        ]
        .rename(columns={
            "param_model__max_depth": "max_depth",
            "param_model__learning_rate": "learning_rate",
            "mean_test_score": "mean_cv_auc",
        })
    )

    return grid.best_estimator_, cv_results, best_ne, best_ra
