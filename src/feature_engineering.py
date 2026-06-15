"""
feature_engineering.py

Two steps, in the correct order to avoid data leakage:
  1. engineer_features(): add business-logic columns on the full cleaned dataset
  2. split_data(): train / validation / test split — no encoding here

Encoding is handled inside each model's sklearn Pipeline in training.py,
fitted on training folds only.

New features added:
  total_stay --> total nights booked (week + weekend)
  has_prior_cancellation --> 1 if guest cancelled before, else 0
  commitment_score  --> special requests + parking spaces
"""

import pandas as pd
from sklearn.model_selection import train_test_split


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add business-logic features to the cleaned dataframe.
    Safe to run on the full dataset — all operations are pure arithmetic
    on columns that already exist, so no test information leaks in.
    Returns a dataframe with new feature columns appended.
    """

    df = df.copy()

    # Total nights booked
    df["total_stay"] = df["stays_in_week_nights"] + df["stays_in_weekend_nights"]

    # Flag guests who have cancelled in the past
    df["has_prior_cancellation"] = (df["previous_cancellations"] > 0).astype(int)

    # Commitment score: more effort invested at booking time = less likely to cancel
    df["commitment_score"] = (df["total_of_special_requests"] + df["required_car_parking_spaces"])

    print("New features: total_stay, has_prior_cancellation, commitment_score")
    return df


def split_data(df: pd.DataFrame, random_state: int = 123):
    """
    Three-way split: train (60%) / validation (20%) / test (20%).

    - train: used for fitting and GridSearchCV hyperparameter tuning
    - validation: used for model-family selection and threshold calibration
    - test: final holdout, touched once for reporting

    Returns:
      X_train, X_val, X_test: feature splits (may contain object columns encoding happens inside Pipeline in training.py)
      Y_train, Y_val, Y_test: target splits
    """

    X = df.drop(columns=["is_canceled"])
    y = df["is_canceled"]

    # Split 1: hold out final test set
    X_temp, X_test, Y_temp, Y_test = train_test_split(X, y, test_size=0.2, random_state=random_state, stratify=y)

    # Split 2: split remaining data into train and validation
    X_train, X_val, Y_train, Y_val = train_test_split(X_temp, Y_temp, test_size=0.25, random_state=random_state, stratify=Y_temp)

    print("Training set: ", X_train.shape)
    print("Validation set: ", X_val.shape)
    print("Test set: ", X_test.shape)

    print("Class balance (train):")
    vc = Y_train.value_counts(normalize=True)
    print(f"  Not Cancelled: {vc[0]:.1%}")
    print(f"  Cancelled: {vc[1]:.1%}")

    return X_train, X_val, X_test, Y_train, Y_val, Y_test


if __name__ == "__main__":
    from src.data_load import load_data
    from src.data_clean import clean_data

    df_raw = load_data()
    df_clean = clean_data(df_raw)
    df_feat = engineer_features(df_clean)

    X_train, X_val, X_test, Y_train, Y_val, Y_test = split_data(df_feat)
    print(X_train.head())
