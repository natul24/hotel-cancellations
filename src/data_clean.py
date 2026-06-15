"""
data_clean.py

Cleans the raw hotel bookings dataframe:
  - Drops leakage columns and low-quality columns
  - Fills missing values
"""

import pandas as pd


# Columns removed as part of cleaning
cols_dropped = [
    "reservation_status",           # Direct leakage: this column is the cancellation outcome
    "reservation_status_date",      # Direct leakage: date the status was set
    "booking_changes",              # Temporal leakage: always 0 at booking creation, accumulates later
    "assigned_room_type",           # Temporal leakage: known only at check-in, not at booking time
    "days_in_waiting_list",         # Near-zero variance: the vast majority of bookings have 0 days
    "company",                      # Many missing values
    "agent",                        # High cardinality, many missing values
    "arrival_date_week_number",     # Redundant with arrival_date_month
    "arrival_date_day_of_month",    # Too granular, not useful for prediction
    "deposit_type",                 # Reverse-causal: hotels pre-flag risky bookings as non-refundable
    "country",                      # High cardinality; majority Portugal — poor generalisation
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop leakage/irrelevant columns and fill missing values.
    Returns pd.DataFrame, a cleaned dataframe ready for feature engineering.
    """

    # Only drop columns that actually exist in this dataframe
    cols_present = [c for c in cols_dropped if c in df.columns]
    df_clean = df.drop(columns=cols_present)

    # Fill missing values
    df_clean["children"] = df_clean["children"].fillna(0)

    print("Columns remaining:", df_clean.shape[1])
    print("Missing values remaining:", df_clean.isnull().sum().sum())

    return df_clean


if __name__ == "__main__":
    from src.data_load import load_data
    df_raw = load_data()
    df_clean = clean_data(df_raw)
    print(df_clean.info())
