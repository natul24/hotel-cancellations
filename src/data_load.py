"""
data_load.py

Loads the hotel bookings dataset.
Tries local CSV first; otherwise downloads from Kaggle.
"""

import shutil
import pandas as pd
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_data(local_path: str | Path = PROJECT_ROOT / "data" / "hotel_bookings.csv") -> pd.DataFrame:
    """
    Load hotel_bookings.csv from disk.
    If not found locally, download from Kaggle and save for future runs.
    Returns pd.DataFrame, raw dataset (119 390 rows × 32 columns)
    """

    local_csv = Path(local_path)
    if not local_csv.is_absolute():
        local_csv = PROJECT_ROOT / local_csv
    local_csv.parent.mkdir(parents=True, exist_ok=True)

    try:
        df = pd.read_csv(local_csv)

    except FileNotFoundError:
        print("Local CSV not found, downloading from Kaggle...")

        import kagglehub
        dataset_dir = Path(kagglehub.dataset_download("jessemostipak/hotel-booking-demand"))
        src_csv = dataset_dir / "hotel_bookings.csv"
        shutil.copy2(src_csv, local_csv)
        df = pd.read_csv(local_csv)
    print("Shape:", df.shape)
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.head())
