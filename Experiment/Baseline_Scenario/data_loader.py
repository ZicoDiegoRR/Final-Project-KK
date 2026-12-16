from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


def _resolve_data_path(filename: str) -> Path:
    """Mencari file CSV di folder umum maupun subfolder di dalam data/."""
    here = Path(__file__).resolve()
    search_roots = [
        here.parent.parent / "data",
        here.parent / "data",
        here.parent,
        Path.cwd() / "data",
        Path.cwd(),
    ]
    checked = []

    for root in search_roots:
        direct = root / filename
        checked.append(str(direct))
        if direct.exists() and direct.is_file():
            return direct

        if root.exists() and root.is_dir():
            for match in root.rglob(filename):
                if match.is_file():
                    return match

    raise FileNotFoundError(
        f"File '{filename}' tidak ditemukan. Lokasi yang dicek: {checked}"
    )


def load_housing_data(
    filename: str = "california_housing_price_log_transformed.csv",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Memuat dataset, membersihkan kolom index, dan melakukan train-test split."""
    data_path = _resolve_data_path(filename)
    df = pd.read_csv(data_path)

    # Hapus kolom index sisa ekspor CSV jika ada
    drop_cols = [col for col in df.columns if col.startswith("Unnamed:")]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    # Deteksi nama kolom target
    if "MedHouseVal (Target)" in df.columns:
        target_col = "MedHouseVal (Target)"
    elif "MedHouseVal" in df.columns:
        target_col = "MedHouseVal"
    else:
        raise ValueError("Kolom target (MedHouseVal) tidak ditemukan.")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test, list(X.columns)


def run_basic_eda(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Menampilkan EDA dasar pada data train (missing, skew, korelasi target, outlier IQR)."""
    q1 = X_train.quantile(0.25)
    q3 = X_train.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_pct = ((X_train.lt(lower_bound)) | (X_train.gt(upper_bound))).mean() * 100
    abs_corr = X_train.apply(lambda col: col.corr(y_train)).abs()
    skewness = X_train.skew()

    eda_df = pd.DataFrame({
        "Missing_Train": X_train.isnull().sum(),
        "Abs_Corr_Target": abs_corr,
        "Skewness": skewness,
        "Outlier_IQR_%": outlier_pct,
    }).sort_values(by="Abs_Corr_Target", ascending=False)

    print("=== EDA RINGKAS (DATA TRAIN) ===")
    print(f"Jumlah baris train : {len(X_train)}")
    print(f"Target missing     : {y_train.isnull().sum()}")
    print(eda_df.round(4).to_string())
    print()

    return eda_df


def compute_metrics(y_true, y_pred) -> dict:
    """Menghitung RMSE, MAE, dan MSE."""
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true, y_pred))
    return {"RMSE": rmse, "MAE": mae, "MSE": float(mse)}
