from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split


def _find_csv(filename: str) -> Path:
    here = Path(__file__).resolve()
    roots = [
        here.parent.parent / "data",
        here.parent / "data",
        here.parent,
        Path.cwd() / "data",
        Path.cwd(),
    ]
    for r in roots:
        if (r / filename).is_file():
            return r / filename
        if r.is_dir():
            hit = next((m for m in r.rglob(filename) if m.is_file()), None)
            if hit:
                return hit
    raise FileNotFoundError(f"File '{filename}' tidak ditemukan di {[str(x) for x in roots]}")


def load_housing_data(filename="california_housing_price_log_transformed.csv", test_size=0.2, random_state=42):
    df = pd.read_csv(_find_csv(filename))
    drop_cols = [c for c in df.columns if c.startswith("Unnamed:")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    target = "MedHouseVal (Target)" if "MedHouseVal (Target)" in df.columns else "MedHouseVal"
    X, y = df.drop(columns=[target]), df[target]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=random_state)
    return X_tr, X_te, y_tr, y_te, list(X.columns)


def run_basic_eda(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    q1, q3 = X_train.quantile(0.25), X_train.quantile(0.75)
    iqr = q3 - q1
    out_pct = ((X_train.lt(q1 - 1.5 * iqr)) | (X_train.gt(q3 + 1.5 * iqr))).mean() * 100
    eda = pd.DataFrame({
        "Missing_Train": X_train.isnull().sum(),
        "Abs_Corr_Target": X_train.apply(lambda c: c.corr(y_train)).abs(),
        "Skewness": X_train.skew(),
        "Outlier_IQR_%": out_pct,
    }).sort_values("Abs_Corr_Target", ascending=False)
    print(f"=== EDA (train={len(X_train)}, target_null={y_train.isnull().sum()}) ===\n", eda.round(4).to_string(), "\n")
    return eda


def compute_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {"RMSE": float(np.sqrt(mse)), "MAE": float(mean_absolute_error(y_true, y_pred)), "MSE": float(mse)}
