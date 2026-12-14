from pathlib import Path
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import KFold, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from data_loader import compute_metrics, load_housing_data, run_basic_eda


# ==========================================
# 1. KONFIGURASI EKSPERIMEN (SESUAIKAN TIM)
# ==========================================
# Pilih: "california_housing_price_log_transformed.csv" atau "california_housing_price.csv"
DATA_FILENAME = "california_housing_price_log_transformed.csv"
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_NEIGHBORS = 5

# Kandidat seleksi fitur manual (silakan tambah/ubah sesuai hasil ranking & diskusi tim)
CANDIDATE_FEATURE_SETS = {
    "FS_Geo_Income": ["MedInc", "Latitude", "Longitude"],
    "FS_Top6_Manual": [
        "MedInc", "Latitude", "Longitude", "AveRooms", "AveOccup", "HouseAge"
    ],
    "FS_Top5_Manual": ["MedInc", "Latitude", "Longitude", "AveRooms", "HouseAge"],
}

# Jika ingin mengunci jumlah komponen PCA tertentu, isi angka (misal 3 atau 7).
# Jika None, otomatis memilih jumlah komponen reduksi terbaik (1 s/d jumlah_fitur - 1).
FIXED_PCA_COMPONENTS = None

# Jumlah komponen pembanding tambahan (misal 3 untuk ruang laten 3D)
COMPARE_PCA_COMPONENTS = 3


def main():
    X_train, X_test, y_train, y_test, feature_cols = load_housing_data(
        filename=DATA_FILENAME,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    print(f"Dataset aktif : {DATA_FILENAME}")
    print(f"Jumlah fitur  : {len(feature_cols)} -> {feature_cols}\n")

    # ------------------------------------------
    # 0. EDA & RANKING FITUR DI TRAIN SET
    # ------------------------------------------
    run_basic_eda(X_train, y_train)

    mi_scores = pd.Series(
        mutual_info_regression(X_train, y_train, random_state=RANDOM_STATE),
        index=X_train.columns,
    ).sort_values(ascending=False)

    corr_abs = X_train.apply(lambda col: col.corr(y_train)).abs().sort_values(ascending=False)

    ranking_df = pd.DataFrame({
        "Abs_Corr_Target": corr_abs,
        "Mutual_Info": mi_scores,
    }).sort_values(by="Mutual_Info", ascending=False)

    print("=== RANKING KORELASI & MUTUAL INFORMATION (TRAIN SET) ===")
    print(ranking_df.round(4).to_string(), "\n")

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    summary_rows = []
    detail_rows = []

    # ------------------------------------------
    # 1. BASELINE KNN + ROBUST SCALER
    # ------------------------------------------
    baseline_pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=N_NEIGHBORS)),
    ])

    cv_rmse_base = -cross_val_score(
        baseline_pipe,
        X_train,
        y_train,
        scoring="neg_root_mean_squared_error",
        cv=cv,
    ).mean()

    baseline_pipe.fit(X_train, y_train)
    pred_base = baseline_pipe.predict(X_test)
    test_base = compute_metrics(y_test, pred_base)

    print("=== [1] BASELINE KNN (FITUR AWAL + ROBUST SCALER) ===")
    print(f"5-Fold CV Train RMSE : {cv_rmse_base:.4f}")
    print(
        f"Test RMSE / MAE / MSE: "
        f"{test_base['RMSE']:.4f} / {test_base['MAE']:.4f} / {test_base['MSE']:.4f}\n"
    )

    base_record = {
        "Tahap": "Baseline KNN",
        "Detail": f"All {len(feature_cols)} features + RobustScaler (K={N_NEIGHBORS})",
        "CV_5Fold_Train_RMSE": cv_rmse_base,
        "Test_RMSE": test_base["RMSE"],
        "Test_MAE": test_base["MAE"],
        "Test_MSE": test_base["MSE"],
    }
    summary_rows.append(base_record)
    detail_rows.append({"Kategori": "Baseline", **base_record})

    # ------------------------------------------
    # 2. FEATURE SELECTION MANUAL + 5-FOLD CV
    # ------------------------------------------
    print("=== [2] FEATURE SELECTION MANUAL (5-FOLD CV DI TRAIN) ===")
    best_fs_name = None
    best_fs_cols = None
    best_fs_cv_rmse = float("inf")

    for name, cols in CANDIDATE_FEATURE_SETS.items():
        valid_cols = [c for c in cols if c in X_train.columns]
        fs_pipe = Pipeline([
            ("scaler", RobustScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=N_NEIGHBORS)),
        ])
        cv_rmse = -cross_val_score(
            fs_pipe,
            X_train[valid_cols],
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=cv,
        ).mean()

        fs_pipe.fit(X_train[valid_cols], y_train)
        test_m = compute_metrics(y_test, fs_pipe.predict(X_test[valid_cols]))

        print(
            f"- {name} ({len(valid_cols)} fitur): "
            f"CV RMSE = {cv_rmse:.4f} | Test RMSE = {test_m['RMSE']:.4f}"
        )

        detail_rows.append({
            "Kategori": "Feature Selection Candidate",
            "Tahap": f"FS Candidate ({name})",
            "Detail": f"Fitur: {', '.join(valid_cols)}",
            "CV_5Fold_Train_RMSE": cv_rmse,
            "Test_RMSE": test_m["RMSE"],
            "Test_MAE": test_m["MAE"],
            "Test_MSE": test_m["MSE"],
        })

        if cv_rmse < best_fs_cv_rmse:
            best_fs_cv_rmse = cv_rmse
            best_fs_name = name
            best_fs_cols = valid_cols

    best_fs_pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("knn", KNeighborsRegressor(n_neighbors=N_NEIGHBORS)),
    ])
    best_fs_pipe.fit(X_train[best_fs_cols], y_train)
    pred_fs = best_fs_pipe.predict(X_test[best_fs_cols])
    test_fs = compute_metrics(y_test, pred_fs)

    print(f"\nTerbaik FS: {best_fs_name} -> {best_fs_cols}")
    print(
        f"Test RMSE / MAE / MSE: "
        f"{test_fs['RMSE']:.4f} / {test_fs['MAE']:.4f} / {test_fs['MSE']:.4f}\n"
    )

    summary_rows.append({
        "Tahap": f"Feature Selection Manual ({best_fs_name})",
        "Detail": f"Fitur: {', '.join(best_fs_cols)}",
        "CV_5Fold_Train_RMSE": best_fs_cv_rmse,
        "Test_RMSE": test_fs["RMSE"],
        "Test_MAE": test_fs["MAE"],
        "Test_MSE": test_fs["MSE"],
    })

    # ------------------------------------------
    # 3. PCA + 5-FOLD CV + ROBUST SCALER (REDUKSI DIMENSI: 1 s/d fitur_awal - 1)
    # ------------------------------------------
    print("=== [3] PCA + ROBUST SCALER (5-FOLD CV DI TRAIN) ===")
    pca_records = []
    max_reduced_comp = max(1, X_train.shape[1] - 1)

    for n_comp in range(1, max_reduced_comp + 1):
        pca_pipe = Pipeline([
            ("scaler", RobustScaler()),
            ("pca", PCA(n_components=n_comp, random_state=RANDOM_STATE)),
            ("knn", KNeighborsRegressor(n_neighbors=N_NEIGHBORS)),
        ])
        cv_rmse = -cross_val_score(
            pca_pipe,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=cv,
        ).mean()

        pca_pipe.fit(X_train, y_train)
        test_m = compute_metrics(y_test, pca_pipe.predict(X_test))
        exp_var = float(pca_pipe.named_steps["pca"].explained_variance_ratio_.sum())

        row_data = {
            "n_components": n_comp,
            "Explained_Variance": exp_var,
            "CV_5Fold_Train_RMSE": cv_rmse,
            "Test_RMSE": test_m["RMSE"],
            "Test_MAE": test_m["MAE"],
            "Test_MSE": test_m["MSE"],
        }
        pca_records.append(row_data)

        detail_rows.append({
            "Kategori": "PCA Candidate",
            "Tahap": f"PCA (n_components={n_comp})",
            "Detail": f"RobustScaler + PCA({n_comp}), ExpVar={exp_var:.2%}",
            "CV_5Fold_Train_RMSE": cv_rmse,
            "Test_RMSE": test_m["RMSE"],
            "Test_MAE": test_m["MAE"],
            "Test_MSE": test_m["MSE"],
        })

        print(
            f"- n_components = {n_comp} (ExpVar={exp_var:.2%}): "
            f"CV RMSE = {cv_rmse:.4f} | Test RMSE = {test_m['RMSE']:.4f}"
        )

    pca_df = pd.DataFrame(pca_records)
    best_auto_comp = int(pca_df.sort_values("CV_5Fold_Train_RMSE").iloc[0]["n_components"])
    chosen_comp = (
        FIXED_PCA_COMPONENTS if FIXED_PCA_COMPONENTS is not None else best_auto_comp
    )

    final_pca_pipe = Pipeline([
        ("scaler", RobustScaler()),
        ("pca", PCA(n_components=chosen_comp, random_state=RANDOM_STATE)),
        ("knn", KNeighborsRegressor(n_neighbors=N_NEIGHBORS)),
    ])
    final_pca_pipe.fit(X_train, y_train)
    pred_pca = final_pca_pipe.predict(X_test)
    test_pca = compute_metrics(y_test, pred_pca)

    best_pca_cv_rmse = float(
        pca_df.loc[pca_df["n_components"] == chosen_comp, "CV_5Fold_Train_RMSE"].iloc[0]
    )
    explained_var = float(
        final_pca_pipe.named_steps["pca"].explained_variance_ratio_.sum()
    )

    print(
        f"\nPCA Terpilih (Reduksi Terbaik): n_components = {chosen_comp} "
        f"(Explained Variance = {explained_var:.2%})"
    )
    print(
        f"Test RMSE / MAE / MSE: "
        f"{test_pca['RMSE']:.4f} / {test_pca['MAE']:.4f} / {test_pca['MSE']:.4f}\n"
    )

    summary_rows.append({
        "Tahap": f"PCA + KNN (n_components={chosen_comp})",
        "Detail": f"RobustScaler + PCA({chosen_comp}), ExpVar={explained_var:.2%}",
        "CV_5Fold_Train_RMSE": best_pca_cv_rmse,
        "Test_RMSE": test_pca["RMSE"],
        "Test_MAE": test_pca["MAE"],
        "Test_MSE": test_pca["MSE"],
    })

    # Tambahkan pembanding PCA n_components=3 jika belum terpilih
    if chosen_comp != COMPARE_PCA_COMPONENTS and COMPARE_PCA_COMPONENTS <= max_reduced_comp:
        row_comp3 = pca_df.loc[pca_df["n_components"] == COMPARE_PCA_COMPONENTS].iloc[0]
        summary_rows.append({
            "Tahap": f"PCA Pembanding (n_components={COMPARE_PCA_COMPONENTS})",
            "Detail": f"RobustScaler + PCA({COMPARE_PCA_COMPONENTS}), ExpVar={row_comp3['Explained_Variance']:.2%}",
            "CV_5Fold_Train_RMSE": float(row_comp3["CV_5Fold_Train_RMSE"]),
            "Test_RMSE": float(row_comp3["Test_RMSE"]),
            "Test_MAE": float(row_comp3["Test_MAE"]),
            "Test_MSE": float(row_comp3["Test_MSE"]),
        })

    # ------------------------------------------
    # 4. SIMPAN RINGKASAN & DETAIL EKSPERIMEN
    # ------------------------------------------
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = out_dir / "skenario1_ringkasan.csv"
    detail_csv = out_dir / "skenario1_detail_eksperimen.csv"

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(detail_rows)

    summary_df.to_csv(summary_csv, index=False)
    detail_df.to_csv(detail_csv, index=False)

    print("=== RINGKASAN AKHIR SKENARIO 1 ===")
    print(summary_df.to_string(index=False))
    print(f"\nRingkasan tersimpan ke : {summary_csv}")
    print(f"Detail tersimpan ke    : {detail_csv}")


if __name__ == "__main__":
    main()