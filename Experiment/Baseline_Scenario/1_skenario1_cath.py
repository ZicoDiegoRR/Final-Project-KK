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

# Kandidat seleksi fitur dibangkitkan otomatis dari ranking Mutual Information di X_train
AUTO_MI_TOP_K = [3, 4, 5, 6]

# Opsional: tambahkan kandidat manual/kustom jika ingin dibandingkan di CV
EXTRA_CANDIDATE_SETS = {}

# Jika ingin mengunci jumlah komponen PCA tertentu, isi angka (misal 3 atau 7).
# Jika None, otomatis memilih jumlah komponen reduksi terbaik (1 s/d jumlah_fitur - 1).
FIXED_PCA_COMPONENTS = None

# Jumlah komponen pembanding tambahan (misal 3 untuk ruang laten 3D)
COMPARE_PCA_COMPONENTS = 3


def build_knn_pipeline(
    n_neighbors: int,
    n_pca_components: int | None = None,
    random_state: int = 42,
) -> Pipeline:
    steps = [("scaler", RobustScaler())]
    if n_pca_components is not None:
        steps.append(("pca", PCA(n_components=n_pca_components, random_state=random_state)))
    steps.append(("knn", KNeighborsRegressor(n_neighbors=n_neighbors)))
    return Pipeline(steps)


def eval_cv_rmse(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, cv: KFold) -> float:
    scores = -cross_val_score(
        pipe,
        X,
        y,
        scoring="neg_root_mean_squared_error",
        cv=cv,
    )
    return float(scores.mean())


def build_candidate_sets(
    mi_scores: pd.Series,
    top_k_list: list[int],
    extra_sets: dict[str, list[str]],
    valid_cols: set[str],
) -> dict[str, list[str]]:
    ranked_cols = [c for c in mi_scores.index if c in valid_cols]
    max_k = len(ranked_cols)
    candidates: dict[str, list[str]] = {}

    for k in top_k_list:
        if 1 <= k <= max_k:
            candidates[f"MI_Top{k}"] = ranked_cols[:k]

    for name, cols in extra_sets.items():
        filtered = [c for c in cols if c in valid_cols]
        if filtered:
            candidates[name] = filtered

    return candidates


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
    ranking_df["MI_Rank"] = range(1, len(ranking_df) + 1)

    print("=== RANKING KORELASI & MUTUAL INFORMATION (TRAIN SET) ===")
    print(ranking_df.round(4).to_string(), "\n")

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    summary_rows = []
    detail_rows = []

    # ------------------------------------------
    # 1. BASELINE KNN + ROBUST SCALER
    # ------------------------------------------
    baseline_pipe = build_knn_pipeline(N_NEIGHBORS)
    cv_rmse_base = eval_cv_rmse(baseline_pipe, X_train, y_train, cv)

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
    # 2. SELEKSI FITUR OTOMATIS BERBASIS MI + 5-FOLD CV
    # ------------------------------------------
    candidate_sets = build_candidate_sets(
        mi_scores=mi_scores,
        top_k_list=AUTO_MI_TOP_K,
        extra_sets=EXTRA_CANDIDATE_SETS,
        valid_cols=set(X_train.columns),
    )

    print("=== [2] SELEKSI FITUR OTOMATIS (5-FOLD CV DI TRAIN) ===")
    best_fs_name = None
    best_fs_cols = None
    best_fs_cv_rmse = float("inf")

    for name, cols in candidate_sets.items():
        fs_pipe = build_knn_pipeline(N_NEIGHBORS)
        cv_rmse = eval_cv_rmse(fs_pipe, X_train[cols], y_train, cv)

        print(f"- {name} ({len(cols)} fitur) -> {cols}: CV RMSE = {cv_rmse:.4f}")

        detail_rows.append({
            "Kategori": "Feature Selection Candidate",
            "Tahap": f"FS Candidate ({name})",
            "Detail": f"Fitur: {', '.join(cols)}",
            "CV_5Fold_Train_RMSE": cv_rmse,
            "Test_RMSE": None,
            "Test_MAE": None,
            "Test_MSE": None,
        })

        if cv_rmse < best_fs_cv_rmse:
            best_fs_cv_rmse = cv_rmse
            best_fs_name = name
            best_fs_cols = cols

    best_fs_pipe = build_knn_pipeline(N_NEIGHBORS)
    best_fs_pipe.fit(X_train[best_fs_cols], y_train)
    pred_fs = best_fs_pipe.predict(X_test[best_fs_cols])
    test_fs = compute_metrics(y_test, pred_fs)

    for row in detail_rows:
        if row["Tahap"] == f"FS Candidate ({best_fs_name})":
            row["Test_RMSE"] = test_fs["RMSE"]
            row["Test_MAE"] = test_fs["MAE"]
            row["Test_MSE"] = test_fs["MSE"]

    print(f"\nTerbaik FS: {best_fs_name} -> {best_fs_cols}")
    print(f"5-Fold CV Train RMSE : {best_fs_cv_rmse:.4f}")
    print(
        f"Test RMSE / MAE / MSE: "
        f"{test_fs['RMSE']:.4f} / {test_fs['MAE']:.4f} / {test_fs['MSE']:.4f}\n"
    )

    summary_rows.append({
        "Tahap": f"Feature Selection ({best_fs_name})",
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
        pca_pipe = build_knn_pipeline(
            N_NEIGHBORS, n_pca_components=n_comp, random_state=RANDOM_STATE
        )
        cv_rmse = eval_cv_rmse(pca_pipe, X_train, y_train, cv)

        pca_pipe.fit(X_train, y_train)
        exp_var = float(pca_pipe.named_steps["pca"].explained_variance_ratio_.sum())

        row_data = {
            "n_components": n_comp,
            "Explained_Variance": exp_var,
            "CV_5Fold_Train_RMSE": cv_rmse,
        }
        pca_records.append(row_data)

        detail_rows.append({
            "Kategori": "PCA Candidate",
            "Tahap": f"PCA (n_components={n_comp})",
            "Detail": f"RobustScaler + PCA({n_comp}), ExpVar={exp_var:.2%}",
            "CV_5Fold_Train_RMSE": cv_rmse,
            "Test_RMSE": None,
            "Test_MAE": None,
            "Test_MSE": None,
        })

        print(f"- n_components = {n_comp} (ExpVar={exp_var:.2%}): CV RMSE = {cv_rmse:.4f}")

    pca_df = pd.DataFrame(pca_records)
    best_auto_comp = int(pca_df.sort_values("CV_5Fold_Train_RMSE").iloc[0]["n_components"])
    chosen_comp = (
        FIXED_PCA_COMPONENTS if FIXED_PCA_COMPONENTS is not None else best_auto_comp
    )

    final_pca_pipe = build_knn_pipeline(
        N_NEIGHBORS, n_pca_components=chosen_comp, random_state=RANDOM_STATE
    )
    final_pca_pipe.fit(X_train, y_train)
    pred_pca = final_pca_pipe.predict(X_test)
    test_pca = compute_metrics(y_test, pred_pca)

    best_pca_cv_rmse = float(
        pca_df.loc[pca_df["n_components"] == chosen_comp, "CV_5Fold_Train_RMSE"].iloc[0]
    )
    explained_var = float(
        final_pca_pipe.named_steps["pca"].explained_variance_ratio_.sum()
    )

    for row in detail_rows:
        if row["Tahap"] == f"PCA (n_components={chosen_comp})":
            row["Test_RMSE"] = test_pca["RMSE"]
            row["Test_MAE"] = test_pca["MAE"]
            row["Test_MSE"] = test_pca["MSE"]

    print(
        f"\nPCA Terpilih (Reduksi Terbaik): n_components = {chosen_comp} "
        f"(Explained Variance = {explained_var:.2%})"
    )
    print(f"5-Fold CV Train RMSE : {best_pca_cv_rmse:.4f}")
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
        comp3_pipe = build_knn_pipeline(
            N_NEIGHBORS, n_pca_components=COMPARE_PCA_COMPONENTS, random_state=RANDOM_STATE
        )
        comp3_pipe.fit(X_train, y_train)
        test_comp3 = compute_metrics(y_test, comp3_pipe.predict(X_test))
        row_comp3 = pca_df.loc[pca_df["n_components"] == COMPARE_PCA_COMPONENTS].iloc[0]

        summary_rows.append({
            "Tahap": f"PCA Pembanding (n_components={COMPARE_PCA_COMPONENTS})",
            "Detail": f"RobustScaler + PCA({COMPARE_PCA_COMPONENTS}), ExpVar={row_comp3['Explained_Variance']:.2%}",
            "CV_5Fold_Train_RMSE": float(row_comp3["CV_5Fold_Train_RMSE"]),
            "Test_RMSE": test_comp3["RMSE"],
            "Test_MAE": test_comp3["MAE"],
            "Test_MSE": test_comp3["MSE"],
        })

    # ------------------------------------------
    # 4. SIMPAN RINGKASAN, DETAIL & RANKING FITUR
    # ------------------------------------------
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = out_dir / "skenario1_ringkasan.csv"
    detail_csv = out_dir / "skenario1_detail_eksperimen.csv"
    ranking_csv = out_dir / "skenario1_ranking_fitur.csv"

    summary_df = pd.DataFrame(summary_rows)
    detail_df = pd.DataFrame(detail_rows)

    summary_df.to_csv(summary_csv, index=False)
    detail_df.to_csv(detail_csv, index=False)
    ranking_df.reset_index(names="Feature").to_csv(ranking_csv, index=False)

    print("=== RINGKASAN AKHIR SKENARIO 1 ===")
    print(summary_df.to_string(index=False))
    print(f"\nRingkasan tersimpan ke : {summary_csv}")
    print(f"Detail tersimpan ke    : {detail_csv}")
    print(f"Ranking tersimpan ke   : {ranking_csv}")


if __name__ == "__main__":
    main()
