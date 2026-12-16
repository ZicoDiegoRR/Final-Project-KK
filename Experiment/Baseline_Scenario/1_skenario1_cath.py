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
# 1. KONFIGURASI
# ==========================================
DATA_FILENAME = "california_housing_price_log_transformed.csv"
TEST_SIZE, RANDOM_STATE, N_NEIGHBORS = 0.2, 42, 5
AUTO_MI_TOP_K = [3, 4, 5, 6]
FIXED_PCA_COMPONENTS, COMPARE_PCA_COMPONENTS = None, 3


def make_pipe(k, n_pca=None):
    steps = [("scaler", RobustScaler())]
    if n_pca is not None:
        steps.append(("pca", PCA(n_components=n_pca, random_state=RANDOM_STATE)))
    return Pipeline(steps + [("knn", KNeighborsRegressor(n_neighbors=k))])


def cv_rmse(pipe, X, y, cv):
    return float((-cross_val_score(pipe, X, y, scoring="neg_root_mean_squared_error", cv=cv)).mean())


def main():
    X_tr, X_te, y_tr, y_te, cols = load_housing_data(DATA_FILENAME, TEST_SIZE, RANDOM_STATE)
    print(f"Dataset: {DATA_FILENAME} | Fitur ({len(cols)}): {cols}\n")

    # ==========================================
    # 2. EDA & RANKING FITUR (TRAIN SET)
    # ==========================================
    run_basic_eda(X_tr, y_tr)

    mi = pd.Series(mutual_info_regression(X_tr, y_tr, random_state=RANDOM_STATE), index=X_tr.columns).sort_values(ascending=False)
    corr = X_tr.apply(lambda c: c.corr(y_tr)).abs().sort_values(ascending=False)
    rank_df = pd.DataFrame({"Mutual_Info": mi, "Abs_Corr_Target": corr}).sort_values("Mutual_Info", ascending=False)
    rank_df["MI_Rank"] = range(1, len(rank_df) + 1)
    print("=== RANKING MI & KORELASI (TRAIN) ===\n", rank_df.round(4).to_string(), "\n")

    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    summary, details = [], []

    # ==========================================
    # 3. BASELINE KNN + ROBUST SCALER
    # ==========================================
    base_pipe = make_pipe(N_NEIGHBORS)
    base_cv = cv_rmse(base_pipe, X_tr, y_tr, cv)
    base_pipe.fit(X_tr, y_tr)
    base_te = compute_metrics(y_te, base_pipe.predict(X_te))
    base_row = {"Tahap": "Baseline KNN", "Detail": f"All {len(cols)} + RobustScaler (K={N_NEIGHBORS})", "CV_5Fold_Train_RMSE": base_cv, **base_te}
    summary.append(base_row)
    details.append({"Kategori": "Baseline", **base_row})
    print(f"[Baseline] CV RMSE: {base_cv:.4f} | Test RMSE/MAE/MSE: {base_te['RMSE']:.4f}/{base_te['MAE']:.4f}/{base_te['MSE']:.4f}\n")

    # ==========================================
    # 4. SELEKSI FITUR OTOMATIS (MI) + 5-FOLD CV
    # ==========================================
    ranked_cols = list(mi.index)
    cands = {f"MI_Top{k}": ranked_cols[:k] for k in AUTO_MI_TOP_K if 1 <= k <= len(ranked_cols)}
    best_fs, best_fs_cols, best_fs_cv = None, None, float("inf")

    print("=== SELEKSI FITUR OTOMATIS (5-FOLD CV) ===")
    for name, fcols in cands.items():
        r = cv_rmse(make_pipe(N_NEIGHBORS), X_tr[fcols], y_tr, cv)
        print(f"- {name} {fcols}: CV RMSE = {r:.4f}")
        details.append({"Kategori": "FS Candidate", "Tahap": f"FS ({name})", "Detail": ", ".join(fcols), "CV_5Fold_Train_RMSE": r, "Test_RMSE": None, "Test_MAE": None, "Test_MSE": None})
        if r < best_fs_cv:
            best_fs_cv, best_fs, best_fs_cols = r, name, fcols

    fs_pipe = make_pipe(N_NEIGHBORS).fit(X_tr[best_fs_cols], y_tr)
    fs_te = compute_metrics(y_te, fs_pipe.predict(X_te[best_fs_cols]))
    for row in details:
        if row["Tahap"] == f"FS ({best_fs})":
            row.update(fs_te)
    summary.append({"Tahap": f"FS ({best_fs})", "Detail": ", ".join(best_fs_cols), "CV_5Fold_Train_RMSE": best_fs_cv, **fs_te})
    print(f"Terbaik FS: {best_fs} -> CV RMSE: {best_fs_cv:.4f} | Test RMSE: {fs_te['RMSE']:.4f}\n")

    # ==========================================
    # 5. PCA + KNN + ROBUST SCALER (5-FOLD CV)
    # ==========================================
    pca_recs = []
    max_c = max(1, X_tr.shape[1] - 1)
    print("=== PCA + ROBUST SCALER (5-FOLD CV) ===")
    for nc in range(1, max_c + 1):
        pp = make_pipe(N_NEIGHBORS, n_pca=nc)
        r = cv_rmse(pp, X_tr, y_tr, cv)
        pp.fit(X_tr, y_tr)
        ev = float(pp.named_steps["pca"].explained_variance_ratio_.sum())
        pca_recs.append({"n_components": nc, "Explained_Variance": ev, "CV_5Fold_Train_RMSE": r})
        details.append({"Kategori": "PCA Candidate", "Tahap": f"PCA ({nc})", "Detail": f"ExpVar={ev:.2%}", "CV_5Fold_Train_RMSE": r, "Test_RMSE": None, "Test_MAE": None, "Test_MSE": None})
        print(f"- n={nc} (ExpVar={ev:.2%}): CV RMSE = {r:.4f}")

    pca_df = pd.DataFrame(pca_recs)
    auto_c = int(pca_df.sort_values("CV_5Fold_Train_RMSE").iloc[0]["n_components"])
    comp = FIXED_PCA_COMPONENTS if FIXED_PCA_COMPONENTS is not None else auto_c
    pca_pipe = make_pipe(N_NEIGHBORS, n_pca=comp).fit(X_tr, y_tr)
    pca_te = compute_metrics(y_te, pca_pipe.predict(X_te))
    pca_cv = float(pca_df.loc[pca_df["n_components"] == comp, "CV_5Fold_Train_RMSE"].iloc[0])
    ev_sel = float(pca_pipe.named_steps["pca"].explained_variance_ratio_.sum())
    for row in details:
        if row["Tahap"] == f"PCA ({comp})":
            row.update(pca_te)
    summary.append({"Tahap": f"PCA + KNN (n={comp})", "Detail": f"ExpVar={ev_sel:.2%}", "CV_5Fold_Train_RMSE": pca_cv, **pca_te})
    print(f"PCA terpilih: n={comp} (ExpVar={ev_sel:.2%}) -> CV RMSE: {pca_cv:.4f} | Test RMSE: {pca_te['RMSE']:.4f}\n")

    if comp != COMPARE_PCA_COMPONENTS and COMPARE_PCA_COMPONENTS <= max_c:
        c3_pipe = make_pipe(N_NEIGHBORS, n_pca=COMPARE_PCA_COMPONENTS).fit(X_tr, y_tr)
        c3_te = compute_metrics(y_te, c3_pipe.predict(X_te))
        r3 = pca_df.loc[pca_df["n_components"] == COMPARE_PCA_COMPONENTS].iloc[0]
        summary.append({"Tahap": f"PCA Pembanding (n={COMPARE_PCA_COMPONENTS})", "Detail": f"ExpVar={r3['Explained_Variance']:.2%}", "CV_5Fold_Train_RMSE": float(r3["CV_5Fold_Train_RMSE"]), **c3_te})

    # ==========================================
    # 6. SIMPAN OUTPUT CSV
    # ==========================================
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    sum_df, det_df = pd.DataFrame(summary), pd.DataFrame(details)
    sum_df.to_csv(out / "skenario1_ringkasan.csv", index=False)
    det_df.to_csv(out / "skenario1_detail_eksperimen.csv", index=False)
    rank_df.reset_index(names="Feature").to_csv(out / "skenario1_ranking_fitur.csv", index=False)
    print("=== RINGKASAN ===\n", sum_df.to_string(index=False))
    print(f"\nSaved to: {out}")


if __name__ == "__main__":
    main()
