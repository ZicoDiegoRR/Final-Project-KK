from __future__ import annotations

import gzip
import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Experiment.Feature_Weighting_Scenario.wrapper import (  # noqa: E402
    GWOFeatureWeightWrapper,
    PSOFeatureWeightWrapper,
    TDLAVOAFeatureWeightWrapper,
    WOAFeatureWeightWrapper,
)


DATA_PATH = PROJECT_ROOT / "data" / "ablasi" / "USA_Housing.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "results_ablasi2"
FEATURES = [
    "Avg. Area Income",
    "Avg. Area House Age",
    "Avg. Area Number of Rooms",
    "Avg. Area Number of Bedrooms",
    "Area Population",
]
MASTER_SEED = 42
TEST_SIZE = 0.2
N_FOLDS = 3
LATENT_COMPONENTS = 3
WEIGHT_BOUNDS = (0.0, 2.0)
PROJECTION_BOUNDS = (-2.0, 2.0)
OPTIMIZERS = {
    "PSO": PSOFeatureWeightWrapper,
    "GWO": GWOFeatureWeightWrapper,
    "WOA": WOAFeatureWeightWrapper,
    "TDLAVOA": TDLAVOAFeatureWeightWrapper,
}
REPRESENTATIONS = ("feature_weighting", "latent_projection")
METHOD_COLORS = dict(zip(OPTIMIZERS, plt.get_cmap("tab10").colors))
REPRESENTATION_LABELS = {
    "feature_weighting": "Feature weighting",
    "latent_projection": "Latent projection",
}


def load_dataset(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    data = pd.read_csv(path)
    if not set(FEATURES + ["Price"]).issubset(data.columns):
        raise ValueError("USA Housing dataset is missing required columns.")
    numeric = data[FEATURES + ["Price"]].apply(pd.to_numeric, errors="raise")
    if numeric.isna().any().any() or not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("USA Housing contains missing or non-finite numeric values.")
    return numeric[FEATURES], numeric["Price"]


def build_folds(X, y):
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=MASTER_SEED
    )
    splitter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=MASTER_SEED)
    folds = []
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_dev)):
        X_train_raw, X_val_raw = X_dev.iloc[train_idx], X_dev.iloc[val_idx]
        scaler = StandardScaler().fit(X_train_raw)
        folds.append({
            "fold": fold_idx,
            "X_train": scaler.transform(X_train_raw),
            "X_val": scaler.transform(X_val_raw),
            "X_test": scaler.transform(X_test),
            "y_train": y_dev.iloc[train_idx].to_numpy(dtype=float),
            "y_val": y_dev.iloc[val_idx].to_numpy(dtype=float),
            "y_test": y_test.to_numpy(dtype=float),
        })
    return folds


def make_seed(*parts: int) -> int:
    sequence = np.random.SeedSequence([MASTER_SEED, *parts])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def projection_penalty(position):
    projection = np.asarray(position).reshape(len(FEATURES), LATENT_COMPONENTS)
    condition_number = float(np.linalg.cond(projection))
    return 1e-4 * condition_number if np.isfinite(condition_number) else 1e3


def make_optimizer(method, k, n_agents, n_iters, seed, representation):
    kwargs = {
        "estimator": lambda: KNeighborsRegressor(n_neighbors=k, n_jobs=1),
        "metric_fn": lambda y_true, y_pred: float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        "n_agents": n_agents,
        "n_iters": n_iters,
        "seed": seed,
    }
    if representation == "feature_weighting":
        kwargs["weight_bounds"] = WEIGHT_BOUNDS
    elif representation == "latent_projection":
        kwargs["weight_bounds"] = PROJECTION_BOUNDS
        kwargs["projection_components"] = LATENT_COMPONENTS
        kwargs["position_penalty"] = projection_penalty
    else:
        raise ValueError(f"Unknown representation: {representation}")
    return OPTIMIZERS[method](**kwargs)


def plot_band(ax, data, metric: str, label: str, color: str, linestyle: str = "-"):
    data = data.sort_values("k")
    mean = data[f"{metric}_mean"]
    std = data[f"{metric}_std"].fillna(0)
    line, = ax.plot(
        data["k"], mean, marker="o", label=label, color=color, linestyle=linestyle
    )
    ax.fill_between(
        data["k"], mean - std, mean + std, color=line.get_color(), alpha=0.15
    )


def make_metric_plots() -> None:
    metric_summary = pd.read_csv(OUTPUT_DIR / "metrics_six_summary.csv")
    runtime_summary = pd.read_csv(OUTPUT_DIR / "results_summary.csv")

    metrics = ("RMSE", "MAE", "MAPE (%)", "MSE", "R2", "Adjusted R2")
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), squeeze=False)
    for row, representation in enumerate(REPRESENTATIONS):
        subset = metric_summary[metric_summary["representation"] == representation]
        for col, metric in enumerate(metrics):
            ax = axes[row, col]
            baseline = metric_summary[
                (metric_summary["representation"] == "original_features")
                & (metric_summary["method"] == "Baseline")
            ]
            plot_band(ax, baseline, metric, "Baseline", "#333333", "--")
            for method, color in METHOD_COLORS.items():
                plot_band(
                    ax,
                    subset[subset["method"] == method],
                    metric,
                    method,
                    color,
                )
            ax.set(
                xlabel="k",
                ylabel=metric,
                title=f"{REPRESENTATION_LABELS[representation]}: {metric} vs k",
            )
            ax.grid(alpha=0.3)
            if col == 0:
                ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "metrics_vs_k.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), squeeze=False)
    for col, representation in enumerate(REPRESENTATIONS):
        ax = axes[0, col]
        subset = runtime_summary[runtime_summary["representation"] == representation]
        for method, color in METHOD_COLORS.items():
            plot_band(ax, subset[subset["method"] == method], "time_s", method, color)
        ax.set(
            xlabel="k",
            ylabel="Seconds per run",
            title=f"Optimization wall time: {REPRESENTATION_LABELS[representation]}",
        )
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "time_vs_k.png", dpi=150)
    plt.close(fig)


def append_convergence_fit(
    optimizer,
    representation: str,
    method: str,
    k: int,
    fold: int,
    work_path: Path,
) -> None:
    records = []
    for _, eval_id, score in optimizer.eval_log_:
        records.append({
            "representation": representation,
            "method": method,
            "k": k,
            "fold": fold,
            "eval_id": eval_id,
            "score": score,
        })
    pd.DataFrame(records).to_csv(
        work_path, mode="a", header=not work_path.exists(), index=False
    )


def collect_convergence_history(config: dict) -> Path:
    history_path = OUTPUT_DIR / "convergence_history.csv.gz"
    if history_path.exists():
        return history_path

    work_path = OUTPUT_DIR / "convergence_history_work.csv"
    completed = set()
    expected_fe = {
        method: int(values["planned_fe"])
        for method, values in config["iterations_by_method"].items()
    }

    if work_path.exists():
        existing = pd.read_csv(work_path)
        key_columns = ["representation", "method", "k", "fold"]
        counts = existing.groupby(key_columns).size()
        complete_keys = {
            key
            for key, count in counts.items()
            if count == expected_fe[key[1]]
        }
        complete_mask = [
            (row.representation, row.method, row.k, row.fold) in complete_keys
            for row in existing.itertuples(index=False)
        ]
        existing.loc[complete_mask].to_csv(work_path, index=False)
        completed = complete_keys

    X, y = load_dataset(DATA_PATH)
    folds = build_folds(X, y)
    k_values = config["knn_k_values"]
    method_names = list(OPTIMIZERS)
    n_agents = int(config["n_agents"])

    total = len(REPRESENTATIONS) * len(method_names) * len(k_values) * len(folds)
    finished = len(completed)
    for representation in REPRESENTATIONS:
        for method_idx, method in enumerate(method_names):
            n_iters = int(config["iterations_by_method"][method]["n_iters"])
            for k in k_values:
                for fold_data in folds:
                    fold_idx = int(fold_data["fold"])
                    key = (representation, method, int(k), fold_idx)
                    if key in completed:
                        continue

                    optimizer = make_optimizer(
                        method,
                        int(k),
                        n_agents,
                        n_iters,
                        make_seed(method_idx),
                        representation,
                    )
                    optimizer.fit(
                        fold_data["X_train"],
                        fold_data["y_train"],
                        fold_data["X_val"],
                        fold_data["y_val"],
                    )
                    if len(optimizer.eval_log_) != expected_fe[method]:
                        raise RuntimeError(
                            f"Unexpected evaluation count for {key}: "
                            f"{len(optimizer.eval_log_)}"
                        )
                    append_convergence_fit(
                        optimizer,
                        representation,
                        method,
                        int(k),
                        fold_idx,
                        work_path,
                    )
                    completed.add(key)
                    finished += 1
                    print(
                        f"Convergence history {finished}/{total}: "
                        f"{representation} {method} k={k} fold={fold_idx}",
                        flush=True,
                    )

    compressed_temp = history_path.with_suffix(".csv.gz.tmp")
    with work_path.open("rb") as source, gzip.open(compressed_temp, "wb") as target:
        shutil.copyfileobj(source, target)
    compressed_temp.replace(history_path)
    work_path.unlink()
    return history_path


def make_convergence_plot(config: dict, history_path: Path) -> None:
    history = pd.read_csv(history_path)
    fold_columns = ["representation", "method", "k", "fold"]
    history["best_so_far"] = history.groupby(fold_columns)["score"].cummin()
    curve = history.groupby(
        ["representation", "method", "k", "eval_id"], as_index=False
    )["best_so_far"].mean()

    k_values = config["knn_k_values"]
    fig, axes = plt.subplots(4, 5, figsize=(22, 16), squeeze=False)
    for row, (representation, k_group) in enumerate(
        (rep, k_values[start : start + 5])
        for rep in REPRESENTATIONS
        for start in range(0, len(k_values), 5)
    ):
        for col, k in enumerate(k_group):
            ax = axes[row, col]
            for method, color in METHOD_COLORS.items():
                data = curve[
                    (curve["representation"] == representation)
                    & (curve["method"] == method)
                    & (curve["k"] == k)
                ].sort_values("eval_id")
                ax.plot(data["eval_id"], data["best_so_far"], label=method, color=color)
            ax.set(
                title=f"{REPRESENTATION_LABELS[representation]} | k={k}",
                xlabel="Function evaluations",
                ylabel="Best-so-far objective",
            )
            ax.grid(alpha=0.3)
            if row == 0 and col == 0:
                ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "convergence.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads((OUTPUT_DIR / "config.json").read_text(encoding="utf-8"))
    if config["features"] != FEATURES:
        raise ValueError("Ablation config does not match the current feature schema.")
    make_metric_plots()
    history_path = collect_convergence_history(config)
    make_convergence_plot(config, history_path)
    print(f"Plots saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
