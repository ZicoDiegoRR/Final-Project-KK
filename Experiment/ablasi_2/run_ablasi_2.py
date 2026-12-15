from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from Experiment.skenario_3.wrapper import (  # noqa: E402
    GWOFeatureWeightWrapper,
    PSOFeatureWeightWrapper,
    TDLAVOAFeatureWeightWrapper,
    WOAFeatureWeightWrapper,
)


DATA_PATH = PROJECT_ROOT / "data" / "ablasi" / "USA_Housing.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "results_ablasi2"
TARGET = "Price"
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
K_VALUES = tuple(range(3, 22, 2))
N_AGENTS = 25
MAX_FE = 2500
WEIGHT_BOUNDS = (0.0, 2.0)
LATENT_COMPONENTS = 3
PROJECTION_BOUNDS = (-2.0, 2.0)
OPTIMIZERS = {
    "PSO": PSOFeatureWeightWrapper,
    "GWO": GWOFeatureWeightWrapper,
    "WOA": WOAFeatureWeightWrapper,
    "TDLAVOA": TDLAVOAFeatureWeightWrapper,
}
REPRESENTATIONS = ("feature_weighting", "latent_projection")


def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    if TARGET not in df.columns or "Address" not in df.columns:
        raise ValueError("USA Housing must contain Price and Address columns.")

    missing_features = sorted(set(FEATURES) - set(df.columns))
    unexpected_columns = sorted(set(df.columns) - set(FEATURES + [TARGET, "Address"]))
    if missing_features or unexpected_columns:
        raise ValueError(
            f"Unexpected USA Housing schema. Missing={missing_features}, "
            f"unexpected={unexpected_columns}"
        )

    numeric = df[FEATURES + [TARGET]].apply(pd.to_numeric, errors="raise")
    if numeric.isna().any().any():
        raise ValueError("USA Housing contains missing numeric values.")
    if not np.isfinite(numeric.to_numpy(dtype=np.float64)).all():
        raise ValueError("USA Housing contains non-finite numeric values.")

    return numeric[FEATURES], numeric[TARGET]


def make_seed(*parts: int) -> int:
    sequence = np.random.SeedSequence([MASTER_SEED, *parts])
    return int(sequence.generate_state(1, dtype=np.uint32)[0])


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mse = float(mean_squared_error(y_true, y_pred))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def build_folds(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    n_folds: int = N_FOLDS,
) -> list[dict[str, object]]:
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=test_size, random_state=MASTER_SEED
    )
    splitter = KFold(n_splits=n_folds, shuffle=True, random_state=MASTER_SEED)
    folds = []

    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(X_dev)):
        X_train_raw, X_val_raw = X_dev.iloc[train_idx], X_dev.iloc[val_idx]
        scaler = StandardScaler().fit(X_train_raw)
        folds.append({
            "fold": fold_idx,
            "X_train": scaler.transform(X_train_raw),
            "X_val": scaler.transform(X_val_raw),
            "X_test": scaler.transform(X_test),
            "y_train": y_dev.iloc[train_idx].to_numpy(dtype=np.float64),
            "y_val": y_dev.iloc[val_idx].to_numpy(dtype=np.float64),
            "y_test": y_test.to_numpy(dtype=np.float64),
        })

    return folds


def projection_penalty(position: np.ndarray) -> float:
    projection = position.reshape(len(FEATURES), LATENT_COMPONENTS)
    condition_number = float(np.linalg.cond(projection))
    return 1e-4 * condition_number if np.isfinite(condition_number) else 1e3


def make_optimizer(
    method: str,
    k: int,
    n_agents: int,
    n_iters: int,
    seed: int,
    representation: str,
):
    kwargs: dict[str, object] = {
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


def calibrate_iteration_budgets(
    folds: list[dict[str, object]],
    n_agents: int,
    max_fe: int,
    k: int,
) -> dict[str, dict[str, int]]:
    fold = folds[0]
    sample_size = min(1500, len(fold["X_train"]), len(fold["X_val"]))
    X_train = fold["X_train"][:sample_size]
    y_train = fold["y_train"][:sample_size]
    X_val = fold["X_val"][:sample_size]
    y_val = fold["y_val"][:sample_size]
    budgets = {}

    for method_idx, method in enumerate(OPTIMIZERS):
        counts = []
        seed = make_seed(900, method_idx)
        for n_iters in (1, 2, 3):
            optimizer = make_optimizer(
                method, k, n_agents, n_iters, seed, "feature_weighting"
            )
            optimizer.fit(X_train, y_train, X_val, y_val)
            counts.append(len(optimizer.eval_log_))

        evals_per_iter = counts[2] - counts[1]
        if counts[1] - counts[0] != evals_per_iter:
            raise RuntimeError(
                f"{method} has a non-constant evaluation count per iteration: "
                f"{counts}"
            )
        initial_evals = counts[0] - evals_per_iter
        n_iters = (max_fe - initial_evals) // evals_per_iter
        if n_iters < 1:
            raise ValueError(
                f"Evaluation budget {max_fe} is too small for {method} "
                f"with {n_agents} agents."
            )
        planned_fe = initial_evals + n_iters * evals_per_iter
        budgets[method] = {
            "initial_evals": initial_evals,
            "evals_per_iter": evals_per_iter,
            "n_iters": n_iters,
            "planned_fe": planned_fe,
        }

    return budgets


def evaluate_baseline(
    folds: list[dict[str, object]], k_values: tuple[int, ...]
) -> list[dict[str, object]]:
    rows = []
    for k in k_values:
        for fold in folds:
            model = KNeighborsRegressor(n_neighbors=k, n_jobs=1)
            model.fit(fold["X_train"], fold["y_train"])
            val_metrics = regression_metrics(
                fold["y_val"], model.predict(fold["X_val"])
            )

            X_train = np.vstack([fold["X_train"], fold["X_val"]])
            y_train = np.concatenate([fold["y_train"], fold["y_val"]])
            model.fit(X_train, y_train)
            test_metrics = regression_metrics(
                fold["y_test"], model.predict(fold["X_test"])
            )
            rows.append({
                "representation": "original_features",
                "method": "Baseline",
                "k": k,
                "fold": fold["fold"],
                "n_agents": 0,
                "n_iters": 0,
                "max_fe": 0,
                "val_RMSE": val_metrics["RMSE"],
                "val_fitness": val_metrics["RMSE"],
                "test_MSE": test_metrics["MSE"],
                "test_RMSE": test_metrics["RMSE"],
                "test_MAE": test_metrics["MAE"],
                "test_R2": test_metrics["R2"],
                "time_s": 0.0,
                "fe_used": 0,
            })
    return rows


def summarize(results: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "val_RMSE",
        "val_fitness",
        "test_MSE",
        "test_RMSE",
        "test_MAE",
        "test_R2",
        "time_s",
        "fe_used",
    ]
    grouped = results.groupby(
        ["representation", "method", "k", "n_agents", "n_iters", "max_fe"],
        dropna=False,
    )[metric_columns].agg(["mean", "std"])
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    return grouped.reset_index()


def run_experiment(smoke: bool = False) -> Path:
    X, y = load_dataset(DATA_PATH)
    if smoke:
        X, _, y, _ = train_test_split(
            X, y, train_size=150, random_state=MASTER_SEED
        )
        n_agents, max_fe = 3, 100
        k_values = (3, 5)
        output_dir = OUTPUT_DIR / "smoke"
    else:
        n_agents, max_fe = N_AGENTS, MAX_FE
        k_values = K_VALUES
        output_dir = OUTPUT_DIR

    output_dir.mkdir(parents=True, exist_ok=True)
    folds = build_folds(X, y)
    budgets = calibrate_iteration_budgets(
        folds, n_agents, max_fe, k=k_values[0]
    )
    baseline = pd.DataFrame(evaluate_baseline(folds, k_values))
    baseline.to_csv(output_dir / "baseline_results.csv", index=False)
    results_path = output_dir / "results_raw.csv"
    summary_path = output_dir / "results_summary.csv"
    parameters_path = output_dir / "optimized_parameters.csv"

    config = {
        "dataset": str(DATA_PATH.relative_to(PROJECT_ROOT)),
        "rows": int(len(X)),
        "features": FEATURES,
        "target": TARGET,
        "dropped_columns": ["Address"],
        "scaler": "StandardScaler, fit on each training fold only",
        "test_size": TEST_SIZE,
        "n_folds": N_FOLDS,
        "cv_shuffle": True,
        "n_seeds": 1,
        "master_seed": MASTER_SEED,
        "knn_k_values": list(k_values),
        "n_agents": n_agents,
        "max_fe_per_run": max_fe,
        "weight_bounds": WEIGHT_BOUNDS,
        "latent_components": LATENT_COMPONENTS,
        "projection_bounds": PROJECTION_BOUNDS,
        "representations": list(REPRESENTATIONS),
        "optimizers": list(OPTIMIZERS),
        "iterations_by_method": budgets,
        "smoke_test": smoke,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )

    result_rows = []
    parameter_rows = []
    for representation_idx, representation in enumerate(REPRESENTATIONS):
        for method_idx, method in enumerate(OPTIMIZERS):
            n_iters = budgets[method]["n_iters"]
            for k in k_values:
                for fold in folds:
                    fold_idx = int(fold["fold"])
                    optimizer = make_optimizer(
                        method,
                        k,
                        n_agents,
                        n_iters,
                        make_seed(method_idx),
                        representation,
                    )

                    started = time.perf_counter()
                    optimizer.fit(
                        fold["X_train"],
                        fold["y_train"],
                        fold["X_val"],
                        fold["y_val"],
                    )
                    elapsed = time.perf_counter() - started

                    if representation == "feature_weighting":
                        if optimizer.best_feature_weights_ is None:
                            raise RuntimeError(f"{method} did not return weights.")
                        X_train_opt = (
                            fold["X_train"] * optimizer.best_feature_weights_
                        )
                        X_val_opt = fold["X_val"] * optimizer.best_feature_weights_
                        solution = optimizer.best_feature_weights_
                        for feature_idx, feature in enumerate(FEATURES):
                            parameter_rows.append({
                                "representation": representation,
                                "method": method,
                                "k": k,
                                "fold": fold_idx,
                                "feature": feature,
                                "component": "weight",
                                "value": float(solution[feature_idx]),
                            })
                    else:
                        if optimizer.best_projection_matrix_ is None:
                            raise RuntimeError(
                                f"{method} did not return a projection matrix."
                            )
                        projection = optimizer.best_projection_matrix_
                        X_train_opt = fold["X_train"] @ projection
                        X_val_opt = fold["X_val"] @ projection
                        solution = projection.ravel()
                        for feature_idx, feature in enumerate(FEATURES):
                            for component_idx in range(LATENT_COMPONENTS):
                                parameter_rows.append({
                                    "representation": representation,
                                    "method": method,
                                    "k": k,
                                    "fold": fold_idx,
                                    "feature": feature,
                                    "component": f"Z{component_idx + 1}",
                                    "value": float(
                                        projection[feature_idx, component_idx]
                                    ),
                                })

                    val_model = KNeighborsRegressor(n_neighbors=k, n_jobs=1)
                    val_model.fit(X_train_opt, fold["y_train"])
                    val_metrics = regression_metrics(
                        fold["y_val"], val_model.predict(X_val_opt)
                    )
                    test_metrics = regression_metrics(
                        fold["y_test"], optimizer.predict(fold["X_test"])
                    )
                    result_rows.append({
                        "representation": representation,
                        "method": method,
                        "k": k,
                        "fold": fold_idx,
                        "n_agents": n_agents,
                        "n_iters": n_iters,
                        "max_fe": max_fe,
                        "val_RMSE": val_metrics["RMSE"],
                        "val_fitness": optimizer.best_val_score_,
                        "test_MSE": test_metrics["MSE"],
                        "test_RMSE": test_metrics["RMSE"],
                        "test_MAE": test_metrics["MAE"],
                        "test_R2": test_metrics["R2"],
                        "time_s": elapsed,
                        "fe_used": len(optimizer.eval_log_),
                        "best_solution": json.dumps(solution.tolist()),
                    })

                    pd.DataFrame(result_rows).to_csv(results_path, index=False)
                    pd.DataFrame(parameter_rows).to_csv(
                        parameters_path, index=False
                    )
                    summarize(pd.DataFrame(result_rows)).to_csv(
                        summary_path, index=False
                    )
                    print(
                        f"{representation:18} {method:7} k={k:2} "
                        f"fold={fold_idx} agents={n_agents} iters={n_iters} "
                        f"FE={len(optimizer.eval_log_)} "
                        f"test_RMSE={test_metrics['RMSE']:.2f} "
                        f"time={elapsed:.1f}s",
                        flush=True,
                    )

    print(f"Results saved to: {output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run USA Housing Ablation Study 2.")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run a small dataset sample with a reduced evaluation budget.",
    )
    args = parser.parse_args()
    run_experiment(smoke=args.smoke)
