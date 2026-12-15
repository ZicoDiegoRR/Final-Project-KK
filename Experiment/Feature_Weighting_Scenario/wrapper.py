from __future__ import annotations

from abc import ABC, abstractmethod
from math import pi
from typing import Callable

import numpy as np
from sklearn.metrics import mean_squared_error


class _BaseFeatureWeightWrapper(ABC):
    """Shared logic: optimizes per-feature weights for any regressor with fit(X, y) / predict(X).

    Subclasses only implement `_optimize`, which minimizes `evaluate(weights) -> float`
    inside `weight_bounds` and returns (best_position, best_score, history).
    """

    def __init__(
        self,
        estimator: Callable[[], object],
        metric_fn: Callable[[np.ndarray, np.ndarray], float] = mean_squared_error,
        n_agents: int = 30,
        n_iters: int = 60,
        weight_bounds: tuple[float, float] = (0.0, 2.0),
        seed: int | None = 42,
        projection_components: int | None = None,
        position_penalty: Callable[[np.ndarray], float] | None = None,
    ) -> None:
        self.estimator = estimator
        self.metric_fn = metric_fn
        self.n_agents = n_agents
        self.n_iters = n_iters
        self.weight_bounds = weight_bounds
        self.seed = seed
        if projection_components is not None and projection_components < 1:
            raise ValueError("projection_components must be positive.")
        self.projection_components = projection_components
        self.position_penalty = position_penalty

        self.best_feature_weights_: np.ndarray | None = None
        self.best_projection_matrix_: np.ndarray | None = None
        self.best_position_: np.ndarray | None = None
        self.best_val_score_: float = np.inf
        self.history_: list[float] = []
        self.estimator_ = None
        # Every fitness evaluation: (iteration, eval_index, score). Iteration 0 = initial population.
        self.eval_log_: list[tuple[int, int, float]] = []
        self._iter = 0
        # Optional hook called after every fitness evaluation: fn(iteration, eval_index, score)
        self.progress_callback: Callable[[int, int, float], None] | None = None

    # ------------------------------------------------------------------ #
    def _eval_candidate(self, weights, X_tr, y_tr, X_va, y_va) -> float:
        est = self.estimator()
        est.fit(self._transform(X_tr, weights), y_tr)
        preds = est.predict(self._transform(X_va, weights))
        score = float(self.metric_fn(y_va, preds))
        if self.position_penalty is not None:
            score += float(self.position_penalty(weights))
        if not np.isfinite(score):
            raise ValueError("Candidate evaluation returned a non-finite score.")
        self.eval_log_.append((self._iter, len(self.eval_log_), score))
        if self.progress_callback is not None:
            self.progress_callback(self._iter, len(self.eval_log_) - 1, score)
        return score

    def _transform(self, X: np.ndarray, position: np.ndarray) -> np.ndarray:
        if self.projection_components is None:
            return X * position
        projection = position.reshape(X.shape[1], self.projection_components)
        return X @ projection

    @abstractmethod
    def _optimize(
        self,
        evaluate: Callable[[np.ndarray], float],
        n_features: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, float, list[float]]: ...

    # ------------------------------------------------------------------ #
    def _init_population(self, n_features: int, rng: np.random.Generator) -> np.ndarray:
        lo, hi = self.weight_bounds
        return rng.uniform(lo, hi, size=(self.n_agents, n_features))

    def _clip(self, pos: np.ndarray) -> np.ndarray:
        return np.clip(pos, *self.weight_bounds)

    def _score_all(self, pos: np.ndarray, evaluate) -> np.ndarray:
        return np.array([evaluate(w) for w in pos], dtype=np.float64)

    # ------------------------------------------------------------------ #
    def fit(self, X_train, y_train, X_val, y_val):
        rng = np.random.default_rng(self.seed)
        self.eval_log_, self._iter = [], 0
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        X_va = np.asarray(X_val, dtype=np.float64)
        y_va = np.asarray(y_val, dtype=np.float64).reshape(-1)

        def evaluate(w: np.ndarray) -> float:
            return self._eval_candidate(w, X_tr, y_tr, X_va, y_va)

        solution_size = X_tr.shape[1]
        if self.projection_components is not None:
            solution_size *= self.projection_components
        best_pos, best_score, history = self._optimize(evaluate, solution_size, rng)
        self.best_position_ = best_pos
        if self.projection_components is None:
            self.best_feature_weights_ = best_pos
            self.best_projection_matrix_ = None
        else:
            self.best_feature_weights_ = None
            self.best_projection_matrix_ = best_pos.reshape(
                X_tr.shape[1], self.projection_components
            )
        self.best_val_score_ = best_score
        self.history_ = history

        # Refit final estimator on combined train + validation weighted features
        X_all = np.vstack([X_tr, X_va])
        y_all = np.concatenate([y_tr, y_va])
        self.estimator_ = self.estimator()
        self.estimator_.fit(self._transform(X_all, best_pos), y_all)
        return self

    def predict(self, X) -> np.ndarray:
        if self.estimator_ is None or self.best_position_ is None:
            raise RuntimeError("Model must be fitted before calling predict.")
        X_arr = np.asarray(X, dtype=np.float64)
        return self.estimator_.predict(self._transform(X_arr, self.best_position_))


# ====================================================================== #
# Particle Swarm Optimization
# ====================================================================== #
class PSOFeatureWeightWrapper(_BaseFeatureWeightWrapper):
    """Particle Swarm Optimization (same behavior as the original standalone wrapper)."""

    def __init__(
        self,
        *args,
        w_inert: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        v_max: float = 0.5,
        n_particles: int | None = None,  # alias for n_agents (backward compatibility)
        **kwargs,
    ) -> None:
        if n_particles is not None:
            kwargs["n_agents"] = n_particles
        super().__init__(*args, **kwargs)
        self.w_inert = w_inert
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max

    @property
    def n_particles(self) -> int:
        return self.n_agents

    def _optimize(self, evaluate, n_features, rng):
        pos = self._init_population(n_features, rng)
        vel = np.zeros_like(pos)

        pbest_pos = pos.copy()
        pbest_scores = self._score_all(pos, evaluate)

        b = int(np.argmin(pbest_scores))
        gbest_pos = pbest_pos[b].copy()
        gbest_score = float(pbest_scores[b])
        history = [gbest_score]

        for t in range(self.n_iters):
            self._iter = t + 1
            r1 = rng.random(pos.shape)
            r2 = rng.random(pos.shape)
            vel = (
                self.w_inert * vel
                + self.c1 * r1 * (pbest_pos - pos)
                + self.c2 * r2 * (gbest_pos - pos)
            )
            vel = np.clip(vel, -self.v_max, self.v_max)
            pos = self._clip(pos + vel)

            scores = self._score_all(pos, evaluate)

            improved = scores < pbest_scores
            pbest_pos = np.where(improved[:, None], pos, pbest_pos)
            pbest_scores = np.where(improved, scores, pbest_scores)

            b = int(np.argmin(pbest_scores))
            if pbest_scores[b] < gbest_score:
                gbest_score = float(pbest_scores[b])
                gbest_pos = pbest_pos[b].copy()
            history.append(gbest_score)

        return gbest_pos, gbest_score, history


# ====================================================================== #
# Grey Wolf Optimizer
# ====================================================================== #
class GWOFeatureWeightWrapper(_BaseFeatureWeightWrapper):
    """Grey Wolf Optimizer (Mirjalili et al., 2014)."""

    def _optimize(self, evaluate, n_features, rng):
        pos = self._init_population(n_features, rng)
        scores = self._score_all(pos, evaluate)

        order = np.argsort(scores)
        alpha, beta, delta = (pos[order[i]].copy() for i in range(3))
        a_s, b_s, d_s = (float(scores[order[i]]) for i in range(3))
        history = [a_s]

        for t in range(self.n_iters):
            self._iter = t + 1
            a = 2.0 * (1.0 - t / self.n_iters)  # linearly 2 -> 0

            new_pos = np.zeros_like(pos)
            for leader in (alpha, beta, delta):
                A = 2.0 * a * rng.random(pos.shape) - a
                C = 2.0 * rng.random(pos.shape)
                D = np.abs(C * leader - pos)
                new_pos += leader - A * D
            pos = self._clip(new_pos / 3.0)

            scores = self._score_all(pos, evaluate)

            # Update leaders using current population (standard GWO)
            for i in range(self.n_agents):
                s = scores[i]
                if s < a_s:
                    delta, d_s = beta, b_s
                    beta, b_s = alpha, a_s
                    alpha, a_s = pos[i].copy(), float(s)
                elif s < b_s:
                    delta, d_s = beta, b_s
                    beta, b_s = pos[i].copy(), float(s)
                elif s < d_s:
                    delta, d_s = pos[i].copy(), float(s)

            history.append(a_s)

        return alpha, a_s, history


# ====================================================================== #
# Whale Optimization Algorithm
# ====================================================================== #
class WOAFeatureWeightWrapper(_BaseFeatureWeightWrapper):
    """Whale Optimization Algorithm (Mirjalili & Lewis, 2016)."""

    def __init__(self, *args, spiral_b: float = 1.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.spiral_b = spiral_b

    def _optimize(self, evaluate, n_features, rng):
        pos = self._init_population(n_features, rng)
        scores = self._score_all(pos, evaluate)

        best_idx = int(np.argmin(scores))
        best_pos = pos[best_idx].copy()
        best_score = float(scores[best_idx])
        history = [best_score]

        for t in range(self.n_iters):
            self._iter = t + 1
            a = 2.0 * (1.0 - t / self.n_iters)  # 2 -> 0

            new_pos = pos.copy()
            for i in range(self.n_agents):
                A = 2.0 * a * rng.random() - a  # scalar per whale
                C = 2.0 * rng.random()
                p = rng.random()

                if p < 0.5:
                    if abs(A) < 1.0:  # exploitation: encircle prey
                        D = np.abs(C * best_pos - pos[i])
                        new_pos[i] = best_pos - A * D
                    else:  # exploration: follow random whale
                        rand_whale = pos[rng.integers(self.n_agents)]
                        D = np.abs(C * rand_whale - pos[i])
                        new_pos[i] = rand_whale - A * D
                else:  # bubble-net spiral
                    l = rng.uniform(-1.0, 1.0)
                    D_prime = np.abs(best_pos - pos[i])
                    new_pos[i] = (
                        D_prime * np.exp(self.spiral_b * l) * np.cos(2.0 * pi * l)
                        + best_pos
                    )

            pos = self._clip(new_pos)
            scores = self._score_all(pos, evaluate)

            idx = int(np.argmin(scores))
            if scores[idx] < best_score:
                best_score = float(scores[idx])
                best_pos = pos[idx].copy()
            history.append(best_score)

        return best_pos, best_score, history


# ====================================================================== #
# TDLAVOA: Three-Dimensional Learning African Vulture Optimization Algorithm
# (Che et al., 2025; as described in Ibrahim et al., JTI 28(1), 2026)
# ====================================================================== #
class TDLAVOAFeatureWeightWrapper(_BaseFeatureWeightWrapper):
    """TDLAVOA following Eqs. (5)-(12) of Ibrahim et al. (2026).

    Per iteration:
      1. Position update from the energy E (Eq. 6): exploration (Eq. 7) if

         |E| >= 1, otherwise exploitation (Eq. 8).
      2. Update global best so Stage 3 uses the freshest best_pos.
      3. Three-Dimensional Learning: EBL (Eq. 9), NBL (Eq. 10), RBL (Eq. 11)
         candidates for each vulture.
      4. Reverse Elite Learning (Eq. 12) around the best solution(s).
      5. Stop at n_iters or after `patience` iterations without improvement.
    """

    def __init__(
        self,
        *args,
        alpha: float = 0.5,         # REL exploration control (paper: 0.5)
        n_elite: int = 1,
        patience: int | None = None,
        chaotic_init: bool = True,  # Use Tent chaotic map for Eq. 5
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.n_elite = n_elite
        self.patience = patience
        self.chaotic_init = chaotic_init

    def _init_population(self, n_features: int, rng: np.random.Generator) -> np.ndarray:
        """Stage 1 (Eq. 5): Tent chaotic mapping or fallback to uniform random."""
        if not self.chaotic_init:
            return super()._init_population(n_features, rng)

        lo, hi = self.weight_bounds
        mu = 0.5
        z = np.empty((self.n_agents, n_features), dtype=np.float64)
        # Avoid exact fixed points (0.0, 0.5, 1.0) on initial seed
        curr = rng.uniform(0.01, 0.99, size=n_features)
        curr = np.where(np.isclose(curr, mu), curr + 0.013, curr)

        for i in range(self.n_agents):
            z[i] = curr
            curr = np.where(curr < mu, curr / mu, (1.0 - curr) / (1.0 - mu))
            # Perturb slightly if floating-point precision collapses to 0, 0.5, or 1
            degenerate = np.isclose(curr, 0.0) | np.isclose(curr, mu) | np.isclose(curr, 1.0)
            if np.any(degenerate):
                curr[degenerate] = rng.uniform(0.01, 0.99, size=int(np.sum(degenerate)))

        return lo + z * (hi - lo)

    def _optimize(self, evaluate, n_features, rng):
        lo, hi = self.weight_bounds
        N = self.n_agents
        pos = self._init_population(n_features, rng)          # Eq. 5
        scores = self._score_all(pos, evaluate)

        b = int(np.argmin(scores))
        best_pos, best_score = pos[b].copy(), float(scores[b])
        history = [best_score]
        stale = 0

        for t in range(self.n_iters):
            self._iter = t + 1
            C = 2.0 * (1.0 - t / self.n_iters)
            x_mean = pos.mean(axis=0)

            # --- Stage 2: position update (Eqs. 6-8) ---------------------
            new_pos = np.empty_like(pos)
            for i in range(N):
                E = 2.0 * C * rng.random() - C
                if abs(E) >= 1.0:   # exploration, Eq. 7
                    new_pos[i] = best_pos * (1 - E) + rng.random(n_features) * (x_mean - pos[i])
                else:               # exploitation, Eq. 8
                    j, k = rng.choice(N, size=2, replace=False)
                    new_pos[i] = best_pos + E * (pos[j] - pos[k])
            new_pos = self._clip(new_pos)
            new_scores = self._score_all(new_pos, evaluate)

            # Update global best immediately so EBL targets the freshest best_pos
            b2 = int(np.argmin(new_scores))
            improved_in_stage2 = False
            if new_scores[b2] < best_score:
                best_score, best_pos = float(new_scores[b2]), new_pos[b2].copy()
                improved_in_stage2 = True

            # --- Stage 3: Three-Dimensional Learning (Eqs. 9-11) ---------
            for i in range(N):
                x = new_pos[i]
                nb = int(rng.choice([m for m in range(N) if m != i])) if N > 1 else i
                cands = [
                    x + rng.random() * (best_pos - x),         # EBL
                    x + rng.random() * (new_pos[nb] - x),      # NBL
                    hi + lo - x,                               # RBL
                ]
                for c in cands:
                    c = self._clip(c)
                    s = evaluate(c)
                    if s < new_scores[i]:
                        new_pos[i], new_scores[i] = c, s

            pos, scores = new_pos, new_scores

            # --- Stage 4: Reverse Elite Learning (Eq. 12) ----------------
            for e in np.argsort(scores)[: self.n_elite]:
                elite_ref = pos[e]
                x_rbl = hi + lo - elite_ref
                c = self._clip(elite_ref + self.alpha * (x_rbl - elite_ref))
                s = evaluate(c)
                if s < scores[e]:
                    pos[e], scores[e] = c, s

            # --- Track best / termination (Stage 5) ----------------------
            b = int(np.argmin(scores))
            if scores[b] < best_score:
                best_score, best_pos = float(scores[b]), pos[b].copy()
                stale = 0
            elif improved_in_stage2:
                stale = 0
            else:
                stale += 1

            history.append(best_score)
            if self.patience is not None and stale >= self.patience:
                break

        return best_pos, best_score, history


# Backwards-compatible alias for the earlier name
AVOA3DFeatureWeightWrapper = TDLAVOAFeatureWeightWrapper