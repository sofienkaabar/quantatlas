"""Experimental penalties and partitioning schemes for Consona.

The evidence option applies a monotone remapping of the original agreement
score within each partition.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.utils.validation import check_is_fitted, validate_data

from consona import FixedConsonaRegressor


def agreement(moments):
    """Bounded agreement per column of a partition-by-feature moment matrix."""
    count = moments.shape[0]
    energy = np.square(moments).sum(axis=0)
    cross = np.square(moments.sum(axis=0)) - energy
    return np.clip(cross / np.maximum((count - 1) * energy, 1e-25), 0.0, 1.0)


def partition_weights(model, X, y, kind, partition, blocks, repeats, seed, purge=0):
    """Compute experimental weights on the frozen screen, using training rows."""
    dimensions = model.n_features_in_ + 1
    count = model.n_selected_features_
    if kind == "uniform" or count == 0:
        return np.ones(count)
    if kind == "pilot":
        diagonal = 0.01 * model.ridge_diagonal_ + 1e-9
        coefficients = cho_solve(
            cho_factor(model.gram_ + np.diag(diagonal)), model.rhs_
        )
        magnitude = np.abs(coefficients[dimensions:])
        magnitude /= max(float(np.median(magnitude)), 1e-10)
        return np.clip((0.1 + magnitude) ** -2, 0.01, 100.0)
    if partition == "reference" and kind == "agreement":
        return model.extra_penalty_[dimensions:].copy()

    design = model._design(model.scaler_.transform(X))
    affine, bank = design[:, :dimensions], design[:, dimensions:]
    rng = np.random.default_rng(seed)
    weights = []
    for _ in range(repeats if partition == "repeated" else 1):
        order = np.arange(len(y)) if partition == "blocked" else rng.permutation(len(y))
        parts = np.array_split(order, blocks)
        if purge and partition == "blocked":
            parts = [piece[:-purge] for piece in parts[:-1]] + parts[-1:]
        moments = []
        for piece in parts:
            if len(piece) < 2:
                raise ValueError(
                    "Each agreement partition needs at least two rows after purging"
                )
            trend = affine[piece]
            coef = np.linalg.lstsq(trend, y[piece], rcond=1e-9)[0]
            moments.append(bank[piece].T @ (y[piece] - trend @ coef) / len(piece))
        moments = np.stack(moments)
        score = agreement(moments)
        if kind == "evidence":
            signal = blocks * moments.mean(axis=0) ** 2
            noise = moments.var(axis=0, ddof=1)
            score = score * signal / np.maximum(signal + 4 * noise, 1e-25)
        weights.append(1 - score if kind == "linear" else (1 - score) / (0.1 + score))
    return np.mean(weights, axis=0)


def solve_independent(model, alpha_affine, alpha_nonlinear, alpha_agreement, weights):
    """Solve the quadratic conditional on the prepared screened basis."""
    diagonal = (
        np.r_[
            0.0,
            np.full(model.n_features_in_, alpha_affine),
            alpha_nonlinear + alpha_agreement * weights,
        ]
        + 1e-10
    )
    return cho_solve(cho_factor(model.gram_ + np.diag(diagonal)), model.rhs_)


class ExperimentalConsonaRegressor(RegressorMixin, BaseEstimator):
    """Fixed experimental penalties. Use an outer CV pipeline to tune them.

    Blocked partitions interpret row order as time order. Purge is a row
    count removed before each block boundary. Callers must verify maturity
    using actual label timestamps for irregular series.
    """

    def __init__(
        self,
        alpha_affine=0.001,
        alpha_nonlinear=0.1,
        alpha_agreement=0.0,
        penalty="uniform",
        partition="reference",
        n_partitions=3,
        n_repeats=5,
        purge=0,
        bandwidth=1.0,
        max_features=128,
        taper=True,
        random_state=2718,
    ):
        self.alpha_affine = alpha_affine
        self.alpha_nonlinear = alpha_nonlinear
        self.alpha_agreement = alpha_agreement
        self.penalty = penalty
        self.partition = partition
        self.n_partitions = n_partitions
        self.n_repeats = n_repeats
        self.purge = purge
        self.bandwidth = bandwidth
        self.max_features = max_features
        self.taper = taper
        self.random_state = random_state

    def fit(self, X, y):
        """Fit the basis and apply the configured nonlinear penalty."""
        self._validate()
        X, y = validate_data(self, X, y, dtype=float, y_numeric=True)
        self.linear_fallback_ = len(y) < 24
        if self.linear_fallback_:
            self.regressor_ = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(
                X, y
            )
            self.n_selected_features_ = 0
            self.agreement_weights_ = np.empty(0)
            return self
        model = FixedConsonaRegressor(
            bandwidth=self.bandwidth,
            max_features=self.max_features,
            taper=self.taper,
            random_state=self.random_state,
        )
        model._prepare(X, y)
        weights = partition_weights(
            model,
            X,
            y,
            self.penalty,
            self.partition,
            self.n_partitions,
            self.n_repeats,
            self.random_state,
            self.purge,
        )
        model.coef_ = solve_independent(
            model,
            self.alpha_affine,
            self.alpha_nonlinear,
            self.alpha_agreement,
            weights,
        )
        self.regressor_ = model
        self.agreement_weights_ = weights
        self.n_selected_features_ = model.n_selected_features_
        return self

    def _validate(self):
        for name in ("alpha_affine", "alpha_nonlinear", "alpha_agreement"):
            value = getattr(self, name)
            if (
                not isinstance(value, (int, float, np.integer, np.floating))
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and nonnegative")
        if self.penalty not in ("uniform", "pilot", "agreement", "linear", "evidence"):
            raise ValueError("Unsupported penalty")
        if self.partition not in ("reference", "random", "blocked", "repeated"):
            raise ValueError("Unsupported partition")
        for value, name, minimum in (
            (self.n_partitions, "n_partitions", 2),
            (self.n_repeats, "n_repeats", 1),
            (self.purge, "purge", 0),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.purge and self.partition != "blocked":
            raise ValueError("Purging requires chronological blocked partitions")
        if (
            self.partition == "reference"
            and self.penalty == "agreement"
            and self.n_partitions != 3
        ):
            raise ValueError("The reference agreement uses three partitions")
        FixedConsonaRegressor(
            bandwidth=self.bandwidth,
            max_features=self.max_features,
            taper=self.taper,
            random_state=self.random_state,
        )._validate_hyperparameters()

    def predict(self, X):
        """Predict the response for each row in X."""
        check_is_fitted(self, "regressor_")
        return self.regressor_.predict(validate_data(self, X, reset=False, dtype=float))
