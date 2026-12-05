"""Fit Consona with specified regularization and basis settings."""

from numbers import Integral, Real
import warnings

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from ._prediction import selected_design


class FixedConsonaRegressor(RegressorMixin, BaseEstimator):
    """Fit an affine trend and a screened nonlinear correction.

    The correction uses splines, quadratic products, and radial features.
    Residual associations across three partitions set each feature's additional
    ridge penalty. Set shrinkage=0 for uniform nonlinear shrinkage.

    Parameters
    ----------
    alpha : float, default=0.01
        Base nonlinear ridge penalty. The affine slopes use 0.01 * alpha.
    shrinkage : float, default=1.0
        Multiplier for the agreement penalty.
    bandwidth : float, default=1.0
        Width parameter for the Gaussian radial features.
    max_features : int, default=128
        Maximum number of nonlinear features to retain.
    n_knots : int, default=8
        Minimum number of knots in each coordinate spline.
    n_centers : int, default=48
        Maximum number of training rows to use as radial centers.
    mode : {"marginal", "replicated"}, default="marginal"
        Rank nonlinear features by their squared mean residual association or
        by their positive cross-partition association.
    taper : bool, default=True
        Attenuate the nonlinear correction outside the training box.
    random_state : int or None, default=2718
        Seed for radial centers and training partitions.
    """

    def __init__(
        self,
        alpha=0.01,
        shrinkage=1.0,
        bandwidth=1.0,
        max_features=128,
        n_knots=8,
        n_centers=48,
        mode="marginal",
        taper=True,
        random_state=2718,
    ):
        self.alpha = alpha
        self.shrinkage = shrinkage
        self.bandwidth = bandwidth
        self.max_features = max_features
        self.n_knots = n_knots
        self.n_centers = n_centers
        self.mode = mode
        self.taper = taper
        self.random_state = random_state

    def _raw(self, z):
        quadratic = z[:, self.pair_i_] * z[:, self.pair_j_]
        radial = np.exp(
            -cdist(z, self.centers_, "sqeuclidean")
            / (self.bandwidth * self.n_features_in_)
        )
        return np.column_stack((self.splines_.transform(z), quadratic, radial))

    def _design(self, z):
        a = np.column_stack((np.ones(len(z)), z))
        if type(self)._raw is FixedConsonaRegressor._raw:
            nonlinear = selected_design(self, z, a)
        else:
            # Private basis subclasses can define different bank layouts.
            bank = (self._raw(z) - a @ self.affine_projection_) / self.bank_scale_
            nonlinear = bank[:, self.selected_]
        if self.taper:
            outside = np.maximum(0.0, np.maximum(z - self.upper_, self.lower_ - z))
            weight = (1 + 4 * np.sum(outside * outside, axis=1)) ** -2
            nonlinear *= weight[:, None]
        return np.column_stack((a, nonlinear))

    def _prepare(self, X, y):
        X, y = validate_data(
            self, X, y, dtype=float, y_numeric=True, ensure_min_samples=24
        )
        self.linear_fallback_ = False
        self.scaler_ = StandardScaler().fit(X)
        z = self.scaler_.transform(X)
        self.lower_, self.upper_ = z.min(axis=0), z.max(axis=0)
        a = np.column_stack((np.ones(len(z)), z))
        rng = np.random.default_rng(self.random_state)
        self.pair_i_, self.pair_j_ = np.triu_indices(z.shape[1])
        self.centers_ = z[
            rng.choice(len(z), min(self.n_centers, len(z)), replace=False)
        ].copy()
        self.effective_knots_ = max(self.n_knots, min(24, 48 // z.shape[1]))
        self.splines_ = SplineTransformer(
            n_knots=self.effective_knots_,
            degree=3,
            include_bias=False,
            extrapolation="linear",
        ).fit(z)
        width = self.splines_.n_features_out_ + len(self.pair_i_) + len(self.centers_)
        if 8 * len(z) * width >= 512 * 1024**2:
            warnings.warn(
                "Consona's raw training bank alone exceeds 512 MiB. "
                "Consider fewer predictors or a smaller training window.",
                UserWarning,
                stacklevel=2,
            )
        bank = self._raw(z)
        self.affine_projection_ = np.linalg.lstsq(a, bank, rcond=1e-9)[0]
        bank -= a @ self.affine_projection_
        self.bank_scale_ = np.maximum(bank.std(axis=0), 0.02)
        bank /= self.bank_scale_
        # Fit the affine nuisance terms separately within each partition.
        pieces = np.array_split(rng.permutation(len(z)), 3)
        moments = []
        for indices in pieces:
            affine = a[indices]
            residual = (
                y[indices] - affine @ np.linalg.lstsq(affine, y[indices], rcond=1e-9)[0]
            )
            moments.append(bank[indices].T @ residual / len(indices))
        moments = np.asarray(moments)
        k = len(moments)
        energy_sum = np.sum(moments * moments, axis=0)
        cross_sum = np.sum(moments, axis=0) ** 2 - energy_sum
        self.cross_energy_ = cross_sum / (k * (k - 1))
        self.agreement_ = np.clip(
            cross_sum / np.maximum((k - 1) * energy_sum, 1e-25), 0.0, 1.0
        )
        if self.mode == "replicated":
            strength = np.maximum(self.cross_energy_, 0.0)
        elif self.mode == "marginal":
            strength = np.mean(moments, axis=0) ** 2
        else:
            raise ValueError("mode must be replicated or marginal")
        count = min(int(self.max_features), max(1, len(z) // 2), len(strength))
        indices = np.argsort(-strength, kind="stable")[:count]
        self.selected_ = indices[
            strength[indices] > max(1e-25, float(np.max(strength)) * 1e-12)
        ]
        self.n_selected_features_ = len(self.selected_)
        self.target_center_ = float(np.mean(y))
        self.target_scale_ = max(float(np.std(y)), 1e-12)
        design = np.column_stack((a, bank[:, self.selected_]))
        target = (y - self.target_center_) / self.target_scale_
        self.gram_ = design.T @ design / len(z)
        self.rhs_ = design.T @ target / len(z)
        self.ridge_diagonal_ = np.r_[
            0.0, np.full(z.shape[1], 0.01), np.ones(len(self.selected_))
        ]
        reliability = self.agreement_[self.selected_]
        self.extra_penalty_ = np.r_[
            np.zeros(a.shape[1]), (1 - reliability) / (0.1 + reliability)
        ]
        return self

    def _solve(self, alpha, shrinkage):
        diagonal = (
            alpha * (self.ridge_diagonal_ + shrinkage * self.extra_penalty_) + 1e-10
        )
        return cho_solve(cho_factor(self.gram_ + np.diag(diagonal)), self.rhs_)

    def _validate_hyperparameters(self):
        for name, value, allow_zero in (
            ("alpha", self.alpha, False),
            ("shrinkage", self.shrinkage, True),
            ("bandwidth", self.bandwidth, False),
        ):
            if (
                not isinstance(value, Real)
                or isinstance(value, bool)
                or not np.isfinite(value)
                or (value < 0 if allow_zero else value <= 0)
            ):
                raise ValueError(
                    f"{name} must be a finite {'nonnegative' if allow_zero else 'positive'} number"
                )
        for name, value, minimum in (
            ("max_features", self.max_features, 1),
            ("n_knots", self.n_knots, 2),
            ("n_centers", self.n_centers, 1),
        ):
            if (
                not isinstance(value, Integral)
                or isinstance(value, bool)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.mode not in ("marginal", "replicated"):
            raise ValueError("mode must be marginal or replicated")
        if not isinstance(self.taper, (bool, np.bool_)):
            raise ValueError("taper must be boolean")
        if self.random_state is not None and (
            not isinstance(self.random_state, Integral)
            or isinstance(self.random_state, bool)
            or self.random_state < 0
        ):
            raise ValueError("random_state must be a nonnegative integer or None")

    def fit(self, X, y):
        """Fit to a dense numerical feature matrix and a single response."""
        self._validate_hyperparameters()
        X, y = validate_data(
            self, X, y, dtype=float, y_numeric=True, ensure_min_samples=1
        )
        names = getattr(self, "feature_names_in_", None)
        self.linear_fallback_ = len(y) < 24
        if self.linear_fallback_:
            self.scaler_ = StandardScaler().fit(X)
            self.fallback_model_ = Ridge(alpha=1.0).fit(self.scaler_.transform(X), y)
            self.n_selected_features_ = 0
            self.coef_ = self.fallback_model_.coef_.copy()
            return self
        self._prepare(X, y)
        if names is not None:
            self.feature_names_in_ = names
        self.coef_ = self._solve(self.alpha, self.shrinkage)
        return self

    def _query(self, X):
        check_is_fitted(self, "coef_")
        return validate_data(self, X, reset=False, dtype=float)

    def predict(self, X):
        """Predict the response for each row in X."""
        X = self._query(X)
        prediction = np.empty(len(X))
        for start in range(0, len(X), 2048):
            batch = X[start : start + 2048]
            z = self.scaler_.transform(batch)
            if self.linear_fallback_:
                prediction[start : start + len(batch)] = self.fallback_model_.predict(z)
            else:
                prediction[
                    start : start + len(batch)
                ] = self.target_center_ + self.target_scale_ * (
                    self._design(z) @ self.coef_
                )
        return prediction

    def predict_components(self, X):
        """Return the affine prediction and nonlinear correction in target units."""
        X = self._query(X)
        if self.linear_fallback_:
            return self.predict(X), np.zeros(len(X))
        affine, nonlinear = np.empty(len(X)), np.empty(len(X))
        split = self.n_features_in_ + 1
        for start in range(0, len(X), 2048):
            z = self.scaler_.transform(X[start : start + 2048])
            design = self._design(z)
            end = start + len(z)
            affine[start:end] = self.target_center_ + self.target_scale_ * (
                design[:, :split] @ self.coef_[:split]
            )
            nonlinear[start:end] = self.target_scale_ * (
                design[:, split:] @ self.coef_[split:]
            )
        return affine, nonlinear
