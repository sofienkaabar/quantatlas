"""Cross-validated regularization for Consona."""

from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, KFold
from sklearn.utils.validation import check_is_fitted, validate_data

from ._core import FixedConsonaRegressor


class ConsonaRegressor(RegressorMixin, BaseEstimator):
    """Select Consona penalties and radial bandwidth by cross-validation.

    An integer cv uses shuffled folds, grouped when fit receives groups.
    For forecasting, pass a chronological splitter that respects when labels
    become available. Each fold fits its own basis and screen.

    Parameters
    ----------
    cv : int, splitter or iterable of index pairs, default=3
        Inner splits for choosing the configuration with lowest mean fold MSE.
    alphas, shrinkages, bandwidths : sequences of float
        Candidate values for the corresponding FixedConsonaRegressor settings.
    max_features, n_knots, n_centers, mode, taper, random_state
        Passed to FixedConsonaRegressor.
    """

    def __init__(
        self,
        cv=3,
        alphas=(1e-5, 0.001, 0.1, 10.0),
        shrinkages=(0.0, 1.0, 10.0, 1e6),
        bandwidths=(0.3, 3.0),
        max_features=128,
        n_knots=8,
        n_centers=48,
        mode="marginal",
        taper=True,
        random_state=2718,
    ):
        self.cv = cv
        self.alphas = alphas
        self.shrinkages = shrinkages
        self.bandwidths = bandwidths
        self.max_features = max_features
        self.n_knots = n_knots
        self.n_centers = n_centers
        self.mode = mode
        self.taper = taper
        self.random_state = random_state

    def _base(self, **params):
        return FixedConsonaRegressor(
            max_features=self.max_features,
            n_knots=self.n_knots,
            n_centers=self.n_centers,
            mode=self.mode,
            taper=self.taper,
            random_state=self.random_state,
            **params,
        )

    def fit(self, X, y, groups=None):
        """Tune on the supplied data and refit the selected configuration."""
        X, y = validate_data(
            self, X, y, dtype=float, y_numeric=True, ensure_min_samples=1
        )
        for name, values, zero in (
            ("alphas", self.alphas, False),
            ("shrinkages", self.shrinkages, True),
            ("bandwidths", self.bandwidths, False),
        ):
            if (
                not isinstance(values, (list, tuple, np.ndarray))
                or np.ndim(values) != 1
                or len(values) == 0
            ):
                raise ValueError(f"{name} must be a nonempty sequence")
            if any(
                not isinstance(v, Real)
                or isinstance(v, bool)
                or not np.isfinite(v)
                or (v < 0 if zero else v <= 0)
                for v in values
            ):
                raise ValueError(f"{name} contains invalid values")
        self._base()._validate_hyperparameters()
        if (
            isinstance(self.cv, Integral)
            and not isinstance(self.cv, bool)
            and self.cv < 2
        ):
            raise ValueError("cv must be at least 2")
        if isinstance(self.cv, bool) or not (
            isinstance(self.cv, Integral)
            or hasattr(self.cv, "split")
            or hasattr(self.cv, "__iter__")
        ):
            raise ValueError(
                "cv must be an integer, splitter, or iterable of index pairs"
            )
        if groups is not None:
            groups = np.asarray(groups)
            if groups.ndim != 1 or len(groups) != len(y):
                raise ValueError(
                    "groups must be one-dimensional with one value per row"
                )
        self.cv_results_ = []
        if len(y) < 24:
            self.best_params_ = dict(alpha=10.0, shrinkage=1e6, bandwidth=1.0)
            self.selection_status_ = (
                "fewer than 24 rows: standardized ridge fallback (alpha=1)"
            )
            self.regressor_ = self._base(**self.best_params_).fit(X, y)
            self.n_selected_features_ = 0
            self.linear_fallback_ = True
            return self
        if isinstance(self.cv, Integral):
            splitter = (
                KFold(self.cv, shuffle=True, random_state=self.random_state)
                if groups is None
                else GroupKFold(self.cv, shuffle=True, random_state=self.random_state)
            )
            folds = list(splitter.split(X, y, groups))
        elif hasattr(self.cv, "split"):
            folds = list(self.cv.split(X, y, groups))
        else:
            try:
                folds = list(self.cv)
            except TypeError as exc:
                raise ValueError(
                    "cv must be an integer, splitter, or iterable of index pairs"
                ) from exc
        if not folds:
            raise ValueError("cv must contain at least one split")
        for train, valid in folds:
            train, valid = np.asarray(train), np.asarray(valid)
            if train.ndim != 1 or valid.ndim != 1 or len(train) == 0 or len(valid) == 0:
                raise ValueError(
                    "Each validation split needs nonempty one-dimensional indices"
                )
            if not np.issubdtype(train.dtype, np.integer) or not np.issubdtype(
                valid.dtype, np.integer
            ):
                raise ValueError("Validation indices must be integers")
            if (
                train.min() < 0
                or valid.min() < 0
                or train.max() >= len(y)
                or valid.max() >= len(y)
            ):
                raise ValueError("Validation indices are out of range")
            if np.intersect1d(train, valid).size:
                raise ValueError("Training and validation indices must not overlap")
            if groups is not None and np.intersect1d(groups[train], groups[valid]).size:
                raise ValueError("Groups overlap between training and validation")
        if min(len(train) for train, valid in folds) < 24:
            self.best_params_ = dict(alpha=10.0, shrinkage=1e6, bandwidth=1.0)
            self.selection_status_ = (
                "short-sample conservative settings; no valid inner CV"
            )
        else:
            losses = {}
            for bandwidth in self.bandwidths:
                for train, valid in folds:
                    model = self._base(bandwidth=bandwidth)._prepare(X[train], y[train])
                    design = model._design(model.scaler_.transform(X[valid]))
                    for alpha in self.alphas:
                        for shrinkage in self.shrinkages:
                            coef = model._solve(alpha, shrinkage)
                            pred = model.target_center_ + model.target_scale_ * (
                                design @ coef
                            )
                            losses.setdefault((bandwidth, alpha, shrinkage), []).append(
                                mean_squared_error(y[valid], pred)
                            )
            best = min(losses, key=lambda key: (np.mean(losses[key]), key))
            bandwidth, alpha, shrinkage = best
            self.best_params_ = dict(
                alpha=alpha, shrinkage=shrinkage, bandwidth=bandwidth
            )
            self.selection_status_ = "training-only cross-validation"
            self.cv_results_ = [
                dict(
                    bandwidth=b,
                    alpha=a,
                    shrinkage=s,
                    mean_mse=float(np.mean(loss)),
                    fold_mse=[float(v) for v in loss],
                )
                for (b, a, s), loss in losses.items()
            ]
        self.regressor_ = self._base(**self.best_params_).fit(X, y)
        self.n_selected_features_ = self.regressor_.n_selected_features_
        self.linear_fallback_ = self.regressor_.linear_fallback_
        return self

    def predict(self, X):
        """Predict the response for each row in X."""
        check_is_fitted(self, "regressor_")
        X = validate_data(self, X, reset=False, dtype=float)
        return self.regressor_.predict(X)

    def predict_components(self, X):
        """Return the fitted affine prediction and tapered nonlinear correction."""
        check_is_fitted(self, "regressor_")
        X = validate_data(self, X, reset=False, dtype=float)
        return self.regressor_.predict_components(X)
