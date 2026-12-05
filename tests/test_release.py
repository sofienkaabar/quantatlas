"""Regression checks for the installed release and edge cases in the paper."""
import pickle

import numpy as np
from numpy.testing import assert_allclose

from quantatlas import ConsonaRegressor, FixedConsonaRegressor
from quantatlas.experimental import ExperimentalConsonaRegressor


def test_repeated_fit_and_serialization_high_dimensional():
    rng = np.random.default_rng(108)
    X = rng.normal(size=(90, 75))
    X[:, 0] = 4
    X[:, 1] = X[:, 2]
    X[:, 3] = X[:, 3] > 0
    y = X[:, 4] + X[:, 5]**2
    model = FixedConsonaRegressor(random_state=7).fit(X, y)
    query = np.tile(X[:30], (75, 1))
    a, b = model.predict_components(query)
    assert_allclose(a+b, model.predict(query), atol=1e-10)
    assert_allclose(pickle.loads(pickle.dumps(model)).predict(query), a+b, atol=1e-10)
    model.fit(X[:12], y[:12])
    a, b = model.predict_components(query)
    assert_allclose(b, 0)
    assert_allclose(model.predict(query), a)
    model.fit(X, y)
    assert_allclose(model.predict(X), FixedConsonaRegressor(random_state=7).fit(X, y).predict(X))


def test_default_nonlinear_taper_matches_at_face():
    rng = np.random.default_rng(19)
    X = np.linspace(-1, 1, 100)[:, None]
    y = X[:, 0]**2 + rng.normal(0, .01, len(X))
    model = FixedConsonaRegressor(alpha=.001).fit(X, y)
    untapered = FixedConsonaRegressor(alpha=.001, taper=False).fit(X, y)
    q = np.array([[-1], [1]])
    assert_allclose(model.predict(q), untapered.predict(q), atol=1e-12)
    h = 1e-6
    face = np.array([[1.]])
    at_face = model.predict(face)
    left = (at_face-model.predict(face-h))/h
    right = (model.predict(face+h)-at_face)/h
    assert_allclose(left, right, rtol=0, atol=2e-4)
    _, correction = model.predict_components(np.array([[100.], [200.]]))
    assert np.abs(correction[1]) < np.abs(correction[0])


def test_fixed_affine_penalty_keeps_the_affine_component():
    rng = np.random.default_rng(10)
    X = rng.normal(size=(100, 4))
    y = X[:, 0] + np.sin(X[:, 1])*X[:, 2]
    affine = []
    for penalty in (0., 1., 100.):
        model = FixedConsonaRegressor(alpha=.01, shrinkage=penalty).fit(X, y)
        affine.append(model.predict_components(X)[0])
    for component in affine[1:]:
        assert_allclose(component, affine[0], atol=1e-10)


def test_degenerate_constant_target_is_finite():
    X = np.linspace(-1, 1, 60).reshape(-1, 1)
    y = np.full(len(X), 3.)
    query = np.array([[0.], [100.]])
    for model in (ConsonaRegressor(), FixedConsonaRegressor(),
                  ExperimentalConsonaRegressor(penalty="evidence", partition="repeated")):
        model.fit(X, y)
        assert_allclose(model.predict(query), 3., atol=1e-10)
