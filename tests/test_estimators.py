import pickle
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.utils.estimator_checks import check_estimator
from threadpoolctl import threadpool_limits
from quantatlas import ConsonaRegressor, FixedConsonaRegressor


@pytest.fixture(autouse=True)
def single_thread():
    with threadpool_limits(1):
        yield


@pytest.fixture
def data():
    rng=np.random.default_rng(42)
    X=rng.normal(size=(96,4))
    return X, 2*X[:,0]+np.sin(X[:,1])+rng.normal(0,.1,96)


@pytest.mark.parametrize("cls",[ConsonaRegressor,FixedConsonaRegressor])
def test_sklearn_contract(cls):
    check_estimator(cls())


@pytest.mark.parametrize("cls",[ConsonaRegressor,FixedConsonaRegressor])
def test_full_nonlinear_branch(data,cls):
    X,y=data
    model=cls().fit(X,y)
    assert not model.linear_fallback_
    assert model.n_selected_features_>0
    assert model.score(X,y)>.8
    np.testing.assert_array_equal(model.predict(X),pickle.loads(pickle.dumps(model)).predict(X))
    np.testing.assert_array_equal(model.predict(X),clone(model).fit(X,y).predict(X))
    df=pd.DataFrame(X,columns=list("abcd"))
    named=cls().fit(df,y)
    assert list(named.feature_names_in_)==list("abcd")
    with pytest.raises(ValueError,match="feature names"):
        named.predict(df[list("bacd")])


def test_projection_and_bounded_agreement(data):
    X,y=data
    m=FixedConsonaRegressor().fit(X,y)
    z=m.scaler_.transform(X)
    A=np.c_[np.ones(len(X)),z]
    B=(m._raw(z)-A@m.affine_projection_)/m.bank_scale_
    np.testing.assert_allclose(A.T@B,0,atol=1e-8)
    assert np.all((m.agreement_>=0)&(m.agreement_<=1))
    assert np.all(m.extra_penalty_>=0)
    np.testing.assert_array_equal(m.extra_penalty_[:5],0)
    q=z[:1]+1000
    actual=m._design(q)[:,5:]
    untapered=(m._raw(q)-np.c_[np.ones(1),q]@m.affine_projection_)/m.bank_scale_
    assert np.linalg.norm(actual)<np.linalg.norm(untapered[:,m.selected_])*1e-10


def test_chronological_and_group_validation(data):
    X,y=data
    cv=TimeSeriesSplit(3,gap=5,test_size=16)
    m=ConsonaRegressor(cv=cv,alphas=(.1,),shrinkages=(0.,1.),bandwidths=(1.,)).fit(X,y)
    assert len(m.cv_results_)==2
    assert all(t.max()+5<v.min() for t,v in cv.split(X))
    groups=np.repeat(np.arange(32),3)
    ConsonaRegressor(alphas=(.1,),shrinkages=(1.,),bandwidths=(1.,)).fit(X,y,groups=groups)
    with pytest.raises(ValueError,match="Groups overlap"):
        ConsonaRegressor(cv=[(np.arange(30),np.arange(31,40))]).fit(X,y,groups=np.zeros(96))
    with pytest.raises(ValueError,match="must not overlap"):
        ConsonaRegressor(cv=[(np.arange(40),np.arange(30,60))]).fit(X,y)
    with pytest.raises(ValueError,match="at least one split"):
        ConsonaRegressor(cv=[]).fit(X,y)


@pytest.mark.parametrize("n",[1,10,23,24])
def test_small_samples(n):
    X=np.arange(n*2).reshape(n,2)
    y=np.arange(n,dtype=float)
    for cls in [ConsonaRegressor,FixedConsonaRegressor]:
        m=cls().fit(X,y)
        assert m.linear_fallback_==(n<24)
        assert np.isfinite(m.predict(X)).all()


@pytest.mark.parametrize("kwargs",[{"alphas":[]},{"alphas":[np.nan]},{"bandwidths":[0]},
    {"shrinkages":[-1]},{"cv":1},{"cv":True},{"mode":"bogus"},{"n_knots":1},
    {"random_state":-1},{"max_features":1.5}])
def test_invalid_params(data,kwargs):
    X,y=data
    with pytest.raises(ValueError):
        ConsonaRegressor(**kwargs).fit(X,y)


def test_fold_local_pipeline(data):
    X,y=data
    X=X.copy(); X[0,0]=np.nan
    pipe=make_pipeline(SimpleImputer(),FixedConsonaRegressor())
    search=GridSearchCV(pipe,{"fixedconsonaregressor__alpha":[.001,.1]},cv=TimeSeriesSplit(3,gap=5))
    search.fit(X,y)
    assert np.isfinite(search.predict(X)).all()
