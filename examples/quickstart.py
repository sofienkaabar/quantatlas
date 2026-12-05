"""Reproduce the grouped, chronological and preprocessing examples."""

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit, train_test_split
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from quantatlas import ConsonaRegressor, FixedConsonaRegressor


def main():
    X,y = load_diabetes(return_X_y=True)
    Xtr,Xte,ytr,_ = train_test_split(X,y,random_state=42)
    with threadpool_limits(1):
        model = ConsonaRegressor(random_state=42).fit(Xtr,ytr)
        p = model.predict(Xte)
        a,b = model.predict_components(Xte)
        np.testing.assert_allclose(a+b,p,rtol=1e-10,atol=1e-10)
        model.fit(Xtr,ytr,groups=np.arange(len(ytr))//4)
        assert np.isfinite(model.predict(Xte)).all()
        series = np.sin(np.arange(250)/7)+.4*np.cos(np.arange(250)/15)
        h = 5
        t = np.arange(10,len(series)-h)
        Z = series[t[:,None]-np.arange(10)]
        label = series[t+h]
        start = 180
        train = (t<start)&(t+h<=start)
        test = t>=start
        assert (t[train]+h).max()<=t[test].min()
        forecast = ConsonaRegressor(cv=TimeSeriesSplit(3,gap=h)).fit(Z[train],label[train])
        assert np.isfinite(forecast.predict(Z[test])).all()
        Xtr = Xtr.copy()
        Xtr[0,0] = np.nan
        pipe = make_pipeline(SimpleImputer(),FixedConsonaRegressor())
        search = RandomizedSearchCV(pipe, {"fixedconsonaregressor__alpha":[.001,.01,.1],
                                           "fixedconsonaregressor__shrinkage":[0,1,10]},
                                    n_iter=4,cv=3,random_state=42)
        search.fit(Xtr,ytr)
        assert np.isfinite(search.predict(Xte)).all()
    print("Tabular, affine decomposition, grouped, chronological and external-search examples passed.")


if __name__=="__main__":
    main()
