QuantAtlas and Consona
======================

Consona fits an affine trend and a nonlinear correction using dense
numerical inputs. It penalizes correction features using their residual
associations across training partitions. Outside the range observed
along each input coordinate, the correction fades toward zero.

Installation
------------

::

   python -m pip install https://github.com/sofienkaabar/quantatlas/releases/download/v0.2.0/quantatlas-0.2.0-py3-none-any.whl

The PDF report, wheel, source distribution, and replication archive are available at https://github.com/sofienkaabar/quantatlas/releases/latest. Python 3.10 or later and
scikit-learn 1.7 or later are required. The validation record lists the
specific versions used for the release checks.

Quick start
-----------

::

   from sklearn.datasets import load_diabetes
   from sklearn.model_selection import train_test_split
   from quantatlas import ConsonaRegressor

   X, y = load_diabetes(return_X_y=True)
   Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=42)
   model = ConsonaRegressor(random_state=42).fit(Xtr, ytr)
   prediction = model.predict(Xte)
   affine, nonlinear = model.predict_components(Xte)

The last line returns components in response units. Their sum recovers
the prediction to floating-point tolerance. Agreement scores describe
the selected basis coordinates. They are not probabilities of feature
relevance, confidence levels or causal effects.

Architecture
------------

Consona projects coordinate splines, pairwise products, and radial
features off the affine design. It screens those columns and estimates
agreement weights. A generalized ridge solve fits the retained columns
and the affine term together. Prediction adds the two fitted components.

Practical validation
--------------------

The default CV assumes exchangeable observations. Pass groups to
ConsonaRegressor for grouped integer CV. For timestamped or serial data
pass a chronological splitter with appropriate horizon gaps and independently
enforce label maturity when timestamps are irregular or rows have been
filtered. The algorithm takes features as supplied and cannot infer
whether they would be known at prediction time.

Put imputation and category encoding inside the validation folds. Use
FixedConsonaRegressor inside a pipeline with external GridSearchCV or
RandomizedSearchCV when fitting preprocessing or tuning the penalty in
the same procedure. Sparse matrices and native missing values are outside
the dense numerical interface. The companion examples exercise grouped
and chronological use and external preprocessing.

Use FixedConsonaRegressor to set alpha, shrinkage, bandwidth and taper
explicitly. Set shrinkage=0 to use the same penalty on all retained
nonlinear features.
The experimental namespace exposes separate affine, base nonlinear and
extra agreement penalties and repeated or chronological partitions.
The experimental option penalty="evidence" applies a monotone remapping
of the agreement score within each partition. Both weights use the same
residual moments.

Use and limitations
-------------------

On the original domain-balanced benchmark, Consona scored 0.4960 NRMSE,
ridge 0.5446, and Extra Trees 0.4564. The phase-two and final studies show
a benefit from adaptive shrinkage in some controlled signals, with limited
evidence of incremental real-data benefit over well-tuned uniform shrinkage.
Results and their weighting conventions appear in the full manuscript.

The taper assumes the fitted affine model is a sensible fallback. It
does not detect every unusual combination within the training box or
repair a structural change in the affine relationship. The raw training
bank grows quadratically with input dimension. Check memory and tuning
time on your own workload before using many predictors or frequent refits.
The release skips unselected quadratic and radial columns at prediction.

Reproducibility, citation and license
-------------------------------------

The companion archive carries the manuscript, source, table and figure code,
protocols, case metrics, tutorial and environment versions. Original data
come from their cited repositories. The complete acquisition and replay
steps appear in REPLICATION.rst.

Cite Sofien Kaabar, CFA (2026), Consona: Agreement-Weighted Nonlinear
Regression with Controlled Extrapolation, Quant Atlas technical report,
and QuantAtlas 0.2.0 for the software. See CITATION.cff. The software
retains the BSD 3-Clause license in LICENSE.
