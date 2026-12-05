"""Query only the retained quadratic and radial columns."""

import numpy as np
from scipy.spatial.distance import cdist


def selected_design(model, z, affine):
    """Evaluate retained columns in their fitted order."""
    indices = model.selected_
    n_spline = model.splines_.n_features_out_
    radial_start = n_spline + len(model.pair_i_)
    bank = np.empty((len(z), len(indices)))
    spline = indices < n_spline
    pair = (indices >= n_spline) & (indices < radial_start)
    radial = indices >= radial_start
    if spline.any():
        bank[:, spline] = model.splines_.transform(z)[:, indices[spline]]
    if pair.any():
        pairs = indices[pair] - n_spline
        bank[:, pair] = z[:, model.pair_i_[pairs]] * z[:, model.pair_j_[pairs]]
    if radial.any():
        centers = model.centers_[indices[radial] - radial_start]
        bank[:, radial] = np.exp(
            -cdist(z, centers, "sqeuclidean") / (model.bandwidth * model.n_features_in_)
        )
    bank -= affine @ model.affine_projection_[:, indices]
    return bank / model.bank_scale_[indices]
