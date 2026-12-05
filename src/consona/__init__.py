"""Consona regression estimators."""
from ._core import FixedConsonaRegressor
from ._selection import ConsonaRegressor

__version__ = "0.2.0"
__all__ = ["ConsonaRegressor", "FixedConsonaRegressor"]
