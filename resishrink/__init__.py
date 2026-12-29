"""ResiShrink: calibrated residual correction for neural regression."""
from .correction import (
    exact_l1_alpha, local_weighted_mean, local_weighted_median, resishrink_correct,
    num_neighbors, sensitivity_g, weighted_median,
)
from .model import fit_mlp

__all__ = ["exact_l1_alpha", "fit_mlp", "local_weighted_mean", "local_weighted_median",
           "resishrink_correct", "num_neighbors", "sensitivity_g", "weighted_median"]
