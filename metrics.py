
import numpy as np
from scipy.optimize import linear_sum_assignment

from .dtw import cost_matrix as dtw_cost_matrix
from .twed import cost_matrix as twed_cost_matrix


def _optimal_transport(costs):
    """
    Compute optimal assignment costs between two
    equally sized gesture datasets.

    Assumes uniform weights for all gestures.
    """
    if costs.ndim != 2 or costs.shape[0] != costs.shape[1]:
        raise ValueError(
            "Cost matrix must be square. "
            "Both datasets must contain the same number of gestures."
        )

    if costs.shape[0] == 0:
        raise ValueError("Cost matrix must not be empty.")

    if not np.isfinite(costs).all():
        raise ValueError("Cost matrix contains NaN or Inf.")

    rows, cols = linear_sum_assignment(costs)

    return float(costs[rows, cols].mean())


class WD:
    """Optimal transport using DTW as ground distance."""

    def __init__(self, gestures1, gestures2):
        self.gestures1 = gestures1
        self.gestures2 = gestures2

        self.w_d = None
        self.w_d_normalized = None

    def fit(self):
        raw, lengths_a, lengths_b = dtw_cost_matrix(
            self.gestures1,
            self.gestures2,
        )

        normalized = raw / (0.5 * (lengths_a[:, None] + lengths_b[None, :]))

        self.w_d = _optimal_transport(raw)
        self.w_d_normalized = _optimal_transport(normalized)

        return self.w_d, self.w_d_normalized

    def get_data(self):
        return self.w_d, self.w_d_normalized


class TWED_WD:
    """Optimal transport using TWED as ground distance."""

    def __init__(self, gestures1, gestures2, nu, lmbda):
        self.gestures1 = gestures1
        self.gestures2 = gestures2

        self.nu = nu
        self.lmbda = lmbda

        self.w_d = None

    def fit(self):
        costs = twed_cost_matrix(
            self.gestures1,
            self.gestures2,
            nu=self.nu,
            lmbda=self.lmbda,
        )

        self.w_d = _optimal_transport(costs)

        return self.w_d

    def get_data(self):
        return self.w_d
