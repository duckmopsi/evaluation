
import math

import numpy as np
from numba import njit


@njit(cache=True)
def _twed_stroke(a, b, nu, lmbda):
    """Compute TWED between two (T, 3) strokes."""

    n, m = len(a), len(b)

    prev = np.full(m + 1, np.inf)
    curr = np.full(m + 1, np.inf)
    prev[0] = 0.0

    for i in range(1, n + 1):
        curr[0] = np.inf

        xa, ya, ta = a[i - 1]

        # Artificial initial point (0, 0, 0)
        if i == 1:
            xa_prev = ya_prev = ta_prev = 0.0
        else:
            xa_prev, ya_prev, ta_prev = a[i - 2]

        # Cost of deleting a point from A
        delete_a_cost = (
            math.hypot(xa - xa_prev, ya - ya_prev)
            + nu * (ta - ta_prev)
            + lmbda
        )

        for j in range(1, m + 1):
            xb, yb, tb = b[j - 1]

            if j == 1:
                xb_prev = yb_prev = tb_prev = 0.0
            else:
                xb_prev, yb_prev, tb_prev = b[j - 2]

            # Cost of deleting a point from B
            delete_b_cost = (
                math.hypot(xb - xb_prev, yb - yb_prev)
                + nu * (tb - tb_prev)
                + lmbda
            )

            # Cost of matching the current segments
            match_cost = (
                math.hypot(xa - xb, ya - yb)
                + math.hypot(
                    xa_prev - xb_prev,
                    ya_prev - yb_prev
                )
                + nu * (
                    abs(ta - tb)
                    + abs(ta_prev - tb_prev)
                )
            )

            curr[j] = min(
                prev[j - 1] + match_cost,
                prev[j] + delete_a_cost,
                curr[j - 1] + delete_b_cost,
            )

        prev, curr = curr, prev

    return prev[m]


def _prepare_gesture(gesture):
    """Validate a gesture and preserve its strokes."""

    if isinstance(gesture, np.ndarray):
        if gesture.ndim == 2:
            strokes = [gesture]
        elif gesture.ndim == 3:
            strokes = list(gesture)
        else:
            raise ValueError("Invalid gesture dimensions.")
    else:
        strokes = list(gesture)

    if not strokes:
        raise ValueError("Gesture contains no strokes.")

    result = []
    previous_end = -np.inf

    for i, stroke in enumerate(strokes):
        arr = np.asarray(stroke, dtype=np.float64)

        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(
                f"Stroke {i} must have shape (T, 3)."
            )

        if len(arr) == 0:
            raise ValueError(f"Stroke {i} is empty.")

        if not np.isfinite(arr).all():
            raise ValueError(
                f"Stroke {i} contains NaN or Inf."
            )

        times = arr[:, 2]

        if times[0] < 0:
            raise ValueError("Timestamps must be >= 0.")

        if np.any(np.diff(times) <= 0):
            raise ValueError(
                "Timestamps must be strictly increasing."
            )

        if times[0] < previous_end:
            raise ValueError(
                "Stroke timestamps are not in order."
            )

        previous_end = times[-1]
        result.append(np.ascontiguousarray(arr))

    return result


def _gesture_twed(a, b, nu, lmbda):
    """Sum TWED over corresponding strokes."""

    if len(a) != len(b):
        raise ValueError(
            "Gestures must have the same number of strokes."
        )

    return sum(
        _twed_stroke(sa, sb, nu, lmbda)
        for sa, sb in zip(a, b)
    )


def twed_distance(gesture_a, gesture_b, *, nu, lmbda):
    """Compute TWED between two gestures."""

    if not (
        np.isfinite(nu)
        and np.isfinite(lmbda)
        and nu >= 0
        and lmbda >= 0
    ):
        raise ValueError(
            "nu and lmbda must be finite and non-negative."
        )

    a = _prepare_gesture(gesture_a)
    b = _prepare_gesture(gesture_b)

    return float(_gesture_twed(a, b, nu, lmbda))


def cost_matrix(gestures_a, gestures_b, *, nu, lmbda):
    """Compute pairwise TWED costs between gesture datasets."""

    if not (
        np.isfinite(nu)
        and np.isfinite(lmbda)
        and nu >= 0
        and lmbda >= 0
    ):
        raise ValueError(
            "nu and lmbda must be finite and non-negative."
        )

    a = [_prepare_gesture(g) for g in gestures_a]
    b = [_prepare_gesture(g) for g in gestures_b]

    if not a or not b:
        raise ValueError("Empty gesture dataset.")

    costs = np.empty((len(a), len(b)), dtype=np.float64)

    for i, ga in enumerate(a):
        for j, gb in enumerate(b):
            costs[i, j] = _gesture_twed(
                ga, gb, nu, lmbda
            )

    return costs
