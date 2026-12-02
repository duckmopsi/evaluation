import numpy as np
from numba import njit


@njit(cache=True)
def _dtw_xy(a, b):
    n, m = len(a), len(b)

    prev = np.full(m + 1, np.inf)
    curr = np.full(m + 1, np.inf)
    prev[0] = 0.0

    for i in range(1, n + 1):
        curr[0] = np.inf

        for j in range(1, m + 1):
            dx = a[i - 1, 0] - b[j - 1, 0]
            dy = a[i - 1, 1] - b[j - 1, 1]

            cost = dx * dx + dy * dy

            curr[j] = cost + min(
                prev[j],
                curr[j - 1],
                prev[j - 1],
            )

        prev, curr = curr, prev

    return np.sqrt(prev[m])


def _xy(gesture):
    try:
        arr = np.asarray(gesture, dtype=np.float64)
    except (ValueError, TypeError):
        arr = None

    if arr is not None and arr.ndim == 2:
        xy = arr[:, :2]
    else:
        xy = np.concatenate(
            [np.asarray(s, dtype=np.float64)[:, :2]
             for s in gesture],
            axis=0,
        )

    if (
        xy.ndim != 2
        or xy.shape[0] == 0
        or xy.shape[1] != 2
        or not np.isfinite(xy).all()
    ):
        raise ValueError("Invalid gesture coordinates.")

    return np.ascontiguousarray(xy)


def cost_matrix(gestures_a, gestures_b):
    a = [_xy(g) for g in gestures_a]
    b = [_xy(g) for g in gestures_b]

    if not a or not b:
        raise ValueError("Empty gesture dataset.")

    costs = np.empty((len(a), len(b)), dtype=np.float64)

    for i, ga in enumerate(a):
        for j, gb in enumerate(b):
            costs[i, j] = _dtw_xy(ga, gb)

    lengths_a = np.array([len(g) for g in a])
    lengths_b = np.array([len(g) for g in b])

    return costs, lengths_a, lengths_b