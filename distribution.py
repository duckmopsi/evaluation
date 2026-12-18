import numpy as np
from scipy.stats import entropy

from .dtw import cost_matrix


def _normalized_dtw_matrix(gestures_a, gestures_b):
    """DTW cost divided by average trajectory length for each pair."""
    costs, lengths_a, lengths_b = cost_matrix(gestures_a, gestures_b)
    lengths = 0.5 * (lengths_a[:, None] + lengths_b[None, :])
    if np.any(lengths <= 0):
        raise ValueError("Gestures must have positive trajectory lengths.")
    return costs / lengths


class NNAD:
    """Mean normalized DTW distance to the nearest other trajectory.

    If gestures2 is omitted, compute within-set diversity, excluding self-matches.
    Otherwise compute novelty of each gesture in gestures1 against gestures2.
    """

    def __init__(self, gestures1, gestures2=None):
        self.gestures1 = list(gestures1)
        self.gestures2 = list(gestures2) if gestures2 is not None else None
        self.nnad = None

    def fit_novelty(self):
        if not self.gestures1 or not self.gestures2:
            raise ValueError("Novelty requires two nonempty gesture collections.")
        distances = _normalized_dtw_matrix(self.gestures1, self.gestures2)
        self.nnad = float(np.min(distances, axis=1).mean())

    def fit_diversity(self):
        if len(self.gestures1) < 2:
            raise ValueError("Diversity requires at least two gestures.")
        distances = _normalized_dtw_matrix(self.gestures1, self.gestures1)
        np.fill_diagonal(distances, np.inf)
        self.nnad = float(np.min(distances, axis=1).mean())

    def fit(self):
        if self.gestures2 is None:
            self.fit_diversity()
        else:
            self.fit_novelty()
            
        return self.nnad

    def get_data(self):
        return self.nnad


class KLD():
    def __init__(self, real, fake):
        self.real = np.asarray(real, dtype=float).reshape(-1)
        self.fake = np.asarray(fake, dtype=float).reshape(-1)
        if len(self.real) == 0 or len(self.fake) == 0:
            raise ValueError("Both distributions must contain samples.")
        
        if not np.isfinite(self.real).all() or not np.isfinite(self.fake).all():
            raise ValueError("KLD requires finite feature values.")
        
        self.min_val = float(np.min(self.real))
        self.max_val = float(np.max(self.real))
        
        self.num_bins = max(2, int(np.ceil(2*len(self.real)**(1/3))))

        if self.min_val == self.max_val:
            pad = max(abs(self.min_val) * 0.01, 1e-6)
            self.bin_edges = np.linspace(self.min_val - pad, self.max_val + pad, self.num_bins + 1)
        else:
            self.bin_edges = np.linspace(self.min_val, self.max_val, self.num_bins + 1)
        
        self.real_hist = None
        self.fake_hist = None
        self.kld_value = None
        
    def fit(self):
        real_bin_idx = np.clip(np.digitize(self.real, bins=self.bin_edges, right=True) - 1, 0, self.num_bins - 1)
        fake_bin_idx = np.clip(np.digitize(self.fake, bins=self.bin_edges, right=True) - 1, 0, self.num_bins - 1)
        
        real_hist = np.bincount(real_bin_idx, minlength=self.num_bins)
        fake_hist = np.bincount(fake_bin_idx, minlength=self.num_bins)
        
        real_hist = real_hist / real_hist.sum()
        fake_hist = fake_hist / fake_hist.sum()
        
        real_hist = np.where(real_hist == 0, 1e-10, real_hist)
        fake_hist = np.where(fake_hist == 0, 1e-10, fake_hist)
        self.kld_value = float(entropy(real_hist, fake_hist))
        
        self.real_hist = real_hist
        self.fake_hist = fake_hist
        return self.kld_value
    
    def get_kld(self):
        return self.kld_value

