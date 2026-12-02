
import numpy as np

from .metrics import TWED_WD


class GestureEvaluator:

    def __init__(self, real_dataset, synthetic_dataset):
        self.real = self._group(real_dataset)
        self.synthetic = self._group(synthetic_dataset)

        if self.real.keys() != self.synthetic.keys():
            raise ValueError(
                "Real and synthetic datasets must contain "
                "the same classes."
            )

        self.metrics = {
            "twed_wd": self._twed_wd,
        }

    @staticmethod
    def _group(dataset):
        """Group gestures by class."""
        gestures = dataset.get_gestures()
        labels = dataset.get_labels()

        if len(gestures) != len(labels):
            raise ValueError("Gestures and labels must match.")

        grouped = {}

        for gesture, label in zip(gestures, labels):
            label = int(label)
            grouped.setdefault(label, []).append(gesture)

        return grouped

    @staticmethod
    def _twed_wd(real, synthetic, nu, lmbda):
        return TWED_WD(
            real, synthetic, nu, lmbda
        ).fit()

    @staticmethod
    def _mean_length(gestures):
        """Mean number of samples in a gesture set."""

        def length(g):
            if isinstance(g, np.ndarray) and g.ndim == 2:
                return len(g)
            return sum(len(stroke) for stroke in g)

        return float(np.mean([length(g) for g in gestures]))

    def register_metric(self, name, function):
        """Register an additional evaluation metric."""
        self.metrics[name] = function

    def evaluate(
        self,
        metric,
        samples_per_class,
        seed=42,
        **kwargs,
    ):
        if metric not in self.metrics:
            raise ValueError(f"Unknown metric: {metric}")

        if samples_per_class < 1:
            raise ValueError("samples_per_class must be positive.")

        results = {}
        classes = sorted(self.real)

        for k, label in enumerate(classes):
            real = self.real[label]
            synthetic = self.synthetic[label]

            n = samples_per_class

            if len(real) < n or len(synthetic) < n:
                raise ValueError(
                    f"Not enough gestures for class {label}."
                )

            # Reproducible, independent sampling
            rng_real = np.random.default_rng(
                np.random.SeedSequence([seed, k, 0])
            )
            rng_synth = np.random.default_rng(
                np.random.SeedSequence([seed, k, 1])
            )

            idx_real = rng_real.choice(
                len(real), n, replace=False
            )
            idx_synth = rng_synth.choice(
                len(synthetic), n, replace=False
            )

            selected_real = [real[i] for i in idx_real]
            selected_synth = [synthetic[i] for i in idx_synth]

            # Compute metric
            value = float(
                self.metrics[metric](
                    selected_real, selected_synth, **kwargs
                )
            )

            if not np.isfinite(value):
                raise ValueError(
                    f"Invalid metric value for class {label}."
                )

            entry = {"raw": value}

            # TWED-WD normalization
            if metric == "twed_wd":
                mean_length = self._mean_length(real)
                entry["normalized"] = value / mean_length

            results[label] = entry

        summary = {
            "per_class": results,
            "mean_raw": float(
                np.mean([r["raw"] for r in results.values()])
            ),
        }

        if metric == "twed_wd":
            summary["mean_normalized"] = float(
                np.mean([
                    r["normalized"] for r in results.values()
                ])
            )

        return summary
