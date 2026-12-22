import csv
import json
from pathlib import Path
from distribution import KLD

import numpy as np


class PhysEig:
    """Presentation layer for Dataset.extract_features()."""

    def __init__(self, dataset):
        if not callable(getattr(dataset, "extract_features", None)):
            raise TypeError("Expected a Dataset exposing extract_features().")
        self.dataset = dataset
        self.features = None

    def fit(self):
        self.features = self.dataset.extract_features(mode="legacy")
        return self

    def _require_fit(self):
        if self.features is None:
            raise RuntimeError("Call fit() before retrieving physical features.")

    def get_data(self):
        self._require_fit()
        return self.features

    @staticmethod
    def compare(real_dataset, synth_dataset):
        real = PhysEig(real_dataset).fit()
        synthetic = PhysEig(synth_dataset).fit()

        real_features = real.get_data()
        synth_features = synthetic.get_data()

        real_stats = real.get_statistics()
        synth_stats = synthetic.get_statistics()

        results = {}

        for level in ("gesture_features", "stroke_features"):
            results[level] = {}

            for key in real_stats[level]:
                real_values = np.asarray([row.get(key, np.nan) for row in real_features[level]], dtype=float)

                synthetic_values = np.asarray([row.get(key, np.nan) for row in synth_features[level]], dtype=float)

                real_values = real_values[np.isfinite(real_values)]
                synthetic_values = synthetic_values[np.isfinite(synthetic_values)]

                if not len(real_values) or not len(synthetic_values):
                    kld = None
                else:
                    kld = KLD(real_values, synthetic_values).fit()

                results[level][key] = {
                    "real": real_stats[level][key],
                    "synthetic": synth_stats[level].get(key),
                    "kld": kld
                }

        return results

    def get_statistics(self):
        """Seven descriptive statistics for each finite numeric feature.

        Gesture-level and stroke-level metrics are deliberately kept separate.
        Identifiers are excluded from the statistics.
        """
        self._require_fit()
        result = {}
        for level in ("gesture_features", "stroke_features"):
            rows = self.features[level]
            keys = sorted(set().union(*(row.keys() for row in rows))) if rows else []
            stats = {}
            for key in keys:
                if key in ("gesture_idx", "stroke_idx"):
                    continue
                values = np.asarray(
                    [row.get(key, np.nan) for row in rows], dtype=float
                )
                values = values[np.isfinite(values)]
                if not len(values):
                    stats[key] = None
                    continue
                stats[key] = {
                    "n": int(len(values)),
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values)),
                    "min": float(np.min(values)),
                    "25%": float(np.percentile(values, 25)),
                    "median": float(np.median(values)),
                    "75%": float(np.percentile(values, 75)),
                    "max": float(np.max(values)),
                }
            result[level] = stats
        return result

    def save_to_csv(self, filename="gestures_data.csv"):
        """Export one row per valid stroke, joined with its gesture features.

        For one-stroke gestures the CSV has one row per gesture, as in the
        benchmark. For multi-stroke gestures, gesture features are repeated.
        """
        self._require_fit()
        gesture_rows = {
            int(row["gesture_idx"]): row
            for row in self.features["gesture_features"]
        }
        labels = getattr(self.dataset, "classes", None)
        rows = []
        for stroke in self.features["stroke_features"]:
            index = int(stroke["gesture_idx"])
            row = {**gesture_rows[index], **stroke}
            if labels is not None:
                label = np.asarray(labels[index]).reshape(-1)
                if len(label) == 1:
                    row["Class"] = label[0].item() if hasattr(label[0], "item") else label[0]
            rows.append(row)
        path = Path(filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not rows:
            raise ValueError("No valid stroke features to export.")
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)

    def save_means_to_json(self, key, path="result.json"):
        self._require_fit()
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        data[key] = self.get_statistics()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def plot_boxplots(self, features=None, level="stroke_features"):
        """Optional visualization; never triggered by get_statistics()."""
        import matplotlib.pyplot as plt

        self._require_fit()
        rows = self.features[level]
        if not rows:
            raise ValueError(f"No values for {level}.")
        if features is None:
            features = [k for k in rows[0] if k not in ("gesture_idx", "stroke_idx")]
        data = []
        selected = []
        for key in features:
            values = np.asarray([row.get(key, np.nan) for row in rows], dtype=float)
            values = values[np.isfinite(values)]
            if len(values):
                selected.append(key)
                data.append(values)
        if not data:
            raise ValueError("No finite values for the requested features.")
        fig, ax = plt.subplots(figsize=(max(8, len(data) * 0.8), 5))
        ax.boxplot(data, tick_labels=selected, showmeans=True)
        ax.tick_params(axis="x", labelrotation=90)
        fig.tight_layout()
        return fig
