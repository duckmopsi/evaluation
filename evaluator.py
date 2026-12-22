
import numpy as np

from metrics import TWED_WD, WD
from distribution import NNAD
from classification.experiments import (ClassificationRunner, DataSplits)
from classification.metrics import aggregate_metrics
from physical import PhysEig
from coherence import Coherence

class GestureEvaluator:

    def __init__(self, real_dataset, synthetic_dataset, class_index=0):
        self.class_index = class_index
        self.real = self._group(real_dataset, class_index)
        self.synthetic = self._group(synthetic_dataset, class_index)
        self.real_dataset = real_dataset
        self.synthetic_dataset = synthetic_dataset

        if self.real.keys() != self.synthetic.keys():
            raise ValueError(
                "Real and synthetic datasets must contain "
                "the same classes."
            )

        self.metrics = {
            "twed_wd": self._twed_wd,
            "wd": self._wd,
        }

        self.register_metric("nnad_novelty", lambda real, synthetic: NNAD(synthetic, real).fit())
        self.register_metric("nnad_diversity", lambda real, synthetic: NNAD(synthetic).fit())

    @staticmethod
    def _group(dataset, class_index):
        """Group gestures by class."""
        gestures = dataset.get_gestures()
        labels = dataset.get_class(class_index)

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
    def _wd(real, synthetic):
        return WD(real, synthetic).fit()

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

    def evaluate(self, metric, *, samples_per_class=None, seed=0, seeds=None, mode="raise", max_invalid_fraction=0.05, **kwargs):
        if metric == "physical":
            results = {}

            for label in sorted(self.real):
                real_subset = self.real_dataset.filter_by_class(0, label)
                synth_subset = self.synthetic_dataset.filter_by_class(0, label)

                results[label] = PhysEig.compare(real_subset, synth_subset)

            return results
        
        if metric == "classification":
            if samples_per_class is not None:
                raise ValueError("samples_per_class is not supported for classification.")

            run_seeds = [seed] if seeds is None else list(seeds)

            if not run_seeds:
                raise ValueError("At least one seed required.")

            results = []

            for run_seed in run_seeds:
                result = self.evaluate_classification(seed=run_seed, **kwargs)
                results.append(result['metrics'])

            return {"experiment": result['experiment'], "backbone": result['backbone'], "seeds": run_seeds, "per_seed": dict(zip(run_seeds, results)), "metrics": aggregate_metrics(results)}

        if metric == "coherence":
            if samples_per_class is not None:
                raise ValueError("samples_per_class is not supported for coherence.")

            run_seeds = [seed] if seeds is None else list(seeds)

            if not run_seeds:
                raise ValueError("At least one seed required.")

            results = {
                run_seed: self.evaluate_coherence(seed=run_seed, **kwargs) for run_seed in run_seeds
            }

            per_class = {
                label: aggregate_metrics([results[run_seed][label] for run_seed in run_seeds]) for label in sorted(self.real)
            }

            return {
                "seeds": run_seeds,
                "per_seed": results,
                "metrics": per_class
            }
        
        if metric not in self.metrics:
            raise ValueError(f"Unknown metric: {metric}")

        if samples_per_class is not None and samples_per_class < 1:
            raise ValueError("samples_per_class must be positive.")

        classes = sorted(self.real)

        if not classes:
            raise ValueError("No classes available for evaluation.")

        synthetic_by_class = self.synthetic
        temporal_report = None

        # Timestamp validation is relevant only for TWED-WD.
        if metric == "twed_wd":
            synthetic_by_class, temporal_report = self.check_timestamps(
                mode=mode,
                max_invalid_fraction=max_invalid_fraction,
            )

            if not temporal_report["gate_passed"]:
                return {
                    "per_class": {},
                    "mean_raw": float("inf"),
                    "mean_normalized": float("inf"),
                    "temporal_validity": temporal_report,
                    "samples_per_class": 0,
                }

        # Determine the number of gestures available in every class.
        available = min(
            min(len(self.real[label]), len(synthetic_by_class[label]))
            for label in classes
        )

        if samples_per_class is None:
            n = available
        else:
            n = min(samples_per_class, available)

        if n < 1:
            raise ValueError("No gestures available for evaluation.")

        # For non-temporal metrics, do not silently reduce
        # a requested sample count.
        if metric != "twed_wd" and samples_per_class is not None:
            if available < samples_per_class:
                raise ValueError("Not enough gestures for evaluation.")

        results = {}

        for k, label in enumerate(classes):
            real = self.real[label]
            synthetic = synthetic_by_class[label]

            # Reproducible, independent sampling.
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

            value = self.metrics[metric](
                    selected_real,
                    selected_synth,
                    **kwargs)

            if metric == "wd":
                value, normalized = float(value[0]), float(value[1])
            else:
                value = float(value)

            if not np.isfinite(value):
                raise ValueError(
                    f"Invalid metric value for class {label}."
                )

            entry = {"raw": value}

            if metric == "twed_wd":
                mean_length = self._mean_length(real)
                entry["normalized"] = value / mean_length

            if metric == "wd":
                entry["normalized"] = normalized

            if metric in ("nnad_novelty", "nnad_diversity"):
                entry["normalized"] = value

            if not all(np.isfinite(v) for v in entry.values()):
                raise ValueError(f"Invalid metric value for class {label}.")

            results[label] = entry

        summary = {
            "per_class": results,
            "mean_raw": float(
                np.mean([r["raw"] for r in results.values()])
            ),
            "samples_per_class": n,
        }

        if metric in ("twed_wd", "wd", "nnad_novelty", "nnad_diversity"):
            summary["mean_normalized"] = float(
                np.mean([
                    r["normalized"] for r in results.values()
                ])
            )

        if metric == "twed_wd":
            summary["temporal_validity"] = temporal_report

        return summary

    def evaluate_classification(self, *, real_splits, synthetic_splits, experiment="tstr", backbone="torch", input_mode="trajectories", sample_unit="gesture", model_kwargs=None, seed=42, ratio=None):
        if experiment not in ("trtr", "trts", "tstr", "dau"):
            raise ValueError(f"Unknown experiment: {experiment}")

        model_kwargs = dict(model_kwargs or {})
        model_kwargs["class_index"] = self.class_index

        runner = ClassificationRunner(real=real_splits, synth=synthetic_splits, backbone=backbone, input_mode=input_mode, sample_unit=sample_unit, model_kwargs=model_kwargs)

        if experiment == "dau":
            if ratio is None:
                raise ValueError("DAU requires a ratio.")

            metrics = runner.dau(ratio=ratio, seed=seed)

        else:
            metrics = getattr(runner, experiment)(seed=seed)

        return {"experiment": experiment, "backbone": backbone, "metrics": metrics}

    def evaluate_coherence(self, *, real_splits, synthetic_splits, seed=0, model_kwargs=None):
        real_splits = DataSplits(*real_splits)
        synthetic_splits = DataSplits(*synthetic_splits)
        
        results = {}

        for label in sorted(self.real):
            real_train = real_splits.train.filter_by_class(self.class_index, label)
            real_valid = real_splits.valid.filter_by_class(self.class_index, label)
            real_test = real_splits.test.filter_by_class(self.class_index, label)
            synth_test = synthetic_splits.test.filter_by_class(self.class_index, label)

            model = Coherence(seed=seed, **(model_kwargs or {}))
            model.fit(real_train=real_train, real_valid=real_valid)

            results[label] = model.evaluate(real_test=real_test, synth_test=synth_test)

        return results

    @staticmethod
    def _valid_timestamps(gesture):
        if isinstance(gesture, np.ndarray) and gesture.ndim == 2:
            strokes = [gesture]
        else:
            strokes = gesture

        if len(strokes) == 0:
            return False

        prev_end = None

        for stroke in strokes:
            stroke = np.asarray(stroke)

            if stroke.ndim != 2 or stroke.shape[1] != 3 or len(stroke) < 2:
                return False

            if not np.isfinite(stroke).all():
                return False

            times = stroke[:, 2]

            if np.any(np.diff(times) <= 0):
                return False

            if prev_end is not None and times[0] < prev_end:
                return False

            prev_end = times[-1]

        return True


    def check_timestamps(self, mode="raise", max_invalid_fraction=0.05):
        if mode not in ("raise", "run"):
            raise ValueError(f"Unknown timestamp validation mode: {mode}")

        if not 0 <= max_invalid_fraction <= 1:
            raise ValueError("max_invalid_fraction must be between 0 and 1.")

        valid_synthetic = {}
        per_class = {}

        total = 0
        invalid_total = 0

        for label, gestures in self.synthetic.items():
            valid = [g for g in gestures if self._valid_timestamps(g)]

            invalid = len(gestures) - len(valid)
            fraction = invalid / len(gestures)

            total += len(gestures)
            invalid_total += invalid

            valid_synthetic[label] = valid

            per_class[str(label)] = {
                "total": len(gestures),
                "valid": len(valid),
                "invalid": invalid,
                "invalid_fraction": fraction,
            }

            if mode == "raise" and invalid:
                raise ValueError(
                    f"Class {label}: {invalid}/{len(gestures)} "
                    "gestures have invalid timestamps."
                )

        invalid_fraction = invalid_total / total
        max_class_fraction = max(
            entry["invalid_fraction"] for entry in per_class.values()
        )

        gate_passed = (
            invalid_fraction <= max_invalid_fraction
            and max_class_fraction <= max_invalid_fraction
            and all(len(v) > 0 for v in valid_synthetic.values())
        )

        report = {
            "total": total,
            "invalid": invalid_total,
            "invalid_fraction": invalid_fraction,
            "max_class_invalid_fraction": max_class_fraction,
            "threshold": max_invalid_fraction,
            "gate_passed": gate_passed,
            "per_class": per_class,
        }

        return valid_synthetic, report
