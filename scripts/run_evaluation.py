import argparse
import json
from pathlib import Path

import numpy as np

from dataset_loader.dataset import Dataset
from evaluator import GestureEvaluator


def load_config(path):
    with open(path, "r") as f:
        return json.load(f)


def load_dataset(config):
    dataset = Dataset.from_json(
        config["path"],
        **config.get("loader_kwargs", {}),
    )

    filters = config.get("filters", {})

    if filters:
        class_filters = {
            int(k): v for k, v in filters.get("class_filters", {}).items()
        }

        dataset = dataset.filter(class_filters)

        strategy = filters.get("timestamp_conflict_strategy")

        if strategy is not None:
            dataset, _ = dataset.clean_timestamps(on_conflict=strategy, warn=False, return_report=True)

        dataset = dataset.filter_by_size(min_size=filters.get("min_size"), max_size=filters.get("max_size"), max_time=filters.get("max_time"))

    return dataset


def load_real_splits(real, config):
    if "paths" in config:
        return tuple(Dataset.from_json(config["paths"][name], timestamp_cleanup=None) for name in ("train", "valid", "test"))

    return real.split(**config)

def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    raise TypeError(
        f"Cannot serialize {type(value)}."
    )


def save_results(results, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = path.with_suffix(path.suffix + ".tmp")

    with open(temp_path, "w") as f:
        json.dump(
            results,
            f,
            indent=4,
            default=json_default,
        )

    temp_path.replace(path)

def preprocess(dataset, config):
    config = dict(config)

    pos_bounds = config.pop("pos_bounds", None)
    time_bounds = config.pop("time_bounds", None)
    mode = config.pop("mode", None)

    if pos_bounds is not None:
        dataset = dataset.normalize_gestures(
            *pos_bounds
        )

    if mode == "interpolate":
        dataset = dataset.interpolate_gestures(
            dt=config.pop("dt")
        )

    elif mode == "resample":
        dataset = dataset.resample_gestures(
            num_points=config.pop("num_points")
        )

    elif mode is not None:
        raise ValueError(
            f"Unknown preprocessing mode: {mode}"
        )

    if time_bounds is not None:
        dataset = dataset.normalize_timestamps(
            *time_bounds
        )

    if config:
        raise ValueError(
            f"Unknown preprocessing parameters: {list(config)}"
        )

    return dataset


def preprocess_splits(splits, config):
    return tuple(
        preprocess(dataset, config)
        for dataset in splits
    )

def run_classification(
    evaluator,
    real_splits,
    synthetic_splits,
    config,
):
    results = {}

    kwargs = config.get("kwargs", {})

    for experiment in config["experiments"]:

        print(
            f"  Running {experiment.upper()}",
            flush=True,
        )

        if experiment == "dau":
            results["dau"] = {}

            for ratio in config["dau_ratios"]:

                print(
                    f"    Ratio: {ratio}",
                    flush=True,
                )

                results["dau"][str(ratio)] = (
                    evaluator.evaluate(
                        metric="classification",
                        experiment="dau",
                        ratio=ratio,
                        real_splits=real_splits,
                        synthetic_splits=synthetic_splits,
                        **kwargs,
                    )
                )

        else:
            results[experiment] = evaluator.evaluate(
                metric="classification",
                experiment=experiment,
                real_splits=real_splits,
                synthetic_splits=synthetic_splits,
                **kwargs,
            )

    return results


def run_evaluation(config):

    print("Loading datasets...", flush=True)

    real = load_dataset(config["real"])
    synthetic = load_dataset(config["synthetic"])

    real_class_index = config.get("real_class_index", 0)
    synthetic_class_index = config.get("synthetic_class_index", 0)

    print(f"Real gestures: {len(real)}")
    print(f"Synthetic gestures: {len(synthetic)}")

    enabled_metrics = {
        metric: metric_config
        for metric, metric_config
        in config["metrics"].items()
        if metric_config.get("enabled", True)
    }

    requires_synthetic_splits = any(
        metric in enabled_metrics
        for metric in ("classification", "coherence")
    )

    real_splits = load_real_splits(real, config["real_split"])
    
    synthetic_splits = None

    if requires_synthetic_splits:

        synthetic_splits = synthetic.split(
            **config["synthetic_split"]
        )

    real = real.filter(keep_condition_indices=[real_class_index])

    synthetic = synthetic.filter(keep_condition_indices=[synthetic_class_index])

    real_splits = tuple(ds.filter(keep_condition_indices=[real_class_index]) for ds in real_splits)

    if synthetic_splits is not None:
        synthetic_splits = tuple(ds.filter(keep_condition_indices=[synthetic_class_index]) for ds in synthetic_splits)

    class_index = 0

    real_references = {
        "all": real,
        "train": real_splits[0],
        "valid": real_splits[1],
        "test": real_splits[2]
    }

    print("\nReal splits:")

    for name in ("train", "valid", "test"):
        print(f"    {name}: {len(real_references[name])}")

    if synthetic_splits is not None:
        print("\nSynthetic splits:")

        for name, ds in zip(("train", "valid", "test"), synthetic_splits):
            print(f"    {name}: {len(ds)}")

    results = {
        "config": config,
        "dataset_sizes": {
            "real": len(real),
            "synthetic": len(synthetic),
        },
        "split_sizes": {
            "real": {
                name: len(ds) for name, ds in zip(("train", "valid", "test"), real_splits)
            },
            "synthetic": {
                name: len(ds) for name, ds in zip(("train", "valid", "test"), synthetic_splits)
            } if synthetic_splits is not None else None
        },
        "metrics": {},
    }

    output_path = config["output_path"]

    for metric, metric_config in enabled_metrics.items():

        print(
            f"\nEvaluating {metric}...",
            flush=True,
        )

        preprocessing = metric_config.get(
            "preprocessing", {}
        )

        kwargs = metric_config.get("kwargs", {})

        reference = metric_config.get("real_reference", "all")

        if reference not in real_references:
            raise ValueError(f"Unknown real references: {reference}")

        if metric in ("classification", "coherence") and reference != "all":
            raise ValueError(f"{metric} requires all real splits.")

        print(f"   Real reference: {reference}", flush=True)

        processed_real = preprocess(real_references[reference], preprocessing)

        processed_synthetic = preprocess(synthetic, preprocessing)

        evaluator = GestureEvaluator(
            processed_real,
            processed_synthetic,
            class_index=class_index,
        )

        if metric in ("classification", "coherence"):

            processed_real_splits = preprocess_splits(
                real_splits,
                preprocessing,
            )

            processed_synthetic_splits = preprocess_splits(
                synthetic_splits,
                preprocessing,
            )

            if metric == "classification":

                result = run_classification(
                    evaluator,
                    processed_real_splits,
                    processed_synthetic_splits,
                    metric_config,
                )

            else:

                result = evaluator.evaluate(
                    metric=metric,
                    real_splits=processed_real_splits,
                    synthetic_splits=processed_synthetic_splits,
                    **kwargs,
                )

        else:

            result = evaluator.evaluate(
                metric=metric,
                **kwargs,
            )

        results["metrics"][metric] = result

        save_results(results, output_path)

        print(
            f"Finished {metric}.",
            flush=True,
        )

    save_results(results, output_path)

    print(
        f"\nResults saved to {output_path}",
        flush=True,
    )

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    config = load_config(args.config)

    run_evaluation(config)


if __name__ == "__main__":
    main()