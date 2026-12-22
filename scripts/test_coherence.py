import numpy as np
import torch

from dataset_loader.dataset import Dataset
from evaluator import GestureEvaluator


def make_dataset(seed, samples_per_class=40, mode="clean"):
    rng = np.random.default_rng(seed)

    t = np.linspace(0, 1, 64)

    gestures = []
    classes = []

    for label in (0, 1):
        for i in range(samples_per_class):

            phase = rng.uniform(-0.2, 0.2)

            x = 0.8 * (2 * t - 1)

            y = 0.6 * np.sin(
                2 * np.pi * t + phase
            )

            if label == 1:
                y = -y

            xy = np.stack([x, y], axis=1)

            xy += rng.normal(0, 0.01, xy.shape)

            if mode == "noisy":
                xy += rng.normal(0, 0.2, xy.shape)

            elif mode == "shuffled":
                xy = xy[rng.permutation(len(xy))]

            xy = np.clip(xy, -1, 1)

            gestures.append([xy])

            # Participant at index 0,
            # gesture class at index 1.
            classes.append([i % 5, label])

    return Dataset(
        gestures=gestures,
        classes=classes,
        has_timestamps=False,
        representation="position",
        interpolated=True,
        pos_normalized=True,
        dt=0.02,
    )


def main():

    torch.set_num_threads(1)

    real = make_dataset(seed=10)

    real_splits = real.split(
        ratios=(0.6, 0.2, 0.2),
        seed=42,
        mode="participant_dependent",
    )

    results = {}

    for mode in ("clean", "noisy", "shuffled"):

        synthetic = make_dataset(
            seed=20,
            mode=mode,
        )

        synthetic_splits = synthetic.split(
            ratios=(0.6, 0.2, 0.2),
            seed=42,
            mode="participant_dependent",
        )

        evaluator = GestureEvaluator(
            real,
            synthetic,
            class_index=1,
        )

        result = evaluator.evaluate(
            metric="coherence",
            real_splits=real_splits,
            synthetic_splits=synthetic_splits,
            seeds=[0, 1],
            model_kwargs={
                "input_length": 16,
                "output_length": 8,
                "epochs": 20,
                "batch_size": 64,
                "learning_rate": 1e-3,
            },
        )

        assert result["seeds"] == [0, 1]
        assert set(result["metrics"]) == {0, 1}

        results[mode] = result["metrics"]

        print(f"\n{mode.upper()}")

        for label, metrics in result["metrics"].items():

            print(
                f"Class {label}: "
                f"real MSE = "
                f"{metrics['real_mse']['mean']:.6f}, "
                f"synthetic MSE = "
                f"{metrics['synthetic_mse']['mean']:.6f}, "
                f"difference = "
                f"{metrics['mse_difference']['mean']:.6f}"
            )

    for label in (0, 1):

        clean = results["clean"][label]
        noisy = results["noisy"][label]
        shuffled = results["shuffled"][label]

        clean_mse = clean["synthetic_mse"]["mean"]
        noisy_mse = noisy["synthetic_mse"]["mean"]
        shuffled_mse = shuffled["synthetic_mse"]["mean"]

        assert np.isfinite(clean_mse)
        assert np.isfinite(noisy_mse)
        assert np.isfinite(shuffled_mse)

        assert clean_mse < noisy_mse
        assert clean_mse < shuffled_mse

        assert noisy["mse_difference"]["mean"] > 0
        assert shuffled["mse_difference"]["mean"] > 0

    print("\nCoherence sanity check passed.")


if __name__ == "__main__":
    main()