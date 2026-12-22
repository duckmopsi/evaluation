import numpy as np

from dataset_loader.dataset import Dataset
from evaluator import GestureEvaluator


def make_dataset(seed, samples_per_class=40):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, 64)

    gestures = []
    classes = []

    for label in (0, 1):
        for _ in range(samples_per_class):
            x = t + rng.normal(0, 0.02, len(t))
            y = (
                np.sin(2 * np.pi * t)
                + label * 0.5
                + rng.normal(0, 0.02, len(t))
            )

            stroke = np.stack([x, y, t], axis=1)

            gestures.append([stroke])
            classes.append([label])

    return Dataset(
        gestures=gestures,
        classes=classes,
        has_timestamps=True,
        representation="position",
    )


# Two independent example datasets.
real = make_dataset(seed=10)
synthetic = make_dataset(seed=20)

real_splits = real.split(
    ratios=(0.6, 0.2, 0.2),
    seed=42,
    mode="participant_dependent",
)

synthetic_splits = synthetic.split(
    ratios=(0.6, 0.2, 0.2),
    seed=42,
    mode="participant_dependent",
)

evaluator = GestureEvaluator(real, synthetic)

config = {
    "backbone": "torch",
    "input_mode": "trajectories",
    "real_splits": real_splits,
    "synthetic_splits": synthetic_splits,
    "model_kwargs": {
        "num_layers": 2,
        "receptive_field": 3,
        "hidden_size": 16,
        "epochs": 30,
        "batch_size": 16,
        "patience": 2,
    },
}

# Test 1: classification on real training/test data.
trtr = evaluator.evaluate(
    metric="classification",
    experiment="trtr",
    seeds=[0, 1],
    **config,
)

print("TRTR:", trtr)

# Test 2: training on synthetic, testing on real.
tstr = evaluator.evaluate(
    metric="classification",
    experiment="tstr",
    seeds=[0, 1],
    **config,
)

print("TSTR:", tstr)

# Basic assertions.
for result in (trtr, tstr):
    assert result["seeds"] == [0, 1]

    accuracy = result["metrics"]["accuracy"]

    assert 0 <= accuracy["mean"] <= 1
    assert accuracy["std"] >= 0

print("Classification smoke test passed.")

physical = evaluator.evaluate(metric="physical")

print(physical.keys())

for label, result in physical.items():
    assert "gesture_features" in result
    assert "stroke_features" in result
    assert "l" in result["gesture_features"]
    assert "kld" in result["gesture_features"]["l"]

print("Physical properties test passed.")