import numpy as np

from dataset_loader.dataset import Dataset
from dataclasses import dataclass
_STROKE_KEYS = ("S_x", "S_y", "E_x", "E_y", "mrl", *(f"{name}_{stat}" for name in ("v_x", "v_y", "a_x", "a_y", "alpha_x", "alpha_y") for stat in ("mean", "std", "min", "25", "median", "75", "max")))


def augment_training_data(real_train, synthetic_train, ratio, seed, class_index=0):
    if not 0 <= ratio <= 1:
        raise ValueError("ratio must be between 0 and 1.")

    if (real_train.get_config() != synthetic_train.get_config() or real_train.has_timestamps != synthetic_train.has_timestamps or real_train.class_dims != synthetic_train.class_dims or real_train.condition_types != synthetic_train.condition_types):
        raise ValueError("Real and synthetic datasets must have compatible configurations.")

    rng = np.random.default_rng(seed)

    real_labels = real_train.get_class(class_index)
    synth_labels = synthetic_train.get_class(class_index)

    selected_indices = []

    for label in np.unique(real_labels):
        n_real = np.sum(real_labels == label)
        n_synthetic = int(round(ratio * n_real))

        candidates = np.flatnonzero(synth_labels == label)

        if n_synthetic > len(candidates):
            raise ValueError(f"Not enough synthetic samples for class {label}.")

        selected_indices.extend(rng.choice(candidates, size=n_synthetic, replace=False))

    gestures = (list(real_train.get_gestures()) + [synthetic_train.get_gestures()[i] for i in selected_indices])

    classes = np.concatenate([real_train.classes, synthetic_train.classes[selected_indices],], axis=0)

    # Shuffle gestures and labels together.
    indices = rng.permutation(len(gestures))

    gestures = [gestures[i] for i in indices]
    classes = classes[indices]

    return Dataset(
        gestures=gestures,
        classes=classes,
        has_timestamps=real_train.has_timestamps,
        class_dims=real_train.class_dims,
        condition_types=real_train.condition_types,
        **real_train.get_config(),
    )

def _strokes(gesture):
    if isinstance(gesture, np.ndarray) and gesture.ndim==2:
        return [gesture]

    return [np.asarray(stroke) for stroke in gesture]

@dataclass
class PreparedSamples:
    features: np.ndarray | None
    trajectories: list | None
    labels: np.ndarray
    groups: np.ndarray
    stroke_mask: np.ndarray | None = None

class ClassificationDataAdapter:
    def __init__(self, sample_unit="gesture", input_mode="features", class_index=0, max_strokes=None):
        if sample_unit not in ("gesture", "stroke"):
            raise ValueError("Invalid sample unit.")

        if input_mode not in ("features", "trajectories", "both"):
            raise ValueError("Invalid input_mode.")

        if max_strokes is not None and max_strokes < 1:
            raise ValueError("max_strokes must be positive")

        self.sample_unit = sample_unit
        self.input_mode = input_mode
        self.class_index = class_index

        self.requested_max_strokes = max_strokes
        self.max_strokes = None
        self.fitted = False

    def fit(self, train):
        gestures = train.get_gestures()

        if len(gestures) == 0:
            raise ValueError("Empty training dataset.")

        if self.sample_unit == "gesture" and self.input_mode != "trajectories":
            max_train = max(len(_strokes(g)) for g in gestures)

            self.max_strokes = self.requested_max_strokes or max_train

            if max_train > self.max_strokes:
                raise ValueError("max_strokes too small")

        self.fitted = True
        return self

    def transform(self, dataset, feature_dataset=None):
        if not self.fitted:
            raise RuntimeError("Call fit() first.")

        use_features = self.input_mode in ("features", "both")
        use_trajectories = self.input_mode in ("trajectories", "both")

        gestures = dataset.get_gestures()
        labels = np.asarray(dataset.get_class(self.class_index))

        if len(gestures) == 0 or len(gestures) != len(labels):
            raise ValueError("Invalid dataset.")

        source = feature_dataset if feature_dataset is not None else dataset

        if use_features:
            if (len(source.get_gestures()) != len(gestures) or not np.array_equal(source.get_class(self.class_index), labels)):
                raise ValueError("Feature and trajectory datasets differ.")

            for original, processed in zip(source.get_gestures(), gestures):
                if len(_strokes(original)) != len(_strokes(processed)):
                    raise ValueError("Stroke counts do not match.")

            extracted = source.extract_features(mode="legacy")

            stroke_lookup = {(int(f["gesture_idx"]), int(f["stroke_idx"])): f for f in extracted["stroke_features"]}

        else:
            extracted = None
            stroke_lookup = {}

        feature_rows = []
        trajectory_rows = []
        stroke_masks = []
        y = []
        groups = []

        for gesture_idx, gesture in enumerate(gestures):
            strokes = _strokes(gesture)

            if not strokes:
                raise ValueError("Gesture contains no strokes")

            if self.sample_unit == "gesture":

                if use_features:
                    if len(strokes) > self.max_strokes:
                        raise ValueError("Gesture exceeds configured max_strokes.")

                    gf = extracted["gesture_features"][gesture_idx]

                    row = [gf["l"], gf["t"], gf["A"]]

                    mask = (np.arange(self.max_strokes) < len(strokes))

                    for stroke_idx in range(self.max_strokes):
                        if stroke_idx < len(strokes):
                            sf = stroke_lookup.get((gesture_idx, stroke_idx))

                            if sf is None:
                                raise ValueError("Missing features for existing stroke.")

                            row.extend(sf[key] for key in _STROKE_KEYS)

                        else:
                            row.extend([0.0] * len(_STROKE_KEYS))

                    row.extend(mask.astype(float))

                    feature_rows.append(row)
                    stroke_masks.append(mask)

                if use_trajectories:
                    trajectory_rows.append(strokes)

                y.append(labels[gesture_idx])
                groups.append(gesture_idx)

            else:
                for stroke_idx, stroke in enumerate(strokes):
                    if use_features:
                        sf = stroke_lookup.get((gesture_idx, stroke_idx))

                        if sf is None:
                            raise ValueError("Missing features for existing stroke.")

                        feature_rows.append([sf[key] for key in _STROKE_KEYS])

                    if use_trajectories:
                        trajectory_rows.append(stroke)

                    y.append(labels[gesture_idx])
                    groups.append(gesture_idx)

        X_features = (np.asarray(feature_rows, dtype=float) if use_features else None)

        if X_features is not None and not np.isfinite(X_features).all():
            raise ValueError("Non-finite extracted features.")

        return PreparedSamples(features=X_features, trajectories=(trajectory_rows if use_trajectories else None), labels=np.asarray(y), groups=np.asarray(groups, dtype=int), stroke_mask=(np.asarray(stroke_masks, dtype=bool) if stroke_masks else None))

    def fit_transform(self, train, feature_dataset=None):
        self.fit(train)
        return self.transform(train, feature_dataset=feature_dataset)