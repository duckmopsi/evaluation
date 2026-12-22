
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    balanced_accuracy_score
)


def _to_labels(values):
    values = np.asarray(values)

    if values.ndim == 1:
        return values

    if values.ndim == 2 and values.shape[1] == 1:
        return values[:, 0]

    if values.ndim == 2 and values.shape[1] > 1:
        return values.argmax(axis=1)

    raise ValueError(
        "Labels must be class indices or one-hot encoded."
    )


def compute_metrics(y_true, y_pred_labels, y_pred_probs=None, *, classes=None):
    """Compute classification metrics for binary or multiclass tasks."""

    true_input = np.asarray(y_true)
    pred_input = np.asarray(y_pred_labels)

    true = _to_labels(true_input)
    pred = _to_labels(pred_input)

    if len(true) != len(pred):
        raise ValueError("True and predicted labels differ in length.")

    if classes is None:
        widths = [x.shape[1] for x in (true_input, pred_input) if x.ndim == 2 and x.shape[1] > 1]

        if widths:
            if len(set(widths)) != 1:
                raise ValueError("One-hot dimensions differ.")
            classes = np.arange(widths[0])
        else:
            classes = np.unique(np.concatenate((true, pred)))

    classes = np.asarray(classes)

    if classes.ndim != 1 or len(classes) < 2:
        raise ValueError("At least two classes are required.")

    if len(np.unique(classes)) != len(classes):
        raise ValueError("Class labels must be unique.")

    result = {
        "accuracy": float(accuracy_score(true, pred)),
        "precision": float(precision_score(
            true, pred, labels=classes,
            average="macro", zero_division=0,
        )),
        "recall": float(recall_score(
            true, pred, labels=classes,
            average="macro", zero_division=0,
        )),
        "f1": float(f1_score(
            true, pred, labels=classes,
            average="macro", zero_division=0,
        )),
        "confusion_matrix": confusion_matrix(
            true, pred, labels=classes,
        ).tolist(),
        "balanced_accuracy": float(balanced_accuracy_score(true, pred))
    }

    if y_pred_probs is not None:
        probs = np.asarray(y_pred_probs, dtype=float)
        probs /= probs.sum(axis=1, keepdims=True)

        # Binary classifiers may return P(class 1) only.
        if len(classes) == 2 and (
            probs.ndim == 1
            or (probs.ndim == 2 and probs.shape[1] == 1)
        ):
            positive = probs.reshape(-1)
            probs = np.column_stack((1 - positive, positive))

        if probs.shape != (len(true), len(classes)):
            raise ValueError(
                f"Expected probability shape "
                f"{(len(true), len(classes))}, got {probs.shape}."
            )

        if not np.all(np.isfinite(probs)):
            raise ValueError("Probabilities must be finite.")

        if np.any(probs < 0) or np.any(probs > 1):
            raise ValueError("Probabilities must lie in [0, 1].")

        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("Class probabilities must sum to 1.")

        try:
            if len(classes) == 2:
                auc = roc_auc_score(true, probs[:, 1])
            else:
                auc = roc_auc_score(
                    true, probs,
                    labels=classes, multi_class="ovr",
                )
            result["roc_auc"] = float(auc)
        except ValueError:
            result["roc_auc"] = None

        try:
            result["log_loss"] = float(
                log_loss(true, probs, labels=classes)
            )
        except ValueError:
            result["log_loss"] = None

    return result


def aggregate_metrics(metrics_list):
    """Aggregate metrics across independent repetitions."""

    if not metrics_list:
        raise ValueError("metrics_list must not be empty.")

    keys = set(metrics_list[0])

    if any(set(result) != keys for result in metrics_list):
        raise ValueError(
            "All repetitions must contain the same metric keys."
        )

    aggregated = {}

    for key in metrics_list[0]:
        values = [
            np.asarray(result[key], dtype=float)
            for result in metrics_list
            if result[key] is not None
        ]

        if not values:
            aggregated[key] = {"mean": None, "std": None}
            continue

        if len({value.shape for value in values}) != 1:
            raise ValueError(
                f"Inconsistent shapes for metric '{key}'."
            )

        values = np.stack(values)

        mean = np.mean(values, axis=0)
        std = np.std(values, axis=0)

        aggregated[key] = {
            "mean": mean.tolist(),
            "std": std.tolist(),
        }

    return aggregated
