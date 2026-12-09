import numpy as np
from sklearn.metrics import (
    accuracy_score, roc_auc_score, precision_score,
    recall_score, f1_score, log_loss, confusion_matrix,
)

def compute_metrics(y_true, y_pred_labels, y_pred_probs):
    metrics = {}
    metrics['accuracy'] = accuracy_score(y_true, y_pred_labels)
    metrics['precision'] = precision_score(y_true, y_pred_labels, average='macro', zero_division=0)
    metrics['recall'] = recall_score(y_true, y_pred_labels, average='macro', zero_division=0)
    metrics['f1'] = f1_score(y_true, y_pred_labels, average='macro', zero_division=0)
    cm = confusion_matrix(y_true.argmax(axis=1), y_pred_labels.argmax(axis=1))
    metrics['confusion_matrix'] = cm.tolist()
    if y_pred_probs is not None:
        try:
            metrics['roc_auc'] = roc_auc_score(y_true, y_pred_probs, multi_class='ovr')
        except ValueError:
            metrics['roc_auc'] = None
        try:
            metrics['log_loss'] = log_loss(y_true, y_pred_probs)
        except ValueError:
            metrics['log_loss'] = None
    return metrics

def aggregate_metrics(metrics_list):
    keys = metrics_list[0].keys()
    aggregated = {}
    for key in keys:
        values = [res[key] for res in metrics_list if res[key] is not None]

        if not values:
            aggregated[key] = {'mean': None, 'std': None}
        else:
            aggregated[key] = {
                'mean': np.mean(values),
                'std': np.std(values)
            }
    return aggregated
