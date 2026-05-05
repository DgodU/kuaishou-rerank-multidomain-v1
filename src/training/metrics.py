from typing import Dict

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def group_auc(y_true, y_score, group_ids) -> float:
    group_truth = {}
    group_score = {}
    for truth, score, group_id in zip(y_true, y_score, group_ids):
        group_truth.setdefault(group_id, []).append(truth)
        group_score.setdefault(group_id, []).append(score)
    total_auc = 0.0
    total_impressions = 0
    for group_id in group_truth:
        truths = np.asarray(group_truth[group_id])
        scores = np.asarray(group_score[group_id])
        if truths.min() == truths.max():
            continue
        auc = roc_auc_score(truths, scores)
        total_auc += auc * len(truths)
        total_impressions += len(truths)
    if total_impressions == 0:
        return 0.0
    return total_auc / total_impressions


def evaluate_binary_classification(y_true, y_prob, group_ids) -> Dict[str, float]:
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "gauc": float(group_auc(y_true, y_prob, group_ids)),
        "logloss": float(log_loss(y_true, y_prob, labels=[0, 1])),
    }
