import torch
import torch.nn.functional as F
import numpy as np

def calculate_ood_scores(logits, temperature=1.0):

    logits = logits / temperature

    probabilities = F.softmax(logits, dim=1)

    msp = probabilities.max(dim=1).values

    entropy = -torch.sum(
        probabilities * F.log_softmax(logits, dim=1),
        dim=1
    )

    return {
        "msp": (1 - msp).numpy(),
        "entropy": entropy.numpy()
    }

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve
)

def calculate_ood_metrics(id_scores, ood_scores):

    labels = np.concatenate([
        np.zeros(len(id_scores)),
        np.ones(len(ood_scores))
    ])

    scores = np.concatenate([
        id_scores,
        ood_scores
    ])

    auroc = roc_auc_score(labels, scores)

    aupr = average_precision_score(labels, scores)

    fpr, tpr, thresholds = roc_curve(
        labels, scores
    )

    fpr95 = fpr[tpr >= 0.95].min()

    return {
        "auroc": float(auroc),
        "aupr_out": float(aupr),
        "fpr95": float(fpr95),
        "mean_id_score": float(id_scores.mean()),
        "mean_ood_score": float(ood_scores.mean())
    }
