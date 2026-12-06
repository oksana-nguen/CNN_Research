import torch
import torch.nn.functional as F

def calculate_uncertainty(logits, labels):

    probabilities = F.softmax(logits, dim=1)

    msp, predictions = probabilities.max(dim=1)

    entropy = -torch.sum(
        probabilities * F.log_softmax(logits, dim=1),
        dim=1
    )

    correct = predictions.eq(labels)

    return {
        "msp": msp.numpy(),
        "entropy": entropy.numpy(),
        "correct": correct.numpy()
    }

from sklearn.metrics import roc_auc_score

def uncertainty_statistics(data):

    msp = data["msp"]
    entropy = data["entropy"]
    correct = data["correct"]

    errors = (~correct).astype(int)

    return {
        "accuracy": float(correct.mean()),

        "correct_msp": float(
            msp[correct].mean()
        ),

        "incorrect_msp": float(
            msp[~correct].mean()
        ),

        "correct_entropy": float(
            entropy[correct].mean()
        ),

        "incorrect_entropy": float(
            entropy[~correct].mean()
        ),

        "error_detection_auroc_msp": float(
            roc_auc_score(errors, 1 - msp)
        ),

        "error_detection_auroc_entropy": float(
            roc_auc_score(errors, entropy)
        )
    }
