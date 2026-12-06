import torch

import torch.nn.functional as F

N_BINS = 15

def calculate_calibration(logits, labels, n_bins=15):

    probabilities = F.softmax(logits, dim=1)

    confidences, predictions = probabilities.max(dim=1)

    correct = predictions.eq(labels)

    accuracy = correct.float().mean().item()

    average_confidence = confidences.mean().item()

    ece = 0.0
    mce = 0.0

    bin_edges = torch.linspace(0, 1, n_bins + 1)

    bin_indices = torch.bucketize(
        confidences,
        bin_edges[1:-1],
        right=True
    )

    bin_results = []

    for i in range(n_bins):

        mask = bin_indices == i

        count = mask.sum().item()

        if count == 0:
            continue

        bin_accuracy = correct[mask].float().mean().item()

        bin_confidence = confidences[mask].mean().item()

        gap = abs(bin_accuracy - bin_confidence)

        ece += gap * count / len(labels)

        mce = max(mce, gap)

        bin_results.append({
            "lower": bin_edges[i].item(),
            "upper": bin_edges[i + 1].item(),
            "count": count,
            "accuracy": bin_accuracy,
            "confidence": bin_confidence
        })

    nll = F.cross_entropy(logits, labels).item()

    return {
        "accuracy": accuracy,
        "average_confidence": average_confidence,
        "ece": ece,
        "mce": mce,
        "nll": nll,
        "bins": bin_results
    }

from scipy.optimize import minimize_scalar

def find_temperature(logits, labels):

    def objective(temperature):

        scaled_logits = logits / temperature

        loss = F.cross_entropy(
            scaled_logits,
            labels
        )

        return loss.item()

    result = minimize_scalar(
        objective,
        bounds=(0.05, 20.0),
        method="bounded"
    )

    if not result.success:
        raise RuntimeError("Temperature optimization failed")

    return float(result.x)
