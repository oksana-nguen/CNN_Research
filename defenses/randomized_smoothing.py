import torch
import numpy as np
from config import device

@torch.no_grad()
def smoothing_votes(model, images, sigma, n_samples):

    model.eval()

    batch_size = images.size(0)

    votes = torch.zeros(
        batch_size, 10,
        dtype=torch.long,
        device=images.device
    )

    for start in range(0, n_samples, 16):

        n = min(16, n_samples - start)

        repeated = images.repeat_interleave(n, dim=0)

        noise = torch.randn_like(repeated) * sigma

        noisy_images = repeated + noise

        outputs = model(noisy_images)

        predictions = outputs.argmax(dim=1)

        predictions = predictions.reshape(batch_size, n)

        votes.scatter_add_(
            1,
            predictions,
            torch.ones_like(predictions)
        )

    return votes

@torch.no_grad()
def evaluate_smoothing(model, loader, sigma, n_samples):

    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        votes = smoothing_votes(
            model,
            images,
            sigma,
            n_samples
        )

        predictions = votes.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total

from scipy.stats import beta, norm

N0 = 100
N_CERT = 1000
CERT_ALPHA = 0.001

@torch.no_grad()
def certify_batch(model, images, sigma):


    votes_selection = smoothing_votes(
        model, images, sigma, N0
    )

    predictions = votes_selection.argmax(dim=1)


    votes_estimation = smoothing_votes(
        model, images, sigma, N_CERT
    )

    counts = votes_estimation.gather(
        1, predictions.unsqueeze(1)
    ).squeeze(1).cpu().numpy()

    predictions = predictions.cpu().numpy()


    p_lower = np.zeros(len(counts))

    mask = counts > 0

    p_lower[mask] = beta.ppf(
        CERT_ALPHA,
        counts[mask],
        N_CERT - counts[mask] + 1
    )


    radii = np.zeros(len(counts))

    certified = p_lower > 0.5

    radii[certified] = sigma * norm.ppf(
        p_lower[certified]
    )


    predictions[~certified] = -1

    return predictions, radii

def evaluate_certification(model, loader, sigma):

    all_predictions = []
    all_radii = []
    all_labels = []

    for images, labels in loader:

        images = images.to(device)

        predictions, radii = certify_batch(
            model, images, sigma
        )

        all_predictions.extend(predictions)
        all_radii.extend(radii)
        all_labels.extend(labels.numpy())

    all_predictions = np.array(all_predictions)
    all_radii = np.array(all_radii)
    all_labels = np.array(all_labels)

    correct = all_predictions == all_labels

    radius_thresholds = [
        0.0, 0.05, 0.1, 0.15,
        0.2, 0.3, 0.4, 0.5
    ]

    certified_accuracy = {}

    for radius in radius_thresholds:

        accuracy = np.mean(
            correct & (all_radii >= radius)
        )

        certified_accuracy[str(radius)] = float(accuracy)

    return {
        "certified_accuracy": certified_accuracy,
        "abstain_rate": float(
            np.mean(all_predictions == -1)
        ),
        "average_certified_radius": float(
            np.mean(all_radii * correct)
        )
    }
