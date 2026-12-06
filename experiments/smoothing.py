import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import random
import json
import copy
from config import SEED, device, WEIGHTS_DIR, RESULTS_DIR, PLOTS_DIR
from models.smallcnn import SmallCNN
from models.resnet import create_resnet18
from models.vgg import create_vgg11
from training import train_model, evaluate
from utils import save_results, collect_logits
from visualization import plot_history, plot_reliability
from defenses.randomized_smoothing import evaluate_smoothing, evaluate_certification, N0, N_CERT, CERT_ALPHA



def run(train_loader, val_loader, test_loader, test_dataset):
    import copy
    import json
    from pathlib import Path

    model = SmallCNN().to(device)

    model.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "smallcnn_baseline_weights.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    criterion = nn.CrossEntropyLoss()

    print("SmallCNN успешно загружена")

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2%}")

    import copy
    from torch.utils.data import Subset, DataLoader

    smoothing_model = copy.deepcopy(model).to(device)
    smoothing_model.eval()

    SIGMAS = [0.12, 0.25, 0.5]
    N_SAMPLES = 100
    SMOOTH_TEST_SIZE = 1000

    generator = torch.Generator().manual_seed(SEED)

    indices = torch.randperm(
        len(test_dataset),
        generator=generator
    )[:SMOOTH_TEST_SIZE].tolist()

    smooth_test_dataset = Subset(test_dataset, indices)

    smooth_test_loader = DataLoader(
        smooth_test_dataset,
        batch_size=32,
        shuffle=False
    )

    smooth_baseline_loss, smooth_baseline_accuracy = evaluate(
        smoothing_model,
        smooth_test_loader,
        criterion,
        device
    )

    print(f"Baseline Accuracy: {smooth_baseline_accuracy:.2%}")
    print(f"Test images: {len(smooth_test_dataset)}")

    smoothing_results = {}

    for sigma in SIGMAS:

        torch.manual_seed(SEED)

        accuracy = evaluate_smoothing(
            smoothing_model,
            smooth_test_loader,
            sigma,
            N_SAMPLES
        )

        smoothing_results[str(sigma)] = accuracy

        print(f"Sigma: {sigma}")
        print(f"Smoothed Accuracy: {accuracy:.2%}")
        print("-" * 40)

    certification_results = {}

    for sigma in SIGMAS:

        torch.manual_seed(SEED + 1)

        result = evaluate_certification(
            smoothing_model,
            smooth_test_loader,
            sigma
        )

        certification_results[str(sigma)] = result

        print(f"\nSigma: {sigma}")

        print(
            f"Abstain Rate: "
            f"{result['abstain_rate']:.2%}"
        )

        print(
            f"Average Certified Radius: "
            f"{result['average_certified_radius']:.4f}"
        )

        for radius, accuracy in result[
            "certified_accuracy"
        ].items():

            print(
                f"Radius {radius}: "
                f"{accuracy:.2%}"
            )

        print("-" * 40)

    import json

    randomized_smoothing_results = {
        "model": "SmallCNN",
        "test_size": SMOOTH_TEST_SIZE,
        "baseline_accuracy": smooth_baseline_accuracy,
        "sigmas": SIGMAS,
        "n_samples": N_SAMPLES,
        "n0": N0,
        "n_cert": N_CERT,
        "alpha": CERT_ALPHA,
        "seed": SEED,
        "certification_seed": SEED + 1,
        "norm": "L2",
        "test_indices": indices,
        "smoothed_accuracy": smoothing_results,
        "certification": certification_results
    }

    with open(
        RESULTS_DIR / "randomized_smoothing_results.json",
        "w"
    ) as file:

        json.dump(
            randomized_smoothing_results,
            file,
            indent=4
        )

    torch.manual_seed(SEED)

    noise_model = copy.deepcopy(model).to(device)

    NOISE_SIGMA = 0.25
    NOISE_EPOCHS = 5

    noise_optimizer = optim.Adam(
        noise_model.parameters(),
        lr=0.001
    )

    noise_history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(NOISE_EPOCHS):

        noise_model.train()

        running_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            noisy_images = images + (
                torch.randn_like(images) * NOISE_SIGMA
            )

            outputs = noise_model(noisy_images)

            loss = criterion(outputs, labels)

            noise_optimizer.zero_grad()
            loss.backward()
            noise_optimizer.step()

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total

        val_loss, val_accuracy = evaluate(
            noise_model,
            val_loader,
            criterion,
            device
        )

        noise_history["train_loss"].append(train_loss)
        noise_history["train_accuracy"].append(train_accuracy)
        noise_history["val_loss"].append(val_loss)
        noise_history["val_accuracy"].append(val_accuracy)

        print(f"Epoch {epoch+1}/{NOISE_EPOCHS}")
        print(f"Noisy Train Loss: {train_loss:.4f}")
        print(f"Noisy Train Accuracy: {train_accuracy:.2%}")
        print(f"Clean Val Loss: {val_loss:.4f}")
        print(f"Clean Val Accuracy: {val_accuracy:.2%}")
        print("-" * 40)

    torch.save(
        noise_model.state_dict(),
        WEIGHTS_DIR / "smallcnn_noise_weights.pth"
    )

    with open(
        RESULTS_DIR / "smallcnn_noise_history.json",
        "w"
    ) as file:

        json.dump(noise_history, file, indent=4)

    noise_test_loss, noise_clean_accuracy = evaluate(
        noise_model,
        smooth_test_loader,
        criterion,
        device
    )

    torch.manual_seed(SEED)

    noise_smoothed_accuracy = evaluate_smoothing(
        noise_model,
        smooth_test_loader,
        NOISE_SIGMA,
        N_SAMPLES
    )

    print(f"Clean Accuracy: {noise_clean_accuracy:.2%}")
    print(f"Smoothed Accuracy: {noise_smoothed_accuracy:.2%}")

    torch.manual_seed(SEED + 1)

    noise_certification = evaluate_certification(
        noise_model,
        smooth_test_loader,
        NOISE_SIGMA
    )

    print(f"Sigma: {NOISE_SIGMA}")

    print(
        f"Abstain Rate: "
        f"{noise_certification['abstain_rate']:.2%}"
    )

    print(
        f"Average Certified Radius: "
        f"{noise_certification['average_certified_radius']:.4f}"
    )

    for radius, accuracy in noise_certification[
        "certified_accuracy"
    ].items():

        print(f"Radius {radius}: {accuracy:.2%}")

    noise_results = {
        "model": "SmallCNN",
        "training_sigma": NOISE_SIGMA,
        "epochs": NOISE_EPOCHS,
        "learning_rate": 0.001,
        "test_size": SMOOTH_TEST_SIZE,
        "n_samples": N_SAMPLES,
        "n0": N0,
        "n_cert": N_CERT,
        "alpha": CERT_ALPHA,
        "seed": SEED,
        "certification_seed": SEED + 1,
        "norm": "L2",
        "test_indices": indices,
        "test_loss": noise_test_loss,
        "clean_accuracy": noise_clean_accuracy,
        "smoothed_accuracy": noise_smoothed_accuracy,
        "certification": noise_certification
    }

    with open(
        RESULTS_DIR / "smallcnn_noise_results.json",
        "w"
    ) as file:

        json.dump(noise_results, file, indent=4)

    import matplotlib.pyplot as plt

    epochs = range(1, NOISE_EPOCHS + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(
        epochs, noise_history["train_loss"],
        marker="o", label="Noisy Train"
    )

    axes[0].plot(
        epochs, noise_history["val_loss"],
        marker="o", label="Clean Validation"
    )

    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_xticks(list(epochs))
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        epochs, noise_history["train_accuracy"],
        marker="o", label="Noisy Train"
    )

    axes[1].plot(
        epochs, noise_history["val_accuracy"],
        marker="o", label="Clean Validation"
    )

    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_xticks(list(epochs))
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "SmallCNN_Noise_history.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    plt.figure(figsize=(9, 5))

    for sigma in SIGMAS:

        data = certification_results[str(sigma)][
            "certified_accuracy"
        ]

        radii = [float(r) for r in data.keys()]
        accuracies = [a * 100 for a in data.values()]

        plt.plot(
            radii,
            accuracies,
            marker="o",
            label=f"Sigma = {sigma}"
        )

    plt.xlabel("Certified L2 Radius")
    plt.ylabel("Certified Accuracy (%)")
    plt.title("Randomized Smoothing — Baseline SmallCNN")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.ylim(0, 100)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "smoothing_sigma_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


    plt.figure(figsize=(9, 5))

    baseline_data = certification_results["0.25"][
        "certified_accuracy"
    ]

    noise_data = noise_certification[
        "certified_accuracy"
    ]

    plt.plot(
        [float(r) for r in baseline_data.keys()],
        [a * 100 for a in baseline_data.values()],
        marker="o",
        label="Baseline SmallCNN"
    )

    plt.plot(
        [float(r) for r in noise_data.keys()],
        [a * 100 for a in noise_data.values()],
        marker="o",
        label="Noise-trained SmallCNN"
    )

    plt.xlabel("Certified L2 Radius")
    plt.ylabel("Certified Accuracy (%)")
    plt.title("Randomized Smoothing — Sigma = 0.25")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.ylim(0, 100)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "smoothing_noise_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
