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
from reliability.calibration import calculate_calibration, find_temperature, N_BINS
from reliability.focal_loss import FocalLoss



def run(train_loader, val_loader, test_loader):
    for gamma in [0, 1, 2, 3]:
        run_single(train_loader, val_loader, test_loader, gamma)


def run_single(train_loader, val_loader, test_loader, FOCAL_GAMMA):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    train_loader.sampler.generator = torch.Generator().manual_seed(SEED)
    train_loader.generator = torch.Generator().manual_seed(SEED)

    experiment_name = f"smallcnn_focal_gamma{FOCAL_GAMMA}"
    FOCAL_EPOCHS = 10
    FOCAL_LR = 0.001

    focal_model = SmallCNN().to(device)

    if FOCAL_GAMMA == 0:
        focal_criterion = nn.CrossEntropyLoss()
    else:
        focal_criterion = FocalLoss(gamma=FOCAL_GAMMA)

    focal_optimizer = optim.Adam(
        focal_model.parameters(),
        lr=FOCAL_LR
    )

    focal_history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(FOCAL_EPOCHS):

        focal_model.train()

        running_loss = 0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = focal_model(images)

            loss = focal_criterion(outputs, labels)

            focal_optimizer.zero_grad()
            loss.backward()
            focal_optimizer.step()

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = correct / total

        val_loss, val_accuracy = evaluate(
            focal_model,
            val_loader,
            focal_criterion,
            device
        )

        focal_history["train_loss"].append(train_loss)
        focal_history["train_accuracy"].append(train_accuracy)
        focal_history["val_loss"].append(val_loss)
        focal_history["val_accuracy"].append(val_accuracy)

        print(f"Epoch {epoch+1}/{FOCAL_EPOCHS}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Accuracy: {train_accuracy:.2%}")
        print(f"Val Loss: {val_loss:.4f}")
        print(f"Val Accuracy: {val_accuracy:.2%}")
        print("-" * 40)

    torch.save(
        focal_model.state_dict(),
        WEIGHTS_DIR / f"{experiment_name}_weights.pth"
    )

    with open(
        RESULTS_DIR / f"{experiment_name}_history.json",
        "w"
    ) as file:

        json.dump(focal_history, file, indent=4)

    focal_val_logits, focal_val_labels = collect_logits(
        focal_model,
        val_loader
    )

    focal_test_logits, focal_test_labels = collect_logits(
        focal_model,
        test_loader
    )

    focal_calibration = calculate_calibration(
        focal_test_logits,
        focal_test_labels,
        N_BINS
    )

    print(experiment_name)
    print("-" * 40)

    print(f"Accuracy: {focal_calibration['accuracy']:.2%}")
    print(f"Confidence: {focal_calibration['average_confidence']:.2%}")
    print(f"ECE: {focal_calibration['ece']:.4f}")
    print(f"MCE: {focal_calibration['mce']:.4f}")
    print(f"NLL: {focal_calibration['nll']:.4f}")

    focal_temperature = find_temperature(
        focal_val_logits,
        focal_val_labels
    )

    focal_calibrated = calculate_calibration(
        focal_test_logits / focal_temperature,
        focal_test_labels,
        N_BINS
    )

    print(f"Temperature: {focal_temperature:.4f}")

    print(f"{experiment_name} + Temperature Scaling")
    print("-" * 40)

    print(f"Accuracy: {focal_calibrated['accuracy']:.2%}")
    print(f"Confidence: {focal_calibrated['average_confidence']:.2%}")
    print(f"ECE: {focal_calibrated['ece']:.4f}")
    print(f"MCE: {focal_calibrated['mce']:.4f}")
    print(f"NLL: {focal_calibrated['nll']:.4f}")

    epochs = range(1, FOCAL_EPOCHS + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for ax, metric in zip(axes, ["loss", "accuracy"]):

        ax.plot(
            epochs,
            focal_history[f"train_{metric}"],
            label="Train"
        )

        ax.plot(
            epochs,
            focal_history[f"val_{metric}"],
            label="Validation"
        )

        ax.set_title(metric.capitalize())
        ax.set_xlabel("Epoch")
        ax.set_xticks(list(epochs))
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle(experiment_name)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"{experiment_name}_history.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


    plot_reliability(
        focal_calibration,
        focal_calibrated,
        experiment_name
    )

    focal_results = {
        "model": "SmallCNN",
        "loss_function": "CrossEntropyLoss" if FOCAL_GAMMA == 0 else "Focal Loss",
        "gamma": FOCAL_GAMMA,
        "epochs": FOCAL_EPOCHS,
        "learning_rate": FOCAL_LR,
        "seed": SEED,
        "n_bins": N_BINS,
        "validation_size": len(focal_val_labels),
        "test_size": len(focal_test_labels),
        "temperature": focal_temperature,
        "before": focal_calibration,
        "after": focal_calibrated
    }

    with open(
        RESULTS_DIR / f"{experiment_name}_results.json",
        "w"
    ) as file:

        json.dump(focal_results, file, indent=4)
