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
from reliability.uncertainty import calculate_uncertainty, uncertainty_statistics



def run(resnet_model, vgg_model, test_loader, smallcnn_test_logits, smallcnn_test_labels, smallcnn_temperature, resnet_calibration_results, vgg_calibration_results):
    resnet_test_logits, resnet_test_labels = collect_logits(
        resnet_model,
        test_loader
    )

    vgg_test_logits, vgg_test_labels = collect_logits(
        vgg_model,
        test_loader
    )

    uncertainty_experiments = {
        "SmallCNN": (
            smallcnn_test_logits,
            smallcnn_test_labels,
            smallcnn_temperature
        ),

        "ResNet18": (
            resnet_test_logits,
            resnet_test_labels,
            resnet_calibration_results["temperature"]
        ),

        "VGG11": (
            vgg_test_logits,
            vgg_test_labels,
            vgg_calibration_results["temperature"]
        )
    }

    uncertainty_data = {}
    uncertainty_results = {}

    for name, (logits, labels, temperature) in \
            uncertainty_experiments.items():

        uncertainty_data[name] = {}
        uncertainty_results[name] = {}

        for stage, t in [
            ("before", 1.0),
            ("after", temperature)
        ]:

            data = calculate_uncertainty(
                logits / t,
                labels
            )

            results = uncertainty_statistics(data)

            uncertainty_data[name][stage] = data
            uncertainty_results[name][stage] = results

            print(f"\n{name} — {stage}")
            print("-" * 40)

            for metric, value in results.items():
                print(f"{metric}: {value:.4f}")

    with open(
        RESULTS_DIR / "uncertainty_results.json",
        "w"
    ) as file:

        json.dump(
            uncertainty_results,
            file,
            indent=4
        )

    for stage in ["before", "after"]:

        fig, axes = plt.subplots(
            3, 2, figsize=(12, 12)
        )

        for i, name in enumerate(uncertainty_data):

            data = uncertainty_data[name][stage]

            correct = data["correct"]

            for j, metric in enumerate(["msp", "entropy"]):

                ax = axes[i, j]

                values = data[metric]

                if metric == "msp":
                    bins = np.linspace(0, 1, 31)
                else:
                    bins = np.linspace(0, np.log(10), 31)

                ax.hist(
                    values[correct],
                    bins=bins,
                    density=True,
                    alpha=0.6,
                    label="Correct"
                )

                ax.hist(
                    values[~correct],
                    bins=bins,
                    density=True,
                    alpha=0.6,
                    label="Incorrect"
                )

                ax.set_title(f"{name} — {metric.upper()}")
                ax.set_xlabel(metric.upper())
                ax.set_ylabel("Density")
                ax.legend()
                ax.grid(alpha=0.3)

        fig.suptitle(
            f"Uncertainty — {stage.capitalize()} Calibration"
        )

        plt.tight_layout()

        plt.savefig(
            PLOTS_DIR / f"uncertainty_{stage}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

    model_names = list(uncertainty_results.keys())

    x = np.arange(len(model_names))
    width = 0.18

    plt.figure(figsize=(11, 5))

    for i, (stage, metric, label) in enumerate([
        ("before", "msp", "MSP Before"),
        ("after", "msp", "MSP After"),
        ("before", "entropy", "Entropy Before"),
        ("after", "entropy", "Entropy After")
    ]):

        values = [
            uncertainty_results[name][stage][
                f"error_detection_auroc_{metric}"
            ]
            for name in model_names
        ]

        plt.bar(
            x + (i - 1.5) * width,
            values,
            width,
            label=label
        )

    plt.xticks(x, model_names)
    plt.ylabel("AUROC")
    plt.title("Error Detection — AUROC Comparison")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "uncertainty_auroc.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    return resnet_test_logits, vgg_test_logits
