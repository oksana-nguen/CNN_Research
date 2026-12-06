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
from datasets import load_ood_dataset
from reliability.ood import calculate_ood_scores, calculate_ood_metrics
from sklearn.metrics import roc_curve



def run(transform, test_dataset, calibration_model, resnet_model, vgg_model, smallcnn_test_logits, resnet_test_logits, vgg_test_logits, smallcnn_temperature, resnet_calibration_results, vgg_calibration_results):
    ood_dataset, ood_loader = load_ood_dataset(transform, test_dataset)

    smallcnn_ood_logits, _ = collect_logits(
        calibration_model,
        ood_loader
    )

    resnet_ood_logits, _ = collect_logits(
        resnet_model,
        ood_loader
    )

    vgg_ood_logits, _ = collect_logits(
        vgg_model,
        ood_loader
    )

    print("SmallCNN:", smallcnn_ood_logits.shape)
    print("ResNet18:", resnet_ood_logits.shape)
    print("VGG11:", vgg_ood_logits.shape)

    ood_experiments = {
        "SmallCNN": (
            smallcnn_test_logits,
            smallcnn_ood_logits,
            smallcnn_temperature
        ),

        "ResNet18": (
            resnet_test_logits,
            resnet_ood_logits,
            resnet_calibration_results["temperature"]
        ),

        "VGG11": (
            vgg_test_logits,
            vgg_ood_logits,
            vgg_calibration_results["temperature"]
        )
    }

    ood_results = {}
    ood_data = {}

    for name, (id_logits, ood_logits, temperature) in \
            ood_experiments.items():

        ood_results[name] = {}
        ood_data[name] = {}

        for stage, t in [
            ("before", 1.0),
            ("after", temperature)
        ]:

            id_scores = calculate_ood_scores(
                id_logits, t
            )

            ood_scores = calculate_ood_scores(
                ood_logits, t
            )

            ood_results[name][stage] = {}

            ood_data[name][stage] = {
                "id": id_scores,
                "ood": ood_scores
            }

            for metric in ["msp", "entropy"]:

                result = calculate_ood_metrics(
                    id_scores[metric],
                    ood_scores[metric]
                )

                ood_results[name][stage][metric] = result

                print(f"\n{name} — {stage} — {metric.upper()}")
                print("-" * 40)

                for key, value in result.items():
                    print(f"{key}: {value:.4f}")

    ood_final_results = {
        "id_dataset": "CIFAR-10",
        "ood_dataset": "CIFAR-100",
        "id_size": len(test_dataset),
        "ood_size": len(ood_dataset),
        "positive_class": "OOD",
        "methods": ["1-MSP", "Predictive Entropy"],
        "aupr_method": "Average Precision",
        "results": ood_results
    }

    with open(
        RESULTS_DIR / "ood_results.json",
        "w"
    ) as file:

        json.dump(
            ood_final_results,
            file,
            indent=4
        )

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    for ax, name in zip(axes, ood_data):

        for stage in ["before", "after"]:

            for metric in ["msp", "entropy"]:

                id_scores = ood_data[name][stage]["id"][metric]
                ood_scores = ood_data[name][stage]["ood"][metric]

                labels = np.concatenate([
                    np.zeros(len(id_scores)),
                    np.ones(len(ood_scores))
                ])

                scores = np.concatenate([
                    id_scores,
                    ood_scores
                ])

                fpr, tpr, _ = roc_curve(labels, scores)

                auc = ood_results[name][stage][metric]["auroc"]

                ax.plot(
                    fpr,
                    tpr,
                    label=f"{metric.upper()} {stage} ({auc:.3f})"
                )

        ax.plot(
            [0, 1], [0, 1],
            linestyle="--",
            color="black",
            label="Random"
        )

        ax.set_title(name)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("OOD Detection — ROC Curves")

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "ood_roc_curves.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    for stage in ["before", "after"]:

        fig, axes = plt.subplots(
            3, 2, figsize=(12, 12)
        )

        for i, name in enumerate(ood_data):

            for j, metric in enumerate(["msp", "entropy"]):

                ax = axes[i, j]

                id_scores = ood_data[name][stage]["id"][metric]
                ood_scores = ood_data[name][stage]["ood"][metric]

                if metric == "msp":
                    bins = np.linspace(0, 1, 31)
                else:
                    bins = np.linspace(0, np.log(10), 31)

                ax.hist(
                    id_scores,
                    bins=bins,
                    density=True,
                    alpha=0.6,
                    label="ID — CIFAR-10"
                )

                ax.hist(
                    ood_scores,
                    bins=bins,
                    density=True,
                    alpha=0.6,
                    label="OOD — CIFAR-100"
                )

                score_name = (
                    "1-MSP" if metric == "msp"
                    else "Entropy"
                )

                ax.set_title(f"{name} — {score_name}")
                ax.set_xlabel(score_name)
                ax.set_ylabel("Density")
                ax.legend()
                ax.grid(alpha=0.3)

        fig.suptitle(
            f"OOD Detection — {stage.capitalize()} Calibration"
        )

        plt.tight_layout()

        plt.savefig(
            PLOTS_DIR / f"ood_distribution_{stage}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.show()

    model_names = list(ood_results.keys())

    metrics = ["auroc", "aupr_out", "fpr95"]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    x = np.arange(len(model_names))
    width = 0.18

    for ax, metric in zip(axes, metrics):

        for i, (stage, method, label) in enumerate([
            ("before", "msp", "MSP Before"),
            ("after", "msp", "MSP After"),
            ("before", "entropy", "Entropy Before"),
            ("after", "entropy", "Entropy After")
        ]):

            values = [
                ood_results[name][stage][method][metric]
                for name in model_names
            ]

            ax.bar(
                x + (i - 1.5) * width,
                values,
                width,
                label=label
            )

        ax.set_title(metric.upper())
        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "ood_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
