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



def run(val_loader, test_loader):
    calibration_model = SmallCNN().to(device)

    calibration_model.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "smallcnn_baseline_weights.pth",
            map_location=device,
            weights_only=True
        )
    )

    calibration_model.eval()

    smallcnn_val_logits, smallcnn_val_labels = collect_logits(
        calibration_model,
        val_loader
    )

    smallcnn_test_logits, smallcnn_test_labels = collect_logits(
        calibration_model,
        test_loader
    )

    smallcnn_calibration = calculate_calibration(
        smallcnn_test_logits,
        smallcnn_test_labels,
        N_BINS
    )

    print("SmallCNN — Before Calibration")
    print("-" * 40)

    print(
        f"Accuracy: "
        f"{smallcnn_calibration['accuracy']:.2%}"
    )

    print(
        f"Average Confidence: "
        f"{smallcnn_calibration['average_confidence']:.2%}"
    )

    print(f"ECE: {smallcnn_calibration['ece']:.4f}")
    print(f"MCE: {smallcnn_calibration['mce']:.4f}")
    print(f"NLL: {smallcnn_calibration['nll']:.4f}")

    smallcnn_temperature = find_temperature(
        smallcnn_val_logits,
        smallcnn_val_labels
    )

    smallcnn_scaled_logits = (
        smallcnn_test_logits / smallcnn_temperature
    )

    smallcnn_calibrated = calculate_calibration(
        smallcnn_scaled_logits,
        smallcnn_test_labels,
        N_BINS
    )

    print(f"Temperature: {smallcnn_temperature:.4f}")

    print("\nSmallCNN — After Calibration")
    print("-" * 40)

    print(
        f"Accuracy: "
        f"{smallcnn_calibrated['accuracy']:.2%}"
    )

    print(
        f"Average Confidence: "
        f"{smallcnn_calibrated['average_confidence']:.2%}"
    )

    print(f"ECE: {smallcnn_calibrated['ece']:.4f}")
    print(f"MCE: {smallcnn_calibrated['mce']:.4f}")
    print(f"NLL: {smallcnn_calibrated['nll']:.4f}")

    plot_reliability(
        smallcnn_calibration,
        smallcnn_calibrated,
        "SmallCNN"
    )

    smallcnn_calibration_results = {
        "model": "SmallCNN",
        "method": "Temperature Scaling",
        "temperature": smallcnn_temperature,
        "n_bins": N_BINS,
        "validation_size": len(smallcnn_val_labels),
        "test_size": len(smallcnn_test_labels),
        "before": smallcnn_calibration,
        "after": smallcnn_calibrated
    }

    with open(
        RESULTS_DIR / "smallcnn_calibration_results.json",
        "w"
    ) as file:

        json.dump(
            smallcnn_calibration_results,
            file,
            indent=4
        )

    resnet_model = create_resnet18().to(device)

    resnet_model.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "resnet18_baseline_weights.pth",
            map_location=device,
            weights_only=True
        )
    )

    resnet_model.eval()


    vgg_model = create_vgg11().to(device)

    vgg_model.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "vgg11_baseline_weights.pth",
            map_location=device,
            weights_only=True
        )
    )

    vgg_model.eval()

    print("ResNet18 и VGG11 успешно загружены")

    def calibrate_model(model, model_name):

        val_logits, val_labels = collect_logits(
            model, val_loader
        )

        test_logits, test_labels = collect_logits(
            model, test_loader
        )

        before = calculate_calibration(
            test_logits, test_labels, N_BINS
        )

        temperature = find_temperature(
            val_logits, val_labels
        )

        after = calculate_calibration(
            test_logits / temperature,
            test_labels,
            N_BINS
        )

        print(f"\n{model_name}")
        print(f"Temperature: {temperature:.4f}")
        print("-" * 40)

        for name, result in [
            ("Before Calibration", before),
            ("After Calibration", after)
        ]:

            print(name)

            print(f"Accuracy: {result['accuracy']:.2%}")
            print(f"Confidence: {result['average_confidence']:.2%}")
            print(f"ECE: {result['ece']:.4f}")
            print(f"MCE: {result['mce']:.4f}")
            print(f"NLL: {result['nll']:.4f}")
            print("-" * 40)

        plot_reliability(before, after, model_name)

        results = {
            "model": model_name,
            "method": "Temperature Scaling",
            "temperature": temperature,
            "n_bins": N_BINS,
            "validation_size": len(val_labels),
            "test_size": len(test_labels),
            "before": before,
            "after": after
        }

        with open(
            RESULTS_DIR / f"{model_name.lower()}_calibration_results.json",
            "w"
        ) as file:

            json.dump(results, file, indent=4)

        return results

    resnet_calibration_results = calibrate_model(
        resnet_model,
        "ResNet18"
    )

    vgg_calibration_results = calibrate_model(
        vgg_model,
        "VGG11"
    )

    all_calibration_results = {
        "SmallCNN": smallcnn_calibration_results,
        "ResNet18": resnet_calibration_results,
        "VGG11": vgg_calibration_results
    }

    model_names = list(all_calibration_results.keys())

    metrics = ["ece", "mce", "nll"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    x = np.arange(len(model_names))
    width = 0.35

    for ax, metric in zip(axes, metrics):

        before = [
            all_calibration_results[name]["before"][metric]
            for name in model_names
        ]

        after = [
            all_calibration_results[name]["after"][metric]
            for name in model_names
        ]

        ax.bar(
            x - width / 2,
            before,
            width,
            label="Before Calibration"
        )

        ax.bar(
            x + width / 2,
            after,
            width,
            label="After Calibration"
        )

        ax.set_title(metric.upper())
        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.set_ylim(bottom=0)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / "calibration_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    with open(
        RESULTS_DIR / "all_calibration_results.json",
        "w"
    ) as file:

        json.dump(
            all_calibration_results,
            file,
            indent=4
        )

    return calibration_model, resnet_model, vgg_model, smallcnn_test_logits, smallcnn_test_labels, smallcnn_temperature, resnet_calibration_results, vgg_calibration_results
