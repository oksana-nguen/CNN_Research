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
from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from attacks.cw import cw_attack
from attacks.evaluation import evaluate_attack



def run(model, resnet_model, vgg_model, criterion, test_loader, test_dataset):
    models = {
        "SmallCNN": model,
        "ResNet18": resnet_model,
        "VGG11": vgg_model
    }

    epsilons = [0, 1/255, 2/255, 4/255, 8/255, 16/255]

    fgsm_results = {}

    for model_name, current_model in models.items():

        print(f"\nModel: {model_name}")

        fgsm_results[model_name] = []

        for epsilon in epsilons:

            accuracy = evaluate_attack(
                current_model,
                test_loader,
                fgsm_attack,
                criterion,
                device,
                epsilon=epsilon
            )

            fgsm_results[model_name].append(accuracy)

            print(
                f"Epsilon: {epsilon:.5f} | "
                f"Accuracy: {accuracy:.2%}"
            )

    plt.figure(figsize=(10, 6))

    for model_name, accuracies in fgsm_results.items():

        plt.plot(
            [epsilon * 255 for epsilon in epsilons],
            [accuracy * 100 for accuracy in accuracies],
            marker="o",
            label=model_name
        )

    plt.xlabel("Epsilon (1/255)")
    plt.ylabel("Accuracy (%)")
    plt.title("Model Robustness under FGSM Attack")

    plt.xticks([0, 1, 2, 4, 8, 16])
    plt.ylim(0, 100)
    plt.legend()
    plt.grid()

    plt.savefig(
        PLOTS_DIR / "fgsm_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    pgd_results = {}

    for model_name, current_model in models.items():

        print(f"\nModel: {model_name}")

        torch.manual_seed(SEED)

        accuracy = evaluate_attack(
            current_model,
            test_loader,
            pgd_attack,
            criterion,
            device,
            epsilon=8/255,
            alpha=2/255,
            steps=10
        )

        pgd_results[model_name] = accuracy

        print(f"PGD Accuracy: {accuracy:.2%}")

    pgd_data = {
        "epsilon": 8/255,
        "alpha": 2/255,
        "steps": 10,
        "random_start": True,
        "seed": SEED,
        "results": pgd_results
    }

    with open(RESULTS_DIR / "pgd_results.json", "w") as file:
        json.dump(pgd_data, file, indent=4)

    cw_results = {}

    for model_name, current_model in models.items():

        print(f"\nModel: {model_name}")

        accuracy = evaluate_attack(
            current_model,
            test_loader,
            cw_attack,
            criterion,
            device,
            c=1,
            kappa=0,
            steps=50,
            lr=0.01
        )

        cw_results[model_name] = accuracy

        print(f"CW Accuracy: {accuracy:.2%}")

    cw_data = {
        "c": 1,
        "kappa": 0,
        "steps": 50,
        "lr": 0.01,
        "norm": "L2",
        "test_size": len(test_dataset),
        "results": cw_results
    }

    with open(RESULTS_DIR / "cw_results.json", "w") as file:
        json.dump(cw_data, file, indent=4)
