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
from training import train_model
from defenses.pgd_at import train_adversarial_epoch
from defenses.trades import train_trades_epoch
from attacks.evaluation import evaluate_all_attacks


def run(model, criterion, train_loader, val_loader, test_loader):
    import copy

    torch.manual_seed(SEED)

    pgd_at_model = copy.deepcopy(model).to(device)

    pgd_at_optimizer = optim.Adam(
        pgd_at_model.parameters(),
        lr=0.001
    )

    pgd_at_history = train_model(
        pgd_at_model,
        train_loader,
        val_loader,
        criterion,
        pgd_at_optimizer,
        device,
        epochs=5,
        train_epoch_func=train_adversarial_epoch,
        epsilon=8 / 255,
        alpha=2 / 255,
        steps=3
    )

    plot_history(pgd_at_history, "SmallCNN_PGD_AT")

    save_results(
        pgd_at_model,
        pgd_at_history,
        "smallcnn_pgd_at"
    )

    (
        pgd_at_test_loss,
        pgd_at_clean_accuracy,
        pgd_at_fgsm_accuracy,
        pgd_at_pgd_accuracy,
        pgd_at_cw_accuracy
    ) = evaluate_all_attacks(
        pgd_at_model, test_loader, criterion, device
    )


    pgd_at_results = {
        "test_loss": pgd_at_test_loss,
        "clean_accuracy": pgd_at_clean_accuracy,
        "fgsm_accuracy": pgd_at_fgsm_accuracy,
        "pgd_accuracy": pgd_at_pgd_accuracy,
        "cw_accuracy": pgd_at_cw_accuracy
    }

    with open(RESULTS_DIR / "smallcnn_pgd_at_results.json", "w") as file:
        json.dump(pgd_at_results, file, indent=4)

    torch.manual_seed(SEED)

    trades_model = copy.deepcopy(model).to(device)

    trades_optimizer = optim.Adam(
        trades_model.parameters(),
        lr=0.001
    )

    trades_history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(5):

        train_loss, train_accuracy = train_trades_epoch(
            trades_model,
            train_loader,
            criterion,
            trades_optimizer,
            device,
            epsilon=8/255,
            alpha=2/255,
            steps=3,
            beta=6
        )

        val_loss, val_accuracy = evaluate(
            trades_model,
            val_loader,
            criterion,
            device
        )

        trades_history["train_loss"].append(train_loss)
        trades_history["train_accuracy"].append(train_accuracy)
        trades_history["val_loss"].append(val_loss)
        trades_history["val_accuracy"].append(val_accuracy)

        print(f"Epoch {epoch+1}/5")
        print(f"TRADES Train Loss: {train_loss:.4f}")
        print(f"Clean Train Accuracy: {train_accuracy:.2%}")
        print(f"Clean Val Loss: {val_loss:.4f}")
        print(f"Clean Val Accuracy: {val_accuracy:.2%}")
        print("-" * 40)

    plot_history(trades_history, "SmallCNN_TRADES")


    save_results(
        trades_model,
        trades_history,
        "smallcnn_trades"
    )

    (
        trades_test_loss,
        trades_clean_accuracy,
        trades_fgsm_accuracy,
        trades_pgd_accuracy,
        trades_cw_accuracy
    ) = evaluate_all_attacks(
        trades_model, test_loader, criterion, device
    )

    trades_results = {
        "test_loss": trades_test_loss,
        "clean_accuracy": trades_clean_accuracy,
        "fgsm_accuracy": trades_fgsm_accuracy,
        "pgd_accuracy": trades_pgd_accuracy,
        "cw_accuracy": trades_cw_accuracy
    }

    with open(RESULTS_DIR / "smallcnn_trades_results.json", "w") as file:
        json.dump(trades_results, file, indent=4)

    torch.manual_seed(SEED)

    trades_v2_model = copy.deepcopy(model).to(device)

    trades_v2_optimizer = optim.Adam(
        trades_v2_model.parameters(),
        lr=0.0001
    )

    trades_v2_history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    for epoch in range(5):

        train_loss, train_accuracy = train_trades_epoch(
            trades_v2_model,
            train_loader,
            criterion,
            trades_v2_optimizer,
            device,
            epsilon=8/255,
            alpha=2/255,
            steps=3,
            beta=3
        )

        val_loss, val_accuracy = evaluate(
            trades_v2_model,
            val_loader,
            criterion,
            device
        )

        trades_v2_history["train_loss"].append(train_loss)
        trades_v2_history["train_accuracy"].append(train_accuracy)
        trades_v2_history["val_loss"].append(val_loss)
        trades_v2_history["val_accuracy"].append(val_accuracy)

        print(f"Epoch {epoch+1}/5")
        print(f"TRADES Train Loss: {train_loss:.4f}")
        print(f"Clean Train Accuracy: {train_accuracy:.2%}")
        print(f"Clean Val Loss: {val_loss:.4f}")
        print(f"Clean Val Accuracy: {val_accuracy:.2%}")
        print("-" * 40)

    plot_history(
        trades_v2_history,
        "SmallCNN_TRADES_v2"
    )


    save_results(
        trades_v2_model,
        trades_v2_history,
        "smallcnn_trades_v2"
    )

    (
        trades_v2_test_loss,
        trades_v2_clean_accuracy,
        trades_v2_fgsm_accuracy,
        trades_v2_pgd_accuracy,
        trades_v2_cw_accuracy
    ) = evaluate_all_attacks(
        trades_v2_model, test_loader, criterion, device
    )

    for epoch in range(5, 10):

        train_loss, train_accuracy = train_trades_epoch(
            trades_v2_model,
            train_loader,
            criterion,
            trades_v2_optimizer,
            device,
            epsilon=8/255,
            alpha=2/255,
            steps=3,
            beta=3
        )

        val_loss, val_accuracy = evaluate(
            trades_v2_model,
            val_loader,
            criterion,
            device
        )

        trades_v2_history["train_loss"].append(train_loss)
        trades_v2_history["train_accuracy"].append(train_accuracy)
        trades_v2_history["val_loss"].append(val_loss)
        trades_v2_history["val_accuracy"].append(val_accuracy)

        print(f"Epoch {epoch+1}/10")
        print(f"TRADES Train Loss: {train_loss:.4f}")
        print(f"Clean Train Accuracy: {train_accuracy:.2%}")
        print(f"Clean Val Loss: {val_loss:.4f}")
        print(f"Clean Val Accuracy: {val_accuracy:.2%}")
        print("-" * 40)

    plot_history(
        trades_v2_history,
        "SmallCNN_TRADES_v2_10epochs"
    )


    save_results(
        trades_v2_model,
        trades_v2_history,
        "smallcnn_trades_v2_10epochs"
    )

    (
        trades_v2_test_loss,
        trades_v2_clean_accuracy,
        trades_v2_fgsm_accuracy,
        trades_v2_pgd_accuracy,
        trades_v2_cw_accuracy
    ) = evaluate_all_attacks(
        trades_v2_model, test_loader, criterion, device
    )

    trades_v2_results = {
        "learning_rate": 0.0001,
        "beta": 3,
        "epochs": 10,
        "epsilon": 8/255,
        "alpha": 2/255,
        "training_attack_steps": 3,
        "test_loss": trades_v2_test_loss,
        "clean_accuracy": trades_v2_clean_accuracy,
        "fgsm_accuracy": trades_v2_fgsm_accuracy,
        "pgd_accuracy": trades_v2_pgd_accuracy,
        "cw_accuracy": trades_v2_cw_accuracy
    }

    with open(RESULTS_DIR / "smallcnn_trades_v2_10epochs_results.json", "w") as file:
        json.dump(trades_v2_results, file, indent=4)
