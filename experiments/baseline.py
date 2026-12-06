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



def run(train_loader, val_loader, test_loader):
    torch.manual_seed(SEED)

    model = SmallCNN().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001
    )

    EPOCHS = 10

    history = train_model(
        model,
        train_loader,
        val_loader,
        criterion,
        optimizer,
        device,
        EPOCHS
    )

    plot_history(history, "SmallCNN")

    save_results(model, history, "smallcnn_baseline")

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion,
        device
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2%}")

    test_results = {
        "test_loss": test_loss,
        "test_accuracy": test_accuracy
    }

    with open(RESULTS_DIR / "smallcnn_baseline_test.json", "w") as file:
        json.dump(test_results, file, indent=4)

    model = SmallCNN().to(device)

    model.load_state_dict(
        torch.load(
            WEIGHTS_DIR / "smallcnn_baseline_weights.pth",
            map_location=device
        )
    )

    model.eval()

    with open(RESULTS_DIR / "smallcnn_baseline_history.json", "r") as file:
        history = json.load(file)

    criterion = nn.CrossEntropyLoss()

    torch.manual_seed(SEED)

    resnet_model = create_resnet18().to(device)

    resnet_optimizer = optim.Adam(
        resnet_model.parameters(),
        lr=0.001
    )

    resnet_history = train_model(
        resnet_model,
        train_loader,
        val_loader,
        criterion,
        resnet_optimizer,
        device,
        epochs=10
    )

    plot_history(resnet_history, "ResNet18")

    save_results(
        resnet_model,
        resnet_history,
        "resnet18_baseline"
    )

    resnet_test_loss, resnet_test_accuracy = evaluate(
        resnet_model,
        test_loader,
        criterion,
        device
    )

    print(f"Test Loss: {resnet_test_loss:.4f}")
    print(f"Test Accuracy: {resnet_test_accuracy:.2%}")

    resnet_test_results = {
        "test_loss": resnet_test_loss,
        "test_accuracy": resnet_test_accuracy
    }

    with open(RESULTS_DIR / "resnet18_baseline_test.json", "w") as file:
        json.dump(resnet_test_results, file, indent=4)

    torch.manual_seed(SEED)

    vgg_model = create_vgg11().to(device)

    vgg_optimizer = optim.Adam(
        vgg_model.parameters(),
        lr=0.001
    )

    vgg_history = train_model(
        vgg_model,
        train_loader,
        val_loader,
        criterion,
        vgg_optimizer,
        device,
        epochs=10
    )

    plot_history(vgg_history, "VGG11")

    save_results(
        vgg_model,
        vgg_history,
        "vgg11_baseline"
    )

    vgg_test_loss, vgg_test_accuracy = evaluate(
        vgg_model,
        test_loader,
        criterion,
        device
    )

    print(f"Test Loss: {vgg_test_loss:.4f}")
    print(f"Test Accuracy: {vgg_test_accuracy:.2%}")

    vgg_test_results = {
        "test_loss": vgg_test_loss,
        "test_accuracy": vgg_test_accuracy
    }

    with open(RESULTS_DIR / "vgg11_baseline_test.json", "w") as file:
        json.dump(vgg_test_results, file, indent=4)

    return model, resnet_model, vgg_model, criterion


def load_baseline():
    model = SmallCNN().to(device)
    model.load_state_dict(torch.load(WEIGHTS_DIR / "smallcnn_baseline_weights.pth", map_location=device))
    model.eval()
    criterion = nn.CrossEntropyLoss()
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

    return model, resnet_model, vgg_model, criterion
