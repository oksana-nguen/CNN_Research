import argparse
import random
import numpy as np
import torch
from config import SEED, device, DATA_ROOT, WEIGHTS_DIR, RESULTS_DIR, PLOTS_DIR
from datasets import load_datasets
from experiments import baseline, attacks, defenses, smoothing, calibration, focal, uncertainty, ood


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-baseline", action="store_true")
    parser.add_argument("--experiment", choices=["all", "baseline", "attacks", "defenses", "smoothing", "calibration", "focal", "uncertainty", "ood"], default="all")
    args = parser.parse_args()
    for directory in (DATA_ROOT, WEIGHTS_DIR, RESULTS_DIR, PLOTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    print("Устройство:", device)
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    train_loader, val_loader, test_loader, test_dataset, transform = load_datasets()
    stage = args.experiment
    if stage in ("all", "baseline", "attacks", "defenses"):
        if args.reuse_baseline:
            model, resnet_model, vgg_model, criterion = baseline.load_baseline()
        else:
            model, resnet_model, vgg_model, criterion = baseline.run(train_loader, val_loader, test_loader)
    if stage in ("all", "attacks"):
        attacks.run(model, resnet_model, vgg_model, criterion, test_loader, test_dataset)
    if stage in ("all", "defenses"):
        defenses.run(model, criterion, train_loader, val_loader, test_loader)
    if stage in ("all", "smoothing"):
        smoothing.run(train_loader, val_loader, test_loader, test_dataset)
    if stage in ("all", "calibration", "uncertainty", "ood"):
        calibration_model, resnet_model, vgg_model, smallcnn_test_logits, smallcnn_test_labels, smallcnn_temperature, resnet_calibration_results, vgg_calibration_results = calibration.run(val_loader, test_loader)
    if stage in ("all", "focal"):
        focal.run(train_loader, val_loader, test_loader)
    if stage in ("all", "uncertainty", "ood"):
        resnet_test_logits, vgg_test_logits = uncertainty.run(resnet_model, vgg_model, test_loader, smallcnn_test_logits, smallcnn_test_labels, smallcnn_temperature, resnet_calibration_results, vgg_calibration_results)
    if stage in ("all", "ood"):
        ood.run(transform, test_dataset, calibration_model, resnet_model, vgg_model, smallcnn_test_logits, resnet_test_logits, vgg_test_logits, smallcnn_temperature, resnet_calibration_results, vgg_calibration_results)


if __name__ == "__main__":
    main()
