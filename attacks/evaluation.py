from training import evaluate
import torch
from config import SEED
from attacks.fgsm import fgsm_attack
from attacks.pgd import pgd_attack
from attacks.cw import cw_attack
def evaluate_attack(model, loader, attack, criterion, device, **attack_params):
    model.eval()

    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        adversarial_images = attack(
            model,
            images,
            labels,
            criterion=criterion,
            **attack_params
        )

        with torch.no_grad():
            outputs = model(adversarial_images)
            predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return correct / total
def evaluate_all_attacks(model, test_loader, criterion, device):
    test_loss, clean_accuracy = evaluate(
        model, test_loader, criterion, device
    )
    print(f"Clean Accuracy: {clean_accuracy:.2%}")

    fgsm_accuracy = evaluate_attack(
        model, test_loader, fgsm_attack,
        criterion, device, epsilon=8/255
    )
    print(f"FGSM Accuracy: {fgsm_accuracy:.2%}")

    torch.manual_seed(SEED)

    pgd_accuracy = evaluate_attack(
        model, test_loader, pgd_attack,
        criterion, device,
        epsilon=8/255, alpha=2/255, steps=10
    )
    print(f"PGD Accuracy: {pgd_accuracy:.2%}")

    cw_accuracy = evaluate_attack(
        model, test_loader, cw_attack,
        criterion, device,
        c=1, kappa=0, steps=50, lr=0.01
    )
    print(f"CW Accuracy: {cw_accuracy:.2%}")

    return test_loss, clean_accuracy, fgsm_accuracy, pgd_accuracy, cw_accuracy