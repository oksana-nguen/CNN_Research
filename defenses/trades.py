import torch

import torch.nn.functional as F

def trades_attack(model, images, epsilon, alpha, steps):

    model.eval()

    original_images = images.clone().detach()

    with torch.no_grad():
        clean_probs = F.softmax(
            model(original_images), dim=1
        )

    adversarial_images = original_images + torch.empty_like(
        original_images
    ).uniform_(-epsilon, epsilon)

    adversarial_images = adversarial_images.clamp(0, 1).detach()

    for step in range(steps):

        adversarial_images.requires_grad_(True)

        outputs = model(adversarial_images)

        loss = F.kl_div(
            F.log_softmax(outputs, dim=1),
            clean_probs,
            reduction="batchmean"
        )

        gradients = torch.autograd.grad(
            loss, adversarial_images
        )[0]

        adversarial_images = (
            adversarial_images.detach()
            + alpha * gradients.sign()
        )

        delta = adversarial_images - original_images
        delta = torch.clamp(delta, -epsilon, epsilon)

        adversarial_images = torch.clamp(
            original_images + delta, 0, 1
        ).detach()

    return adversarial_images

def train_trades_epoch(
    model, loader, criterion, optimizer, device,
    epsilon, alpha, steps, beta
):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        adversarial_images = trades_attack(
            model, images, epsilon, alpha, steps
        )

        model.train()
        optimizer.zero_grad()

        clean_outputs = model(images)
        adv_outputs = model(adversarial_images)

        clean_loss = criterion(clean_outputs, labels)

        robust_loss = F.kl_div(
            F.log_softmax(adv_outputs, dim=1),
            F.softmax(clean_outputs, dim=1),
            reduction="batchmean"
        )

        loss = clean_loss + beta * robust_loss

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = clean_outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total
