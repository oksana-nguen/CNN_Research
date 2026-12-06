from attacks.pgd import pgd_attack
from training import evaluate

def train_adversarial_epoch(
    model, loader, criterion, optimizer, device,
    epsilon, alpha, steps
):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        images = images.to(device)
        labels = labels.to(device)

        adversarial_images = pgd_attack(
            model,
            images,
            labels,
            epsilon=epsilon,
            alpha=alpha,
            steps=steps,
            criterion=criterion
        )

        model.train()

        optimizer.zero_grad()

        outputs = model(adversarial_images)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total


