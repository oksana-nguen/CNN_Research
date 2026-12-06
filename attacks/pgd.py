import torch

def pgd_attack(
    model, images, labels,
    epsilon, alpha, steps, criterion
):
    model.eval()

    original_images = images.clone().detach()

    adversarial_images = original_images + torch.empty_like(
        original_images
    ).uniform_(-epsilon, epsilon)

    adversarial_images = torch.clamp(
        adversarial_images, 0, 1
    ).detach()

    for step in range(steps):

        adversarial_images.requires_grad_(True)

        outputs = model(adversarial_images)
        loss = criterion(outputs, labels)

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
