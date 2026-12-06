import torch

def fgsm_attack(model, images,labels, epsilon, criterion):
  model.eval()

  images = images.clone().detach()
  images.requires_grad_(True)

  outputs = model(images)
  loss=criterion(outputs, labels)

  gradients = torch.autograd.grad(loss,images)[0]

  adversarial_images = images + epsilon * gradients.sign()

  adversarial_images = torch.clamp(adversarial_images,0,1)

  return adversarial_images.detach()
