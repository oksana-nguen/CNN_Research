import torch

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    running_loss = 0.0
    correct=0
    total=0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss+=loss.item()*labels.size(0)

        predictions=outputs.argmax(dim=1)

        correct+=(predictions==labels).sum().item()
        total+=labels.size(0)

    epoch_loss=running_loss/total
    epoch_accuracy=correct/total

    return epoch_loss,epoch_accuracy

def evaluate(model, loader, criterion, device):
    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:

            images=images.to(device)
            labels=labels.to(device)

            outputs=model(images)

            loss=criterion(outputs,labels)

            running_loss+=loss.item()*labels.size(0)

            predictions=outputs.argmax(dim=1)

            correct+=(predictions==labels).sum().item()
            total+=labels.size(0)

    epoch_loss = running_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy

def train_model(model, train_loader,val_loader,criterion,optimizer,device, epochs, train_epoch_func=train_one_epoch, **kwargs):
  history = {
      "train_loss": [],
      "train_accuracy": [],
      "val_loss": [],
      "val_accuracy": []
  }
  for epoch in range(epochs):
    train_loss, train_accuracy = train_epoch_func(model, train_loader, criterion, optimizer, device,**kwargs)
    val_loss, val_accuracy=evaluate(model, val_loader, criterion, device)
    history["train_loss"].append(train_loss)
    history["train_accuracy"].append(train_accuracy)
    history["val_loss"].append(val_loss)
    history["val_accuracy"].append(val_accuracy)

    print(f"Epoch {epoch + 1}/{epochs}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Train Accuracy: {train_accuracy:.2%}")
    print(f"Val Loss: {val_loss:.4f}")
    print(f"Val Accuracy: {val_accuracy:.2%}")
    print("-" * 40)

  return history
