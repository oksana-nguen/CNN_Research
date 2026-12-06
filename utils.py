import torch
import json
from config import device, WEIGHTS_DIR, RESULTS_DIR

def save_results(model, history, model_name):

    torch.save(
        model.state_dict(),
        WEIGHTS_DIR / f"{model_name}_weights.pth"
    )

    with open(RESULTS_DIR / f"{model_name}_history.json", "w") as file:
        json.dump(history, file, indent=4)

@torch.no_grad()
def collect_logits(model, loader):

    model.eval()

    all_logits = []
    all_labels = []

    for images, labels in loader:

        images = images.to(device)

        logits = model(images)

        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    return (
        torch.cat(all_logits),
        torch.cat(all_labels)
    )
