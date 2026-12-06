import matplotlib.pyplot as plt
from config import PLOTS_DIR

def plot_history(history, model_name):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid()

    axes[1].plot(epochs, history["train_accuracy"], label="Train")
    axes[1].plot(epochs, history["val_accuracy"], label="Validation")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid()

    fig.suptitle(model_name)
    plt.tight_layout()
    plt.savefig(
    PLOTS_DIR / f"{model_name}_history.png",
    dpi=300,
    bbox_inches="tight"
    )
    plt.show()

def plot_reliability(before, after, model_name):

    plt.figure(figsize=(7, 7))

    plt.plot(
        [0, 1], [0, 1],
        linestyle="--",
        color="black",
        label="Perfect Calibration"
    )

    for data, name in [
        (before, "Before Calibration"),
        (after, "After Calibration")
    ]:

        confidence = [
            b["confidence"]
            for b in data["bins"]
        ]

        accuracy = [
            b["accuracy"]
            for b in data["bins"]
        ]

        plt.plot(
            confidence,
            accuracy,
            marker="o",
            label=name
        )

    plt.xlabel("Confidence")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} — Reliability Diagram")

    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        PLOTS_DIR / f"{model_name}_reliability.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
