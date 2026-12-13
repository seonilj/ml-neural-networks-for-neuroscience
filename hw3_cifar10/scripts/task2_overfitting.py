
# Analyze overfitting and compare regularization methods

from pathlib import Path
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

import random
import numpy as np

# Set random seeds for reproducibility
SEED = 1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "task2_models_results.pth"
OUTPUT_DIR = PROJECT_DIR / "results" / "task2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load saved training results
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=False
)

large_history = checkpoint["large_history"]
dropout_history = checkpoint["dropout_history"]
weight_decay_history = checkpoint["weight_decay_history"]

# Define the model architecture to verify saved model weights
class LargeCNN(nn.Module):
    def __init__(self, dropout_rate=0.0):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# Restore the three trained models
models = {
    "Baseline": LargeCNN(0.0),
    "Dropout": LargeCNN(0.5),
    "Weight Decay": LargeCNN(0.0)
}

models["Baseline"].load_state_dict(checkpoint["large_cnn"])
models["Dropout"].load_state_dict(checkpoint["dropout_cnn"])
models["Weight Decay"].load_state_dict(checkpoint["weight_decay_cnn"])

print("All three trained models loaded successfully.")

histories = {
    "Baseline": large_history,
    "Dropout": dropout_history,
    "Weight Decay": weight_decay_history
}

# Plot baseline training and validation curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(large_history["train_loss"], label="Train")
axes[0].plot(large_history["val_loss"], label="Validation")
axes[0].set_title("Baseline CNN Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(large_history["train_acc"], label="Train")
axes[1].plot(large_history["val_acc"], label="Validation")
axes[1].set_title("Baseline CNN Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "baseline_training_curves.png", dpi=300)
plt.close()

# Detect overfitting using consecutive validation loss increases
val_loss = large_history["val_loss"]
train_loss = large_history["train_loss"]

best_val_loss_epoch = min(range(len(val_loss)), key=val_loss.__getitem__)
overfitting_epoch = None

for i in range(best_val_loss_epoch + 1, len(val_loss) - 1):
    if val_loss[i] > val_loss[i - 1] and val_loss[i + 1] > val_loss[i]:
        overfitting_epoch = i + 1
        break

accuracy_gaps = [
    train - val
    for train, val in zip(
        large_history["train_acc"],
        large_history["val_acc"]
    )
]

print("\nOverfitting analysis:")
print(f"Minimum validation loss: {val_loss[best_val_loss_epoch]:.4f}")
print(f"Minimum validation loss epoch: {best_val_loss_epoch + 1}")

if overfitting_epoch is not None:
    print(f"Possible overfitting onset: Epoch {overfitting_epoch}")
else:
    print("No two consecutive validation loss increases detected.")

print(f"Maximum train-validation accuracy gap: {max(accuracy_gaps) * 100:.2f}%")

# Compare regularization methods
comparison = []

for name, history in histories.items():
    best_epoch = max(
        range(len(history["val_acc"])),
        key=history["val_acc"].__getitem__
    )

    comparison.append({
        "Model": name,
        "Best Epoch": best_epoch + 1,
        "Best Val Accuracy (%)": history["val_acc"][best_epoch] * 100,
        "Val Loss at Best Accuracy": history["val_loss"][best_epoch],
        "Train Accuracy (%)": history["train_acc"][best_epoch] * 100
    })

comparison_df = pd.DataFrame(comparison)
comparison_df.to_csv(OUTPUT_DIR / "regularization_comparison.csv", index=False)

# Plot validation loss and accuracy for all methods
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

epochs = range(1, len(large_history["train_loss"]) + 1)

axes[0].plot(epochs, large_history["train_loss"], label="Train")
axes[0].plot(epochs, large_history["val_loss"], label="Validation")
axes[0].set_title("Baseline CNN Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(epochs, large_history["train_acc"], label="Train")
axes[1].plot(epochs, large_history["val_acc"], label="Validation")
axes[1].set_title("Baseline CNN Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()

for ax in axes:
    ax.set_xticks(list(epochs))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "regularization_comparison.png", dpi=300)
plt.close()

print("\nRegularization comparison:")
print(comparison_df.round(3).to_string(index=False))

# print("\nTask 2 outputs saved to:", OUTPUT_DIR)
print("Generated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)
