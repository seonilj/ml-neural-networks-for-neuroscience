
# Reproduce Task 1 results and figures using saved model checkpoints

import os
import time
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import random

# Set random seeds for reproducibility
SEED = 1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Set project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "task1_models_results.pth"
DATA_DIR = PROJECT_DIR.parent / "data"
RESULT_DIR = PROJECT_DIR / "results" / "task1"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Define the original MLP architecture
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.layers(x)


# Define the original CNN architecture
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# Load saved models and experiment results
checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

mlp_model = MLP().to(device)
cnn_model = CNN().to(device)

mlp_model.load_state_dict(checkpoint["mlp_model"])
cnn_model.load_state_dict(checkpoint["cnn_model"])

mlp_model.eval()
cnn_model.eval()

print("Saved MLP and CNN models loaded successfully.")
print("Device:", device)


# Recreate the CIFAR-10 test DataLoader
test_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=False,
    transform=transforms.ToTensor()
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=2
)

class_names = checkpoint["class_names"]


# Plot training and validation histories
for model_name in ["mlp", "cnn"]:
    history = checkpoint[f"{model_name}_history"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set_title(f"{model_name.upper()} Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train")
    axes[1].plot(epochs, history["val_acc"], label="Validation")
    axes[1].set_title(f"{model_name.upper()} Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()

    for ax in axes:
      ax.set_xticks(list(epochs))

    plt.tight_layout()
    plt.savefig(RESULT_DIR / f"{model_name}_training.png", dpi=300)
    plt.close()


# Visualize the first-layer MLP weight maps
mlp_weights = mlp_model.layers[1].weight.detach().cpu()
mlp_weights = mlp_weights.reshape(-1, 3, 32, 32)

fig, axes = plt.subplots(2, 5, figsize=(12, 5))

for i, ax in enumerate(axes.flat):
    weight_map = mlp_weights[i].abs().mean(dim=0)
    ax.imshow(weight_map, cmap="viridis")
    ax.set_title(f"Neuron {i + 1}")
    ax.axis("off")

plt.suptitle("MLP First-layer Weight Maps")
plt.tight_layout()
plt.savefig(RESULT_DIR / "mlp_weight_maps.png", dpi=300)
plt.close()


# Visualize the first-layer CNN filters
cnn_filters = cnn_model.features[0].weight.detach().cpu()

fig, axes = plt.subplots(4, 8, figsize=(12, 7))

for i, ax in enumerate(axes.flat):
    filt = cnn_filters[i].permute(1, 2, 0)
    filt = (filt - filt.min()) / (filt.max() - filt.min() + 1e-8)
    ax.imshow(filt)
    ax.set_title(f"Filter {i + 1}")
    ax.axis("off")

plt.suptitle("CNN First-layer Filters")
plt.tight_layout()
plt.savefig(RESULT_DIR / "cnn_filters.png", dpi=300)
plt.close()


# Measure inference time and parameter memory
def measure_inference(model, loader):
    model.eval()
    images, _ = next(iter(loader))
    images = images.to(device)

    with torch.no_grad():
        for _ in range(5):
            model(images)

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(30):
            model(images)

    if device.type == "cuda":
        torch.cuda.synchronize()

    return (time.perf_counter() - start) / 30 * 1000


mlp_params = checkpoint["mlp_params"]
cnn_params = checkpoint["cnn_params"]

efficiency = pd.DataFrame({
    "Model": ["MLP", "CNN"],
    "Test Accuracy (%)": [
        checkpoint["mlp_test_acc"] * 100,
        checkpoint["cnn_test_acc"] * 100
    ],
    "Parameters": [mlp_params, cnn_params],
    "Inference time (ms/batch)": [
        measure_inference(mlp_model, test_loader),
        measure_inference(cnn_model, test_loader)
    ],
    "Parameter memory (MB)": [
        mlp_params * 4 / (1024 ** 2),
        cnn_params * 4 / (1024 ** 2)
    ]
})

efficiency.to_csv(RESULT_DIR / "model_comparison.csv", index=False)


# Save learning-rate and cross-validation comparisons
learning_rate_results = pd.DataFrame({
    "Learning Rate": list(checkpoint["mlp_lr_results"].keys()),
    "MLP Validation Accuracy": list(checkpoint["mlp_lr_results"].values()),
    "CNN Validation Accuracy": list(checkpoint["cnn_lr_results"].values())
})

learning_rate_results.to_csv(
    RESULT_DIR / "learning_rate_comparison.csv",
    index=False
)

cv_results = pd.DataFrame({
    "Model": ["MLP", "CNN"],
    "Mean Accuracy (%)": [
        np.mean(checkpoint["mlp_cv_scores"]) * 100,
        np.mean(checkpoint["cnn_cv_scores"]) * 100
    ],
    "Standard Deviation (%)": [
        np.std(checkpoint["mlp_cv_scores"]) * 100,
        np.std(checkpoint["cnn_cv_scores"]) * 100
    ]
})

cv_results.to_csv(RESULT_DIR / "cross_validation_comparison.csv", index=False)


# Print the main comparison results
print("\nModel comparison:")
print(efficiency.to_string(index=False))

print("\nCross-validation comparison:")
print(cv_results.to_string(index=False))
