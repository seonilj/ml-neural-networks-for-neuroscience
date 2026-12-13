
# Reproduce Task 4 feature consistency results using saved checkpoints

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import random
import numpy as np

# Set random seeds for reproducibility
SEED = 1

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# Set project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
DATA_DIR = PROJECT_DIR.parent / "data"
RESULT_DIR = PROJECT_DIR / "results" / "task4"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TASK1_PATH = CHECKPOINT_DIR / "task1_models_results.pth"
TASK4_PATH = CHECKPOINT_DIR / "task4_feature_consistency_results.pth"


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


# Define the feature consistency model
class FeatureConsistencyModel(nn.Module):
    def __init__(self, baseline_model):
        super().__init__()
        self.cnn = baseline_model

    def forward(self, x):
        feature_map = self.cnn.features(x)
        logits = self.cnn.classifier(feature_map)
        feature_vector = F.adaptive_avg_pool2d(
            feature_map, 1
        ).flatten(1)

        return logits, feature_vector


# Load saved checkpoints
task1_checkpoint = torch.load(
    TASK1_PATH,
    map_location=device,
    weights_only=False
)

task4_checkpoint = torch.load(
    TASK4_PATH,
    map_location=device,
    weights_only=False
)

baseline_model = CNN().to(device)
baseline_model.load_state_dict(task1_checkpoint["cnn_model"])

feature_model = FeatureConsistencyModel(
    CNN()
).to(device)

feature_model.load_state_dict(
    task4_checkpoint["feature_model_state_dict"]
)

baseline_model.eval()
feature_model.eval()

print("Task 1 and Task 4 models loaded successfully.")
print("Device:", device)


# Define the original and augmented test transformations
original_transform = transforms.ToTensor()

augmentation_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.RandomResizedCrop(32, scale=(0.8, 1.0)),
    transforms.ToTensor()
])

# Create test datasets and loaders
original_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=False,
    transform=original_transform
)

augmented_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=False,
    transform=augmentation_transform
    )

# Build ONE fixed augmented test set
torch.manual_seed(123)

imgs, labels = zip(
    *[augmented_dataset[i]
      for i in range(len(augmented_dataset))]
)

fixed_aug = torch.utils.data.TensorDataset(
    torch.stack(imgs),
    torch.tensor(labels)
)

original_loader = DataLoader(
    original_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=2
)

augmented_loader = DataLoader(
    fixed_aug,
    batch_size=128,shuffle=False
    )

# Evaluate both models on the same input batches
def compare_models(loader):
    baseline_correct = 0
    feature_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            baseline_logits = baseline_model(images)
            feature_logits, _ = feature_model(images)

            baseline_correct += (
                baseline_logits.argmax(dim=1) == labels
            ).sum().item()

            feature_correct += (
                feature_logits.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

    return (
        baseline_correct / total * 100,
        feature_correct / total * 100
    )


# Evaluate original and augmented test images
baseline_original, feature_original = compare_models(original_loader)
baseline_augmented, feature_augmented = compare_models(augmented_loader)

results = pd.DataFrame({
    "Model": ["Baseline CNN", "Feature Consistency CNN"],
    "Original Test Accuracy (%)": [
        baseline_original, feature_original
    ],
    "Augmented Test Accuracy (%)": [
        baseline_augmented, feature_augmented
    ]
})

results["Performance Drop (percentage points)"] = (
    results["Original Test Accuracy (%)"]
    - results["Augmented Test Accuracy (%)"]
)

results.to_csv(
    RESULT_DIR / "feature_consistency_comparison.csv",
    index=False
)

print("\nTask 4 comparison:")
print(results.to_string(index=False))


# Plot feature consistency training history
history = task4_checkpoint["feature_consistency_history"]
epochs = range(1, len(history["train_loss"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(epochs, history["train_loss"], marker="o", label="Total Loss")
axes[0].plot(
    epochs,
    history["classification_loss"],
    marker="o",
    label="Classification Loss"
)
axes[0].plot(
    epochs,
    history["consistency_loss"],
    marker="o",
    label="Consistency Loss"
)
axes[0].set_title("Feature Consistency Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(
    epochs,
    history["train_accuracy"],
    marker="o",
    label="Training Accuracy"
)
axes[1].set_title("Feature Consistency Training Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()

plt.tight_layout()
plt.savefig(
    RESULT_DIR / "feature_consistency_training.png",
    dpi=300
)
plt.close()


# Plot original and augmented test accuracy
fig, ax = plt.subplots(figsize=(8, 5))

x = range(2)
width = 0.35

ax.bar(
    [i - width / 2 for i in x],
    [baseline_original, baseline_augmented],
    width,
    label="Baseline CNN"
)

ax.bar(
    [i + width / 2 for i in x],
    [feature_original, feature_augmented],
    width,
    label="Feature Consistency CNN"
)

ax.set_xticks(list(x))
ax.set_xticklabels(["Original Test", "Augmented Test"])
ax.set_ylabel("Accuracy (%)")
ax.set_title("Robustness Comparison")
ax.legend()

plt.tight_layout()
plt.savefig(
    RESULT_DIR / "feature_consistency_comparison.png",
    dpi=300
)
plt.close()


# Print final performance drops
print("\nRobustness summary:")
for _, row in results.iterrows():
    print(
        f"{row['Model']}: "
        f"Performance drop = "
        f"{row['Performance Drop (percentage points)']:.2f} percentage points"
    )

# print("\nTask 4 outputs saved to:", RESULT_DIR)
