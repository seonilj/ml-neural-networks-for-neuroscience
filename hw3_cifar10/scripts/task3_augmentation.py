
# Generate Task 3. Python script: Analyze data augmentation effects on CNN performance

from pathlib import Path
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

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
CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "task3_augmentation_results.pth"
TASK1_CHECKPOINT_PATH = PROJECT_DIR / "checkpoints" / "task1_models_results.pth"
DATA_DIR = PROJECT_DIR.parent / "data"
OUTPUT_DIR = PROJECT_DIR / "results" / "task3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define the CNN architecture used in the original notebook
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

# Load saved model checkpoints
task3_checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

task1_checkpoint = torch.load(
    TASK1_CHECKPOINT_PATH,
    map_location=device,
    weights_only=False
)

baseline_model = CNN().to(device)
augmented_model = CNN().to(device)

baseline_model.load_state_dict(task1_checkpoint["cnn_model"])
augmented_model.load_state_dict(task3_checkpoint["augmented_cnn_model"])

baseline_model.eval()
augmented_model.eval()

class_names = task3_checkpoint["class_names"]
augmented_history = task3_checkpoint["augmented_history"]

print("Baseline and augmented CNN models loaded successfully.")
print("Device:", device)

# Create the standard CIFAR-10 test loader
test_transform = transforms.ToTensor()

test_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=False,
    download=False,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=128,
    shuffle=False,
    num_workers=2,
    pin_memory=torch.cuda.is_available()
)

# Evaluate a model on the test dataset
def evaluate_model(model, loader):
    criterion = nn.CrossEntropyLoss()
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())

    return (
        total_loss / total,
        correct / total,
        all_labels,
        all_predictions
    )

# Evaluate both models on the same unaugmented test images
baseline_loss, baseline_acc, baseline_labels, baseline_predictions = (
    evaluate_model(baseline_model, test_loader)
)

augmented_loss, augmented_acc, augmented_labels, augmented_predictions = (
    evaluate_model(augmented_model, test_loader)
)

print("\nTest performance:")
print(f"Baseline CNN Accuracy: {baseline_acc * 100:.2f}%")
print(f"Augmented CNN Accuracy: {augmented_acc * 100:.2f}%")
print(f"Accuracy Difference: {(augmented_acc - baseline_acc) * 100:.2f} percentage points")

# Save test performance comparison
comparison_df = pd.DataFrame({
    "Model": ["Baseline CNN", "Augmented CNN"],
    "Test Accuracy (%)": [baseline_acc * 100, augmented_acc * 100],
    "Test Loss": [baseline_loss, augmented_loss]
})

comparison_df.to_csv(
    OUTPUT_DIR / "augmentation_test_comparison.csv",
    index=False
)

# Plot augmented CNN training history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

epochs = range(1, len(augmented_history["train_loss"]) + 1)

axes[0].plot(epochs, augmented_history["train_loss"], label="Train")
axes[0].plot(epochs, augmented_history["val_loss"], label="Validation")
axes[0].set_title("Augmented CNN Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Loss")
axes[0].legend()

axes[1].plot(epochs, augmented_history["train_acc"], label="Train")
axes[1].plot(epochs, augmented_history["val_acc"], label="Validation")
axes[1].set_title("Augmented CNN Accuracy")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Accuracy")
axes[1].legend()

for ax in axes:
    ax.set_xticks(list(epochs))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "augmented_training_curves.png", dpi=300)
plt.close()

# Visualize individual augmentation transformations
visual_dataset = datasets.CIFAR10(
    root=str(DATA_DIR),
    train=True,
    download=False,
    transform=transforms.ToTensor()
)

sample_image, _ = visual_dataset[0]
sample_image = transforms.ToPILImage()(sample_image)

augmentation_transforms = {
    "Random Crop": transforms.RandomCrop(32, padding=4),
    "Rotation": transforms.RandomRotation(15),
    "Zoom": transforms.RandomResizedCrop(
        32,
        scale=(0.8, 1.0),
        interpolation=InterpolationMode.BILINEAR
    ),
    "Horizontal Flip": transforms.RandomHorizontalFlip(p=1.0),
    "Vertical Flip": transforms.RandomVerticalFlip(p=1.0)
}

fig, axes = plt.subplots(1, 6, figsize=(15, 3))

axes[0].imshow(sample_image)
axes[0].set_title("Original")

for ax, (name, transform) in zip(axes[1:], augmentation_transforms.items()):
    ax.imshow(transform(sample_image))
    ax.set_title(name)

for ax in axes:
    ax.axis("off")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "augmentation_examples.png", dpi=300)
plt.close()

# Generate confusion matrices for both models
baseline_cm = confusion_matrix(
    baseline_labels,
    baseline_predictions
)

augmented_cm = confusion_matrix(
    augmented_labels,
    augmented_predictions
)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

ConfusionMatrixDisplay(
    baseline_cm,
    display_labels=class_names
).plot(ax=axes[0], xticks_rotation=45, colorbar=False)

axes[0].set_title("Baseline CNN")

ConfusionMatrixDisplay(
    augmented_cm,
    display_labels=class_names
).plot(ax=axes[1], xticks_rotation=45, colorbar=False)

axes[1].set_title("Augmented CNN")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "augmentation_confusion_matrices.png", dpi=300)
plt.close()

print("\nTest comparison:")
print(comparison_df.round(3).to_string(index=False))

# print("\nTask 3 outputs saved to:", OUTPUT_DIR)
print("Generated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(file.name)
