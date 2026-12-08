# MLNN Assignment 3 – CIFAR-10

## Overview

This project explores neural network approaches for CIFAR-10 image classification through four experiments.

## Project Structure

- `scripts/`: Python scripts for reproducing the analyses and figures.
- `results/`: Generated figures (PNG) and numerical results (CSV), organized by task.
- `notebooks/`: Notebook workspace.

## Tasks

### Task 1 – CNN vs. MLP
Comparison of CNN and MLP architectures in classification performance, model complexity, and computational efficiency.

### Task 2 – Overfitting Analysis
Investigation of overfitting and comparison of dropout and weight decay.

### Task 3 – Data Augmentation
Evaluation of image augmentation techniques and their effects on CNN performance.

### Task 4 – Feature Consistency
Exploration of feature consistency between original and augmented image representations.

## Requirements

- Python 3
- PyTorch
- torchvision
- NumPy
- Matplotlib
- pandas
- scikit-learn

## Reproducibility

The Python scripts use saved model checkpoints and CIFAR-10 data to reproduce the analyses and figures. Checkpoint files and the dataset are not included in this repository.