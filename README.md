<p align="center">
  <img src="https://img.shields.io/badge/Python-3.7+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
</p>

<h1 align="center">SVM Kernel Performance Analysis</h1>
<p align="center">
  <strong>Compare Linear vs RBF SVM classifiers • Reproducible ML experiment</strong>
</p>

---

## Overview

This project is a machine learning experiment that compares the performance of two **Support Vector Machine (SVM)** classifiers using different kernel functions. The goal is to evaluate whether a linear or Radial Basis Function (RBF) kernel yields better classification accuracy on the given dataset.

> **Kernel functions** transform data into a higher-dimensional space, enabling SVMs to find optimal decision boundaries—linear in feature space, non-linear in the original space.

---

## Problem Statement

Given a labeled dataset, we aim to:

| # | Goal |
|---|------|
| 1 | Train two SVM models—**linear** and **RBF** kernels |
| 2 | Evaluate their accuracy on held-out test data |
| 3 | Identify which kernel performs best for this classification task |

---

## Pipeline

```mermaid
flowchart LR
    A[data.csv] --> B[Load & Split]
    B --> C[75% Train]
    B --> D[25% Test]
    C --> E[Linear SVM]
    C --> F[RBF SVM]
    E --> G[Predict]
    F --> G
    G --> H[Accuracy Score]
    H --> I[Best Model]
    style E fill:#4CAF50
    style F fill:#2196F3
```

---

## Dataset

| Property | Value |
|----------|-------|
| **File** | `data.csv` |
| **Target** | `label` (binary: 0 or 1) |
| **Features** | X1, X2, X3, ... (all non-label columns) |
| **Location** | Project root |

The dataset is automatically loaded and split for reproducible experimentation (`random_state=42`).

---

## Methodology

```
┌─────────────────────────────────────────────────────────┐
│  1. Load data.csv                                       │
│  2. X = features, y = label                             │
│  3. train_test_split (75% / 25%)                        │
│  4. Train Linear SVM  →  Predict  →  Accuracy           │
│  5. Train RBF SVM     →  Predict  →  Accuracy           │
│  6. Compare & report best model                         │
└─────────────────────────────────────────────────────────┘
```

### Model Comparison

| Model | Kernel | Best For |
|:-----:|:------:|----------|
| **Linear** | `linear` | Linearly separable data, high-dimensional sparse data |
| **RBF** | `rbf` | Non-linear boundaries, general-purpose default |

The RBF kernel often outperforms on non-linearly separable data by projecting into a higher-dimensional space where a linear separator exists.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the experiment

```bash
python svm_models.py
```

### 3. Sample output

```
----- SVM MODEL RESULTS -----

Linear Kernel Accuracy: 0.94
RBF Kernel Accuracy: 1.00

Best Model: RBF Kernel
```

*Exact values depend on the dataset; run the script to see your results.*

---

## Project Structure

```
svm-kernel-performance-analysis/
├── data.csv              # Dataset (features + label)
├── svm_models.py         # Main script: train, evaluate, compare
├── requirements.txt      # Dependencies
└── README.md
```

---

## Dependencies

- **pandas** — Data loading and manipulation
- **scikit-learn** — SVM, train_test_split, accuracy_score
- **numpy** — Numerical operations (via sklearn)
