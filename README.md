# Iris Classification Benchmark

A comprehensive machine learning project that trains and compares multiple classification algorithms on the Iris dataset.

## Overview

This project demonstrates the implementation and evaluation of four different machine learning classifiers:
- **K-Nearest Neighbors (KNN)**
- **Support Vector Machine (SVM)**
- **Logistic Regression**
- **Decision Tree**

Each model is trained, tested, and evaluated using standard machine learning metrics.

## Features

- Data loading and exploration from the Iris dataset
- Train-test split with stratification (80-20 split)
- Feature scaling using StandardScaler
- Multiple classification algorithms
- Comprehensive model evaluation including:
  - Accuracy scores
  - Detailed classification reports (precision, recall, F1-score)
  - Confusion matrices
- Comparative performance table

## Results

All models achieve strong performance on the Iris classification task:

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-score (Macro) |
|-------|----------|-------------------|----------------|------------------|
| KNN | 93.33% | 0.94 | 0.93 | 0.93 |
| SVM | **96.67%** | 0.97 | 0.97 | 0.97 |
| Logistic Regression | 93.33% | 0.93 | 0.93 | 0.93 |
| Decision Tree | 93.33% | 0.93 | 0.93 | 0.93 |

**Best Performer:** SVM with 96.67% accuracy

## Requirements

- numpy
- pandas
- scikit-learn
- matplotlib

## Usage

```bash
python ML-Assignment.py
```

The script will:
1. Load and explore the Iris dataset
2. Display dataset statistics and class distribution
3. Train all four classifiers
4. Display performance metrics for each model
5. Generate confusion matrices for visual analysis
6. Output a comparison table


## Dataset

The project uses the classic Iris dataset containing:
- **150 samples** across 3 flower species
- **4 features** (sepal length, sepal width, petal length, petal width)
- **3 classes** (Setosa, Versicolor, Virginica)
