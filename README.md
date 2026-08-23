# Fraud Detection

Supervised and unsupervised machine-learning demos for fraud detection, customer segmentation, and sales forecasting — implemented in a single Jupyter notebook with scikit-learn.

## Overview

Compact end-to-end notebook covering three analytics workflows:

1. **Supervised fraud detection** — binary classification on a synthetic fraud dataset  
2. **Unsupervised customer segmentation** — K-Means clustering on simulated customer profiles  
3. **Sales prediction** — linear regression relating advertising spend to sales  

All datasets are generated in-code (no external downloads).

## Notebook

| File | Description |
|------|-------------|
| `Supervised_learning_for_fraud_detection.ipynb` | Main notebook (6 cells): fraud classification, K-Means segmentation, sales regression |

## Pipeline

### 1. Supervised fraud detection

- Synthetic binary data via `sklearn.datasets.make_classification` (5,000 samples, 6 features)
- **Random Forest Classifier**
- Classification report + confusion matrix
- Matplotlib / Seaborn plots

### 2. Customer segmentation

- Simulated features: `Age`, `Annual_Income`, `Spending_Score`
- `StandardScaler` + **K-Means**
- Scatter plots and segment summaries

### 3. Sales prediction

- Synthetic advertising spend → sales (linear signal + noise)
- `LinearRegression` with **MSE** and **R²**

## Tech Stack

Python 3 · pandas · NumPy · Matplotlib · Seaborn · scikit-learn (`RandomForestClassifier`, `KMeans`, `LinearRegression`, `StandardScaler`, `train_test_split`, `make_classification`)

## Getting Started

```bash
pip install scikit-learn pandas matplotlib seaborn jupyter
jupyter notebook Supervised_learning_for_fraud_detection.ipynb
```

## Project Structure

```
Fraud_Detection/
└── Supervised_learning_for_fraud_detection.ipynb
```

## Notes

Synthetic data only — educational demo, not a production fraud system.

## Author

[rohaan2802](https://github.com/rohaan2802)
