# Fraud Detection — Random Forest, K-Means, and Sales Regression

One Jupyter notebook with **three independent analytics demos**: supervised **fraud classification** (Random Forest on synthetic imbalanced data), unsupervised **customer segmentation** (K-Means), and **sales vs advertising** linear regression. All datasets are generated in-code (no CSV downloads). Educational notebook by **Mohammad Rohaan ([rohaan2802](https://github.com/rohaan2802))**; not a production fraud stack.

## Table of contents

- [Problem statement / academic context](#problem-statement--academic-context)
- [Features](#features)
- [Architecture / design](#architecture--design)
- [Algorithms and data structures](#algorithms-and-data-structures)
- [File-by-file reference](#file-by-file-reference)
- [Data formats / schemas](#data-formats--schemas)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Prerequisites and install](#prerequisites-and-install)
- [How to build and run](#how-to-build-and-run)
- [Usage walkthrough](#usage-walkthrough)
- [Configuration / constants](#configuration--constants)
- [Results / metrics](#results--metrics)
- [Controls / CLI](#controls--cli)
- [Known limitations / bugs](#known-limitations--bugs)
- [How to extend](#how-to-extend)
- [Author](#author)

## Problem statement / academic context

Show three sklearn workflows that often appear together in “applied ML” labs:

1. **Supervised fraud detection** — binary labels, class imbalance (~10% fraud), ensemble classifier, precision/recall on the minority class, confusion-matrix heatmap.
2. **Unsupervised segmentation** — scale three customer attributes, fit K-Means (k=4), name the clusters in a lookup table.
3. **Sales prediction** — simple linear model `Sales ~ Advertising_Spend` with noise, MSE and R².

There is no shared database and no streaming fraud engine. Feature names like `Amount` and `MerchantCode` are **cosmetic labels** on `make_classification` Gaussians, not real money or MCC codes.

## Features

- Cell 0 markdown title: “Supervised learning for fraud detection”.
- Cell 1: `!pip install scikit-learn pandas matplotlib seaborn`, then the full fraud pipeline.
- Cell 2–3: K-Means customer demo (`n_init=10`).
- Cell 4–5: advertising linear regression and scatter + fitted line.

Executed environment (Colab stream): scikit-learn **1.6.1**, pandas **2.2.2**, matplotlib **3.10.0**, seaborn **0.13.2**, numpy **2.0.2**.

## Architecture / design

Three **disconnected** cells; variables are not reused across parts (`model` is RF then later a new `LinearRegression` also named `model`).

```
Part 1  make_classification → DataFrame → train_test_split
        → RandomForestClassifier(100 trees) → classification_report + heatmap

Part 2  randint Age/Income/Score (n=200) → StandardScaler → KMeans(k=4)
        → scatter Annual_Income vs Spending_Score hue=Cluster
        → hardcoded meaning table (not computed from cluster centers)

Part 3  advertising_spend ~ U{1000..4999}, sales = 50 + 0.8*spend + U{1000..4999}
        → LinearRegression → intercept, coef, MSE, R² → plot
```

## Algorithms and data structures

### 1. Random Forest fraud classifier

`sklearn.datasets.make_classification`:

- `n_samples=5000`, `n_features=6`, `n_informative=4`, `n_redundant=0`
- `n_classes=2`, `weights=[0.9, 0.1]` → about 10% class 1
- `random_state=42`

Columns: `Amount`, `TimeGap`, `LocationCode`, `DeviceType`, `Frequency`, `MerchantCode`, target `Fraudulent`.

`RandomForestClassifier(n_estimators=100, random_state=42)` — default `max_depth=None`, Gini splits, bootstrap. Test size 0.2 → **1000** test rows.

### 2. K-Means

Features standardized (mean 0, var 1). `KMeans(n_clusters=4, random_state=42, n_init=10)`. Cluster **labels 0–3** are arbitrary; the notebook’s English names (Budget / Premium / Careful / Young) are a **fixed dictionary**, not `groupby.mean()` of income/spend. They may not match the actual centers on this seed.

### 3. OLS sales

True simulation: \( \mathrm{Sales} = 50 + 0.8 \times \mathrm{AdSpend} + \varepsilon \), \(\varepsilon\) uniform integer 1000–4999 (very large noise vs the 0.8 slope). Fitted slope on the 80/20 split is **0.954**, intercept **2592.3** (the intercept absorbs the mean of the huge noise). R² **0.40** on test — ad spend explains some but not most variance.

## File-by-file reference

| File | Description |
|------|-------------|
| `Supervised_learning_for_fraud_detection.ipynb` | All three parts (6 cells). |

No CSV, no saved `.pkl`.

## Data formats / schemas

**Fraud (synthetic) example head from the notebook:**

| Amount | TimeGap | LocationCode | DeviceType | Frequency | MerchantCode | Fraudulent |
|--------|---------|--------------|------------|-----------|--------------|------------|
| 0.461 | 0.851 | −1.876 | −1.597 | −0.677 | −0.067 | 0 |

Values are **z-like continuous** features from `make_classification`, not currency.

**Customers:** `Age` 18–64, `Annual_Income` 20000–149999, `Spending_Score` 1–99, n=200, `seed=42`. Sample row 0: Age 56, income 72733, score 93.

**Sales:** 100 rows, `Advertising_Spend` int 1000–4999, `Sales` float (e.g. 4174 → 6838.2).

## Tech stack

- Python 3 / Jupyter (Colab magics `!pip install`)
- pandas, numpy, matplotlib, seaborn
- sklearn: `make_classification`, `train_test_split`, `RandomForestClassifier`, `classification_report`, `confusion_matrix`, `KMeans`, `StandardScaler`, `LinearRegression`, `mean_squared_error`, `r2_score`

## Project structure

```
Fraud_Detection/
└── Supervised_learning_for_fraud_detection.ipynb
```

## Prerequisites and install

```bash
pip install scikit-learn pandas matplotlib seaborn jupyter numpy
```

Skip the notebook’s `!pip install` on a local machine if packages already exist.

## How to build and run

```bash
cd Fraud_Detection
jupyter notebook Supervised_learning_for_fraud_detection.ipynb
```

Run cells top to bottom. Part 1’s pip cell is slow the first time in Colab; parts 2–3 re-import libraries and do not need part 1’s fitted RF.

## Usage walkthrough

1. **Fraud:** read `df_fraud.head()`, then the classification report and blue heatmap titled “Fraud Detection Confusion Matrix”. Focus on **class 1 recall** (fraud caught) vs precision (false alarms).
2. **Segmentation:** inspect the four-color scatter (income vs spending). Read the printed meaning table with skepticism — verify with `customer_data.groupby('Cluster').mean()` if you need real personas.
3. **Sales:** print intercept/coefficient/MSE/R²; blue test scatter vs red predicted line.

## Configuration / constants

| Item | Value |
|------|-------|
| Fraud n | 5000 |
| Fraud weights | 90% / 10% |
| RF trees | 100 |
| Split | `test_size=0.2`, `random_state=42` |
| K-Means k | 4, `n_init=10`, `seed=42` |
| Customers n | 200 |
| Sales n | 100 |
| Sales slope (simulated) | 0.8 |
| Sales intercept (simulated) | 50 |
| Noise | `randint(1000, 5000)` added to sales |

## Results / metrics

**Fraud RF (test n=1000, 884 non-fraud / 116 fraud) — executed report:**

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| 0 (legit) | 0.95 | 0.99 | 0.97 | 884 |
| 1 (fraud) | **0.90** | **0.61** | **0.73** | 116 |
| accuracy | | | **0.95** | 1000 |
| macro avg | 0.92 | 0.80 | 0.85 | |
| weighted avg | 0.95 | 0.95 | 0.94 | |

High overall accuracy is easy with 90% negatives; the useful number is **fraud recall 0.61** (about 39% of fraud missed) at precision 0.90.

**K-Means:** four clusters plotted; printed meanings:

| Cluster | Stated meaning |
|---------|----------------|
| 0 | Budget: low income, low spending |
| 1 | Premium: high income, high spending |
| 2 | Careful: high income, low spending |
| 3 | Young/active: low–medium income, high spending |

**Sales LR (test):**

| Quantity | Value |
|----------|--------|
| Intercept | **2592.3477069110827** |
| Coefficient (slope) | **[0.95394906]** |
| MSE | **1476032.885910144** |
| R² | **0.40472594830793285** |

MSE is huge because Sales is thousands; R² ≈ 0.40 matches the large additive noise.

## Controls / CLI

None. Heatmap `cmap="Blues"`, `annot=True`, `fmt="d"`. K-Means palette `Set2`, point size 80.

## Known limitations / bugs

- **Synthetic fraud features are not transactional.** You cannot interpret “Amount” as dollars.
- **No class_weight='balanced'** or undersampling; RF still gets recall 0.61 on the minority class.
- **Cluster labels vs story table** are not derived from centers — possible mismatch.
- **Sales intercept 2592 vs simulated 50** because noise mean is ~3000; the model is not recovering the data-generating intercept.
- Cell 1 `!pip` is Colab-specific; local Jupyter may treat it as a shell magic.
- Confusion matrix axes are unlabeled 0/1 (no “Fraud/Legit” tick labels).
- Filename says “Supervised” but two of three parts are unsupervised / regression.
- Not suitable for real AML/fraud deployment (no concept drift, no explainability beyond RF, no cost-sensitive threshold).

## How to extend

- Replace `make_classification` with a public set (e.g. credit-card fraud) and report PR-AUC.
- `class_weight='balanced'` or SMOTE; threshold tuning on predicted probabilities.
- Choose k with inertia / silhouette; label clusters from sorted `cluster_centers_`.
- Multivariate sales (TV, radio, web) and residual plots.
- `joblib.dump` the RF if you need a demo API.

## Author

**Mohammad Rohaan** · [rohaan2802](https://github.com/rohaan2802)
