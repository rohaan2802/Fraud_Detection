# Fraud Detection – Random Forest, K-Means and Sales Regression

**Three short sklearn demos in one repository: a Random Forest fraud classifier on synthetic imbalanced data, K-Means customer segmentation, and a linear regression of sales on advertising spend.**

[![Python](https://img.shields.io/badge/Python-3.11%2B-7a1f3d?style=for-the-badge&logo=python&logoColor=white)](https://github.com/rohaan2802/Fraud_Detection)
[![sklearn](https://img.shields.io/badge/scikit--learn-1.9.1-e8a07a?style=for-the-badge)](https://github.com/rohaan2802/Fraud_Detection)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

---

## Live Links

| What | Link |
|------|------|
| Repository | [https://github.com/rohaan2802/Fraud_Detection](https://github.com/rohaan2802/Fraud_Detection) |
| Website (GitHub Pages) | [https://rohaan2802.github.io/Fraud_Detection/](https://rohaan2802.github.io/Fraud_Detection/) |
| Download (ZIP) | [https://github.com/rohaan2802/Fraud_Detection/archive/refs/heads/main.zip](https://github.com/rohaan2802/Fraud_Detection/archive/refs/heads/main.zip) |

---

## Table of Contents

1. [Live Links](#live-links)
2. [Overview](#overview)
3. [What's Inside](#whats-inside)
4. [Fraud Classification (Random Forest)](#fraud-classification-random-forest)
5. [Customer Segmentation (K-Means)](#customer-segmentation-k-means)
6. [Sales Regression](#sales-regression)
7. [Folder Structure](#folder-structure)
8. [How to Run](#how-to-run)
9. [Screenshots](#screenshots)
10. [License](#license)
11. [Author](#author)

---

## Overview

This repository holds three independent sklearn demos I wrote in a Jupyter notebook and later also as plain Python scripts. Each part builds its own synthetic table in code, so there is no CSV to download and the three parts do not share data or a fitted model.

1. **Fraud classification** — `make_classification` with about 10% of the rows labelled fraud, then a Random Forest (100 trees). The useful number is fraud recall on the test set, which is 0.61 at precision 0.90.
2. **Customer segmentation** — 200 customers with age, annual income and spending score, scaled and clustered with K-Means (`k=4`). The printed summaries are the actual group means.
3. **Sales regression** — a straight line fitted to simulated advertising spend and sales. The simulated noise is large, so R² on the test set is 0.40.

The fraud column names (`Amount`, `TimeGap`, `LocationCode`, `DeviceType`, `Frequency`, `MerchantCode`) are only labels. The values come from sklearn and are not real transactions.

I recorded the metrics below with Python 3.13 and the versions in `requirements.txt`. Seeds are fixed (`random_state=42`), so a fresh run should match these numbers.

---

## What's Inside

| Section | Path | What's in it |
|---------|------|----------------|
| Fraud classifier | [src/fraud_classifier.py](src/fraud_classifier.py) | Random Forest on 5,000 synthetic rows |
| Customer segmentation | [src/customer_segmentation.py](src/customer_segmentation.py) | K-Means, k=4, 200 customers |
| Sales regression | [src/sales_regression.py](src/sales_regression.py) | Linear regression, 100 rows |
| Notebook | [notebooks/fraud_detection.ipynb](notebooks/fraud_detection.ipynb) | The same three parts, with plots |
| Website | [index.html](index.html) | GitHub Pages site for this repo |
| Screenshots | [screenshots/](screenshots/) | 18 pictures, all 1600×1000 |

---

## Fraud Classification (Random Forest)

`sklearn.datasets.make_classification` is called with `n_samples=5000`, `n_features=6`, `n_informative=4`, `n_redundant=0`, `n_classes=2`, `weights=[0.9, 0.1]` and `random_state=42`. That gives 4,483 legitimate rows and 517 fraud rows (10.3%). The data is split 80/20 (`test_size=0.2`, `random_state=42`): 4,000 train rows and 1,000 test rows, of which 116 are fraud.

The model is `RandomForestClassifier(n_estimators=100, random_state=42)`, default Gini splits. On the test set:

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| 0 (legit) | 0.95 | 0.99 | 0.97 | 884 |
| 1 (fraud) | 0.90 | 0.61 | 0.73 | 116 |
| accuracy | | | 0.95 | 1,000 |
| macro avg | 0.92 | 0.80 | 0.85 | 1,000 |
| weighted avg | 0.95 | 0.95 | 0.94 | 1,000 |

Confusion matrix (rows are actual, columns are predicted):

|  | Pred legit | Pred fraud |
|--|------------|------------|
| Actual legit | 876 | 8 |
| Actual fraud | 45 | 71 |

71 of 116 fraud rows are caught; 45 are missed; 8 legitimate rows are flagged. Overall accuracy is high because most rows are legitimate. Feature importance from the fitted forest: `MerchantCode` 0.2719, `DeviceType` 0.2311, `TimeGap` 0.1995, `Frequency` 0.1574, `Amount` 0.0722, `LocationCode` 0.0679.

```bash
python src/fraud_classifier.py
```

```
Class counts:  legit = 4483    fraud = 517    (10.3% fraud)

Train rows: 4000    Test rows: 1000    Fraud in the test set: 116

              precision    recall  f1-score   support

           0       0.95      0.99      0.97       884
           1       0.90      0.61      0.73       116

    accuracy                           0.95      1000
   macro avg       0.92      0.80      0.85      1000
weighted avg       0.95      0.95      0.94      1000
```

---

## Customer Segmentation (K-Means)

200 rows, `random_state=42`. Age is an integer from 18 to 64, annual income from 20,000 to 149,999, spending score from 1 to 99. The three columns are passed through `StandardScaler`, then `KMeans(n_clusters=4, random_state=42, n_init=10)`.

The script prints the actual group means. Cluster ids 0–3 are arbitrary labels from K-Means; they only mean something once you look at those averages.

| Cluster | Count | Mean age | Mean income | Mean spending score |
|---------|-------|----------|-------------|---------------------|
| 0 | 46 | 29.93 | 40,391.67 | 40.48 |
| 1 | 62 | 51.87 | 94,383.11 | 79.35 |
| 2 | 53 | 30.70 | 121,369.11 | 44.81 |
| 3 | 39 | 53.69 | 78,402.64 | 22.77 |

- Cluster 0 — younger (age 30), lowest income (~40k), moderate spend (40)
- Cluster 1 — older (age 52), mid-high income (~94k), highest spend (79)
- Cluster 2 — younger (age 31), highest income (~121k), moderate spend (45)
- Cluster 3 — older (age 54), mid income (~78k), lowest spend (23)

```bash
python src/customer_segmentation.py
```

---

## Sales Regression

100 rows. Advertising spend is a random integer between 1,000 and 4,999. Sales are generated as:

```text
Sales = 50 + 0.8 × Advertising_Spend + Uniform(1000, 4999)
```

An 80/20 split (80 train, 20 test), then `LinearRegression`. On the test set:

| Quantity | Value |
|----------|--------|
| Intercept | 2592.3477 |
| Slope | 0.95394906 |
| Mean squared error | 1,476,032.8859 |
| RMSE | 1,214.9209 |
| R² | 0.40472595 |

The fitted intercept sits far above the simulated 50 because the noise has a mean of about 3,000, and that offset is absorbed into the intercept. R² of 0.40 matches that noise: spend explains some of the variance, not most of it. MSE is large because sales themselves are in the thousands.

```bash
python src/sales_regression.py
```

```
Intercept:           2592.3477
Coefficient (slope): 0.95394906
Mean squared error:  1476032.8859
RMSE:                1214.9209
R-squared:           0.40472595
```

---

## Folder Structure

```text
Fraud_Detection/
├── src/
│   ├── fraud_classifier.py
│   ├── customer_segmentation.py
│   └── sales_regression.py
├── notebooks/
│   └── fraud_detection.ipynb
├── screenshots/
├── assets/
│   ├── css/style.css
│   ├── js/main.js
│   ├── favicon.svg
│   └── og-image.png
├── index.html
├── requirements.txt
├── LICENSE
├── README.md
├── .gitignore
├── .gitattributes
└── .nojekyll
```

---

## How to Run

Python 3.11 or newer. I used Python 3.13.

```bash
git clone https://github.com/rohaan2802/Fraud_Detection.git
cd Fraud_Detection
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then either run a script:

```bash
python src/fraud_classifier.py
python src/customer_segmentation.py
python src/sales_regression.py
```

or open the notebook (Jupyter is not in `requirements.txt` because the scripts do not need it):

```bash
pip install jupyter
jupyter notebook notebooks/fraud_detection.ipynb
```

There is nothing extra to download. A plot window opens at the end of each script; close it to return to the terminal. On a machine without a display, the numbers still print and matplotlib may warn that it cannot show the figure.

---

## Screenshots

### 1. Repository Folder Structure

![Repository folder structure](screenshots/01-repository-structure.png)

### 2. Synthetic Fraud Data

![Synthetic fraud data](screenshots/02-fraud-sample-data.png)

### 3. Classification Report

![Classification report](screenshots/03-fraud-classification-report.png)

### 4. Confusion Matrix

![Confusion matrix](screenshots/04-fraud-confusion-matrix.png)

### 5. Feature Importance

![Feature importance](screenshots/05-fraud-feature-importance.png)

### 6. Sample Customer Data

![Sample customer data](screenshots/06-customer-sample-data.png)

### 7. K-Means Clusters

![K-Means clusters](screenshots/07-customer-clusters-plot.png)

### 8. Cluster Means

![Cluster means](screenshots/08-customer-cluster-means.png)

### 9. Sample Sales Data

![Sample sales data](screenshots/09-sales-sample-data.png)

### 10. Regression Metrics

![Regression metrics](screenshots/10-sales-metrics.png)

### 11. Fitted Regression Line

![Fitted regression line](screenshots/11-sales-regression-plot.png)

### 12. Notebook Overview

![Notebook overview](screenshots/12-notebook-overview.png)

### 13. Website Home (Dark Theme)

![Website home, dark theme](screenshots/13-website-hero-dark.png)

### 14. Website Home (Light Theme)

![Website home, light theme](screenshots/14-website-hero-light.png)

### 15. Live Links on the Website

![Live Links on the website](screenshots/15-website-live-links.png)

### 16. Website on a Phone

![Website on a phone](screenshots/16-website-mobile.png)

### 17. Screenshots Gallery

![Screenshots gallery](screenshots/17-website-gallery.png)

### 18. How to Run

![How to run](screenshots/18-website-how-to-run.png)

---

## License

This project is under the [MIT License](LICENSE).

---

## Author

**Mohammad Rohaan**
BS Computer Science – FAST-NUCES
Roll no. 22I-2327

- GitHub: [@rohaan2802](https://github.com/rohaan2802)
- Email: [m.rohaanarshad@gmail.com](mailto:m.rohaanarshad@gmail.com)
