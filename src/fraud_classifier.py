"""Random Forest fraud classifier on a synthetic, imbalanced dataset.

The six feature names (Amount, TimeGap, and so on) are only labels.
sklearn's make_classification fills them with continuous values, not
real transaction fields.
"""

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns


def build_data():
    X, y = make_classification(
        n_samples=5000,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=2,
        weights=[0.9, 0.1],
        random_state=42,
    )
    df = pd.DataFrame(
        X,
        columns=[
            "Amount",
            "TimeGap",
            "LocationCode",
            "DeviceType",
            "Frequency",
            "MerchantCode",
        ],
    )
    df["Fraudulent"] = y
    return df


def train(df):
    X = df.drop("Fraudulent", axis=1)
    y = df["Fraudulent"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X, X_train, X_test, y_train, y_test, y_pred


def plot_confusion(y_test, y_pred, path=None):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legit (0)", "Fraud (1)"],
        yticklabels=["Legit (0)", "Fraud (1)"],
        ax=ax,
        annot_kws={"size": 16},
        cbar=True,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Fraud Detection Confusion Matrix")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig, cm


def main():
    df = build_data()
    print("Synthetic fraud data (first five rows)")
    print(df.head().to_string())
    print()
    counts = df["Fraudulent"].value_counts().sort_index()
    n_fraud = int(counts.get(1, 0))
    n_legit = int(counts.get(0, 0))
    print(f"Class counts:  legit = {n_legit}    fraud = {n_fraud}"
          f"    ({n_fraud / len(df) * 100:.1f}% fraud)")
    print()

    model, X, X_train, X_test, y_train, y_test, y_pred = train(df)
    print(f"Train rows: {len(X_train)}    Test rows: {len(X_test)}"
          f"    Fraud in the test set: {int(y_test.sum())}")
    print()
    print("Classification report")
    print(classification_report(y_test, y_pred, digits=2))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix  (rows = actual, columns = predicted)")
    print(f"                   Pred legit    Pred fraud")
    print(f"    Actual legit       {cm[0, 0]:5d}          {cm[0, 1]:5d}")
    print(f"    Actual fraud       {cm[1, 0]:5d}          {cm[1, 1]:5d}")
    print()
    print("Feature importance")
    imp = pd.Series(model.feature_importances_, index=X.columns)
    imp = imp.sort_values(ascending=False)
    for name, value in imp.items():
        print(f"    {name:14s}  {value:.4f}")

    plot_confusion(y_test, y_pred)
    plt.show()


if __name__ == "__main__":
    main()
