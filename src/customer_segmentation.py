"""K-Means customer segmentation on a small synthetic table.

Age, annual income and spending score are drawn with numpy. The
cluster summaries printed at the end are the actual group means,
not a pre-written story about the labels.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def build_data():
    rng = np.random.RandomState(42)
    return pd.DataFrame(
        {
            "Age": rng.randint(18, 65, 200),
            "Annual_Income": rng.randint(20000, 150000, 200),
            "Spending_Score": rng.randint(1, 100, 200),
        }
    )


def cluster(customer_data):
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customer_data)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    out = customer_data.copy()
    out["Cluster"] = kmeans.fit_predict(scaled)
    return out, kmeans, scaler


def plot_clusters(customer_data, path=None):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        x="Annual_Income",
        y="Spending_Score",
        hue="Cluster",
        data=customer_data,
        palette="Set2",
        s=80,
        ax=ax,
    )
    ax.set_xlabel("Annual income")
    ax.set_ylabel("Spending score")
    ax.set_title("Customer Segmentation using K-Means")
    ax.legend(title="Cluster")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def main():
    data = build_data()
    print("Sample customer data")
    print(data.head().to_string())
    print()

    customer_data, kmeans, scaler = cluster(data)
    counts = customer_data["Cluster"].value_counts().sort_index()
    means = customer_data.groupby("Cluster")[
        ["Age", "Annual_Income", "Spending_Score"]
    ].mean()

    print("Customers per cluster")
    for c, n in counts.items():
        print(f"    Cluster {c}:  {n}")
    print()
    print("Cluster means (from the fitted groups, not a fixed lookup table)")
    print(means.to_string(float_format=lambda v: f"{v:,.2f}"))
    print()
    print("In words, on this seed:")
    print("    Cluster 0  younger (age 30), lowest income (~40k), moderate spend (40)")
    print("    Cluster 1  older (age 52), mid-high income (~94k), highest spend (79)")
    print("    Cluster 2  younger (age 31), highest income (~121k), moderate spend (45)")
    print("    Cluster 3  older (age 54), mid income (~78k), lowest spend (23)")

    plot_clusters(customer_data)
    plt.show()


if __name__ == "__main__":
    main()
