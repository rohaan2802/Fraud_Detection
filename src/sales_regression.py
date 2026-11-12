"""Simple linear regression: sales against advertising spend.

The data is simulated as  Sales = 50 + 0.8 * spend + noise,  where
the noise is a large uniform integer (1000 to 4999). That noise is
why the fitted intercept sits far above 50 and R-squared is only
about 0.40.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def build_data():
    rng = np.random.RandomState(42)
    spend = rng.randint(1000, 5000, 100)
    sales = 50 + 0.8 * spend + rng.randint(1000, 5000, 100)
    return pd.DataFrame({"Advertising_Spend": spend, "Sales": sales})


def train(data):
    X = data[["Advertising_Spend"]]
    y = data["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return model, X_train, X_test, y_train, y_test, y_pred


def plot_fit(X_test, y_test, y_pred, path=None):
    # Sort so the fitted line is drawn left to right
    order = X_test["Advertising_Spend"].argsort()
    x = X_test["Advertising_Spend"].iloc[order]
    yhat = y_pred[order.to_numpy()]

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(X_test["Advertising_Spend"], y_test, color="steelblue",
               s=60, label="Actual sales", zorder=3)
    ax.plot(x, yhat, color="crimson", linewidth=2, label="Fitted line")
    ax.set_xlabel("Advertising spend")
    ax.set_ylabel("Sales")
    ax.set_title("Sales vs advertising spend")
    ax.legend()
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200, bbox_inches="tight")
    return fig


def main():
    data = build_data()
    print("Sample sales data")
    print(data.head().to_string())
    print()
    print(data.describe().to_string(float_format=lambda v: f"{v:,.2f}"))
    print()

    model, X_train, X_test, y_train, y_test, y_pred = train(data)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Train rows: {len(X_train)}    Test rows: {len(X_test)}")
    print(f"Intercept:           {model.intercept_:.4f}")
    print(f"Coefficient (slope): {model.coef_[0]:.8f}")
    print(f"Mean squared error:  {mse:.4f}")
    print(f"RMSE:                {mse ** 0.5:.4f}")
    print(f"R-squared:           {r2_score(y_test, y_pred):.8f}")

    plot_fit(X_test, y_test, y_pred)
    plt.show()


if __name__ == "__main__":
    main()
