import itertools
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data_io import read_csv
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error
from sklearn.model_selection import cross_val_predict
from statsmodels.tsa.arima.model import ARIMA
from pathlib import Path

plt.style.use(Path(__file__).with_name("article.mplstyle"))


def load_ercot_data(logger) -> None:
    df = read_csv("ercot_load_data.csv")
    df["date"] = pd.to_datetime(df["date"])
    df["values"] = pd.to_numeric(df["values"], errors="coerce")
    df = df.sort_values("date").dropna()
    df = df.set_index("date").resample("h").mean().reset_index()
    hold_out_hours = 24
    len(df) - hold_out_hours
    df["lag_1"] = df["values"].shift(1)
    df["lag_2"] = df["values"].shift(2)
    df["lag_24"] = df["values"].shift(24)
    df["rate_of_change"] = df["values"].diff()
    df["direction"] = (df["values"].shift(-1) > df["values"]).astype(int)
    df["next_value"] = df["values"].shift(-1)
    df = df.dropna()
    train_end_adjusted = len(df) - hold_out_hours
    train_df = df.iloc[:train_end_adjusted]
    test_df = df.iloc[train_end_adjusted:]
    features = ["lag_1", "lag_2", "lag_24", "rate_of_change"]
    X_train = train_df[features]
    y_class_train = train_df["direction"]
    y_reg_train = train_df["next_value"]
    X_test = test_df[features]
    y_class_test = test_df["direction"]
    y_reg_test = test_df["next_value"]
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_class_train)
    X_train_ensemble = X_train.copy()
    X_train_ensemble["direction_pred"] = cross_val_predict(
        clf, X_train, y_class_train, cv=5
    )
    X_test_ensemble = X_test.copy()
    X_test_ensemble["direction_pred"] = clf.predict(X_test)
    reg = RandomForestRegressor(n_estimators=100, random_state=42)
    reg.fit(X_train_ensemble, y_reg_train)
    y_class_pred = clf.predict(X_test)
    y_reg_pred_rf = reg.predict(X_test_ensemble)
    acc = accuracy_score(y_class_test, y_class_pred)
    mae_rf = mean_absolute_error(y_reg_test, y_reg_pred_rf)
    logger.info(f"Classification Accuracy: {acc:.2f}")
    logger.info(f"Regression MAE (Random Forest): {mae_rf:.2f}")
    y_train_series = train_df["values"]
    p = d = q = range(0, 3)
    pdq = list(itertools.product(p, d, q))
    best_aic = np.inf
    best_model = None
    for param in pdq:
        try:
            model = ARIMA(y_train_series, order=param)
            results = model.fit()
            if results.aic < best_aic:
                best_aic = results.aic
                best_model = results
        except Exception:
            continue
    if best_model:
        forecast = best_model.forecast(steps=len(y_reg_test))
        mae_arima = mean_absolute_error(y_reg_test, forecast)
        logger.info(f"Regression MAE (ARIMA): {mae_arima:.2f}")


def visualization(
    best_model,
    df,
    forecast,
    mae_arima,
    mae_rf,
    split_idx,
    test_df,
    y_reg_pred,
    y_reg_test,
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))
    axes[0].plot(df.index, df["value"], color="#2c3e50", linewidth=1.5)
    axes[0].axvline(
        split_idx, color="red", linestyle="--", alpha=0.5, label="Train/Test Split"
    )
    axes[0].set_title("Original Time Series with Train/Test Split", fontsize=12)
    axes[0].legend()
    axes[1].plot(
        test_df.index, y_reg_test.values, color="#2c3e50", linewidth=1.5, label="Actual"
    )
    axes[1].plot(
        test_df.index,
        y_reg_pred,
        color="#e74c3c",
        linewidth=1.5,
        alpha=0.7,
        label="RF Predictions",
    )
    axes[1].set_title(f"Random Forest Predictions (MAE: {mae_rf:.2f})", fontsize=12)
    axes[1].legend()
    if best_model:
        axes[2].plot(
            test_df.index,
            y_reg_test.values,
            color="#2c3e50",
            linewidth=1.5,
            label="Actual",
        )
        axes[2].plot(
            test_df.index,
            forecast.values,
            color="#3498db",
            linewidth=1.5,
            alpha=0.7,
            label="ARIMA",
        )
        axes[2].set_title(f"ARIMA Predictions (MAE: {mae_arima:.2f})", fontsize=12)
        axes[2].legend()
    plt.tight_layout()
    plt.savefig("ensemble_synthetic_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()


def visualization_2(
    best_model,
    forecast,
    mae_arima,
    mae_rf,
    test_df,
    train_df,
    y_reg_pred_rf,
    y_reg_test,
) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    train_dates = (
        train_df["date"].iloc[-168:] if len(train_df) > 168 else train_df["date"]
    )
    train_values = (
        train_df["values"].iloc[-168:] if len(train_df) > 168 else train_df["values"]
    )
    axes[0].plot(
        train_dates,
        train_values,
        color="#2c3e50",
        linewidth=1,
        label="Last 7 Days Training",
    )
    axes[0].set_title("ERCOT Load - Training Period (Last 7 Days)", fontsize=12)
    axes[0].legend()
    axes[0].set_ylabel("Load (MW)")
    test_dates = test_df["date"].values
    axes[1].plot(
        test_dates,
        y_reg_test.values,
        color="#2c3e50",
        linewidth=2,
        label="Actual",
        marker="o",
    )
    axes[1].plot(
        test_dates,
        y_reg_pred_rf,
        color="#e74c3c",
        linewidth=1.5,
        alpha=0.7,
        label=f"RF (MAE: {mae_rf:.2f})",
        marker="s",
    )
    if best_model:
        axes[1].plot(
            test_dates,
            forecast.values,
            color="#3498db",
            linewidth=1.5,
            alpha=0.7,
            label=f"ARIMA (MAE: {mae_arima:.2f})",
            marker="^",
        )
    axes[1].set_title("24-Hour Hold-Out Forecast Comparison", fontsize=12)
    axes[1].legend()
    axes[1].set_ylabel("Load (MW)")
    axes[1].set_xlabel("Date")
    plt.tight_layout()
    plt.savefig("ensemble_ercot_forecast.png", dpi=300, bbox_inches="tight")
    plt.show()


def seed() -> None:
    global X_train, df, logger, split_idx, test_df, train_df
    np.random.seed(42)
    logger = logging.getLogger(__name__)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    data = pd.Series(np.cumsum(np.random.randn(200)))
    df = pd.DataFrame(
        {
            "value": data,
            "lag_1": data.shift(1),
            "lag_2": data.shift(2),
            "lag_3": data.shift(3),
            "rate_of_change": data.diff(),
        }
    ).dropna()
    df["direction"] = (df["value"].shift(-1) > df["value"]).astype(int)
    df["next_value"] = df["value"].shift(-1)
    df = df.dropna()
    split_idx = int(len(df) * 0.8)
    train_df = df.iloc[:split_idx]
    test_df = df.iloc[split_idx:]
    X_train = train_df[["lag_1", "lag_2", "lag_3", "rate_of_change"]]


def prepare_y_class_train() -> None:
    global \
        X_test, \
        X_test_ensemble, \
        X_train, \
        X_train_ensemble, \
        clf, \
        reg, \
        test_df, \
        train_df, \
        y_class_test, \
        y_reg_test, \
        y_reg_train
    y_class_train = train_df["direction"]
    y_reg_train = train_df["next_value"]
    X_test = test_df[["lag_1", "lag_2", "lag_3", "rate_of_change"]]
    y_class_test = test_df["direction"]
    y_reg_test = test_df["next_value"]
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_class_train)
    X_test_ensemble = X_test.copy()
    X_test_ensemble["direction_pred"] = clf.predict(X_test)
    X_train_ensemble = X_train.copy()
    X_train_ensemble["direction_pred"] = cross_val_predict(
        clf, X_train, y_class_train, cv=5
    )
    reg = RandomForestRegressor(n_estimators=100, random_state=42)


def fit() -> None:
    global \
        X_test, \
        X_test_ensemble, \
        X_train_ensemble, \
        clf, \
        df, \
        logger, \
        reg, \
        split_idx, \
        test_df, \
        train_df, \
        y_class_test, \
        y_reg_test, \
        y_reg_train
    reg.fit(X_train_ensemble, y_reg_train)
    y_class_pred = clf.predict(X_test)
    y_reg_pred = reg.predict(X_test_ensemble)
    acc = accuracy_score(y_class_test, y_class_pred)
    mae_rf = mean_absolute_error(y_reg_test, y_reg_pred)
    logger.info(f"Classification Accuracy: {acc:.2f}")
    logger.info(f"Regression MAE (Random Forest): {mae_rf:.2f}")
    y_train_series = train_df["value"]
    p = d = q = range(0, 3)
    pdq = list(itertools.product(p, d, q))
    best_aic = np.inf
    best_model = None
    for param in pdq:
        try:
            model = ARIMA(y_train_series, order=param)
            results = model.fit()
            if results.aic < best_aic:
                best_aic = results.aic
                best_model = results
        except Exception:
            continue
    if best_model:
        forecast = best_model.forecast(steps=len(y_reg_test))
        mae_arima = mean_absolute_error(y_reg_test, forecast)
        logger.info(f"Regression MAE (ARIMA): {mae_arima:.2f}")
    visualization(
        best_model,
        df,
        forecast,
        mae_arima,
        mae_rf,
        split_idx,
        test_df,
        y_reg_pred,
        y_reg_test,
    )
    load_ercot_data(logger)
    visualization_2(
        best_model,
        forecast,
        mae_arima,
        mae_rf,
        test_df,
        train_df,
        y_reg_pred_rf,
        y_reg_test,
    )


def main() -> None:
    seed()
    prepare_y_class_train()
    fit()


if __name__ == "__main__":
    main()
