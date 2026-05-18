import logging
from pathlib import Path

from sklearn.metrics import accuracy_score, mean_absolute_error
from src.core import (
    add_direction_feature,
    create_features,
    find_best_arima,
    fit_classifier,
    fit_regressor,
    forecast_arima,
    generate_synthetic_data,
    plot_predictions,
    plot_residuals,
    plot_time_series,
    split_data,
    test_stationarity,
)


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")


def run_random_forest_ensemble(
    df,
    X_train,
    X_test,
    y_class_train,
    y_class_test,
    y_reg_train,
    y_reg_test,
    output_dir: Path,
) -> None:
    clf = fit_classifier(X_train, y_class_train)
    X_train_reg = add_direction_feature(X_train, clf)
    X_test_reg = add_direction_feature(X_test, clf)
    reg = fit_regressor(X_train_reg, y_reg_train)
    y_class_pred = clf.predict(X_test)
    y_reg_pred = reg.predict(X_test_reg)
    logging.info(
        f"Classification Accuracy: {accuracy_score(y_class_test, y_class_pred):.2f}"
    )
    logging.info(
        f"Regression MAE (RF): {mean_absolute_error(y_reg_test, y_reg_pred):.2f}"
    )
    plot_time_series(df["value"], output_dir / "original_time_series.png", plot=True)
    plot_predictions(
        y_reg_test,
        y_reg_pred,
        output_dir / "rf_predictions.png",
        "RF Predictions vs Actual",
        plot=True,
    )
    plot_residuals(
        y_reg_test.values - y_reg_pred,
        output_dir / "rf_residuals.png",
        "Residuals - RF",
        plot=True,
    )


def run_arima_baseline(y_reg_train, y_reg_test, output_dir: Path) -> None:
    y_reg_train_series = y_reg_train.diff().dropna()
    stationarity = test_stationarity(y_reg_train_series)
    logging.info(f"ADF Statistic: {stationarity['adf_statistic']}")
    logging.info(f"p-value: {stationarity['p_value']}")
    best_arima = find_best_arima(y_reg_train_series)
    if not best_arima:
        logging.info("No valid ARIMA model found.")
        return

    logging.info(f"Best ARIMA model: ARIMA{best_arima['order']}")
    y_pred_arima = forecast_arima(
        best_arima["model"], len(y_reg_test), y_reg_train.iloc[-1]
    )
    logging.info(
        f"Regression MAE (ARIMA): {mean_absolute_error(y_reg_test, y_pred_arima):.2f}"
    )
    plot_residuals(
        y_reg_test.values - y_pred_arima,
        output_dir / "arima_residuals.png",
        "Residuals - ARIMA",
        plot=True,
    )


def main() -> None:
    configure_logging()
    output_dir = Path(".")
    data = generate_synthetic_data()
    df = create_features(data)
    X = df[["value", "lag_1", "lag_2", "rate_of_change"]]
    y_class = df["direction"]
    y_reg = df["next_value"]
    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = split_data(
        X, y_class, y_reg
    )
    run_random_forest_ensemble(
        df,
        X_train,
        X_test,
        y_class_train,
        y_class_test,
        y_reg_train,
        y_reg_test,
        output_dir,
    )
    run_arima_baseline(y_reg_train, y_reg_test, output_dir)


if __name__ == "__main__":
    main()
