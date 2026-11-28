# Ensemble Models for Time Series Forecasting in Python

This project demonstrates ensemble forecasting using classification and regression techniques, including Random Forest models and ARIMA.

## Business context

In time series forecasting, relying on a single modeling approach may not fully capture the complexities of real-world data. By combining...

In time series forecasting, relying on a single modeling approach may not fully capture the complexities of real-world data. By combining classification and regression techniques into ensemble models, we can achieve greater forecasting accuracy and versatility.

<figcaption>Photo by <a class="markup--anchor markup--figure-anchor" rel="photo-creator noopener" target="_blank">Steve Harvey</a> on <a class="markup--anchor markup--figure-anchor"

## Article

Medium article: [Ensemble Models for Time Series Forecasting](https://medium.com/@kylejones_47003/using-classification-and-regression-techniques-in-ensemble-models-for-time-series-forecasting-in-5c240a7a1b70)

## How to run

```bash
uv sync
uv run python ensemble_forecasting.py
```

| File | What it shows |
|---|---|
| `ensemble_forecasting.py` | Two-stage ensemble on a seeded synthetic random walk: a random-forest classifier predicts direction, a random-forest regressor uses it as a feature, plus an ARIMA baseline; uses the helpers in `src/core.py` and writes PNGs to the working directory |
| `polars_duckdb/core.py` | The same lag and direction features built with DuckDB window functions over Polars |
| `2024-12-18_…-5c240a7a1b70.py` | Code from the article as published |

Plots use the shared matplotlib style in `article.mplstyle`.

## Caveats

- `ensemble_forecasting.py` generates synthetic random walk data. To use your own data, replace `generate_synthetic_data()` in `src/core.py` with a data loading function.
- The ensemble approach uses a two-stage model: classification for direction, then regression with direction as a feature.
- ARIMA grid search can be slow for large parameter spaces. Adjust `max_order` in `find_best_arima()`.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).