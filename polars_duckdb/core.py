"""Ensemble forecasting features via DuckDB window functions."""

import duckdb
import numpy as np
import polars as pl


def generate_synthetic_data(n_samples: int = 200, seed: int = 42) -> pl.Series:
    rng = np.random.default_rng(seed)
    return pl.Series("value", np.cumsum(rng.standard_normal(n_samples)).tolist())


def create_features(data: pl.Series) -> pl.DataFrame:
    pl.DataFrame({"value": data, "idx": list(range(data.len()))})
    return (
        duckdb.sql("""
        SELECT
            value,
            LAG(value, 1) OVER (ORDER BY idx) AS lag_1,
            LAG(value, 2) OVER (ORDER BY idx) AS lag_2,
            value - LAG(value, 1) OVER (ORDER BY idx) AS rate_of_change,
            CASE
                WHEN LEAD(value, 1) OVER (ORDER BY idx) > value THEN 1
                ELSE 0
            END AS direction,
            LEAD(value, 1) OVER (ORDER BY idx) AS next_value
        FROM df
        ORDER BY idx
    """)
        .pl()
        .drop_nulls()
    )
