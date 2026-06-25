"""
utils/data_generator.py
Synthetic dataset generator mimicking M5/DataCo demand patterns with
clearly distinguishable stable and volatile regimes.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict


def generate_demand_dataset(
    n_skus: int = 5,
    n_days: int = 730,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate synthetic supply-chain demand data with stable and volatile regimes.

    Returns a long-format DataFrame with columns:
        date, sku_id, demand, day_of_week, month, week_of_year,
        is_holiday, is_promo, regime (stable/volatile)
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_days, freq="D")

    records = []
    for sku in range(n_skus):
        base_demand = rng.integers(50, 200)
        trend = rng.uniform(-0.05, 0.1)

        # Regime schedule: alternate ~90-day stable / ~30-day volatile windows
        regime_labels = []
        i = 0
        while i < n_days:
            stable_len = rng.integers(70, 110)
            volatile_len = rng.integers(20, 45)
            regime_labels.extend(["stable"] * min(stable_len, n_days - i))
            i += stable_len
            if i < n_days:
                regime_labels.extend(["volatile"] * min(volatile_len, n_days - i))
                i += volatile_len
        regime_labels = regime_labels[:n_days]

        for d_idx, date in enumerate(dates):
            regime = regime_labels[d_idx]

            # Seasonality
            seasonal = (
                10 * np.sin(2 * np.pi * d_idx / 365)
                + 5 * np.sin(2 * np.pi * d_idx / 7)
            )

            # Trend
            trend_component = trend * d_idx

            # Noise — low for stable, high for volatile
            if regime == "stable":
                noise = rng.normal(0, base_demand * 0.05)
            else:
                # Demand shock: spike or dip
                shock = rng.choice([-1, 0, 1], p=[0.2, 0.4, 0.4])
                noise = rng.normal(shock * base_demand * 0.5, base_demand * 0.25)

            # Promotional boost
            is_promo = int(rng.random() < 0.08)
            promo_effect = base_demand * 0.3 * is_promo

            # Holiday
            is_holiday = int(date.month == 12 and date.day >= 20)
            holiday_effect = base_demand * 0.4 * is_holiday

            demand = max(
                0,
                base_demand
                + trend_component
                + seasonal
                + noise
                + promo_effect
                + holiday_effect,
            )

            records.append(
                {
                    "date": date,
                    "sku_id": f"SKU_{sku:03d}",
                    "demand": round(demand, 2),
                    "day_of_week": date.dayofweek,
                    "month": date.month,
                    "week_of_year": date.isocalendar().week,
                    "is_holiday": is_holiday,
                    "is_promo": is_promo,
                    "regime": regime,
                }
            )

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    return df


def engineer_features(df: pd.DataFrame, target_col: str = "demand") -> pd.DataFrame:
    """
    Engineer rolling statistics, lag features, and volatility indicators.
    Returns enriched DataFrame. Operates per SKU.
    """
    dfs = []
    for sku, grp in df.groupby("sku_id"):
        grp = grp.sort_values("date").copy()

        # Lag features
        for lag in [1, 7, 14, 28]:
            grp[f"lag_{lag}"] = grp[target_col].shift(lag)

        # Rolling stats
        for w in [7, 14, 28]:
            grp[f"rolling_mean_{w}"] = grp[target_col].shift(1).rolling(w).mean()
            grp[f"rolling_std_{w}"] = grp[target_col].shift(1).rolling(w).std()

        # Coefficient of variation (volatility proxy)
        grp["cv_7"] = grp["rolling_std_7"] / (grp["rolling_mean_7"] + 1e-8)
        grp["cv_28"] = grp["rolling_std_28"] / (grp["rolling_mean_28"] + 1e-8)

        # Momentum
        grp["momentum_7"] = grp[target_col].shift(1) - grp[target_col].shift(8)
        grp["momentum_28"] = grp[target_col].shift(1) - grp[target_col].shift(29)

        # Sine / cosine encoding
        grp["dow_sin"] = np.sin(2 * np.pi * grp["day_of_week"] / 7)
        grp["dow_cos"] = np.cos(2 * np.pi * grp["day_of_week"] / 7)
        grp["month_sin"] = np.sin(2 * np.pi * grp["month"] / 12)
        grp["month_cos"] = np.cos(2 * np.pi * grp["month"] / 12)

        dfs.append(grp)

    out = pd.concat(dfs).dropna()
    return out


def train_test_split_temporal(
    df: pd.DataFrame,
    val_frac: float = 0.15,
    test_frac: float = 0.20,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split: train | val | test."""
    dates = df["date"].sort_values().unique()
    n = len(dates)
    train_end_idx = int(n * (1 - val_frac - test_frac))
    val_end_idx = int(n * (1 - test_frac))

    train_dates = dates[:train_end_idx]
    val_dates = dates[train_end_idx:val_end_idx]
    test_dates = dates[val_end_idx:]

    train = df[df["date"].isin(train_dates)].copy()
    val = df[df["date"].isin(val_dates)].copy()
    test = df[df["date"].isin(test_dates)].copy()

    return train, val, test


FEATURE_COLS = [
    "lag_1", "lag_7", "lag_14", "lag_28",
    "rolling_mean_7", "rolling_mean_14", "rolling_mean_28",
    "rolling_std_7", "rolling_std_14", "rolling_std_28",
    "cv_7", "cv_28",
    "momentum_7", "momentum_28",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
    "is_holiday", "is_promo",
]

CONTEXT_FEATURES = [
    "cv_7", "cv_28",
    "rolling_std_7", "rolling_std_28",
    "momentum_7", "momentum_28",
    "dow_sin", "dow_cos",
    "month_sin", "month_cos",
    "is_holiday", "is_promo",
]

TARGET_COL = "demand"
