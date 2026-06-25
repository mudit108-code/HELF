"""
utils/metrics.py
Evaluation metrics and ablation framework.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + eps))) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1.0) -> float:
    denom = np.abs(y_true) + np.abs(y_pred) + eps
    return float(np.mean(2 * np.abs(y_true - y_pred) / denom) * 100)


def compute_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "MAPE (%)": mape(y_true, y_pred),
        "sMAPE (%)": smape(y_true, y_pred),
    }


def stratify_by_regime(
    df: pd.DataFrame,
    regime_col: str = "regime",
) -> Tuple[pd.Index, pd.Index]:
    """Return index masks for stable and volatile regime rows."""
    stable_idx = df.index[df[regime_col] == "stable"]
    volatile_idx = df.index[df[regime_col] == "volatile"]
    return stable_idx, volatile_idx


def run_ablation(
    y_true: np.ndarray,
    pred_tcn: np.ndarray,
    pred_lgbm: np.ndarray,
    pred_fixed: np.ndarray,
    pred_adaptive: np.ndarray,
    regime_labels: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Full four-way ablation table.
    If regime_labels provided, results are split by stable/volatile.
    """
    variants = {
        "(a) TCN only": pred_tcn,
        "(b) LGBM only": pred_lgbm,
        "(c) Fixed 60/40": pred_fixed,
        "(d) Adaptive Fusion": pred_adaptive,
    }

    rows = []
    regimes = ["All"]
    masks = [np.ones(len(y_true), dtype=bool)]

    if regime_labels is not None:
        regimes += ["Stable", "Volatile"]
        masks += [
            regime_labels == "stable",
            regime_labels == "volatile",
        ]

    for regime, mask in zip(regimes, masks):
        if mask.sum() == 0:
            continue
        for name, pred in variants.items():
            m = compute_all_metrics(y_true[mask], pred[mask])
            rows.append({"Variant": name, "Regime": regime, **m})

    return pd.DataFrame(rows)


def inject_demand_shock(
    y: np.ndarray,
    shock_type: str = "multiplicative",
    shock_frac: float = 0.1,
    shock_magnitude: float = 2.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Inject demand disruptions for robustness testing.

    shock_type:
        'multiplicative' — multiply random windows by shock_magnitude
        'level_shift'    — add/subtract a constant level for a window
        'stockout'       — zero out a window
    """
    rng = np.random.default_rng(seed)
    y_shocked = y.copy()
    n = len(y)
    window = int(n * shock_frac)
    start = rng.integers(0, n - window)
    idx = slice(start, start + window)

    if shock_type == "multiplicative":
        y_shocked[idx] = y[idx] * shock_magnitude
    elif shock_type == "level_shift":
        level = np.mean(y) * (shock_magnitude - 1)
        y_shocked[idx] = y[idx] + level * rng.choice([-1, 1])
    elif shock_type == "stockout":
        y_shocked[idx] = 0.0
    else:
        raise ValueError(f"Unknown shock_type: {shock_type}")

    return y_shocked


def robustness_table(
    y_true: np.ndarray,
    pred_tcn: np.ndarray,
    pred_lgbm: np.ndarray,
    pred_fixed: np.ndarray,
    pred_adaptive: np.ndarray,
) -> pd.DataFrame:
    """Evaluate RMSE under three disruption types."""
    shock_types = ["multiplicative", "level_shift", "stockout"]
    rows = []
    for st in shock_types:
        y_shocked = inject_demand_shock(y_true, shock_type=st)
        for name, pred in [
            ("(a) TCN only", pred_tcn),
            ("(b) LGBM only", pred_lgbm),
            ("(c) Fixed 60/40", pred_fixed),
            ("(d) Adaptive Fusion", pred_adaptive),
        ]:
            rows.append({
                "Variant": name,
                "Shock Type": st.replace("_", " ").title(),
                "RMSE": rmse(y_shocked, pred),
                "MAE": mae(y_shocked, pred),
            })
    return pd.DataFrame(rows)
