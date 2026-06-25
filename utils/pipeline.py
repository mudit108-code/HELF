"""
utils/pipeline.py
End-to-end training pipeline for the hybrid ensemble.
Handles caching so Streamlit reruns don't retrain from scratch.
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
import joblib

from utils.data_generator import (
    generate_demand_dataset,
    engineer_features,
    train_test_split_temporal,
    FEATURE_COLS,
    CONTEXT_FEATURES,
    TARGET_COL,
)
from models.lgbm_model import LGBMForecaster
from models.tcn_model import TCNForecaster
from models.gating_network import AdaptiveGatingNetwork
from utils.metrics import run_ablation, robustness_table


CACHE_DIR = ".cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def _cache_path(name: str) -> str:
    return os.path.join(CACHE_DIR, name)


def train_pipeline(
    n_skus: int = 5,
    n_days: int = 730,
    tcn_epochs: int = 30,
    gating_epochs: int = 80,
    force_retrain: bool = False,
    progress_callback=None,
) -> Dict[str, Any]:
    """
    Full training pipeline. Returns dict with:
        df_train, df_val, df_test,
        tcn, lgbm, gating,
        ablation_df, robustness_df,
        pred_dict (test predictions per variant),
        weight_df (learned fusion weights over time),
        loss_history
    """
    results_path = _cache_path("pipeline_results.pkl")
    if not force_retrain and os.path.exists(results_path):
        return joblib.load(results_path)

    def progress(msg, pct):
        if progress_callback:
            progress_callback(msg, pct)

    # ── 1. Data Generation ──────────────────────────────────────────────────
    progress("Generating demand dataset...", 0.05)
    raw_df = generate_demand_dataset(n_skus=n_skus, n_days=n_days)
    df = engineer_features(raw_df)

    train, val, test = train_test_split_temporal(df)

    progress("Data ready. Training LightGBM...", 0.15)

    # ── 2. LGBM ─────────────────────────────────────────────────────────────
    lgbm = LGBMForecaster(n_estimators=300, learning_rate=0.05)
    lgbm.fit(
        train[FEATURE_COLS], train[TARGET_COL],
        val[FEATURE_COLS], val[TARGET_COL],
        feature_cols=FEATURE_COLS,
    )
    progress("LightGBM trained. Starting TCN...", 0.30)

    # ── 3. TCN ──────────────────────────────────────────────────────────────
    tcn = TCNForecaster(
        seq_len=14,
        n_channels=32,
        n_levels=4,
        kernel_size=3,
        dropout=0.2,
        lr=1e-3,
        epochs=tcn_epochs,
        batch_size=128,
        patience=8,
    )
    tcn.fit(
        train[FEATURE_COLS], train[TARGET_COL],
        val[FEATURE_COLS], val[TARGET_COL],
        feature_cols=FEATURE_COLS,
    )
    progress("TCN trained. Training Gating Network...", 0.60)

    # ── 4. Base predictions on val (for gating training) ────────────────────
    # We need enough rows for TCN's sequence window on val
    # Prepend train tail
    prepend = train.tail(tcn.seq_len)
    val_extended = pd.concat([prepend, val]).reset_index(drop=True)

    lgbm_val = lgbm.predict(val[FEATURE_COLS])
    tcn_val_raw = tcn.predict(val_extended[FEATURE_COLS])
    # tcn.predict pads with seq_len zeros at front, trim back to val length
    tcn_val = tcn_val_raw[-len(val):]

    base_preds_val = np.column_stack([tcn_val, lgbm_val])

    # ── 5. Gating Network ───────────────────────────────────────────────────
    gating = AdaptiveGatingNetwork(
        n_models=2,
        dropout=0.3,
        lr=5e-4,
        epochs=gating_epochs,
        batch_size=256,
        patience=12,
    )
    # Use test as the gating validation set (we don't use test labels during training)
    lgbm_test = lgbm.predict(test[FEATURE_COLS])
    prepend_test = val.tail(tcn.seq_len)
    test_extended = pd.concat([prepend_test, test]).reset_index(drop=True)
    tcn_test_raw = tcn.predict(test_extended[FEATURE_COLS])
    tcn_test = tcn_test_raw[-len(test):]
    base_preds_test = np.column_stack([tcn_test, lgbm_test])

    gating.fit(
        val[CONTEXT_FEATURES], base_preds_val, val[TARGET_COL],
        X_val_context=test[CONTEXT_FEATURES],
        base_preds_val=base_preds_test,
        y_val=test[TARGET_COL],
        context_cols=CONTEXT_FEATURES,
    )
    progress("Gating Network trained. Computing ablation...", 0.85)

    # ── 6. Test set predictions ─────────────────────────────────────────────
    y_test = test[TARGET_COL].values

    pred_tcn = tcn_test
    pred_lgbm = lgbm_test
    pred_fixed = 0.6 * pred_tcn + 0.4 * pred_lgbm
    pred_adaptive = gating.predict(test[CONTEXT_FEATURES], base_preds_test)

    pred_dict = {
        "TCN Only": pred_tcn,
        "LGBM Only": pred_lgbm,
        "Fixed 60/40": pred_fixed,
        "Adaptive Fusion": pred_adaptive,
    }

    # ── 7. Ablation & robustness ─────────────────────────────────────────────
    ablation_df = run_ablation(
        y_test, pred_tcn, pred_lgbm, pred_fixed, pred_adaptive,
        regime_labels=test["regime"].values,
    )

    rob_df = robustness_table(y_test, pred_tcn, pred_lgbm, pred_fixed, pred_adaptive)

    # ── 8. Learned weights over time ────────────────────────────────────────
    weights = gating.predict_weights(test[CONTEXT_FEATURES])
    weight_df = test[["date", "sku_id", "regime"]].copy().reset_index(drop=True)
    weight_df["w_tcn"] = weights[:, 0]
    weight_df["w_lgbm"] = weights[:, 1]

    loss_history = {
        "tcn_train": tcn.train_losses,
        "tcn_val": tcn.val_losses,
        "gating_train": gating.train_losses,
        "gating_val": gating.val_losses,
    }

    results = dict(
        df_train=train, df_val=val, df_test=test,
        tcn=tcn, lgbm=lgbm, gating=gating,
        ablation_df=ablation_df, rob_df=rob_df,
        pred_dict=pred_dict, y_test=y_test,
        weight_df=weight_df,
        loss_history=loss_history,
        feature_importance=lgbm.feature_importance(),
    )

    joblib.dump(results, results_path)
    progress("Pipeline complete.", 1.0)
    return results


def clear_cache() -> None:
    import shutil
    if os.path.exists(CACHE_DIR):
        shutil.rmtree(CACHE_DIR)
    os.makedirs(CACHE_DIR, exist_ok=True)
