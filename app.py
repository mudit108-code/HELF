
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from utils.pipeline import train_pipeline, clear_cache
from utils.plots import (
    plot_forecast_comparison,
    plot_ablation_heatmap,
    plot_ablation_grouped_bar,
    plot_fusion_weights,
    plot_weight_distribution,
    plot_loss_curves,
    plot_robustness,
    plot_feature_importance,
)
from utils.metrics import compute_all_metrics

# ── Page config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Hybrid Ensemble | Learnable Fusion",
    page_icon="🔀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background: #F8FAFC; }
    .metric-card {
        background: white;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        text-align: center;
    }
    .metric-card h3 { margin: 0; font-size: 1.7rem; color: #1E293B; }
    .metric-card p  { margin: 0; font-size: 0.8rem; color: #64748B; }
    .highlight { color: #EF4444; font-weight: 700; }
    .section-header {
        font-size: 1.05rem;
        font-weight: 600;
        color: #1E293B;
        border-bottom: 2px solid #E2E8F0;
        padding-bottom: 0.3rem;
        margin-bottom: 0.8rem;
    }
    .badge {
        display: inline-block;
        padding: 0.15rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.3rem;
    }
    .badge-blue   { background: #EEF2FF; color: #4F46E5; }
    .badge-amber  { background: #FFFBEB; color: #B45309; }
    .badge-green  { background: #ECFDF5; color: #059669; }
    .badge-red    { background: #FEF2F2; color: #DC2626; }
    div[data-testid="stSidebar"] { background: #1E293B; }
    div[data-testid="stSidebar"] * { color: #F1F5F9 !important; }
    div[data-testid="stSidebar"] .stSlider > div { color: #F1F5F9; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🔀 Hybrid Ensemble")
    st.markdown("**Learnable Fusion for Non-Stationary Demand**")
    st.markdown("---")

    st.markdown("### ⚙️ Training Config")
    n_skus = st.slider("Number of SKUs", 2, 10, 5)
    n_days = st.slider("Days of Data", 365, 1000, 730)
    tcn_epochs = st.slider("TCN Epochs", 10, 80, 30)
    gating_epochs = st.slider("Gating Epochs", 30, 150, 80)

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        run_btn = st.button("▶ Train", use_container_width=True, type="primary")
    with col2:
        clear_btn = st.button("🗑 Clear", use_container_width=True)

    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown("""
    This prototype implements **context-aware adaptive gating** — learned fusion weights
    conditioned on raw input features (NOT model outputs), distinguishing it from a
    stacked meta-learner.

    **Components:**
    - 🔵 TCN (deep sequential)
    - 🟡 LightGBM (tree ensemble)
    - 🔴 Adaptive Gating MLP
    """)
    st.markdown("---")
   


# ── Main area ────────────────────────────────────────────────────────────────────
st.title("🔀 Hybrid Ensemble with Learnable Fusion")
st.markdown(
    "##### Context-aware adaptive gating for non-stationary demand forecasting"
)
st.markdown("""
<div style='margin-bottom:1rem'>
<span class='badge badge-blue'>Ensemble Learning</span>
<span class='badge badge-amber'>Meta-Learning</span>
<span class='badge badge-green'>LightGBM</span>
<span class='badge badge-red'>TCN</span>
<span class='badge badge-blue'>Adaptive Gating</span>
</div>
""", unsafe_allow_html=True)

# Clear cache
if clear_btn:
    clear_cache()
    if "results" in st.session_state:
        del st.session_state["results"]
    st.success("Cache cleared. Ready to retrain.")

# Train or load
if run_btn or "results" not in st.session_state:
    force = run_btn and "results" in st.session_state

    progress_bar = st.progress(0.0, text="Initialising pipeline...")
    status_text = st.empty()

    def progress_cb(msg, pct):
        progress_bar.progress(pct, text=msg)
        status_text.text(msg)

    try:
        results = train_pipeline(
            n_skus=n_skus,
            n_days=n_days,
            tcn_epochs=tcn_epochs,
            gating_epochs=gating_epochs,
            force_retrain=force,
            progress_callback=progress_cb,
        )
        st.session_state["results"] = results
        progress_bar.empty()
        status_text.empty()
        st.success("✅ Pipeline complete!")
    except Exception as e:
        progress_bar.empty()
        status_text.empty()
        st.error(f"Pipeline error: {e}")
        st.stop()

results = st.session_state["results"]

test = results["df_test"]
y_test = results["y_test"]
pred_dict = results["pred_dict"]
ablation_df = results["ablation_df"]
rob_df = results["rob_df"]
weight_df = results["weight_df"]
loss_history = results["loss_history"]
fi_df = results["feature_importance"]

skus = test["sku_id"].unique().tolist()

# ── Tabs ─────────────────────────────────────────────────────────────────────────
tab_overview, tab_forecast, tab_ablation, tab_weights, tab_robust, tab_training = st.tabs([
    "📊 Overview",
    "📈 Forecasts",
    "🧪 Ablation Study",
    "⚖️ Fusion Weights",
    "💥 Robustness",
    "🏋️ Training",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
with tab_overview:
    st.markdown("### 📐 Architecture Overview")

    st.markdown("""
    <div style='background:white; border-radius:12px; padding:1.2rem; box-shadow:0 1px 4px rgba(0,0,0,0.08); margin-bottom:1rem'>
    <b>Core Idea:</b> Replace fixed fusion weights with a lightweight MLP that reads
    raw demand context features (volatility, seasonality, momentum) and outputs
    dynamic per-sample weights for each base model. The gating network is trained to
    minimise ensemble MSE on the validation set — with base model parameters frozen.
    This is fundamentally different from a stacked meta-learner, which conditions
    on model outputs rather than raw input context.
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class='metric-card'>
            <p>🔵 TCN Deep Model</p>
            <h3>4 levels</h3>
            <p>Dilated causal convolutions<br>Receptive field: 112 timesteps</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='metric-card'>
            <p>🟡 LightGBM Ensemble</p>
            <h3>300 trees</h3>
            <p>Gradient boosted, 63 leaves<br>Early stopping on validation</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <p>🔴 Gating MLP</p>
            <h3>[32→64→32→2]</h3>
            <p>Softmax output, dropout 0.3<br>Conditioned on context features</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 📋 Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)
    n_train = len(results["df_train"])
    n_val = len(results["df_val"])
    n_test = len(test)
    regime_split = test["regime"].value_counts(normalize=True) * 100

    c1.metric("Train rows", f"{n_train:,}")
    c2.metric("Val rows", f"{n_val:,}")
    c3.metric("Test rows", f"{n_test:,}")
    c4.metric("Volatile %", f"{regime_split.get('volatile', 0):.1f}%")

    # Quick metric summary for all variants
    st.markdown("---")
    st.markdown("### 🏆 Test Set Performance (All regimes)")
    cols = st.columns(4)
    var_colors = {"TCN Only": "🔵", "LGBM Only": "🟡", "Fixed 60/40": "🟢", "Adaptive Fusion": "🔴"}
    for col, (name, pred) in zip(cols, pred_dict.items()):
        m = compute_all_metrics(y_test, pred)
        col.markdown(f"""
        <div class='metric-card'>
            <p>{var_colors[name]} {name}</p>
            <h3>{m['RMSE']:.2f}</h3>
            <p>RMSE</p>
            <p style='font-size:0.78rem;color:#64748B'>MAE {m['MAE']:.2f} | MAPE {m['MAPE (%)']:.1f}%</p>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### 🔍 Feature Space")
    from utils.data_generator import FEATURE_COLS, CONTEXT_FEATURES
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Forecaster features ({len(FEATURE_COLS)}):**")
        st.code(", ".join(FEATURE_COLS))
    with c2:
        st.markdown(f"**Gating context features ({len(CONTEXT_FEATURES)}):**")
        st.code(", ".join(CONTEXT_FEATURES))


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — FORECASTS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_forecast:
    st.markdown("### 📈 Forecast Comparison")

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_sku = st.selectbox("Select SKU", skus)
    with col2:
        show_variants = st.multiselect(
            "Show variants",
            list(pred_dict.keys()),
            default=["TCN Only", "LGBM Only", "Adaptive Fusion"],
        )

    sku_mask = test["sku_id"] == selected_sku
    sku_test = test[sku_mask].reset_index(drop=True)
    sku_y = y_test[sku_mask.values]
    sku_preds = {k: v[sku_mask.values] for k, v in pred_dict.items() if k in show_variants}
    sku_regimes = sku_test["regime"].values

    fig = plot_forecast_comparison(
        sku_test["date"], sku_y, sku_preds,
        regime_labels=sku_regimes,
        title=f"Demand Forecast — {selected_sku}  (shaded = volatile regime)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Per-variant metrics for this SKU
    st.markdown("#### 📋 Metrics for selected SKU")
    rows = []
    for name, pred in sku_preds.items():
        m = compute_all_metrics(sku_y, pred)
        rows.append({"Variant": name, **m})
    st.dataframe(
        pd.DataFrame(rows).set_index("Variant").style.format("{:.3f}").highlight_min(axis=0, color="#DCFCE7"),
        use_container_width=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ABLATION
# ═══════════════════════════════════════════════════════════════════════════════
with tab_ablation:
    st.markdown("### 🧪 Four-Way Ablation Study")
    st.info(
        "Results are broken out by **Stable** and **Volatile** demand regimes, "
        "as required by the challenge specification. Red shading = higher error (worse)."
    )

    metric = st.radio("Metric", ["RMSE", "MAE", "MAPE (%)", "sMAPE (%)"], horizontal=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_heat = plot_ablation_heatmap(ablation_df, metric)
        st.plotly_chart(fig_heat, use_container_width=True)
    with c2:
        fig_bar = plot_ablation_grouped_bar(ablation_df, metric)
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("#### 📊 Full Ablation Table")
    display_df = ablation_df.copy()
    for col in ["RMSE", "MAE", "MAPE (%)", "sMAPE (%)"]:
        display_df[col] = display_df[col].round(3)
    st.dataframe(
        display_df.set_index(["Variant", "Regime"]).style.highlight_min(
            axis=0, subset=["RMSE", "MAE"], color="#DCFCE7"
        ),
        use_container_width=True,
    )

    # Regime-specific improvement table
    st.markdown("#### 🔺 Improvement of Adaptive Fusion over Fixed 60/40")
    rows = []
    for regime in ["Stable", "Volatile", "All"]:
        sub = ablation_df[ablation_df["Regime"] == regime]
        if sub.empty:
            continue
        fixed_rmse = sub[sub["Variant"] == "(c) Fixed 60/40"]["RMSE"].values
        adapt_rmse = sub[sub["Variant"] == "(d) Adaptive Fusion"]["RMSE"].values
        if len(fixed_rmse) > 0 and len(adapt_rmse) > 0:
            imp = (fixed_rmse[0] - adapt_rmse[0]) / fixed_rmse[0] * 100
            rows.append({"Regime": regime, "Fixed 60/40 RMSE": fixed_rmse[0],
                         "Adaptive Fusion RMSE": adapt_rmse[0], "Improvement (%)": imp})
    if rows:
        imp_df = pd.DataFrame(rows).set_index("Regime")
        st.dataframe(imp_df.style.format("{:.3f}").applymap(
            lambda v: "color: #059669; font-weight:700" if v > 0 and isinstance(v, float) else "",
            subset=["Improvement (%)"]
        ), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — FUSION WEIGHTS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_weights:
    st.markdown("### ⚖️ Learned Fusion Weight Interpretability")
    st.markdown("""
    The gating network outputs per-sample weights $w_{TCN}$ and $w_{LGBM}$ summing to 1.
    **Key insight:** during volatile regimes (shaded red), the network should allocate
    higher weight to LightGBM, which degrades more gracefully under demand shocks.
    During stable periods, the TCN should dominate for its superior sequential modelling.
    """)

    sku_w = st.selectbox("SKU for weight plot", ["All SKUs"] + skus)
    fig_w = plot_fusion_weights(weight_df, sku=None if sku_w == "All SKUs" else sku_w)
    st.plotly_chart(fig_w, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_dist = plot_weight_distribution(weight_df)
        st.plotly_chart(fig_dist, use_container_width=True)
    with c2:
        st.markdown("#### 📊 Mean Weights by Regime")
        wstats = weight_df.groupby("regime")[["w_tcn", "w_lgbm"]].mean().round(4)
        wstats.columns = ["Mean W(TCN)", "Mean W(LGBM)"]
        st.dataframe(wstats.style.format("{:.4f}"), use_container_width=True)

        st.markdown("""
        <div style='background:#EEF2FF; border-radius:8px; padding:0.8rem; margin-top:0.5rem'>
        <b>Interpretation:</b> If the gating network has learned meaningful patterns,
        <span class='highlight'>W(LGBM) should be higher in volatile regimes</span>
        than in stable ones. This would confirm that the gating network has
        learned regime-appropriate allocation — validating the adaptive fusion hypothesis.
        </div>
        """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 5 — ROBUSTNESS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_robust:
    st.markdown("### 💥 Robustness Under Demand Disruptions")
    st.markdown("""
    All four variants are evaluated under three classes of simulated demand shocks.
    The variant that **degrades most gracefully** (lowest RMSE increase) is the most
    robust.
    """)

    rob_metric = st.radio("Metric", ["RMSE", "MAE"], horizontal=True, key="rob_metric")
    fig_rob = plot_robustness(rob_df, rob_metric)
    st.plotly_chart(fig_rob, use_container_width=True)

    st.markdown("#### 📋 Full Robustness Table")
    st.dataframe(
        rob_df.set_index(["Variant", "Shock Type"]).style.format("{:.3f}").highlight_min(
            axis=0, subset=["RMSE", "MAE"], color="#DCFCE7"
        ),
        use_container_width=True,
    )

    st.markdown("#### 🧠 Disruption Type Descriptions")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class='metric-card'>
            <p>📈 Multiplicative</p>
            <h3>×2 spike</h3>
            <p>Random window multiplied by 2×<br>Simulates promotional surge</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class='metric-card'>
            <p>📊 Level Shift</p>
            <h3>+mean shift</h3>
            <p>Sustained upward/downward shift<br>Simulates new baseline</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class='metric-card'>
            <p>📉 Stockout</p>
            <h3>→ 0</h3>
            <p>Demand zeroed for a window<br>Simulates supply disruption</p>
        </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 6 — TRAINING
# ═══════════════════════════════════════════════════════════════════════════════
with tab_training:
    st.markdown("### 🏋️ Training Details")

    fig_loss = plot_loss_curves(loss_history)
    st.plotly_chart(fig_loss, use_container_width=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🌲 LightGBM Feature Importance")
        fig_fi = plot_feature_importance(fi_df)
        st.plotly_chart(fig_fi, use_container_width=True)
    with c2:
        st.markdown("#### ⚙️ Hyperparameter Summary")
        st.markdown("""
        | Component | Hyperparameter | Value |
        |-----------|---------------|-------|
        | TCN | Sequence length | 14 |
        | TCN | Channels | 32 |
        | TCN | Dilation levels | 4 |
        | TCN | Kernel size | 3 |
        | TCN | Dropout | 0.2 |
        | TCN | LR | 1e-3 |
        | LightGBM | Estimators | 300 |
        | LightGBM | Learning rate | 0.05 |
        | LightGBM | Num leaves | 63 |
        | Gating MLP | Hidden dims | 64 → 32 |
        | Gating MLP | Dropout | 0.3 |
        | Gating MLP | LR | 5e-4 |
        """)

    st.markdown("---")
    st.markdown("#### 📥 Export Predictions")
    export_df = test[["date", "sku_id", "regime"]].copy().reset_index(drop=True)
    export_df["actual"] = y_test
    for name, pred in pred_dict.items():
        export_df[name.replace(" ", "_")] = np.round(pred, 4)

    csv = export_df.to_csv(index=False)
    st.download_button(
        "⬇️ Download Predictions CSV",
        data=csv,
        file_name="hybrid_ensemble_predictions.csv",
        mime="text/csv",
    )
