"""
utils/plots.py
Centralised Plotly chart builders.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, Optional, List

# ── Colour palette ─────────────────────────────────────────────────────────────
PALETTE = {
    "TCN Only":        "#6366F1",   # indigo
    "LGBM Only":       "#F59E0B",   # amber
    "Fixed 60/40":     "#10B981",   # emerald
    "Adaptive Fusion": "#EF4444",   # red
    "actual":          "#1E293B",   # dark slate
    "stable":          "#BFDBFE",   # light blue bg
    "volatile":        "#FEE2E2",   # light red bg
}

BG = "#F8FAFC"
GRID = "#E2E8F0"


def _base_layout(title: str = "", height: int = 400) -> dict:
    return dict(
        title=dict(text=title, font=dict(size=15, color="#1E293B")),
        height=height,
        paper_bgcolor=BG,
        plot_bgcolor=BG,
        font=dict(family="Arial", size=12, color="#334155"),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=GRID),
        margin=dict(l=50, r=20, t=50, b=40),
    )


def plot_forecast_comparison(
    dates: pd.Series,
    y_true: np.ndarray,
    pred_dict: Dict[str, np.ndarray],
    regime_labels: Optional[np.ndarray] = None,
    title: str = "Forecast Comparison — All Variants",
) -> go.Figure:
    fig = go.Figure()

    # Regime shading
    if regime_labels is not None:
        in_volatile = False
        start_i = 0
        dates_arr = np.array(dates)
        for i, r in enumerate(regime_labels):
            if r == "volatile" and not in_volatile:
                in_volatile = True
                start_i = i
            elif r != "volatile" and in_volatile:
                in_volatile = False
                fig.add_vrect(
                    x0=dates_arr[start_i], x1=dates_arr[i],
                    fillcolor="#FEE2E2", opacity=0.35, line_width=0,
                    annotation_text="Volatile" if start_i == np.where(regime_labels == "volatile")[0][0] else "",
                    annotation_position="top left",
                    annotation_font_size=10,
                )
        if in_volatile:
            fig.add_vrect(
                x0=dates_arr[start_i], x1=dates_arr[-1],
                fillcolor="#FEE2E2", opacity=0.35, line_width=0,
            )

    # Actual
    fig.add_trace(go.Scatter(
        x=dates, y=y_true, name="Actual",
        line=dict(color=PALETTE["actual"], width=2),
        mode="lines",
    ))

    # Predictions
    for name, pred in pred_dict.items():
        fig.add_trace(go.Scatter(
            x=dates, y=pred, name=name,
            line=dict(color=PALETTE[name], width=1.5, dash="dot" if "Fixed" in name else "solid"),
            opacity=0.85,
        ))

    fig.update_layout(**_base_layout(title, height=420))
    return fig


def plot_ablation_heatmap(ablation_df: pd.DataFrame, metric: str = "RMSE") -> go.Figure:
    pivot = ablation_df.pivot(index="Variant", columns="Regime", values=metric)
    pivot = pivot.reindex(
        ["(a) TCN only", "(b) LGBM only", "(c) Fixed 60/40", "(d) Adaptive Fusion"]
    )

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=list(pivot.columns),
        y=[v.split(") ")[1] if ") " in v else v for v in pivot.index],
        colorscale="RdYlGn_r",
        text=np.round(pivot.values, 2),
        texttemplate="%{text}",
        textfont=dict(size=13),
        showscale=True,
        colorbar=dict(title=metric),
    ))
    fig.update_layout(**_base_layout(f"Ablation Heatmap — {metric} by Regime", height=320))
    return fig


def plot_ablation_grouped_bar(ablation_df: pd.DataFrame, metric: str = "RMSE") -> go.Figure:
    regimes = [r for r in ["Stable", "Volatile", "All"] if r in ablation_df["Regime"].values]
    variant_order = ["(a) TCN only", "(b) LGBM only", "(c) Fixed 60/40", "(d) Adaptive Fusion"]
    colors = [PALETTE["TCN Only"], PALETTE["LGBM Only"], PALETTE["Fixed 60/40"], PALETTE["Adaptive Fusion"]]

    fig = go.Figure()
    for variant, color in zip(variant_order, colors):
        sub = ablation_df[ablation_df["Variant"] == variant]
        vals = [sub[sub["Regime"] == r][metric].values[0] if r in sub["Regime"].values else 0 for r in regimes]
        short = variant.split(") ")[1] if ") " in variant else variant
        fig.add_trace(go.Bar(name=short, x=regimes, y=vals, marker_color=color, opacity=0.88))

    fig.update_layout(
        barmode="group",
        **_base_layout(f"{metric} by Regime — Four-Way Ablation", height=380),
    )
    return fig


def plot_fusion_weights(weight_df: pd.DataFrame, sku: Optional[str] = None) -> go.Figure:
    df = weight_df.copy()
    if sku:
        df = df[df["sku_id"] == sku]

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.65, 0.35],
                        subplot_titles=["TCN Weight", "LGBM Weight"])

    daily = df.groupby("date")[["w_tcn", "w_lgbm", "regime"]].agg(
        {"w_tcn": "mean", "w_lgbm": "mean", "regime": lambda x: x.mode()[0]}
    ).reset_index()

    # Regime background
    for row in [1, 2]:
        in_vol = False
        start_d = None
        for _, r in daily.iterrows():
            if r["regime"] == "volatile" and not in_vol:
                in_vol = True
                start_d = r["date"]
            elif r["regime"] != "volatile" and in_vol:
                in_vol = False
                fig.add_vrect(x0=start_d, x1=r["date"],
                              fillcolor="#FEE2E2", opacity=0.3, line_width=0, row=row, col=1)
        if in_vol and start_d is not None:
            fig.add_vrect(x0=start_d, x1=daily["date"].iloc[-1],
                          fillcolor="#FEE2E2", opacity=0.3, line_width=0, row=row, col=1)

    fig.add_trace(go.Scatter(
        x=daily["date"], y=daily["w_tcn"], name="W(TCN)",
        line=dict(color=PALETTE["TCN Only"], width=2), fill="tozeroy",
        fillcolor="rgba(99,102,241,0.15)",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=daily["date"], y=daily["w_lgbm"], name="W(LGBM)",
        line=dict(color=PALETTE["LGBM Only"], width=2), fill="tozeroy",
        fillcolor="rgba(245,158,11,0.15)",
    ), row=2, col=1)

    fig.update_layout(height=420, paper_bgcolor=BG, plot_bgcolor=BG,
                      font=dict(family="Arial", size=12),
                      title=dict(text="Learned Fusion Weights Over Time (red = volatile regime)",
                                 font=dict(size=14)),
                      margin=dict(l=50, r=20, t=60, b=40),
                      showlegend=False)
    for axis in ["xaxis", "xaxis2", "yaxis", "yaxis2"]:
        fig.update_layout(**{axis: dict(gridcolor=GRID)})
    return fig


def plot_weight_distribution(weight_df: pd.DataFrame) -> go.Figure:
    stable = weight_df[weight_df["regime"] == "stable"]["w_tcn"]
    volatile = weight_df[weight_df["regime"] == "volatile"]["w_tcn"]

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=stable, name="Stable — W(TCN)", nbinsx=30,
        marker_color=PALETTE["TCN Only"], opacity=0.7,
    ))
    fig.add_trace(go.Histogram(
        x=volatile, name="Volatile — W(TCN)", nbinsx=30,
        marker_color=PALETTE["Adaptive Fusion"], opacity=0.7,
    ))
    fig.update_layout(
        barmode="overlay",
        **_base_layout("TCN Weight Distribution: Stable vs Volatile Regimes", height=350),
    )
    return fig


def plot_loss_curves(loss_history: dict) -> go.Figure:
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["TCN Training Loss", "Gating Network Loss"])

    if loss_history["tcn_train"]:
        fig.add_trace(go.Scatter(
            y=loss_history["tcn_train"], name="Train", line=dict(color=PALETTE["TCN Only"])
        ), row=1, col=1)
    if loss_history["tcn_val"]:
        fig.add_trace(go.Scatter(
            y=loss_history["tcn_val"], name="Val", line=dict(color=PALETTE["TCN Only"], dash="dash")
        ), row=1, col=1)
    if loss_history["gating_train"]:
        fig.add_trace(go.Scatter(
            y=loss_history["gating_train"], name="Train", line=dict(color=PALETTE["Adaptive Fusion"]),
            showlegend=False,
        ), row=1, col=2)
    if loss_history["gating_val"]:
        fig.add_trace(go.Scatter(
            y=loss_history["gating_val"], name="Val", line=dict(color=PALETTE["Adaptive Fusion"], dash="dash"),
            showlegend=False,
        ), row=1, col=2)

    fig.update_layout(height=330, paper_bgcolor=BG, plot_bgcolor=BG,
                      font=dict(family="Arial", size=12),
                      title=dict(text="Model Training Loss Curves", font=dict(size=14)),
                      margin=dict(l=50, r=20, t=60, b=40))
    for axis in ["xaxis", "xaxis2", "yaxis", "yaxis2"]:
        fig.update_layout(**{axis: dict(gridcolor=GRID)})
    return fig


def plot_robustness(rob_df: pd.DataFrame, metric: str = "RMSE") -> go.Figure:
    shock_types = rob_df["Shock Type"].unique().tolist()
    colors = [PALETTE["TCN Only"], PALETTE["LGBM Only"], PALETTE["Fixed 60/40"], PALETTE["Adaptive Fusion"]]
    variant_order = ["(a) TCN only", "(b) LGBM only", "(c) Fixed 60/40", "(d) Adaptive Fusion"]

    fig = go.Figure()
    for variant, color in zip(variant_order, colors):
        sub = rob_df[rob_df["Variant"] == variant]
        vals = [sub[sub["Shock Type"] == st][metric].values[0] if st in sub["Shock Type"].values else 0
                for st in shock_types]
        short = variant.split(") ")[1] if ") " in variant else variant
        fig.add_trace(go.Bar(name=short, x=shock_types, y=vals, marker_color=color, opacity=0.88))

    fig.update_layout(
        barmode="group",
        **_base_layout(f"Robustness Under Demand Disruptions — {metric}", height=370),
    )
    return fig


def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    top = fi_df.head(top_n).sort_values("importance")
    fig = go.Figure(go.Bar(
        x=top["importance"], y=top["feature"],
        orientation="h",
        marker_color=PALETTE["LGBM Only"],
    ))
    fig.update_layout(**_base_layout("LightGBM Feature Importance (top features)", height=380))
    return fig
