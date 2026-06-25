# 🔀 Hybrid Ensemble Architecture with Learnable Fusion

> **Context-aware adaptive gating for non-stationary demand forecasting**


## 📌 Problem Statement

Combining deep learning and machine learning forecasting models through **fixed weighted averaging** is a common but unjustified practice. Static weights cannot adapt to the fact that:

- **Deep sequential models (TCN)** dominate during *stable* demand periods with smooth, periodic patterns
- **Tree-based ensembles (LightGBM)** are more robust during *demand shocks* and volatile regimes

This prototype implements a **context-aware gating mechanism** that conditions fusion weights on raw input features — not model outputs — making it fundamentally different from a stacked meta-learner.

---

### Why This Is NOT a Stacked Meta-Learner

| Property | Stacked Meta-Learner | Adaptive Gating (This Work) |
|----------|---------------------|----------------------------|
| Gating input | Model outputs (ŷ₁, ŷ₂) | Raw context features |
| Regime awareness | Indirect (via predictions) | Direct (via volatility signals) |
| Interpretability | Low | High (visualise w over time) |
| Expressiveness | Dependent on predictions | Independent of prediction quality |

---

## 🗂 Project Structure

```
hybrid_ensemble/
├── app.py                    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── .streamlit/
│   └── config.toml           # Streamlit theme and server config
├── models/
│   ├── __init__.py
│   ├── tcn_model.py          # Temporal Convolutional Network
│   ├── lgbm_model.py         # LightGBM forecaster wrapper
│   └── gating_network.py     # Adaptive Gating MLP
└── utils/
    ├── __init__.py
    ├── data_generator.py     # Demand data with regime labels based on datasets provided 
    ├── metrics.py            # RMSE, MAE, MAPE, ablation, robustness
    ├── pipeline.py           # End-to-end training orchestrator
    └── plots.py              # Plotly chart builders
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10
- pip

### Local Installation

```bash
# Clone or download the project
cd project name

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Launch Streamlit app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 📊 Features

### 6 Interactive Tabs

| Tab | Content |
|-----|---------|
| 📊 Overview | Architecture summary, dataset stats, performance leaderboard |
| 📈 Forecasts | Per-SKU forecast comparison with regime shading |
| 🧪 Ablation Study | Four-way ablation: (a) TCN, (b) LGBM, (c) Fixed 60/40, (d) Adaptive |
| ⚖️ Fusion Weights | Time-series of learned weights, regime-stratified distribution |
| 💥 Robustness | Performance under multiplicative shocks, level shifts, stockouts |
| 🏋️ Training | Loss curves, feature importance, hyperparameter table, CSV export |

### Key Visualisations

- **Regime-stratified ablation heatmap** — RMSE/MAE split by stable vs volatile
- **Fusion weight time series** — w(TCN) and w(LGBM) plotted against regime background
- **Weight distribution histograms** — stable vs volatile regime weight allocation
- **Robustness grouped bar chart** — graceful degradation under 3 disruption types

---

## 🧪 Ablation Study Design

The full four-way ablation required by the challenge spec:

| Variant | Description |
|---------|-------------|
| (a) TCN only | Deep sequential model in isolation |
| (b) LGBM only | Tree-based ensemble in isolation |
| (c) Fixed 60/40 | Static weighted average (TCN×0.6 + LGBM×0.4) |
| (d) Adaptive Fusion | Learned gating with context-aware weights |

Results are reported **separately for stable and volatile regime windows**.

---

## 💥 Robustness Testing

Three disruption types are simulated on the test set:

| Type | Description |
|------|-------------|
| Multiplicative | Random window demand ×2 (promotional surge) |
| Level Shift | Sustained level change (structural break) |
| Stockout | Demand zeroed for a window (supply disruption) |

---

## ⚙️ Configuration

All hyperparameters are tunable via the sidebar:

| Parameter | Default | Range |
|-----------|---------|-------|
| Number of SKUs | 5 | 2–10 |
| Days of Data | 730 | 365–1000 |
| TCN Epochs | 30 | 10–80 |
| Gating Epochs | 80 | 30–150 |

Training results are cached in `.cache/` so reruns are instant.

---

## 📐 Technical Details

### Temporal Convolutional Network
- Architecture: 4 residual blocks, dilation factors 1, 2, 4, 8
- Channels: 32 per layer
- Kernel size: 3
- Sequence length: 14 timesteps
- Effective receptive field: (kernel-1) × sum(dilations) + 1 = 43 timesteps
- Regularisation: BatchNorm, Dropout (p=0.2), gradient clipping (norm=1.0)

### LightGBM Forecaster
- 300 gradient-boosted trees
- 63 leaves per tree
- Learning rate: 0.05 with early stopping (patience=50)
- Feature set: 20 engineered features (lags, rolling stats, seasonality encodings)

### Adaptive Gating MLP
- Input: 12 context features (volatility, momentum, seasonality — NOT model outputs)
- Architecture: Linear(12→64) → ReLU → Dropout(0.3) → Linear(64→32) → ReLU → Dropout(0.3) → Linear(32→2) → Softmax
- Trained on validation set with frozen base model parameters
- Optimiser: Adam (lr=5e-4, weight_decay=1e-4)

