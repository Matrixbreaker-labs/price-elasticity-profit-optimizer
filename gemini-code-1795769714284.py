import io
import json
import urllib.request
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
import streamlit as st
from pydantic import BaseModel, Field, ValidationError

# =====================================================================
# PAGE CONFIGURATION
# =====================================================================
st.set_page_config(
    page_title="Price Elasticity & Profit Optimizer v2",
    page_icon="📈",
    layout="wide",
)


# =====================================================================
# DATA VALIDATION & COLUMN NORMALIZATION
# =====================================================================
class SalesRecordSchema(BaseModel):
    unit_price: float = Field(..., gt=0)
    units_sold: int = Field(..., gt=0)
    unit_cost: float = Field(..., gt=0)


COLUMN_ALIASES = {
    "unit_price": ["unit_price", "price", "selling_price", "avg_price", "rate"],
    "units_sold": ["units_sold", "quantity", "qty", "demand", "units", "sales_volume"],
    "unit_cost": ["unit_cost", "cost", "cogs", "production_cost", "variable_cost"],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    lower_map = {col.strip().lower().replace(" ", "_"): col for col in df.columns}
    rename_dict = {}
    for target_col, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower_map:
                rename_dict[lower_map[alias]] = target_col
                break
    return df.rename(columns=rename_dict)


def generate_sample_data() -> pd.DataFrame:
    """Generates realistic synthetic sales data for instant live demos."""
    np.random.seed(42)
    prices = np.array([18.0, 19.5, 20.0, 21.0, 22.5, 23.0, 24.5, 25.0, 26.5, 28.0, 29.0, 30.5])
    true_elasticity = -1.85
    base_demand = np.exp(11.2 + true_elasticity * np.log(prices))
    noise = np.random.normal(1.0, 0.04, size=len(prices))
    units = np.maximum(5, np.round(base_demand * noise)).astype(int)
    costs = np.full(len(prices), 12.50)
    return pd.DataFrame({"unit_price": prices, "units_sold": units, "unit_cost": costs})


def trigger_n8n_webhook(webhook_url: str, payload: dict) -> tuple[bool, str]:
    """Sends pricing results JSON payload to an n8n Webhook trigger."""
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            webhook_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return True, f"HTTP {resp.status} — Sent to n8n successfully!"
    except Exception as exc:
        return False, f"Webhook error: {exc}"


# =====================================================================
# SIDEBAR CONTROLS & N8N AUTOMATION BRIDGE
# =====================================================================
with st.sidebar:
    st.header("📂 1. Data Source")
    data_mode = st.radio(
        "Choose input method:",
        ["Upload Excel / CSV", "Use Built-in Demo Dataset"],
    )

    uploaded_file = None
    if data_mode == "Upload Excel / CSV":
        uploaded_file = st.file_uploader(
            "Upload sales file (.xlsx or .csv)",
            type=["xlsx", "csv"],
        )

    st.divider()
    st.header("⚙️ 2. Simulation Settings")
    cost_override = st.number_input(
        "Override Unit Cost ($) [0 = use file avg]",
        min_value=0.0,
        value=0.0,
        step=0.50,
    )
    max_price_multiplier = st.slider(
        "Max Price Search Range (× Historical Max)",
        min_value=1.1,
        max_value=2.5,
        value=1.5,
        step=0.1,
    )

    st.divider()
    st.header("🔗 3. n8n Automation Hook")
    n8n_webhook_url = st.text_input(
        "n8n Webhook URL (Optional)",
        placeholder="https://your-n8n-domain/webhook/pricing-report",
    )


# =====================================================================
# MAIN HEADER & DATA INGESTION
# =====================================================================
st.title("📈 Dynamic Price Elasticity & Profit Optimizer")
st.caption("Econometric Log-Linear Demand Modeling • Real-Time What-If Simulator • n8n Automation Ready")

raw_df: Optional[pd.DataFrame] = None
source_name = "demo_sales_data.xlsx"

if data_mode == "Use Built-in Demo Dataset":
    raw_df = generate_sample_data()
elif uploaded_file is not None:
    source_name = uploaded_file.name
    try:
        if source_name.lower().endswith(".csv"):
            raw_df = pd.read_csv(uploaded_file)
        else:
            raw_df = pd.read_excel(uploaded_file)
    except Exception as err:
        st.error(f"Could not read file: {err}")
        st.stop()

if raw_df is None:
    st.info("👈 Upload an Excel/CSV file or select **Use Built-in Demo Dataset** in the sidebar to launch the simulation.")
    st.stop()

# Normalize & Validate Rows
df_norm = normalize_columns(raw_df)
valid_records = []
invalid_count = 0

for _, row in df_norm.iterrows():
    try:
        rec = SalesRecordSchema(
            unit_price=float(row["unit_price"]),
            units_sold=int(round(float(row["units_sold"]))),
            unit_cost=float(row["unit_cost"]),
        )
        valid_records.append(rec.model_dump())
    except (ValidationError, KeyError, ValueError, TypeError):
        invalid_count += 1

if len(valid_records) < 3:
    st.error(
        "Minimum 3 valid rows required with columns: `unit_price`, `units_sold`, and `unit_cost`."
    )
    st.stop()

df = pd.DataFrame(valid_records)
if invalid_count > 0:
    st.warning(f"Skipped {invalid_count} invalid row(s) during validation. {len(df)} clean records loaded.")


# =====================================================================
# ECONOMETRIC MODELING & OPTIMIZATION
# =====================================================================
df["ln_price"] = np.log(df["unit_price"])
df["ln_demand"] = np.log(df["units_sold"])

X = sm.add_constant(df["ln_price"])
y = df["ln_demand"]
model = sm.OLS(y, X).fit()

intercept = float(model.params["const"])
elasticity = float(model.params["ln_price"])
p_value = float(model.pvalues["ln_price"])
r_squared = float(model.rsquared)
ci_low, ci_high = [float(v) for v in model.conf_int().loc["ln_price"]]

avg_cost = float(cost_override) if cost_override > 0 else float(df["unit_cost"].mean())
avg_price = float(df["unit_price"].mean())

baseline_demand = float(np.exp(intercept + elasticity * np.log(avg_price)))
baseline_revenue = avg_price * baseline_demand
baseline_profit = (avg_price - avg_cost) * baseline_demand

min_test_price = max(avg_cost * 1.05, float(df["unit_price"].min()) * 0.7)
max_test_price = max(min_test_price * 1.2, float(df["unit_price"].max()) * max_price_multiplier)
test_prices = np.linspace(min_test_price, max_test_price, 400)

pred_demand = np.exp(intercept + elasticity * np.log(test_prices))
pred_revenue = test_prices * pred_demand
pred_profit = (test_prices - avg_cost) * pred_demand

best_idx = int(np.argmax(pred_profit))
optimal_price = float(test_prices[best_idx])
optimal_units = float(pred_demand[best_idx])
optimal_revenue = float(pred_revenue[best_idx])
max_profit = float(pred_profit[best_idx])
profit_lift_pct = ((max_profit - baseline_profit) / abs(baseline_profit) * 100) if baseline_profit != 0 else 0.0


# =====================================================================
# KPI CARDS
# =====================================================================
col1, col2, col3, col4 = st.columns(4)
col1.metric(
    "Price Elasticity (PED)",
    f"{elasticity:.3f}",
    "Elastic" if abs(elasticity) > 1 else "Inelastic",
)
col2.metric(
    "Optimal Selling Price",
    f"${optimal_price:.2f}",
    f"{optimal_price - avg_price:+.2f} vs. avg",
)
col3.metric(
    "Projected Max Profit",
    f"${max_profit:,.2f}",
    f"{profit_lift_pct:+.1f}% lift",
)
col4.metric(
    "Model Fit (R²)",
    f"{r_squared:.3f}",
    f"p = {p_value:.4f}",
)

if elasticity >= 0:
    st.warning("⚠️ Positive/zero price elasticity detected. Review historical promotions or seasonality before applying price changes.")


# =====================================================================
# INTERACTIVE WHAT-IF SIMULATOR SLIDER
# =====================================================================
st.subheader("🎛️ Interactive What-If Price Simulator")
sim_price = st.slider(
    "Drag slider to test any selling price ($):",
    min_value=float(np.round(min_test_price, 2)),
    max_value=float(np.round(max_test_price, 2)),
    value=float(np.round(optimal_price, 2)),
    step=0.10,
)

sim_demand = float(np.exp(intercept + elasticity * np.log(sim_price)))
sim_revenue = sim_price * sim_demand
sim_profit = (sim_price - avg_cost) * sim_demand

s1, s2, s3 = st.columns(3)
s1.metric("Simulated Demand", f"{int(round(sim_demand)):,} units")
s2.metric("Simulated Revenue", f"${sim_revenue:,.2f}")
s3.metric(
    "Simulated Profit",
    f"${sim_profit:,.2f}",
    f"${sim_profit - baseline_profit:+,.2f} vs. baseline",
)


# =====================================================================
# INTERACTIVE PLOTLY CHARTS
# =====================================================================
tab1, tab2, tab3 = st.tabs(["📊 Profit & Revenue Curve", "📉 Demand Elasticity Fit", "📋 Data & Export"])

with tab1:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=test_prices,
            y=pred_profit,
            mode="lines",
            name="Projected Profit ($)",
            line=dict(width=3, color="#10b981"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=test_prices,
            y=pred_revenue,
            mode="lines",
            name="Projected Revenue ($)",
            line=dict(width=2, dash="dash", color="#3b82f6"),
            yaxis="y2",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[optimal_price],
            y=[max_profit],
            mode="markers+text",
            name="Optimal Price",
            text=[f