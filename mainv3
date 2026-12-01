import os
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from typing import Optional
from pydantic import BaseModel, Field, ValidationError
from google.colab import files

# 1. Flexible Enterprise Data Validation Schema
class SalesRecordSchemaV3(BaseModel):
    sku: str = Field(default="DEFAULT_PRODUCT")
    unit_price: float = Field(..., gt=0)
    units_sold: int = Field(..., gt=0)
    unit_cost: float = Field(..., gt=0)
    ad_spend: Optional[float] = Field(default=None, ge=0)
    competitor_price: Optional[float] = Field(default=None, gt=0)

# 2. Outlier Removal Helper (IQR Method)
def remove_outliers(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if len(df) < 8:
        return df
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]

# 3. Core Econometric & Optimization Engine (v3.0)
def run_dynamic_elasticity_pipeline_v3(filter_outliers: bool = True):
    print("=================================================================")
    print("🌐 INITIALIZING: ENTERPRISE PRICE ELASTICITY ENGINE (v3.0)")
    print("=================================================================\n")

    print("[📂] Please upload the client's Excel (.xlsx) sales file:")
    uploaded = files.upload()
    if not uploaded:
        print("[❌] No file uploaded. Execution halted.")
        return

    # Fixed: Extract the first filename string from the uploaded dictionary
    input_filename = list(uploaded.keys())[0]
    base_name = os.path.splitext(input_filename)[0]

    try:
        raw_df = pd.read_excel(input_filename)
        raw_df.columns = [str(col).strip().lower() for col in raw_df.columns]
    except Exception as e:
        print(f"[❌] Error reading Excel file: {e}")
        return

    if "product_id" in raw_df.columns and "sku" not in raw_df.columns:
        raw_df.rename(columns={"product_id": "sku"}, inplace=True)

    required_cols = {"unit_price", "units_sold", "unit_cost"}
    if not required_cols.issubset(set(raw_df.columns)):
        print(f"[❌] Missing required columns: {required_cols}")
        return

    valid_records = []
    for index, row in raw_df.iterrows():
        try:
            record = SalesRecordSchemaV3(
                sku=str(row["sku"]).strip() if "sku" in raw_df.columns and pd.notna(row["sku"]) else "MAIN_PRODUCT",
                unit_price=float(row["unit_price"]),
                units_sold=int(float(row["units_sold"])),
                unit_cost=float(row["unit_cost"]),
                ad_spend=float(row["ad_spend"]) if "ad_spend" in raw_df.columns and pd.notna(row["ad_spend"]) else None,
                competitor_price=float(row["competitor_price"]) if "competitor_price" in raw_df.columns and pd.notna(row["competitor_price"]) else None
            )
            valid_records.append(record.model_dump())
        except (ValidationError, ValueError):
            print(f"[⚠️] Skipping invalid row {index + 2}")

    master_df = pd.DataFrame(valid_records)
    if master_df.empty:
        print("[❌] No valid records found.")
        return

    skus = master_df["sku"].unique()
    print(f"\n[✔] Verified {len(master_df)} records across {len(skus)} product(s)/SKU(s).\n")

    executive_summaries = []
    sku_simulations = {}

    for sku in skus:
        df = master_df[master_df["sku"] == sku].copy()
        
        if filter_outliers:
            before_len = len(df)
            df = remove_outliers(df, "units_sold")
            if len(df) < before_len:
                print(f"[🧹] [{sku}] Filtered {before_len - len(df)} outlier row(s).")

        if len(df) < 4:
            print(f"[⚠️] [{sku}] Skipped: Insufficient data points ({len(df)} rows) for reliable regression.")
            continue

        df["ln_price"] = np.log(df["unit_price"])
        df["ln_demand"] = np.log(df["units_sold"])
        features = ["ln_price"]

        has_ad = df["ad_spend"].notna().all() and (df["ad_spend"] > 0).all() and df["ad_spend"].nunique() > 1
        has_comp = df["competitor_price"].notna().all() and df["competitor_price"].nunique() > 1

        if has_ad:
            df["ln_ad_spend"] = np.log(df["ad_spend"])
            features.append("ln_ad_spend")
        if has_comp:
            df["ln_comp_price"] = np.log(df["competitor_price"])
            features.append("ln_comp_price")

        X = sm.add_constant(df[features])
        y = df["ln_demand"]
        model = sm.OLS(y, X).fit()

        elasticity = model.params["ln_price"]
        p_value = model.pvalues["ln_price"]
        r_squared = model.rsquared
        cross_elasticity = model.params["ln_comp_price"] if has_comp else np.nan
        ad_elasticity = model.params["ln_ad_spend"] if has_ad else np.nan

        base_log_demand = model.params["const"]
        if has_ad:
            base_log_demand += ad_elasticity * df["ln_ad_spend"].mean()
        if has_comp:
            base_log_demand += cross_elasticity * df["ln_comp_price"].mean()

        avg_unit_cost = df["unit_cost"].mean()
        current_avg_price = df["unit_price"].mean()
        current_avg_units = df["units_sold"].mean()
        current_avg_profit = (current_avg_price - avg_unit_cost) * current_avg_units

        min_test_price = avg_unit_cost * 1.05
        max_test_price = df["unit_price"].max() * 1.5
        test_prices = np.linspace(min_test_price, max_test_price, 300)

        predicted_demand = np.exp(base_log_demand + elasticity * np.log(test_prices))
        predicted_revenue = test_prices * predicted_demand
        predicted_profit = (test_prices - avg_unit_cost) * predicted_demand

        max_idx = np.argmax(predicted_profit)
        optimal_price = test_prices[max_idx]
        max_profit = predicted_profit[max_idx]
        expected_units = predicted_demand[max_idx]
        profit_lift = ((max_profit - current_avg_profit) / abs(current_avg_profit)) * 100

        status_flag = "OK"
        if elasticity >= 0:
            status_flag = "WARNING: Positive PED (Check Data)"
        elif p_value > 0.05:
            status_flag = "WARNING: Low Significance (P > 0.05)"

        executive_summaries.append({
            "SKU": sku,
            "Model_Type": f"Multivariate ({len(features)} vars)" if len(features) > 1 else "Univariate",
            "Price_Elasticity (PED)": round(elasticity, 4),
            "Cross_Price_Elasticity": round(cross_elasticity, 4) if has_comp else "N/A",
            "Ad_Spend_Elasticity": round(ad_elasticity, 4) if has_ad else "N/A",
            "P_Value": round(p_value, 5),
            "R_Squared": round(r_squared, 4),
            "Current_Avg_Price ($)": round(current_avg_price, 2),
            "Unit_Cost ($)": round(avg_unit_cost, 2),
            "Optimal_Price ($)": round(optimal_price, 2),
            "Expected_Units": int(expected_units),
            "Current_Avg_Profit ($)": round(current_avg_profit, 2),
            "Projected_Max_Profit ($)": round(max_profit, 2),
            "Profit_Lift (%)": round(profit_lift, 2),
            "Model_Status": status_flag
        })

        sku_simulations[sku] = pd.DataFrame({
            "Simulated_Price ($)": np.round(test_prices, 2),
            "Predicted_Demand (Units)": np.round(predicted_demand, 0),
            "Projected_Revenue ($)": np.round(predicted_revenue, 2),
            "Projected_Profit ($)": np.round(predicted_profit, 2)
        })

    if not executive_summaries:
        print("[❌] Could not generate models for any SKU.")
        return

    summary_df = pd.DataFrame(executive_summaries)
    print("-----------------------------------------------------------------")
    print("📊 PORTFOLIO EXECUTIVE SUMMARY")
    print("-----------------------------------------------------------------")
    print(summary_df[["SKU", "Price_Elasticity (PED)", "Current_Avg_Price ($)", "Optimal_Price ($)", "Profit_Lift (%)", "Model_Status"]].to_string(index=False))

    # Fixed: Clean chart filename
    chart_filename = f"v3_portfolio_chart_{base_name}.png"
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(summary_df))
    width = 0.35

    ax.bar(x - width/2, summary_df["Current_Avg_Price ($)"], width, label="Current Avg Price ($)", color="#95a5a6")
    ax.bar(x + width/2, summary_df["Optimal_Price ($)"], width, label="Optimal Price ($)", color="#2ecc71")

    ax.set_ylabel("Price ($)")
    ax.set_title("Current vs. Optimal Pricing Across Products (v3.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_df["SKU"], rotation=25, ha="right")
    ax.legend()
    plt.tight_layout()
    plt.savefig(chart_filename, dpi=300)
    plt.close()

    output_file = f"v3_enterprise_pricing_{base_name}.xlsx"
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Portfolio_Summary", index=False)
        for sku, sim_df in sku_simulations.items():
            safe_sheet_name = f"Sim_{str(sku)[:25]}"
            sim_df.to_excel(writer, sheet_name=safe_sheet_name, index=False)

    print(f"\n[💾] Enterprise report exported: {output_file}")
    files.download(output_file)
    files.download(chart_filename)

if __name__ == "__main__":
    run_dynamic_elasticity_pipeline_v3(filter_outliers=True)
