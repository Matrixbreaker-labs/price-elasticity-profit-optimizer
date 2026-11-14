import numpy as np
import pandas as pd
import statsmodels.api as sm
from pydantic import BaseModel, Field, ValidationError
from google.colab import files

# 1. Data Validation Schema
class SalesRecordSchema(BaseModel):
    unit_price: float = Field(..., gt=0)
    units_sold: int = Field(..., gt=0)
    unit_cost: float = Field(..., gt=0)

# 2. Dynamic Excel Ingestion & Econometric Engine
def run_dynamic_elasticity_pipeline():
    print("=================================================================")
    print("📈 INITIALIZING: DYNAMIC EXCEL PRICE ELASTICITY ENGINE")
    print("=================================================================\n")

    # Upload Excel file from local device
    print("[📂] Please upload the client's Excel (.xlsx) sales file:")
    uploaded = files.upload()
    
    if not uploaded:
        print("[❌] No file uploaded. Execution halted.")
        return

    input_filename = list(uploaded.keys())[0]
    print(f"\n[✔] File '{input_filename}' loaded successfully. Validating records...")

    # Read Excel file
    try:
        raw_df = pd.read_excel(input_filename)
    except Exception as e:
        print(f"[❌] Error reading Excel file: {e}")
        return

    # Validate each row using Pydantic
    valid_records = []
    for index, row in raw_df.iterrows():
        try:
            record = SalesRecordSchema(
                unit_price=float(row["unit_price"]),
                units_sold=int(row["units_sold"]),
                unit_cost=float(row["unit_cost"])
            )
            valid_records.append(record.model_dump())
        except (ValidationError, KeyError, ValueError) as e:
            print(f"[⚠️] Skipping invalid row {index + 2}: {e}")

    if len(valid_records) < 3:
        print("[❌] Insufficient valid records (minimum 3 required for regression).")
        return

    df = pd.DataFrame(valid_records)
    print(f"[✔] {len(df)} valid sales records verified.\n")

    # Econometric Log-Linear Transformation: ln(Q) = a + b * ln(P)
    df["ln_price"] = np.log(df["unit_price"])
    df["ln_demand"] = np.log(df["units_sold"])

    # Fit OLS Regression Model
    X = sm.add_constant(df["ln_price"])
    y = df["ln_demand"]
    model = sm.OLS(y, X).fit()

    elasticity = model.params["ln_price"]
    p_value = model.pvalues["ln_price"]
    r_squared = model.rsquared

    print("-----------------------------------------------------------------")
    print("📊 ECONOMETRIC REGRESSION RESULTS (LOG-LINEAR MODEL)")
    print("-----------------------------------------------------------------")
    print(f"|-- Price Elasticity of Demand (PED): {elasticity:.4f}")
    print(f"|-- Statistical Significance (P-Value): {p_value:.6f}")
    print(f"|-- Model Fit Accuracy (R-Squared): {r_squared:.4f}")

    if abs(elasticity) > 1:
        demand_type = "ELASTIC (High price sensitivity; demand drops sharply if price rises)"
    else:
        demand_type = "INELASTIC (Low price sensitivity; demand remains stable if price rises)"
    print(f"|-- Demand Sensitivity: {demand_type}")

    # 3. Dynamic Profit Maximization Simulation
    min_test_price = df["unit_cost"].mean() * 1.1
    max_test_price = df["unit_price"].max() * 1.5
    test_prices = np.linspace(min_test_price, max_test_price, 300)

    intercept = model.params["const"]
    avg_unit_cost = df["unit_cost"].mean()

    predicted_demand = np.exp(intercept + elasticity * np.log(test_prices))
    predicted_revenue = test_prices * predicted_demand
    predicted_profit = (test_prices - avg_unit_cost) * predicted_demand

    max_profit_idx = np.argmax(predicted_profit)
    optimal_price = test_prices[max_profit_idx]
    max_profit = predicted_profit[max_profit_idx]
    expected_units = predicted_demand[max_profit_idx]

    print("\n-----------------------------------------------------------------")
    print("💰 PROFIT MAXIMIZATION & PRICING RECOMMENDATION")
    print("-----------------------------------------------------------------")
    print(f"|-- Average Production Cost per Unit: ${avg_unit_cost:.2f}")
    print(f"|-- Optimal Selling Price: ${optimal_price:.2f}")
    print(f"|-- Expected Sales at Optimal Price: {int(expected_units)} units")
    print(f"|-- Projected Maximum Profit: ${max_profit:,.2f}")
    print("-----------------------------------------------------------------")

    # Export simulation report to Excel
    sim_df = pd.DataFrame({
        "Simulated_Price ($)": np.round(test_prices, 2),
        "Predicted_Demand (Units)": np.round(predicted_demand, 0),
        "Projected_Revenue ($)": np.round(predicted_revenue, 2),
        "Projected_Profit ($)": np.round(predicted_profit, 2)
    })
    output_file = f"optimized_pricing_{input_filename}"
    sim_df.to_excel(output_file, index=False)
    print(f"\n[💾] Full pricing simulation exported to: {output_file}")

if __name__ == "__main__":
    run_dynamic_elasticity_pipeline()
