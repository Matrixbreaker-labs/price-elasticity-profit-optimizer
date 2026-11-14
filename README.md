# Dynamic Excel Price Elasticity & Profit Optimization Engine

An automated econometric pricing and revenue optimization pipeline built with **Python**, **Statsmodels**, **Pandas**, and **Pydantic**. This tool ingests historical sales data directly from Excel (`.xlsx`) files, calculates Price Elasticity of Demand (PED) via Log-Linear OLS Regression, and mathematically identifies the optimal selling price to maximize net profit.

## 🚀 Key Features
- **Dynamic Excel Ingestion:** Reads unit price, sales volume, and production cost records directly from any client-provided `.xlsx` spreadsheet.
- **Strict Data Validation:** Enforces data integrity using **Pydantic** schemas to filter out invalid, missing, or negative entries before modeling.
- **Econometric OLS Regression:** Applies natural logarithmic transformations (`ln(Q) = a + b * ln(P)`) using **Statsmodels** to compute Price Elasticity, P-values, and R-Squared model fit accuracy.
- **Automated Profit Maximization:** Simulates 300+ dynamic price points above production cost to pinpoint the exact profit-maximizing selling price.
- **Instant Excel Reporting:** Exports the complete price simulation table (`optimized_pricing_<filename>.xlsx`) ready for executive decision-making.

## 🛠️ Tech Stack
- **Language:** Python 3.10+
- **Econometrics & Math:** `statsmodels`, `numpy`
- **Data Processing:** `pandas`, `openpyxl`
- **Data Validation:** `pydantic`

## 📊 Input Excel Format
Ensure your input `.xlsx` file contains the following three required columns:

| unit_price | units_sold | unit_cost |
| :--- | :--- | :--- |
| 45.00 | 1250 | 25.00 |
| 48.00 | 1120 | 25.00 |
| 52.00 | 960 | 25.00 |

## 💻 How to Run
1. Install the required dependencies:
   ```bash
   pip install pandas numpy statsmodels pydantic openpyxl
   ```
2. Run the script in Google Colab or your local Python environment:
   ```bash
   python main.py
   ```
3. Upload your `.xlsx` sales file when prompted, view the regression insights in the console, and download the generated `optimized_pricing_*.xlsx` report.
