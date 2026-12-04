☕ Afficionado Coffee Roasters — Sales Analytics & Intraday Demand Forecasting

An end-to-end exploratory data analysis (EDA) and interactive Streamlit executive dashboard for Afficionado Coffee Roasters, built to uncover store-level revenue drivers, hourly rush patterns, product-mix performance, and intraday demand forecasts across 149,116 point-of-sale transactions.

📌 Project Overview

Coffee retail demand fluctuates sharply throughout the day—morning rushes create sudden volume spikes, while afternoon demand varies by store location. This project transforms raw POS transaction data into an interactive decision-support tool for:

Store-level revenue & ticket-size benchmarking

Hourly peak-demand detection & staffing alignment

Category & best-seller inventory prioritization

Intraday hourly forecasting, model comparison & rush-scenario planning

📊 Key Findings (EDA Highlights)

Metric / Dimension

Verified Result

Total Revenue

$698,812.33 across 149,116 transactions and 214,470 units sold

Store Locations

3 stores: Hell's Kitchen, Astoria, and Lower Manhattan

Top Revenue Store

Hell's Kitchen ($236,511.17), followed by Astoria ($232,243.91) and Lower Manhattan ($230,057.25)

Highest Demand & ATV Store

Lower Manhattan (71,742 units sold; $4.81 average transaction value)

Peak Rush Window

8:00 AM – 10:00 AM, peaking at 10:00 AM (26,713 units / $88,673.39) across all 3 stores

Top Revenue Categories

Coffee ($269,952.45 / 89,250 units) and Tea ($196,405.95 / 69,737 units)

#1 Best-Selling Product

Earl Grey Rg (4,708 units sold)

✨ Dashboard Features (app.py)

☕ Overview & Hourly Rush

Executive KPI cards (Total Revenue, Transactions, Units Sold, Average Transaction Value) dynamically filtered by store, category, and operating hours.

Interactive hourly revenue/demand trend chart highlighting the 8 AM – 10 AM Morning Rush and store-level ATV comparison.

🔮 Forecasting & Models

Time-based train/test split across continuous operating hours (6 AM – 8 PM) with a configurable Test Horizon slider (2–6 hours).

Evaluates Naive, Moving Average (3h), Exponential Smoothing (Holt), and Gradient Boosting on MAE, RMSE, MAPE (%), Peak Error Rate (%), and Forecast Accuracy (%) with 95% confidence intervals.

Demand Rush Scenario Simulation (±5% to ±30%) with Live Manager Suggestions that adapt staffing, stock-buffer, and waste-control guidance to the selected store and sensitivity level.

🔥 Store × Hour Heatmap

Demand intensity heatmap across all three stores and operating hours, plus a peak-hour summary table.

🥐 Categories & Best Sellers

Category revenue ranking, Top 10 best-selling products, and store-by-category grouped comparisons.

📋 Insights & Data Explorer

Actionable operational recommendations, searchable transaction table, and one-click filtered CSV export.

⚠️ Dataset Scope & Forecasting Note

The source dataset (Afficionado Coffee Roasters.xlsx - Transactions.csv, 149,116 rows × 11 columns, 0 nulls, 0 duplicates) records year (2025) and transaction_time (HH:MM:SS) without calendar dates (transaction_date).

Implemented Approach: To avoid fabricating synthetic dates, forecasting is modeled strictly on the ordered intraday hourly series (6 AM – 8 PM) paired with probabilistic Worst-Case / Baseline / Peak-Rush scenario simulations.

Data Engineering Recommendation: Capturing transaction_date in future POS exports will unlock multi-day (1–30 day) calendar forecasting with Prophet/SARIMA and day-of-week seasonality.

🛠️ Tech Stack

Python (pandas, numpy, scikit-learn)

Dashboard & Visualization (streamlit, plotly, matplotlib, seaborn)

Notebook (Afficionado_Coffee_Forecasting_ (4).ipynb)

📁 Repository Structure

Afficionado-Coffee-Roasters-Dashboard/
├── app.py                                              # Dark-roast themed Streamlit dashboard
├── Afficionado_Coffee_Forecasting_ (4).ipynb           # Exploratory Data Analysis notebook
└── README.md                                           # Project documentation


🚀 Run Locally in VS Code

Clone the repository

git clone https://github.com/khanarooba2003is-oss/Afficionado-Coffee-Roasters-Dashboard.git
cd Afficionado-Coffee-Roasters-Dashboard


Install dependencies

pip install -r requirements.txt


Launch the Streamlit dashboard

streamlit run app.py
