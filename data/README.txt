# Predictive Demand Forecasting — Synthetic 200-Customer Dataset

This dataset is fully synthetic and contains no real personal information.

## Contents
- `customers_200.csv`: exactly 200 unique customer profiles.
- `transactions_1600.csv`: 1,600 purchase transactions across 2024–2025 (8 per customer).
- `daily_demand.csv`: daily total quantity, sales, transaction count, and unique customers.
- `monthly_demand.csv`: monthly aggregated demand and sales.
- `product_daily_demand.csv`: daily quantity and sales for each of 10 products, including zero-demand dates.
- `products.csv`: product catalogue and base prices.
- `data_dictionary.csv`: sheet/file descriptions.
- `Predictive_Demand_Forecasting_200_Customers.xlsx`: all datasets in one Excel workbook.

## Recommended use
For an initial overall demand forecasting model, use `daily_demand.csv` with:
- Date as the time column
- Total_Quantity as the target variable

For product-level forecasting, use `product_daily_demand.csv`:
- Date as the time column
- Product_ID to select a product
- Demand_Quantity as the target variable

## Important limitations
This is generated demonstration data, not actual business data. It is suitable for learning, prototyping, and demonstrating a forecasting workflow. Model accuracy on synthetic data does not establish real-world business performance.
