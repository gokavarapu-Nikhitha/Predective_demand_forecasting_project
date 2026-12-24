
import pandas as pd
from pathlib import Path

# -----------------------------------
# 1. LOAD DATASET
# -----------------------------------

df = pd.read_csv("data/transactions_1600.csv")

print("ORIGINAL DATASET")
print(df.head())

print("\nOriginal rows:", len(df))

# -----------------------------------
# 2. CHECK MISSING VALUES
# -----------------------------------

print("\nMISSING VALUES")
print(df.isnull().sum())

# Remove rows missing essential information
required_columns = [
    "Transaction_ID",
    "Customer_ID",
    "Purchase_Date",
    "Product_ID",
    "Quantity",
    "Unit_Price_INR"
]

df = df.dropna(subset=required_columns)

# -----------------------------------
# 3. REMOVE DUPLICATES
# -----------------------------------

df = df.drop_duplicates(subset="Transaction_ID")

print("\nRows after duplicate removal:", len(df))

# -----------------------------------
# 4. CONVERT DATA TYPES
# -----------------------------------

df["Purchase_Date"] = pd.to_datetime(
    df["Purchase_Date"],
    errors="coerce"
)

df["Quantity"] = pd.to_numeric(
    df["Quantity"],
    errors="coerce"
)

df["Unit_Price_INR"] = pd.to_numeric(
    df["Unit_Price_INR"],
    errors="coerce"
)

df["Discount_Percent"] = pd.to_numeric(
    df["Discount_Percent"],
    errors="coerce"
)

# Remove invalid records
df = df.dropna(
    subset=[
        "Purchase_Date",
        "Quantity",
        "Unit_Price_INR",
        "Discount_Percent"
    ]
)

# -----------------------------------
# 5. REMOVE INVALID VALUES
# -----------------------------------

df = df[
    (df["Quantity"] > 0) &
    (df["Unit_Price_INR"] > 0) &
    (df["Discount_Percent"].between(0, 100))
].copy()

# -----------------------------------
# 6. RECALCULATE SALES
# -----------------------------------

df["Sales_INR"] = (
    df["Quantity"] *
    df["Unit_Price_INR"] *
    (1 - df["Discount_Percent"] / 100)
).round(2)

# -----------------------------------
# 7. CREATE DAILY DEMAND DATA
# -----------------------------------

daily_demand = (
    df.groupby("Purchase_Date")
    .agg(
        Total_Quantity=("Quantity", "sum"),
        Total_Sales_INR=("Sales_INR", "sum"),
        Number_of_Transactions=("Transaction_ID", "count"),
        Unique_Customers=("Customer_ID", "nunique")
    )
    .reset_index()
)

# Include dates with zero demand
all_dates = pd.date_range(
    start="2024-01-01",
    end="2025-12-31",
    freq="D"
)

daily_demand = (
    daily_demand.set_index("Purchase_Date")
    .reindex(all_dates, fill_value=0)
    .rename_axis("Date")
    .reset_index()
)

# -----------------------------------
# 8. CREATE PROCESSED FOLDER
# -----------------------------------

output_folder = Path("data/processed")
output_folder.mkdir(parents=True, exist_ok=True)

# -----------------------------------
# 9. SAVE CLEANED DATA
# -----------------------------------

df.to_csv(
    output_folder / "cleaned_transactions.csv",
    index=False
)

daily_demand.to_csv(
    output_folder / "cleaned_daily_demand.csv",
    index=False
)

# -----------------------------------
# 10. FINAL REPORT
# -----------------------------------

print("\nDATA PREPROCESSING COMPLETED!")

print("Cleaned transactions:", len(df))
print("Daily demand records:", len(daily_demand))

print("\nFinal missing values:")
print(df.isnull().sum())

print("\nCleaned daily demand preview:")
print(daily_demand.head())

print("\nFiles saved successfully!")
