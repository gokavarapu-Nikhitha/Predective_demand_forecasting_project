
import pandas as pd
from pathlib import Path

# -------------------------------------
# 1. LOAD CLEANED DAILY DEMAND DATA
# -------------------------------------

df = pd.read_csv(
    "data/processed/cleaned_daily_demand.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

print("Original Dataset:")
print(df.head())

# -------------------------------------
# 2. CREATE DATE FEATURES
# -------------------------------------

df["Day"] = df["Date"].dt.day
df["Day_of_Week"] = df["Date"].dt.day_of_week
df["Month"] = df["Date"].dt.month
df["Quarter"] = df["Date"].dt.quarter
df["Year"] = df["Date"].dt.year

# 1 = weekend, 0 = weekday
df["Is_Weekend"] = (
    df["Day_of_Week"] >= 5
).astype(int)
import numpy as np

# Cyclical month features
df["Month_Sin"] = np.sin(
    2 * np.pi * df["Month"] / 12
)

df["Month_Cos"] = np.cos(
    2 * np.pi * df["Month"] / 12
)

# Cyclical weekday features
df["Weekday_Sin"] = np.sin(
    2 * np.pi * df["Day_of_Week"] / 7
)

df["Weekday_Cos"] = np.cos(
    2 * np.pi * df["Day_of_Week"] / 7
)
# -------------------------------------
# 3. CREATE LAG FEATURES
# -------------------------------------

# Previous day demand
df["Lag_1"] = df["Total_Quantity"].shift(1)

# Demand 7 days ago
df["Lag_7"] = df["Total_Quantity"].shift(7)

# Demand 14 days ago
df["Lag_14"] = df["Total_Quantity"].shift(14)

# Demand 28 days ago
df["Lag_28"] = df["Total_Quantity"].shift(28)

# -------------------------------------
# 4. CREATE ROLLING AVERAGES
# -------------------------------------

# Shift by one day to avoid using today's demand
previous_demand = df["Total_Quantity"].shift(1)

df["Rolling_Mean_7"] = (
    previous_demand.rolling(window=7).mean()
)

df["Rolling_Mean_14"] = (
    previous_demand.rolling(window=14).mean()
)

df["Rolling_Mean_28"] = (
    previous_demand.rolling(window=28).mean()
)

# -------------------------------------
# 5. CHECK FEATURE DATA
# -------------------------------------

print("\nFEATURE ENGINEERING RESULTS")
print(df.head(35))

print("\nMissing values in new features:")
print(df.isnull().sum())

# -------------------------------------
# 6. SAVE FEATURE DATASET
# -------------------------------------

output_folder = Path("data/processed")
output_folder.mkdir(parents=True, exist_ok=True)

df.to_csv(
    output_folder / "demand_features.csv",
    index=False
)

# Create model-ready dataset
model_df = df.dropna().copy()

model_df.to_csv(
    output_folder / "model_ready_dataset.csv",
    index=False
)

print("\nFEATURE ENGINEERING COMPLETED!")
print("Total daily records:", len(df))
print("Model-ready records:", len(model_df))

print("\nSaved files:")
print("demand_features.csv")
print("model_ready_dataset.csv")
