
import pandas as pd
import matplotlib.pyplot as plt

# Load transaction dataset
df = pd.read_csv("data/transactions_1600.csv")

# Convert date column
df["Purchase_Date"] = pd.to_datetime(df["Purchase_Date"])

# Create month column
df["Month"] = df["Purchase_Date"].dt.to_period("M").astype(str)

# --------------------------------
# 1. MONTHLY DEMAND ANALYSIS
# --------------------------------

monthly_demand = df.groupby("Month")["Quantity"].sum()

plt.figure(figsize=(12, 5))
monthly_demand.plot(kind="line", marker="o")

plt.title("Monthly Demand Trend")
plt.xlabel("Month")
plt.ylabel("Total Quantity")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("outputs/monthly_demand.png")
plt.show()

# --------------------------------
# 2. PRODUCT-WISE DEMAND
# --------------------------------

product_demand = (
    df.groupby("Product_Name")["Quantity"]
    .sum()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12, 6))
product_demand.plot(kind="bar")

plt.title("Product-wise Demand Analysis")
plt.xlabel("Product")
plt.ylabel("Total Quantity")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig("outputs/product_demand.png")
plt.show()

# --------------------------------
# 3. CATEGORY-WISE SALES
# --------------------------------

category_sales = (
    df.groupby("Category")["Sales_INR"]
    .sum()
    .sort_values(ascending=False)
)

print("\nCATEGORY-WISE SALES")
print(category_sales)

print("\nEDA COMPLETED SUCCESSFULLY!")
