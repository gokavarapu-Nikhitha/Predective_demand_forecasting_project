
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load daily demand data
df = pd.read_csv(
    "data/processed/cleaned_daily_demand.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date")

# Create output folder
Path("outputs").mkdir(exist_ok=True)

# ---------------------------------
# 1. WEEKDAY DEMAND ANALYSIS
# ---------------------------------

weekday_names = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday"
}

df["Weekday_Name"] = df["Date"].dt.day_of_week.map(
    weekday_names
)

weekday_demand = (
    df.groupby("Weekday_Name")["Total_Quantity"]
    .mean()
    .reindex(list(weekday_names.values()))
)

print("\nAVERAGE DEMAND BY WEEKDAY")
print(weekday_demand)

weekday_demand.to_csv(
    "outputs/weekday_demand.csv"
)

plt.figure(figsize=(10, 5))
weekday_demand.plot(kind="bar")

plt.title("Average Demand by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Average Quantity")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig("outputs/weekday_demand.png")
plt.show()

# ---------------------------------
# 2. MONTHLY DEMAND ANALYSIS
# ---------------------------------

df["Month_Name"] = df["Date"].dt.month

monthly_demand = (
    df.groupby("Month_Name")["Total_Quantity"]
    .mean()
)

print("\nAVERAGE DEMAND BY MONTH")
print(monthly_demand)

monthly_demand.to_csv(
    "outputs/monthly_demand_analysis.csv"
)

plt.figure(figsize=(10, 5))
monthly_demand.plot(kind="line", marker="o")

plt.title("Average Demand by Month")
plt.xlabel("Month")
plt.ylabel("Average Quantity")
plt.xticks(range(1, 13))
plt.tight_layout()

plt.savefig("outputs/monthly_demand_analysis.png")
plt.show()

# ---------------------------------
# 3. ZERO-DEMAND ANALYSIS
# ---------------------------------

zero_days = (
    df["Total_Quantity"] == 0
).sum()

total_days = len(df)

print("\nZERO DEMAND ANALYSIS")
print("Total days:", total_days)
print("Zero demand days:", zero_days)
print(
    "Zero demand percentage:",
    round(zero_days / total_days * 100, 2),
    "%"
)

# ---------------------------------
# 4. DEMAND DISTRIBUTION
# ---------------------------------

print("\nDEMAND STATISTICS")
print(df["Total_Quantity"].describe())

plt.figure(figsize=(10, 5))

plt.hist(
    df["Total_Quantity"],
    bins=20,
    edgecolor="black"
)

plt.title("Daily Demand Distribution")
plt.xlabel("Total Quantity")
plt.ylabel("Number of Days")
plt.tight_layout()

plt.savefig("outputs/demand_distribution.png")
plt.show()

print("\nDEMAND PATTERN ANALYSIS COMPLETED!")
