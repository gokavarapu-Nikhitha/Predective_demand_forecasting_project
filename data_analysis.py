
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the daily demand dataset
df = pd.read_csv("data/daily_demand.csv")

# 2. Convert Date into datetime format
df["Date"] = pd.to_datetime(df["Date"])

# 3. Display first five records
print("\nFIRST FIVE RECORDS")
print(df.head())

# 4. Display dataset information
print("\nDATASET INFORMATION")
df.info()

# 5. Check missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 6. Calculate demand statistics
print("\nDEMAND STATISTICS")
print(df["Total_Quantity"].describe())

# 7. Plot daily demand
plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Total_Quantity"],
    label="Daily Demand"
)

plt.title("Daily Demand Analysis")
plt.xlabel("Date")
plt.ylabel("Total Quantity")
plt.legend()
plt.xticks(rotation=45)

plt.tight_layout()

# 8. Save graph
plt.savefig("outputs/daily_demand.png")

plt.show()

print("\nAnalysis completed successfully!")
