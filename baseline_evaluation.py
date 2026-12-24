
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load dataset
df = pd.read_csv(
    "data/processed/model_ready_dataset.csv"
)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Actual demand
y = df["Total_Quantity"]

# Same chronological 80/20 split
split_index = int(len(df) * 0.80)

test_df = df.iloc[split_index:].copy()
y_test = y.iloc[split_index:]

# Baseline predictions
baseline_predictions = {
    "Previous Day": test_df["Lag_1"],
    "Previous Week": test_df["Lag_7"]
}

# Evaluate baselines
results = []

for name, prediction in baseline_predictions.items():

    mae = mean_absolute_error(y_test, prediction)

    rmse = np.sqrt(
        mean_squared_error(y_test, prediction)
    )

    r2 = r2_score(y_test, prediction)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    })

results_df = pd.DataFrame(results)

print("\nBASELINE MODEL COMPARISON")
print(results_df.to_string(index=False))

# Save results
results_df.to_csv(
    "outputs/baseline_comparison.csv",
    index=False
)

print("\nBASELINE EVALUATION COMPLETED!")
