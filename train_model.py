
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -------------------------------------
# 1. LOAD DATA
# -------------------------------------

df = pd.read_csv(
    "data/processed/model_ready_dataset.csv"
)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# -------------------------------------
# 2. FEATURES AND TARGET
# -------------------------------------

features = [
    "Day",
    "Year",
    "Is_Weekend",

    # Cyclical features
    "Month_Sin",
    "Month_Cos",
    "Weekday_Sin",
    "Weekday_Cos",

    # Historical demand features
    "Lag_1",
    "Lag_7",
    "Lag_14",
    "Lag_28",

    # Rolling averages
    "Rolling_Mean_7",
    "Rolling_Mean_14",
    "Rolling_Mean_28"
]

X = df[features]
y = df["Total_Quantity"]

# -------------------------------------
# 3. TIME-BASED SPLIT
# -------------------------------------

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

test_dates = df["Date"].iloc[split_index:]

print("\nTRAINING RECORDS:", len(X_train))
print("TESTING RECORDS:", len(X_test))

# -------------------------------------
# 4. DEFINE MODELS
# -------------------------------------

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=2,
        random_state=42
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "Hist Gradient Boosting": HistGradientBoostingRegressor(
        max_iter=100,
        learning_rate=0.05,
        max_leaf_nodes=15,
        l2_regularization=1.0,
        random_state=42
    )
}

results = []
predictions = {}
trained_models = {}

# -------------------------------------
# 5. TRAIN AND EVALUATE
# -------------------------------------

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    y_pred = np.maximum(y_pred, 0)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    })

    predictions[name] = y_pred
    trained_models[name] = model

    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))

# -------------------------------------
# 6. BASELINE COMPARISON
# -------------------------------------


# -------------------------------------
# 6. BASELINE COMPARISON
# -------------------------------------

baselines = {
    "Previous Day": df["Lag_1"].iloc[split_index:].to_numpy(),

    "Previous Week": df["Lag_7"].iloc[split_index:].to_numpy(),

    "Previous 28 Days": df["Lag_28"].iloc[split_index:].to_numpy(),

    "7-Day Rolling Average": df["Rolling_Mean_7"].iloc[split_index:].to_numpy(),

    "14-Day Rolling Average": df["Rolling_Mean_14"].iloc[split_index:].to_numpy(),

    "28-Day Rolling Average": df["Rolling_Mean_28"].iloc[split_index:].to_numpy()
}

for name, baseline_pred in baselines.items():

    mae = mean_absolute_error(y_test, baseline_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, baseline_pred)
    )

    r2 = r2_score(y_test, baseline_pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2_Score": r2
    })

    print(f"\n{name}")
    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2 Score:", round(r2, 3))


# -------------------------------------
# 7. COMPARE ALL RESULTS
# -------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "RMSE"
).reset_index(drop=True)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

# Select best machine-learning model only
ml_results = results_df[
    results_df["Model"].isin(trained_models.keys())
]

best_model_name = ml_results.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBEST MACHINE LEARNING MODEL:", best_model_name)

# Best overall forecasting method
best_overall = results_df.iloc[0]

print("\nBEST OVERALL FORECASTING METHOD:")
print("Method:", best_overall["Model"])
print("MAE:", round(best_overall["MAE"], 3))
print("RMSE:", round(best_overall["RMSE"], 3))
print("R2 Score:", round(best_overall["R2_Score"], 3))

# -------------------------------------
# 8. SAVE MODEL AND RESULTS
# -------------------------------------

Path("models").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

joblib.dump(
    best_model,
    "models/best_demand_model.pkl"
)

results_df.to_csv(
    "outputs/model_comparison.csv",
    index=False
)

# -------------------------------------
# 9. SAVE PREDICTIONS
# -------------------------------------

best_predictions = predictions[best_model_name]

prediction_df = pd.DataFrame({
    "Date": test_dates.to_numpy(),
    "Actual_Demand": y_test.to_numpy(),
    "Predicted_Demand": best_predictions
})

prediction_df.to_csv(
    "outputs/demand_predictions.csv",
    index=False
)

# -------------------------------------
# 10. ACTUAL VS PREDICTED GRAPH
# -------------------------------------

plt.figure(figsize=(14, 6))

plt.plot(
    test_dates,
    y_test,
    label="Actual Demand"
)

plt.plot(
    test_dates,
    best_predictions,
    label="Predicted Demand"
)

plt.title(f"Actual vs Predicted Demand - {best_model_name}")
plt.xlabel("Date")
plt.ylabel("Total Quantity")

plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    "outputs/actual_vs_predicted.png"
)

plt.show()

print("\nMODEL TRAINING COMPLETED SUCCESSFULLY!")
print("Best model:", best_model_name)
print("Saved model: models/best_demand_model.pkl")
print("Saved comparison: outputs/model_comparison.csv")
print("Saved predictions: outputs/demand_predictions.csv")
