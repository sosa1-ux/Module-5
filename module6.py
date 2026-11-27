import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df_2024 = pd.read_csv("va_2024.csv")
df_2025 = pd.read_csv("va_2025.csv")

print("2024 data:", df_2024.shape)
print("2025 data:", df_2025.shape)

print(df_2024.columns.tolist())
print(df_2025.columns.tolist())

df_2024["FIPS code"] = df_2024["FIPS code"].astype(str).str.zfill(5)
df_2025["FIPS code"] = df_2025["FIPS code"].astype(str).str.zfill(5)

df_2024 = df_2024[df_2024["FIPS code"] != "00000"].copy()
df_2025 = df_2025[df_2025["FIPS code"] != "00000"].copy()

numeric_columns = [
    "Total: Disability Compensation Recipients",
    "SCD rating: 0% to 20%",
    "SCD rating: 30% to 40%",
    "SCD rating: 50% to 60%",
    "SCD rating: 70% to 90%",
    "SCD rating: 100%",
    "Age: 17-44",
    "Age: 45-64",
    "Age: 65 or older",
    "Male",
    "Female"
]

for df in [df_2024, df_2025]:
    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

df_2025["percent_100"] = (
    df_2025["SCD rating: 100%"] /
    df_2025["Total: Disability Compensation Recipients"]
) * 100

target_data = df_2025[
    ["FIPS code", "State", "County Name", "percent_100"]
].copy()

features = [
    "Total: Disability Compensation Recipients",
    "SCD rating: 0% to 20%",
    "SCD rating: 30% to 40%",
    "SCD rating: 50% to 60%",
    "SCD rating: 70% to 90%",
    "SCD rating: 100%",
    "Age: 17-44",
    "Age: 45-64",
    "Age: 65 or older",
    "Male",
    "Female"
]

features = [col for col in features if col in df_2024.columns]

X_data = df_2024[["FIPS code"] + features].copy()

data = pd.merge(
    X_data,
    target_data,
    on="FIPS code",
    how="inner"
)

data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna(subset=["percent_100"])

print("Merged dataset:", data.shape)
print(data.head())

X = data[features]
y = data["percent_100"]

X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
    X,
    y,
    data.index,
    test_size=0.20,
    random_state=42
)

model = make_pipeline(
    SimpleImputer(strategy="median"),
    RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        max_depth=10
    )
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R-squared:", round(r2, 3))

results = data.loc[test_idx, [
    "State", "County Name", "percent_100"
]].copy()

results["predicted_percent"] = predictions

results["prediction_error"] = (
    results["percent_100"] -
    results["predicted_percent"]
)

results["absolute_error"] = results["prediction_error"].abs()

five_wrong = results.sort_values(
    by="absolute_error",
    ascending=False
).head(5)

print("\nFIVE LARGEST PREDICTION ERRORS")
print(five_wrong.to_string(index=False))

results.to_csv("va_model_predictions.csv", index=False)
five_wrong.to_csv("va_five_largest_errors.csv", index=False)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.6)
plt.xlabel("Actual Percentage of 100% Ratings")
plt.ylabel("Predicted Percentage of 100% Ratings")
plt.title("Actual vs. Predicted VA Disability Ratings")
plt.plot([0, 100], [0, 100], linestyle="--")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300, bbox_inches="tight")

plot_data = five_wrong.sort_values("absolute_error")

county_labels = (
    plot_data["County Name"] + ", " + plot_data["State"]
)

plt.figure(figsize=(10, 6))
plt.barh(county_labels, plot_data["absolute_error"])
plt.xlabel("Absolute Prediction Error (Percentage Points)")
plt.title("Five Counties with Largest Prediction Errors")
plt.tight_layout()
plt.savefig("five_largest_errors.png", dpi=300, bbox_inches="tight")

forest = model.named_steps["randomforestregressor"]

importance = pd.DataFrame({
    "Feature": features,
    "Importance": forest.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

plt.figure(figsize=(9, 6))
plt.barh(importance["Feature"], importance["Importance"])
plt.xlabel("Feature Importance")
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300, bbox_inches="tight")


plt.show()

import os
print(os.path.abspath("five_largest_errors.png"))

