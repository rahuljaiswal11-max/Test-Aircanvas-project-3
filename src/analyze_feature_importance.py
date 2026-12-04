
import pandas as pd
import joblib
from pathlib import Path

print("\nSIGNBRIDGE AI - FEATURE IMPORTANCE ANALYSIS")
print("=" * 60)

# Load original OLD baseline model
backup = joblib.load(
    "backup/signbridge_model_before_day17.pkl"
)

model = backup["model"]
features = backup["feature_columns"]

print("\nMODEL INFORMATION")
print("-" * 40)
print("Model:", type(model).__name__)
print("Total features:", len(features))
print("Classes:", backup["classes"])

# Get Random Forest feature importance
importance = model.feature_importances_

if len(features) != len(importance):
    raise ValueError("Feature count does not match model importance.")

# Create importance DataFrame
df = pd.DataFrame({
    "feature": features,
    "importance": importance
})

df = df.sort_values(
    by="importance",
    ascending=False
).reset_index(drop=True)

df["rank"] = range(1, len(df) + 1)

# Save complete feature importance
output_dir = Path("dataset/test")
output_dir.mkdir(parents=True, exist_ok=True)

df[["rank", "feature", "importance"]].to_csv(
    output_dir / "feature_importance.csv",
    index=False
)

print("\nTOP 20 MOST IMPORTANT FEATURES")
print("-" * 50)

print(
    df[["rank", "feature", "importance"]]
    .head(20)
    .to_string(index=False)
)

# Aggregate X, Y and Z importance for each landmark
df["axis"] = df["feature"].str[0]
df["landmark"] = (
    df["feature"]
    .str[1:]
    .astype(int)
)

landmark_importance = (
    df.groupby("landmark")["importance"]
    .sum()
    .sort_values(ascending=False)
    .reset_index()
)

landmark_importance.to_csv(
    output_dir / "landmark_importance.csv",
    index=False
)

print("\nTOP 10 IMPORTANT LANDMARKS")
print("-" * 50)

print(
    landmark_importance.head(10).to_string(index=False)
)

# Coordinate-wise importance
axis_importance = (
    df.groupby("axis")["importance"]
    .sum()
    .reset_index()
)

print("\nX, Y, Z IMPORTANCE")
print("-" * 40)
print(axis_importance.to_string(index=False))

print("\nFILES SAVED")
print("dataset/test/feature_importance.csv")
print("dataset/test/landmark_importance.csv")

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
