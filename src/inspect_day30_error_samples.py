
import pandas as pd
import joblib

DATA_PATH = "dataset/raw/day30_new_samples.csv"
MODEL_PATH = "models/signbridge_model.pkl"

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["feature_columns"]

df = pd.read_csv(DATA_PATH)

X = df[features]

probabilities = model.predict_proba(X)
predictions = model.predict(X)

df["predicted_label"] = predictions
df["correct"] = df["label"] == predictions
df["confidence"] = probabilities.max(axis=1)

wrong = df[df["correct"] == False].copy()
wrong["sample_number"] = wrong.index + 1

print("\nDAY 34 ERROR INSPECTION")
print("=" * 50)

for label in ["POSE_FIST", "POSE_OPEN", "POSE_THUMBS_UP"]:

    group = wrong[wrong["label"] == label]

    print(f"\nACTUAL CLASS: {label}")
    print("Wrong samples:", len(group))

    print(
        group[
            ["sample_number", "predicted_label", "confidence"]
        ].round(4).to_string(index=False)
    )

print("\nMOST CONFIDENT WRONG PREDICTIONS")

print(
    wrong.sort_values(
        "confidence",
        ascending=False
    )[
        ["sample_number", "label", "predicted_label", "confidence"]
    ].head(10).round(4).to_string(index=False)
)

output = "dataset/test/day30_wrong_predictions.csv"
wrong.to_csv(output, index=False)

print("\nSaved:", output)
