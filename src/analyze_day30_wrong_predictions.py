
import pandas as pd
import joblib

MODEL_PATH = "models/signbridge_model.pkl"
DATA_PATH = "dataset/raw/day30_new_samples.csv"

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["feature_columns"]

df = pd.read_csv(DATA_PATH)

X = df[features]
y_true = df["label"]

predictions = model.predict(X)
probabilities = model.predict_proba(X)

classes = list(model.classes_)

df["predicted_label"] = predictions
df["correct"] = df["label"] == predictions
df["confidence"] = probabilities.max(axis=1)

for i, class_name in enumerate(classes):
    df[f"prob_{class_name}"] = probabilities[:, i]

wrong = df[df["correct"] == False].copy()

print("\nDAY 30 WRONG PREDICTION ANALYSIS")
print("=" * 50)

print("Total samples:", len(df))
print("Correct:", int(df["correct"].sum()))
print("Wrong:", len(wrong))

print("\nWRONG PREDICTIONS BY ACTUAL CLASS")
print(wrong["label"].value_counts())

print("\nACTUAL VS PREDICTED")
print(
    pd.crosstab(
        wrong["label"],
        wrong["predicted_label"]
    )
)

print("\nFIRST 15 WRONG PREDICTIONS")

columns = [
    "label",
    "predicted_label",
    "confidence"
]

print(
    wrong[columns].head(15).round(4).to_string(index=False)
)

print("\nAVERAGE CONFIDENCE")

print(
    wrong.groupby("label")["confidence"]
    .mean()
    .round(4)
)

wrong.to_csv(
    "dataset/test/day30_wrong_predictions.csv",
    index=False
)

print("\nSaved:")
print("dataset/test/day30_wrong_predictions.csv")
