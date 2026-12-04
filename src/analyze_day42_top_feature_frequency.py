
import numpy as np
import pandas as pd
from pathlib import Path

print("\nDAY 42 - BOOTSTRAP TOP FEATURE FREQUENCY")
print("=" * 60)

data = pd.read_csv("dataset/raw/day30_new_samples.csv")

fist = data[data["label"] == "POSE_FIST"]
open_hand = data[data["label"] == "POSE_OPEN"]

import joblib

bundle = joblib.load("models/signbridge_model.pkl")
features = bundle["feature_columns"]

N_BOOTSTRAP = 500
rng = np.random.default_rng(42)


def cohens_d(a, b):
    if len(a) < 2 or len(b) < 2:
        return 0.0

    sa = np.std(a, ddof=1)
    sb = np.std(b, ddof=1)

    pooled = np.sqrt(
        (
            (len(a) - 1) * sa**2
            + (len(b) - 1) * sb**2
        ) / (len(a) + len(b) - 2)
    )

    if pooled == 0:
        return 0.0

    return abs(np.mean(a) - np.mean(b)) / pooled


frequency = {feature: 0 for feature in features}
effect_values = {feature: [] for feature in features}

for iteration in range(N_BOOTSTRAP):

    fist_sample = fist.sample(
        n=len(fist),
        replace=True,
        random_state=iteration
    )

    open_sample = open_hand.sample(
        n=len(open_hand),
        replace=True,
        random_state=iteration + 10000
    )

    effects = {}

    for feature in features:

        a = fist_sample[feature].to_numpy()
        b = open_sample[feature].to_numpy()

        effect = cohens_d(a, b)
        effects[feature] = effect
        effect_values[feature].append(effect)

    # Ignore constant wrist coordinates
    ranked = sorted(
        [
            (f, v) for f, v in effects.items()
            if f not in ["x0", "y0", "z0"]
        ],
        key=lambda item: item[1],
        reverse=True
    )

    for feature, value in ranked[:10]:
        frequency[feature] += 1


results = []

for feature in features:

    values = np.array(effect_values[feature])

    results.append({
        "feature": feature,
        "top10_count": frequency[feature],
        "top10_frequency_percent":
            frequency[feature] / N_BOOTSTRAP * 100,
        "mean_effect": values.mean(),
        "lower_95": np.percentile(values, 2.5),
        "upper_95": np.percentile(values, 97.5)
    })


report = pd.DataFrame(results)

report = report.sort_values(
    ["top10_count", "mean_effect"],
    ascending=False
)

print("\nTOP 20 REPEATEDLY IMPORTANT FEATURES")
print("-" * 60)

print(
    report.head(20).round(3).to_string(index=False)
)

output = Path(
    "dataset/test/day42_top_feature_frequency.csv"
)

report.to_csv(output, index=False)

print("\nSaved:", output)
print("\nDAY 42 COMPLETED")
