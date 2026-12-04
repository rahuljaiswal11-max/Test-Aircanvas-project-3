
import numpy as np
import pandas as pd
from pathlib import Path

print("\nDAY 41 - BOOTSTRAP FEATURE STABILITY")
print("=" * 65)

# Load Day 30 data
data = pd.read_csv("dataset/raw/day30_new_samples.csv")

# Select FIST and OPEN
fist = data[data["label"] == "POSE_FIST"]
open_hand = data[data["label"] == "POSE_OPEN"]

# Load model feature names
import joblib

bundle = joblib.load("models/signbridge_model.pkl")
features = bundle["feature_columns"]

# Bootstrap settings
N_BOOTSTRAP = 500
rng = np.random.default_rng(42)


def calculate_cohens_d(a, b):
    if len(a) < 2 or len(b) < 2:
        return 0.0

    std_a = np.std(a, ddof=1)
    std_b = np.std(b, ddof=1)

    pooled = np.sqrt(
        (
            (len(a) - 1) * std_a**2
            + (len(b) - 1) * std_b**2
        )
        /
        (len(a) + len(b) - 2)
    )

    if pooled == 0:
        return 0.0

    return abs(np.mean(a) - np.mean(b)) / pooled


results = []

print("\nBOOTSTRAP PROCESS STARTED")
print("Bootstrap repetitions:", N_BOOTSTRAP)

# Analyze every feature
for feature in features:

    fist_values = fist[feature].dropna().to_numpy()
    open_values = open_hand[feature].dropna().to_numpy()

    if len(fist_values) < 2 or len(open_values) < 2:
        continue

    bootstrap_effects = []

    for _ in range(N_BOOTSTRAP):

        sampled_fist = rng.choice(
            fist_values,
            size=len(fist_values),
            replace=True
        )

        sampled_open = rng.choice(
            open_values,
            size=len(open_values),
            replace=True
        )

        effect = calculate_cohens_d(
            sampled_fist,
            sampled_open
        )

        bootstrap_effects.append(effect)

    effects = np.array(bootstrap_effects)

    results.append({
        "feature": feature,
        "observed_effect": calculate_cohens_d(
            fist_values,
            open_values
        ),
        "bootstrap_mean": np.mean(effects),
        "ci_lower_95": np.percentile(effects, 2.5),
        "ci_upper_95": np.percentile(effects, 97.5),
        "bootstrap_std": np.std(effects),
        "bootstrap_repetitions": N_BOOTSTRAP
    })


# Create report
report = pd.DataFrame(results)

report = report.sort_values(
    "observed_effect",
    ascending=False
).reset_index(drop=True)

report.insert(
    0,
    "rank",
    range(1, len(report) + 1)
)

print("\nTOP 15 FEATURES - BOOTSTRAP RESULTS")
print("-" * 65)

print(
    report.head(15).round(4).to_string(index=False)
)

# Identify features with relatively narrow intervals
report["ci_width"] = (
    report["ci_upper_95"] - report["ci_lower_95"]
)

print("\nTOP 10 FEATURES WITH NARROWEST INTERVALS")
print("-" * 65)

print(
    report.sort_values("ci_width")
    .head(10)
    .round(4)
    .to_string(index=False)
)

# Save report
output = Path(
    "dataset/test/day41_bootstrap_stability.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)

report.to_csv(output, index=False)

print("\nSaved:", output)
print("\nDAY 41 COMPLETED")
