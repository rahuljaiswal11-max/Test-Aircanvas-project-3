
import pandas as pd
import numpy as np

train = pd.read_csv("dataset/raw/hand_landmarks.csv")
new = pd.read_csv("dataset/raw/day30_new_samples.csv")

features = [
    f"{axis}{i}"
    for i in range(21)
    for axis in ["x", "y", "z"]
]

for label in ["POSE_OPEN", "POSE_FIST", "POSE_THUMBS_UP"]:

    old = train[train.label == label][features]
    fresh = new[new.label == label][features]

    old_mean = old.mean()
    new_mean = fresh.mean()

    old_std = old.std(ddof=1)

    shift = (
        (new_mean - old_mean).abs()
        / old_std.replace(0, np.nan)
    )

    report = pd.DataFrame({
        "feature": features,
        "original_mean": old_mean.values,
        "day30_mean": new_mean.values,
        "standardized_mean_shift": shift.values
    })

    report = report.sort_values(
        "standardized_mean_shift",
        ascending=False
    )

    print("\n" + "=" * 55)
    print(label)
    print("=" * 55)

    print(report.head(10).round(4).to_string(index=False))

    report.to_csv(
        f"dataset/test/day30_{label.lower()}_feature_shift.csv",
        index=False
    )

print("\nFeature shift analysis completed.")
