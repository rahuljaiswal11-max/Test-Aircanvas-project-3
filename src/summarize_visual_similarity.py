import pandas as pd

path = "dataset/visual_test/image_similarity.csv"

df = pd.read_csv(path)

# Only compare images belonging to the same gesture
same_class = df[df["label_1"] == df["label_2"]].copy()

summary = same_class.groupby("label_1")[
    "mean_pixel_difference"
].agg(
    total_pairs="count",
    average_difference="mean",
    minimum_difference="min",
    maximum_difference="max",
    median_difference="median"
)

print("\nVISUAL VARIATION BY GESTURE")
print(summary.round(3).to_string())

print("\nLOWEST 5 DIFFERENCES BY GESTURE")

for label in same_class["label_1"].unique():

    group = same_class[
        same_class["label_1"] == label
    ].sort_values("mean_pixel_difference")

    print(f"\n{label}")
    print(
        group[
            ["sample_1", "sample_2", "mean_pixel_difference"]
        ].head(5).to_string(index=False)
    )

summary.to_csv(
    "dataset/visual_test/visual_variation_summary.csv"
)

print("\nSaved: dataset/visual_test/visual_variation_summary.csv")