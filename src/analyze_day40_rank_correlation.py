
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from pathlib import Path

print("\nDAY 40 - FEATURE RANK CORRELATION")
print("=" * 60)

# Load Day 39 report
path = Path("dataset/test/day39_feature_stability.csv")
data = pd.read_csv(path)

# Calculate rank correlation
spearman, spearman_p = spearmanr(
    data["original_rank"],
    data["day30_rank"]
)

kendall, kendall_p = kendalltau(
    data["original_rank"],
    data["day30_rank"]
)

print("\nRANK CORRELATION RESULTS")
print("-" * 60)

print(f"Spearman correlation: {spearman:.4f}")
print(f"Spearman p-value: {spearman_p:.6f}")

print(f"Kendall correlation: {kendall:.4f}")
print(f"Kendall p-value: {kendall_p:.6f}")

# Top 15 rank comparison
print("\nTOP 15 FEATURE RANK COMPARISON")
print("-" * 60)

comparison = data[
    [
        "feature",
        "original_effect",
        "day30_effect",
        "original_rank",
        "day30_rank",
        "rank_difference"
    ]
].copy()

print(
    comparison.sort_values("original_rank")
    .head(15)
    .round(4)
    .to_string(index=False)
)

# Save results
output = Path(
    "dataset/test/day40_rank_correlation.csv"
)

comparison.to_csv(output, index=False)

print("\nSaved:", output)
print("\nDAY 40 COMPLETED")
