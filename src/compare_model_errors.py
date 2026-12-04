
import pandas as pd
from pathlib import Path

print("\nSIGNBRIDGE AI - FINAL MODEL ERROR COMPARISON")
print("=" * 60)

# --------------------------------------------------
# STEP 1: FILE PATHS
# --------------------------------------------------

old_path = Path(
    "dataset/test/old_backup_recheck.csv"
)

advanced_path = Path(
    "dataset/test/advanced_evaluation_results.csv"
)

# Check files
if not old_path.exists():
    raise FileNotFoundError(f"OLD file not found: {old_path}")

if not advanced_path.exists():
    raise FileNotFoundError(
        f"ADVANCED file not found: {advanced_path}"
    )

# --------------------------------------------------
# STEP 2: LOAD DATA
# --------------------------------------------------

old = pd.read_csv(old_path)
advanced = pd.read_csv(advanced_path)

# Standardize column names
old.columns = old.columns.str.strip().str.lower()
advanced.columns = advanced.columns.str.strip().str.lower()

required = {"actual", "predicted"}

for name, df in [
    ("OLD", old),
    ("ADVANCED", advanced)
]:
    if not required.issubset(df.columns):
        raise ValueError(
            f"{name} file has unexpected columns: "
            f"{df.columns.tolist()}"
        )

# --------------------------------------------------
# STEP 3: VERIFY DATA
# --------------------------------------------------

if len(old) != len(advanced):
    raise ValueError("Sample counts do not match.")

if not old["actual"].reset_index(drop=True).equals(
    advanced["actual"].reset_index(drop=True)
):
    raise ValueError(
        "Actual labels or sample order do not match."
    )

print("\nDATA VERIFICATION")
print("-" * 45)
print("OLD samples:", len(old))
print("ADVANCED samples:", len(advanced))
print("Actual labels match: YES")

# --------------------------------------------------
# STEP 4: CREATE COMPARISON DATAFRAME
# --------------------------------------------------

comparison = pd.DataFrame({
    "sample_id": range(1, len(old) + 1),
    "actual": old["actual"].values,
    "old_prediction": old["predicted"].values,
    "advanced_prediction": advanced["predicted"].values
})

comparison["old_correct"] = (
    comparison["actual"] ==
    comparison["old_prediction"]
)

comparison["advanced_correct"] = (
    comparison["actual"] ==
    comparison["advanced_prediction"]
)

# --------------------------------------------------
# STEP 5: CLASSIFY RESULTS
# --------------------------------------------------

comparison["result"] = "Both Correct"

comparison.loc[
    comparison["old_correct"] &
    ~comparison["advanced_correct"],
    "result"
] = "OLD Correct, Advanced Wrong"

comparison.loc[
    ~comparison["old_correct"] &
    comparison["advanced_correct"],
    "result"
] = "OLD Wrong, Advanced Correct"

comparison.loc[
    ~comparison["old_correct"] &
    ~comparison["advanced_correct"],
    "result"
] = "Both Wrong"

# --------------------------------------------------
# STEP 6: OVERALL COMPARISON
# --------------------------------------------------

print("\nOVERALL COMPARISON SUMMARY")
print("-" * 45)

print(
    comparison["result"].value_counts()
)

print("\nACCURACY COMPARISON")
print("-" * 45)

old_accuracy = comparison["old_correct"].mean() * 100
advanced_accuracy = (
    comparison["advanced_correct"].mean() * 100
)

print(f"OLD Baseline Accuracy: {old_accuracy:.2f}%")
print(f"Advanced Accuracy:     {advanced_accuracy:.2f}%")
print(f"Difference:            {old_accuracy - advanced_accuracy:.2f}%")

# --------------------------------------------------
# STEP 7: CLASS-WISE ERROR ANALYSIS
# --------------------------------------------------

print("\nCLASS-WISE ERROR SUMMARY")
print("-" * 45)

for label, group in comparison.groupby("actual"):

    print(f"\nGesture: {label}")

    print("Total samples:", len(group))

    print(
        "OLD correct:",
        group["old_correct"].sum()
    )

    print(
        "Advanced correct:",
        group["advanced_correct"].sum()
    )

    print(
        "Both wrong:",
        (
            ~group["old_correct"] &
            ~group["advanced_correct"]
        ).sum()
    )

    print(
        "OLD only correct:",
        (
            group["old_correct"] &
            ~group["advanced_correct"]
        ).sum()
    )

    print(
        "Advanced only correct:",
        (
            ~group["old_correct"] &
            group["advanced_correct"]
        ).sum()
    )

# --------------------------------------------------
# STEP 8: SAVE REPORTS
# --------------------------------------------------

output_path = Path(
    "dataset/test/model_error_comparison.csv"
)

comparison.to_csv(
    output_path,
    index=False
)

different = comparison[
    comparison["old_correct"] !=
    comparison["advanced_correct"]
]

different.to_csv(
    "dataset/test/model_disagreement_analysis.csv",
    index=False
)

# Save common mistakes separately
both_wrong = comparison[
    ~comparison["old_correct"] &
    ~comparison["advanced_correct"]
]

both_wrong.to_csv(
    "dataset/test/common_model_errors.csv",
    index=False
)

# --------------------------------------------------
# STEP 9: FINAL SUMMARY
# --------------------------------------------------

print("\nSAVED REPORTS")
print("-" * 45)

print("1. model_error_comparison.csv")
print("2. model_disagreement_analysis.csv")
print("3. common_model_errors.csv")

print("\nFINAL VERIFICATION")
print("-" * 45)

print("OLD accuracy:", f"{old_accuracy:.2f}%")
print("Advanced accuracy:", f"{advanced_accuracy:.2f}%")

print("\nDAY 26 FINAL ERROR ANALYSIS COMPLETED!")
