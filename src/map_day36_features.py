
import pandas as pd
from pathlib import Path
import re

print("\nDAY 36 - LANDMARK MAPPING")
print("=" * 60)

# MediaPipe landmark mapping
landmarks = {
    0: "Wrist",
    1: "Thumb CMC",
    2: "Thumb MCP",
    3: "Thumb IP",
    4: "Thumb TIP",
    5: "Index MCP",
    6: "Index PIP",
    7: "Index DIP",
    8: "Index TIP",
    9: "Middle MCP",
    10: "Middle PIP",
    11: "Middle DIP",
    12: "Middle TIP",
    13: "Ring MCP",
    14: "Ring PIP",
    15: "Ring DIP",
    16: "Ring TIP",
    17: "Pinky MCP",
    18: "Pinky PIP",
    19: "Pinky DIP",
    20: "Pinky TIP"
}

files = {
    "FIST": "dataset/test/day35_fist_feature_analysis.csv",
    "OPEN": "dataset/test/day35_open_feature_analysis.csv"
}

all_results = []

for group, file_path in files.items():

    path = Path(file_path)

    if not path.exists():
        print("File not found:", path)
        continue

    df = pd.read_csv(path)

    print(f"\n{group} IMPORTANT LANDMARKS")
    print("-" * 60)

    mapped = []

    for _, row in df.head(15).iterrows():

        feature = row["feature"]
        match = re.fullmatch(r"([xyz])(\d+)", feature)

        if not match:
            continue

        coordinate = match.group(1).upper()
        landmark_id = int(match.group(2))

        mapped.append({
            "group": group,
            "feature": feature,
            "coordinate": coordinate,
            "landmark_id": landmark_id,
            "hand_part": landmarks.get(
                landmark_id, "Unknown"
            ),
            "standardized_difference":
                row["standardized_difference"]
        })

    result = pd.DataFrame(mapped)
    all_results.append(result)

    print(result.to_string(index=False))

# Save combined mapping
if all_results:
    final_result = pd.concat(
        all_results,
        ignore_index=True
    )

    output = Path(
        "dataset/test/day36_landmark_mapping.csv"
    )

    final_result.to_csv(output, index=False)

    print("\nSaved:", output)

print("\nDAY 36 COMPLETED")
