import cv2
import pandas as pd
from pathlib import Path
from itertools import combinations

csv_path = Path("dataset/visual_test/visual_test_landmarks.csv")
df = pd.read_csv(csv_path)

image_dir = Path("dataset/visual_test/images")

images = {}

for _, row in df.iterrows():
    path = Path(row["image_path"])

    if not path.is_absolute():
        path = Path.cwd() / path

    image = cv2.imread(str(path))

    if image is None:
        print("Could not read:", path)
        continue

    image = cv2.resize(image, (64, 64))
    images[int(row["sample_id"])] = (
        row["label"],
        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    )

results = []

for (id1, (label1, img1)), (id2, (label2, img2)) in combinations(
    images.items(), 2
):
    difference = cv2.absdiff(img1, img2)
    mean_difference = difference.mean()

    results.append({
        "sample_1": id1,
        "sample_2": id2,
        "label_1": label1,
        "label_2": label2,
        "mean_pixel_difference": mean_difference
    })

result = pd.DataFrame(results)

result = result.sort_values("mean_pixel_difference")

output = Path("dataset/visual_test/image_similarity.csv")
result.to_csv(output, index=False)

print("Total images:", len(images))
print("Total image pairs:", len(result))
print("\n10 most visually similar pairs:")
print(result.head(10).to_string(index=False))
print("\nSaved:", output)