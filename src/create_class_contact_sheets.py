import pandas as pd
from PIL import Image, ImageDraw
from pathlib import Path

csv_path = Path("dataset/visual_test/visual_test_landmarks.csv")
df = pd.read_csv(csv_path)

output_dir = Path("dataset/visual_test")
image_dir = output_dir / "images"

for label in ["POSE_FIST", "POSE_THUMBS_UP"]:

    samples = df[df["label"] == label].head(12)

    width = 750
    cell_width = 250
    cell_height = 290

    rows = (len(samples) + 2) // 3

    sheet = Image.new(
        "RGB",
        (width, rows * cell_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, (_, sample) in enumerate(samples.iterrows()):

        image_path = Path(sample["image_path"])

        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path

        if not image_path.exists():
            print("Missing:", image_path)
            continue

        image = Image.open(image_path).convert("RGB")
        image.thumbnail((240, 250))

        x = (i % 3) * cell_width
        y = (i // 3) * cell_height

        sheet.paste(image, (x, y))
        draw.text(
            (x + 5, y + 255),
            f"{label} - Sample {sample['sample_id']}",
            fill="black"
        )

    output_path = output_dir / f"{label}_contact_sheet.jpg"
    sheet.save(output_path)

    print("Saved:", output_path)