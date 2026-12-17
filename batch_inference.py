
import os
import csv
from pathlib import Path
from collections import Counter

from PIL import Image, ImageDraw, ImageFont
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

# Project folders
BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input_images"
OUTPUT_DIR = BASE_DIR / "output"

MODEL_ID = "clash-royale-bhjq1/2"

# Check API key
api_key = os.environ.get("ROBOFLOW_API_KEY")

if not api_key:
    raise SystemExit("ROBOFLOW_API_KEY is missing. Set it in this CMD window.")

# Connect to local Roboflow server
client = InferenceHTTPClient(
    api_url="http://127.0.0.1:9001",
    api_key=api_key
).configure(
    InferenceConfiguration(
        confidence_threshold=0.1,
        api_key_transport="header"
    )
)

OUTPUT_DIR.mkdir(exist_ok=True)

# Find supported images
extensions = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

image_files = sorted(
    file for file in INPUT_DIR.iterdir()
    if file.is_file() and file.suffix.lower() in extensions
)

if not image_files:
    raise SystemExit("No images found inside input_images!")

font = ImageFont.load_default()

total_detections = 0
successful_images = 0
csv_rows = []

print(f"\nFound {len(image_files)} images.")
print("Starting batch inference...\n")

for index, image_path in enumerate(image_files, start=1):

    print(f"[{index}/{len(image_files)}] Processing: {image_path.name}")

    try:
        # Load image
        image = Image.open(image_path).convert("RGB")

        # Run model
        result = client.infer(
            image,
            model_id=MODEL_ID
        )

        predictions = result.get("predictions", [])
        draw = ImageDraw.Draw(image)

        class_counts = Counter()

        # Draw detections
        for prediction in predictions:
            x = prediction["x"]
            y = prediction["y"]
            w = prediction["width"]
            h = prediction["height"]

            x1 = int(x - w / 2)
            y1 = int(y - h / 2)
            x2 = int(x + w / 2)
            y2 = int(y + h / 2)

            name = prediction["class"]
            confidence = prediction["confidence"] * 100

            class_counts[name] += 1

            label = f"{name} {confidence:.1f}%"

            draw.rectangle(
                (x1, y1, x2, y2),
                outline="lime",
                width=3
            )

            label_y = max(0, y1 - 18)
            draw.text(
                (x1, label_y),
                label,
                fill="yellow",
                font=font
            )

        # Save annotated image
        output_path = OUTPUT_DIR / f"{image_path.stem}_detected.png"
        image.save(output_path)

        # Store summary
        total_detections += len(predictions)
        successful_images += 1

        classes = ", ".join(
            f"{name}: {count}"
            for name, count in sorted(class_counts.items())
        )

        csv_rows.append({
            "image": image_path.name,
            "detections": len(predictions),
            "inference_seconds": result.get("time", ""),
            "classes": classes
        })

        print(f"    Detected: {len(predictions)} objects")
        print(f"    Saved: {output_path.name}\n")

    except Exception as error:
        print(f"    ERROR: {error}\n")

# Export CSV report
csv_path = OUTPUT_DIR / "results.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.DictWriter(
        csv_file,
        fieldnames=[
            "image",
            "detections",
            "inference_seconds",
            "classes"
        ]
    )
    writer.writeheader()
    writer.writerows(csv_rows)

# Final summary
print("=" * 45)
print("BATCH INFERENCE COMPLETED")
print("=" * 45)
print(f"Images processed successfully: {successful_images}/{len(image_files)}")
print(f"Total objects detected: {total_detections}")
print(f"CSV report: {csv_path}")
print(f"Annotated images: {OUTPUT_DIR}")

os.startfile(str(OUTPUT_DIR))
