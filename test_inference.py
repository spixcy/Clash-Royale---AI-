
import os
from PIL import Image, ImageDraw, ImageFont
from inference_sdk import InferenceHTTPClient, InferenceConfiguration

IMAGE_PATH = r"C:\Users\KIIT\Pictures\Screenshots\Screenshot (3958).png"
OUTPUT_PATH = "annotated_result.png"

# Load screenshot
image = Image.open(IMAGE_PATH).convert("RGB")
print("Image loaded:", image.size)

# Connect to local Roboflow server
client = InferenceHTTPClient(
    api_url="http://127.0.0.1:9001",
    api_key=os.environ["ROBOFLOW_API_KEY"]
).configure(
    InferenceConfiguration(
        confidence_threshold=0.1,
        api_key_transport="header"
    )
)

# Run object detection
result = client.infer(
    image,
    model_id="clash-royale-bhjq1/2"
)

# Draw bounding boxes
draw = ImageDraw.Draw(image)
font = ImageFont.load_default()

for prediction in result["predictions"]:
    x = prediction["x"]
    y = prediction["y"]
    w = prediction["width"]
    h = prediction["height"]

    # Convert center coordinates into box corners
    x1 = int(x - w / 2)
    y1 = int(y - h / 2)
    x2 = int(x + w / 2)
    y2 = int(y + h / 2)

    name = prediction["class"]
    confidence = prediction["confidence"] * 100
    label = f"{name} {confidence:.1f}%"

    # Draw rectangle and label
    draw.rectangle((x1, y1, x2, y2), outline="lime", width=3)
    label_y = max(0, y1 - 18)
    draw.text((x1, label_y), label, fill="yellow", font=font)

# Save annotated screenshot
image.save(OUTPUT_PATH)

print("\nObjects detected:", len(result["predictions"]))
print("Saved annotated image:", os.path.abspath(OUTPUT_PATH))

# Open the result automatically on Windows
os.startfile(os.path.abspath(OUTPUT_PATH))
