
import json
import cv2
from pathlib import Path
from ultralytics import YOLO

from card_reader import capture_screen

PROJECT_DIR = Path(__file__).resolve().parents[1]

MODEL_PATH = PROJECT_DIR / "models" / "best.onnx"
OUTPUT_PATH = Path(__file__).resolve().parent / "latest_battlefield.json"

IMG_SIZE = 640
CONFIDENCE = 0.40
PREVIEW_SCALE = 0.60

model = YOLO(str(MODEL_PATH))

print("Battlefield reader started.")
print("Model classes:", len(model.names))


def extract_detections(result, width, height):

    detections = []

    if result.boxes is None:
        return detections

    boxes = result.boxes

    for box in boxes:

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

        class_id = int(box.cls[0].item())
        confidence = float(box.conf[0].item())

        detections.append({
            "class_id": class_id,
            "class": model.names[class_id],
            "confidence": round(confidence, 3),

            "bbox": [
                round(float(x1), 1),
                round(float(y1), 1),
                round(float(x2), 1),
                round(float(y2), 1)
            ],

            "center": [
                round(float((x1 + x2) / 2), 1),
                round(float((y1 + y2) / 2), 1)
            ],

            "normalized_center": [
                round(float((x1 + x2) / (2 * width)), 4),
                round(float((y1 + y2) / (2 * height)), 4)
            ]
        })

    return detections


while True:

    # Same screenshot source as card_reader and elixir_reader.
    frame = capture_screen()

    height, width = frame.shape[:2]

    results = model.predict(
        frame,
        imgsz=IMG_SIZE,
        conf=CONFIDENCE,
        device="cpu",
        verbose=False
    )

    result = results[0]

    detections = extract_detections(
        result,
        width,
        height
    )

    state = {
        "frame_width": width,
        "frame_height": height,
        "detection_count": len(detections),
        "detections": detections
    }

    annotated = result.plot()

    preview = cv2.resize(
        annotated,
        (
            int(width * PREVIEW_SCALE),
            int(height * PREVIEW_SCALE)
        )
    )

    cv2.imshow("Clash Royale Battlefield Reader", preview)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("d"):

        with open(OUTPUT_PATH, "w") as file:
            json.dump(state, file, indent=4)

        print("\n===== BATTLEFIELD DETECTIONS =====")
        print(json.dumps(state, indent=4))
        print("\nSaved:", OUTPUT_PATH)

    if key == ord("q"):
        break

cv2.destroyAllWindows()
