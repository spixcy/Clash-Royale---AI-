
import subprocess
import cv2
import numpy as np
import json
import time
from ultralytics import YOLO

ADB = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
DEVICE = "127.0.0.1:5555"

model = YOLO("models/best.pt")

print("Live YOLO started. Press Q to quit.")

while True:
    result = subprocess.run(
        [ADB, "-s", DEVICE, "exec-out", "screencap", "-p"],
        capture_output=True
    )

    frame = cv2.imdecode(
        np.frombuffer(result.stdout, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if frame is None:
        print("Screenshot failed")
        time.sleep(1)
        continue

    predictions = model.predict(
        frame,
        imgsz=640,
        conf=0.25,
        verbose=False
    )

    game_state = []

    for box in predictions[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        game_state.append({
            "name": model.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 3),
            "bbox": [x1, y1, x2, y2],
            "center": [(x1+x2)//2, (y1+y2)//2]
        })

    print(json.dumps(game_state, indent=2))

    preview = predictions[0].plot()
    preview = cv2.resize(preview, (526,760))

    cv2.imshow("Clash Royale - Live YOLO", preview)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
