
import time
import cv2
import numpy as np
import pygetwindow as gw
from mss import MSS
from ultralytics import YOLO

MODEL_PATH = "models/best.onnx"
IMG_SIZE = 640
PREVIEW_SCALE = 1.5

model = YOLO(MODEL_PATH)

print("Starting Clash Royale detection...")

with MSS() as sct:
    frame_count = 0
    total_capture = 0
    total_inference = 0
    start_time = time.perf_counter()

    while True:
        windows = gw.getWindowsWithTitle("BlueStacks App Player")

        if not windows:
            print("BlueStacks window not found!")
            break

        window = windows[0]

        if window.isMinimized:
            print("BlueStacks is minimized!")
            time.sleep(1)
            continue

        monitor = {
            "left": window.left,
            "top": window.top,
            "width": window.width,
            "height": window.height
        }

        capture_start = time.perf_counter()

        frame = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        capture_ms = (time.perf_counter() - capture_start) * 1000

        inference_start = time.perf_counter()

        results = model.predict(
            frame,
            imgsz=IMG_SIZE,
            conf=0.40,
            device="cpu",
            verbose=False
        )

        inference_ms = (time.perf_counter() - inference_start) * 1000

        annotated = results[0].plot()

        preview_width = int(annotated.shape[1] * PREVIEW_SCALE)
        preview_height = int(annotated.shape[0] * PREVIEW_SCALE)

        preview = cv2.resize(
            annotated,
            (preview_width, preview_height)
        )

        cv2.imshow("Clash Royale AI", preview)

        total_capture += capture_ms
        total_inference += inference_ms
        frame_count += 1

        if frame_count % 30 == 0:
            elapsed = time.perf_counter() - start_time

            print(
                f"FPS: {frame_count / elapsed:.1f} | "
                f"Capture: {total_capture / frame_count:.2f} ms | "
                f"Inference: {total_inference / frame_count:.2f} ms"
            )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cv2.destroyAllWindows()
