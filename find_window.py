import time
import cv2
import pygetwindow as gw
from mss import MSS
import numpy as np

windows = gw.getWindowsWithTitle("BlueStacks App Player")
window = windows[0]

monitor = {
    "left": window.left,
    "top": window.top,
    "width": window.width,
    "height": window.height
}

print("Capturing:", monitor)

with MSS() as sct:
    times = []

    for i in range(200):
        start = time.perf_counter()

        frame = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        times.append((time.perf_counter() - start) * 1000)

    print("Average capture:", round(np.mean(times), 2), "ms")
    print("Median capture:", round(np.median(times), 2), "ms")
    print("Capture FPS:", round(1000 / np.mean(times), 1))

    cv2.imwrite("mss_test.png", frame)

print("Saved mss_test.png")