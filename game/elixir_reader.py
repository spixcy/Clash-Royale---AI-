import subprocess
import cv2
import numpy as np
from pathlib import Path

ADB = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
DEVICE = "127.0.0.1:5555"

BASE_DIR = Path(__file__).resolve().parent

# Elixir bar coordinates in the 900x1600 screenshot.
BAR_X1 = 260
BAR_X2 = 870
BAR_Y1 = 1545
BAR_Y2 = 1565


def capture_screen():
    result = subprocess.run(
        [ADB, "-s", DEVICE, "exec-out", "screencap", "-p"],
        capture_output=True,
        check=True
    )

    screen = cv2.imdecode(
        np.frombuffer(result.stdout, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if screen is None:
        raise RuntimeError("Screenshot capture failed.")

    if screen.shape[:2] != (1600, 900):
        raise ValueError(f"Unexpected screen size: {screen.shape}")

    return screen


def read_elixir(screen):
    roi = screen[BAR_Y1:BAR_Y2, BAR_X1:BAR_X2]

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Detect the pink/magenta filled portion.
    lower = np.array([140, 60, 80], dtype=np.uint8)
    upper = np.array([175, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower, upper)

    # Count pink pixels in each vertical column.
    column_counts = np.count_nonzero(mask, axis=0)

    # A column must contain at least 8 pink pixels.
    active_columns = np.where(column_counts >= 8)[0]

    if len(active_columns) == 0:
        fill_ratio = 0.0
    else:
        filled_width = active_columns[-1] + 1
        fill_ratio = filled_width / roi.shape[1]

    elixir = min(10.0, max(0.0, fill_ratio * 10))

    cv2.imwrite(str(BASE_DIR / "elixir_mask.png"), mask)

    return round(elixir, 1)


if __name__ == "__main__":
    screen = capture_screen()
    elixir = read_elixir(screen)

    print("\n===== ELIXIR READER =====")
    print(f"Estimated Elixir: {elixir} / 10")
    print("=========================\n")