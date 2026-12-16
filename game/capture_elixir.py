import subprocess
import cv2
import numpy as np
from pathlib import Path

ADB = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
DEVICE = "127.0.0.1:5555"

BASE_DIR = Path(__file__).resolve().parent

def capture_elixir_region():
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
        raise RuntimeError("Could not capture screenshot.")

    print("Screen dimensions:", screen.shape[1], "x", screen.shape[0])

    # Capture the lower portion of the game screen.
    region = screen[1200:1600, 0:900]

    output = BASE_DIR / "elixir_region.png"
    cv2.imwrite(str(output), region)

    print("Saved:", output)


if __name__ == "__main__":
    capture_elixir_region()