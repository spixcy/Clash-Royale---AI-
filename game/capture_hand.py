import subprocess
import cv2
import numpy as np
from pathlib import Path

ADB = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
DEVICE = "127.0.0.1:5555"

# Approximate card regions based on our verified slot positions.
# Format: (x1, y1, x2, y2)
CARD_BOXES = {
    1: (208, 1300, 352, 1520),
    2: (378, 1300, 522, 1520),
    3: (548, 1300, 692, 1520),
    4: (718, 1300, 862, 1520),
}

OUTPUT_DIR = Path(__file__).parent / "debug_cards"


def capture_screen():
    result = subprocess.run(
        [ADB, "-s", DEVICE, "exec-out", "screencap", "-p"],
        capture_output=True,
        check=True
    )

    image = cv2.imdecode(
        np.frombuffer(result.stdout, dtype=np.uint8),
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise RuntimeError("Could not decode BlueStacks screenshot.")

    return image


def capture_cards():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    screen = capture_screen()
    height, width = screen.shape[:2]

    cv2.imwrite(str(OUTPUT_DIR / "full_screen.png"), screen)

    print(f"Screenshot size: {width}x{height}")

    for card_number, (x1, y1, x2, y2) in CARD_BOXES.items():

        if x2 > width or y2 > height:
            raise ValueError(
                f"Card {card_number} crop is outside the screenshot."
            )

        card_image = screen[y1:y2, x1:x2]

        output_path = OUTPUT_DIR / f"card_{card_number}.png"
        cv2.imwrite(str(output_path), card_image)

        print(f"Card {card_number} saved: {output_path}")

    print("\nAll four card crops captured!")


if __name__ == "__main__":
    capture_cards()