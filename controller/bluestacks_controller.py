
import subprocess

ADB = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
DEVICE = "127.0.0.1:5555"

SCREEN_WIDTH = 900
SCREEN_HEIGHT = 1600


class BlueStacksController:

    def __init__(self, dry_run=True):
        self.dry_run = dry_run

    def tap(self, x, y):
        if not (0 <= x < SCREEN_WIDTH and 0 <= y < SCREEN_HEIGHT):
            raise ValueError("Coordinates outside screen!")

        command = [
            ADB, "-s", DEVICE,
            "shell", "input", "tap",
            str(x), str(y)
        ]

        if self.dry_run:
            print(f"[DRY RUN] Tap at ({x}, {y})")
            return

        subprocess.run(command, check=True)

if __name__ == "__main__":
    controller = BlueStacksController(dry_run=False)

    cards = [
        (280, 1410),
        (450, 1410),
        (620, 1410),
        (790, 1410)
    ]

    for i, (x, y) in enumerate(cards, start=1):
        print(f"Testing card {i}")
        controller.tap(x, y)
        input("Press Enter for next card...")

    print("All four card slots tested.")