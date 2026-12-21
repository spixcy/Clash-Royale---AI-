"""Small BlueStacks ADB controller. Live input is always opt-in."""
from __future__ import annotations

import argparse
import subprocess
from collections.abc import Iterable

ADB = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
DEVICE = "emulator-5554"
SCREEN_WIDTH = 900
SCREEN_HEIGHT = 1600
DEFAULT_TAP_GAP = 0.15


class BlueStacksController:
    def __init__(self, dry_run: bool = True, timeout: float = 8.0):
        self.dry_run = dry_run
        self.timeout = timeout

    @staticmethod
    def _validate_point(x: int, y: int) -> tuple[int, int]:
        x, y = int(x), int(y)
        if not (0 <= x < SCREEN_WIDTH and 0 <= y < SCREEN_HEIGHT):
            raise ValueError(f"Coordinates outside {SCREEN_WIDTH}x{SCREEN_HEIGHT} screen: ({x}, {y})")
        return x, y

    def tap_sequence(self, points: Iterable[tuple[int, int]], interval: float = DEFAULT_TAP_GAP) -> None:
        """Send several taps in one ADB shell session instead of one process per tap."""
        if not 0 <= interval <= 2.0:
            raise ValueError("Tap interval must be between 0 and 2 seconds")

        validated = [self._validate_point(x, y) for x, y in points]
        if not validated:
            raise ValueError("At least one tap coordinate is required")

        if self.dry_run:
            for index, (x, y) in enumerate(validated, start=1):
                print(f"[DRY RUN] Tap {index}/{len(validated)} at ({x}, {y})")
            return

        commands: list[str] = []
        for index, (x, y) in enumerate(validated):
            commands.append(f"input tap {x} {y}")
            if index < len(validated) - 1 and interval > 0:
                commands.append(f"sleep {interval:.2f}")

        # Coordinates are integers validated above; interval is a bounded float.
        # A single remote shell command avoids starting a separate adb process per tap.
        remote_command = "; ".join(commands)
        subprocess.run(
            [ADB, "-s", DEVICE, "shell", remote_command],
            check=True,
            timeout=self.timeout,
        )

    def tap(self, x: int, y: int) -> None:
        self.tap_sequence([(x, y)], interval=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Test BlueStacks card-slot taps safely.")
    parser.add_argument("--execute", action="store_true", help="Actually send taps. Omit for dry-run.")
    parser.add_argument("--interval", type=float, default=DEFAULT_TAP_GAP,
                        help="Gap between taps in a sequence (default: 0.15s).")
    args = parser.parse_args()

    cards = [(280, 1410), (450, 1410), (620, 1410), (790, 1410)]
    controller = BlueStacksController(dry_run=not args.execute)
    print("LIVE INPUT ENABLED" if args.execute else "DRY RUN ONLY")
    for index, (x, y) in enumerate(cards, start=1):
        print(f"Testing card slot {index}")
        controller.tap(x, y)
        input("Press Enter for next card...")
    print("Card-slot test finished.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
