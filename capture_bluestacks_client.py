"""Capture only the client area of the exactly titled BlueStacks window."""

from pathlib import Path

import mss
from PIL import Image

from bluestacks_window import find_window, list_visible_windows


TARGET = "BlueStacks App Player"


def main() -> int:
    windows = list_visible_windows()
    print("Visible windows containing 'BlueStacks':")
    for window in windows:
        if "bluestacks" in window["title"].casefold():
            left, top, right, bottom = window["client"]
            print(
                f"- title={window['title']!r}, hwnd={window['hwnd']}, "
                f"client={(left, top, right, bottom)}, minimized={window['minimized']}"
            )

    chosen = find_window(TARGET)
    left, top, right, bottom = chosen["client"]
    width, height = right - left, bottom - top
    region = {"left": left, "top": top, "width": width, "height": height}
    print(f"Selected exact-title client capture: {region}")

    out = Path(__file__).resolve().parent / "output" / "bluestacks_client_test.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    with mss.MSS() as sct:
        shot = sct.grab(region)
        image = Image.frombytes("RGB", shot.size, shot.rgb)
        image.save(out, quality=95)

    print("Saved:", out)
    print("Captured dimensions:", image.size)
    print("Open bluestacks_client_test.jpg and confirm it shows the BlueStacks client.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
