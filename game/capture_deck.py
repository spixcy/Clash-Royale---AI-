import subprocess
from pathlib import Path

ADB = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
DEVICE = "127.0.0.1:5555"

OUTPUT = Path("game/deck_screen.png")


def capture_deck():
    result = subprocess.run(
        [
            ADB,
            "-s", DEVICE,
            "exec-out",
            "screencap",
            "-p"
        ],
        capture_output=True,
        check=True
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(result.stdout)

    print(f"Deck screenshot saved: {OUTPUT.resolve()}")


if __name__ == "__main__":
    capture_deck()