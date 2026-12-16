
import cv2
from pathlib import Path

IMAGE = Path("game/deck_screen.png")
OUTPUT = Path("game/card_refs")

# Coordinates measured from your 900x1600 deck screenshot.
CARDS = {
    "knight":       (18, 398, 220, 695),
    "archers":      (235, 398, 437, 695),
    "minions":      (452, 398, 654, 695),
    "spear_goblins":(669, 398, 871, 695),

    "fireball":     (18, 746, 220, 1047),
    "giant":        (235, 746, 437, 1047),
    "mini_pekka":   (452, 746, 654, 1047),
    "musketeer":    (669, 746, 871, 1047),
}


def main():
    image = cv2.imread(str(IMAGE))

    if image is None:
        raise FileNotFoundError(
            f"Cannot find {IMAGE}. Capture the deck screen first."
        )

    height, width = image.shape[:2]
    print(f"Screenshot: {width}x{height}")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for name, (x1, y1, x2, y2) in CARDS.items():
        if x2 > width or y2 > height:
            raise ValueError(f"{name} crop is outside screenshot")

        crop = image[y1:y2, x1:x2]
        path = OUTPUT / f"{name}.png"

        cv2.imwrite(str(path), crop)
        print(f"Saved: {path}")

    print("\nAll 8 deck reference images created!")


if __name__ == "__main__":
    main()
