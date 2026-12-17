
import subprocess
import cv2
import numpy as np
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

ADB = r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe"
DEVICE ="emulator-5554"

BASE_DIR = Path(__file__).resolve().parent
REF_DIR = BASE_DIR / "card_refs"
OUTPUT_DIR = BASE_DIR / "live_hand"

CARD_BOXES = {
    1: (208, 1300, 352, 1520),
    2: (378, 1300, 522, 1520),
    3: (548, 1300, 692, 1520),
    4: (718, 1300, 862, 1520),
}

CARD_NAMES = [
    "knight",
    "archers",
    "minions",
    "spear_goblins",
    "fireball",
    "giant",
    "mini_pekka",
    "musketeer",
]

orb = cv2.ORB_create(nfeatures=1500)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING)


def capture_screen():
    """Capture a BlueStacks screenshot via a remote PNG and ADB pull.

    Returns an OpenCV BGR image, preserving the interface used by the card
    reader and unified observation builder.
    """
    remote_path = f"/sdcard/cr_ai_capture_{uuid4().hex}.png"
    local_path = None
    try:
        with NamedTemporaryFile(prefix="cr_ai_capture_", suffix=".png", delete=False) as temp:
            local_path = Path(temp.name)

        capture = subprocess.run(
            [ADB, "-s", DEVICE, "shell", "screencap", "-p", remote_path],
            capture_output=True, text=True, timeout=30,
        )
        if capture.returncode != 0:
            detail = capture.stderr.strip() or capture.stdout.strip() or f"exit code {capture.returncode}"
            raise RuntimeError(f"ADB shell screencap failed: {detail}")

        pull = subprocess.run(
            [ADB, "-s", DEVICE, "pull", remote_path, str(local_path)],
            capture_output=True, text=True, timeout=30,
        )
        if pull.returncode != 0:
            detail = pull.stderr.strip() or pull.stdout.strip() or f"exit code {pull.returncode}"
            raise RuntimeError(f"ADB pull failed: {detail}")

        image = cv2.imread(str(local_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f"ADB screenshot was pulled but OpenCV could not decode it: {local_path}")
        return image
    except FileNotFoundError as exc:
        raise RuntimeError(f"ADB executable was not found: {ADB}") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ADB screenshot capture timed out during {exc.cmd!r}") from exc
    finally:
        if local_path is not None:
            local_path.unlink(missing_ok=True)
        # The emulator-side file is temporary too. Cleanup is best-effort and
        # must not hide the original capture error.
        try:
            subprocess.run(
                [ADB, "-s", DEVICE, "shell", "rm", "-f", remote_path],
                capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            pass


def get_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    _, descriptors = orb.detectAndCompute(gray, None)
    return descriptors


def load_references():
    references = {}

    for name in CARD_NAMES:
        path = REF_DIR / f"{name}.png"

        if not path.exists():
            raise FileNotFoundError(f"Missing reference: {path}")

        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Cannot read {path}")

        # Focus on artwork, avoiding outer border and elixir badge.
        h, w = image.shape[:2]
        artwork = image[
            int(h * 0.08):int(h * 0.72),
            int(w * 0.10):int(w * 0.95)
        ]

        references[name] = get_features(artwork)

    return references


def match_card(live_image, references):
    live_features = get_features(live_image)

    if live_features is None:
        return "unknown", 0

    scores = {}

    for name, reference_features in references.items():
        if reference_features is None:
            scores[name] = 0
            continue

        matches = matcher.knnMatch(
            live_features,
            reference_features,
            k=2
        )

        good = [
            first for first, second in matches
            if first.distance < 0.75 * second.distance
        ]

        scores[name] = len(good)

    ranked = sorted(
        scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    best_name, best_score = ranked[0]
    second_score = ranked[1][1]

    if best_score < 5 or best_score - second_score < 2:
        return "uncertain", best_score

    return best_name, best_score


def recognize_hand():
    OUTPUT_DIR.mkdir(exist_ok=True)

    references = load_references()
    screen = capture_screen()

    if screen.shape[:2] != (1600, 900):
        raise ValueError(
            f"Expected 900x1600 screenshot, got {screen.shape[1]}x{screen.shape[0]}"
        )

    print("\n===== LIVE CARD RECOGNITION =====")

    for slot, (x1, y1, x2, y2) in CARD_BOXES.items():
        crop = screen[y1:y2, x1:x2]

        cv2.imwrite(
            str(OUTPUT_DIR / f"card_{slot}.png"),
            crop
        )

        # Focus on artwork, not elixir number or card border.
        h, w = crop.shape[:2]
        artwork = crop[
            int(h * 0.08):int(h * 0.78),
            int(w * 0.08):int(w * 0.92)
        ]

        name, score = match_card(artwork, references)

        print(f"Slot {slot}: {name} (match score: {score})")

    print("\nRecognition finished.")


if __name__ == "__main__":
    recognize_hand()
