"""Read visible tower-health numbers from one BlueStacks screenshot.

This is the first reward-signal reader (R1). It does not modify observations,
transitions, the action policy, or the DQN. A tower whose HP text is hidden is
reported as unavailable; this module never fills in an assumed full-health value.

Run from the project root:
    python game/tower_health_reader.py
    python game/tower_health_reader.py --image output/active_battle.png
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

try:
    from rapidocr import RapidOCR
except ImportError as exc:
    raise SystemExit(
        "Tower HP reading needs RapidOCR. Install it with: "
        "python -m pip install -r requirements-tower-ocr.txt"
    ) from exc

try:
    from card_reader import capture_screen
except ImportError:
    # Supports `python -m game.tower_health_reader` as well as the documented
    # direct-script invocation, without duplicating the existing ADB capture.
    try:
        from game.card_reader import capture_screen
    except ImportError as exc:
        raise SystemExit(
            "Could not import game/card_reader.py. Run from the project root."
        ) from exc


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = PROJECT_ROOT / "output" / "tower_health.json"
DEFAULT_OVERLAY = PROJECT_ROOT / "output" / "tower_health_debug.jpg"
EXPECTED_ASPECT = 9 / 16
ASPECT_TOLERANCE = 0.015

# Normalized screenshot regions for the HP text above/near each tower. The
# princess regions exclude the level badge, which RapidOCR otherwise joins to
# the HP digits on the friendly side (e.g. "21512" instead of "1512").
# King regions are deliberately wider because their label appears only after
# damage and its exact vertical position varies with the tower animation.
TOWER_ROIS: tuple[tuple[str, str, str, tuple[float, float, float, float]], ...] = (
    ("enemy_king", "enemy", "king", (0.36, 0.015, 0.64, 0.205)),
    ("enemy_left_princess", "enemy", "left_princess", (0.185, 0.126, 0.285, 0.158)),
    ("enemy_right_princess", "enemy", "right_princess", (0.715, 0.126, 0.815, 0.158)),
    ("friendly_left_princess", "friendly", "left_princess", (0.189, 0.603, 0.289, 0.647)),
    ("friendly_right_princess", "friendly", "right_princess", (0.717, 0.603, 0.817, 0.647)),
    ("friendly_king", "friendly", "king", (0.36, 0.595, 0.64, 0.790)),
)


def _roi_pixels(
    image_width: int,
    image_height: int,
    normalized_roi: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = normalized_roi
    return (
        max(0, min(image_width - 1, round(x1 * image_width))),
        max(0, min(image_height - 1, round(y1 * image_height))),
        max(1, min(image_width, round(x2 * image_width))),
        max(1, min(image_height, round(y2 * image_height))),
    )


def _ocr_result_parts(result: Any) -> tuple[list[str], list[float]]:
    if result is None:
        return [], []
    texts = list(getattr(result, "txts", []) or [])
    scores = list(getattr(result, "scores", []) or [])
    return [str(text) for text in texts], [float(score) for score in scores]


def _numeric_hp_candidates(
    engine: Any,
    crop: Any,
    *,
    min_confidence: float,
) -> list[dict[str, Any]]:
    """OCR a crop and keep only plausible 3–5 digit tower-health strings."""
    if crop.size == 0:
        return []

    # Small HP labels are easier for OCR after enlargement. Avoid thresholding:
    # the in-game white lettering has a dark outline and a colored health bar.
    scale = 3 if crop.shape[0] < 100 else 2
    enlarged = cv2.resize(
        crop,
        (crop.shape[1] * scale, crop.shape[0] * scale),
        interpolation=cv2.INTER_CUBIC,
    )
    texts, scores = _ocr_result_parts(engine(enlarged))
    candidates: list[dict[str, Any]] = []
    for text, score in zip(texts, scores):
        digits = re.sub(r"\D", "", text)
        if score < min_confidence or not 3 <= len(digits) <= 4:
            continue
        hp = int(digits)
        if hp <= 0:
            continue
        candidates.append({
            "hp": hp,
            "raw_text": text,
            "confidence": round(score, 4),
        })
    return candidates


def read_tower_health(
    image: Any,
    *,
    min_confidence: float = 0.55,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read all six tower regions and return structured results plus ROIs."""
    if image is None or len(image.shape) < 2:
        raise ValueError("Screenshot could not be decoded as an image.")
    height, width = image.shape[:2]
    aspect = width / height
    if abs(aspect - EXPECTED_ASPECT) / EXPECTED_ASPECT > ASPECT_TOLERANCE:
        raise ValueError(
            f"Screenshot is {width}x{height} (aspect {aspect:.4f}); expected a "
            "9:16 BlueStacks game view. Capture the game viewport without the "
            "BlueStacks side toolbar before reading tower labels."
        )

    engine = RapidOCR()
    towers: dict[str, Any] = {}
    overlay_regions: list[dict[str, Any]] = []

    for key, side, tower_type, normalized_roi in TOWER_ROIS:
        x1, y1, x2, y2 = _roi_pixels(width, height, normalized_roi)
        crop = image[y1:y2, x1:x2]
        candidates = _numeric_hp_candidates(
            engine,
            crop,
            min_confidence=min_confidence,
        )
        best = max(candidates, key=lambda item: item["confidence"], default=None)
        if best is None:
            hidden_king_hp = tower_type == "king"
            reading = {
                "side": side,
                "tower": tower_type,
                "hp": None,
                "status": "hidden_until_damaged" if hidden_king_hp else "not_visible",
                "confidence": None,
                "raw_text": None,
                "note": (
                    "King Tower HP is hidden by the game until that tower is hit. "
                    "Keep this as an unknown numeric value; use the hidden state "
                    "only while the tower is intact and has no prior damage record."
                    if hidden_king_hp
                    else "No readable 3–4 digit HP text was present in this tower ROI."
                ),
            }
        else:
            reading = {
                "side": side,
                "tower": tower_type,
                "hp": best["hp"],
                "status": "read",
                "confidence": best["confidence"],
                "raw_text": best["raw_text"],
                "note": None,
            }
        towers[key] = reading
        overlay_regions.append({
            "key": key,
            "box": (x1, y1, x2, y2),
            "reading": reading,
        })

    readable_count = sum(item["status"] == "read" for item in towers.values())
    payload = {
        "schema_version": 1,
        "processed_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "source_image_size": {"width": width, "height": height},
        "source": "provided_image_or_BlueStacks_ADB_screenshot",
        "readable_tower_count": readable_count,
        "total_tower_count": 6,
        "complete": readable_count == 6,
        "towers": towers,
        "notes": [
            "King Tower HP text is hidden until that tower is hit; its numeric HP remains null until then.",
            "No full-health values are inferred from tower level badges.",
            "OCR confidence is the recognizer score, not a calibrated probability.",
        ],
    }
    return payload, overlay_regions


def write_debug_overlay(image: Any, regions: list[dict[str, Any]], path: Path) -> None:
    overlay = image.copy()
    height, width = overlay.shape[:2]
    short_names = {
        "enemy_king": "EK",
        "enemy_left_princess": "EL",
        "enemy_right_princess": "ER",
        "friendly_left_princess": "FL",
        "friendly_right_princess": "FR",
        "friendly_king": "FK",
    }
    for item in regions:
        x1, y1, x2, y2 = item["box"]
        reading = item["reading"]
        readable = reading["status"] == "read"
        color = (40, 205, 50) if readable else (0, 175, 255)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, max(2, width // 450))
        label_value = str(reading["hp"]) if readable else "?"
        label = f"{short_names[item['key']]} {label_value}"
        font_scale = max(0.48, width / 1600)
        thickness = max(1, width // 600)
        label_x = x1
        label_y = y1 - 7
        if item["key"] == "enemy_king":
            label_y = min(height - 6, y2 + 20)
        elif item["key"] == "friendly_king":
            label_y = min(height - 6, y2 + 20)
        (label_width, label_height), baseline = cv2.getTextSize(
            label,
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            thickness,
        )
        top = max(0, label_y - label_height - baseline - 3)
        right = min(width - 1, label_x + label_width + 5)
        cv2.rectangle(overlay, (label_x, top), (right, label_y + 3), (20, 20, 20), -1)
        cv2.putText(
            overlay,
            label,
            (label_x + 2, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (245, 245, 245),
            thickness,
            cv2.LINE_AA,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), overlay):
        raise OSError(f"Could not write tower-health debug overlay: {path}")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read the visible HP labels for six Clash Royale towers."
    )
    parser.add_argument(
        "--image",
        type=Path,
        help="Read a saved screenshot; without this option, capture one using the existing ADB reader.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--debug-overlay", type=Path, default=DEFAULT_OVERLAY)
    parser.add_argument("--min-confidence", type=float, default=0.55)
    args = parser.parse_args()
    if not 0.0 <= args.min_confidence <= 1.0:
        parser.error("--min-confidence must be between 0 and 1")

    try:
        if args.image:
            image = cv2.imread(str(args.image))
            source = str(args.image)
            source_capture_time = datetime.fromtimestamp(
                args.image.stat().st_mtime
            ).astimezone()
        else:
            source_capture_time = datetime.now().astimezone()
            image = capture_screen()
            source = "BlueStacks ADB screenshot via game/card_reader.py"
        payload, regions = read_tower_health(image, min_confidence=args.min_confidence)
        payload["source"] = source
        payload["source_capture_time"] = source_capture_time.isoformat(timespec="milliseconds")
        write_debug_overlay(image, regions, args.debug_overlay)
        atomic_write_json(args.output, payload)
    except (FileNotFoundError, OSError, RuntimeError, ValueError) as exc:
        print(f"Tower-health read failed: {exc}", file=sys.stderr)
        return 1

    print("\n===== TOWER HEALTH (R1) =====")
    for key, reading in payload["towers"].items():
        value = str(reading["hp"]) if reading["hp"] is not None else reading["status"]
        confidence = (
            f" ({reading['confidence']:.3f})"
            if reading["confidence"] is not None
            else ""
        )
        print(f"{key}: {value}{confidence}")
    print(f"Readable: {payload['readable_tower_count']}/6")
    print(f"Saved: {args.output}")
    print(f"Debug overlay: {args.debug_overlay}")
    if not payload["complete"]:
        print("R1 incomplete: hidden/unreadable tower labels remain unknown.")
    print("=============================\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
