"""Continuously capture a BlueStacks window and run an existing Roboflow model.

Requirements (install in the same venv used for inference-sdk):
    python -m pip install mss pillow inference-sdk

The local Roboflow Inference Server must already be running at 127.0.0.1:9001.
Set ROBOFLOW_API_KEY in the terminal before starting this script.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from bluestacks_window import find_window as find_bluestacks_window
from bluestacks_window import list_visible_windows

try:
    import mss
    from PIL import Image, ImageDraw, ImageFont
    from inference_sdk import InferenceHTTPClient, InferenceConfiguration
except ImportError as exc:
    print(f"Missing package: {exc.name}")
    print("Install with: python -m pip install mss pillow inference-sdk")
    raise SystemExit(1)


DEFAULT_MODEL_ID = "clash-royale-bhjq1/2"
DEFAULT_API_URL = "http://127.0.0.1:9001"
DEFAULT_WINDOW_TITLE = "BlueStacks App Player"
ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output"
FRAME_DIR = OUTPUT_DIR / "frames"
LOG_FILE = OUTPUT_DIR / "detections_bluestacks.jsonl"
LATEST_IMAGE = OUTPUT_DIR / "live_latest.jpg"


def list_windows() -> None:
    windows = [window for window in list_visible_windows() if window["client_area"] > 10_000]
    if not windows:
        print("No visible sizeable titled windows found.")
        return
    print("Visible windows (copy the BlueStacks game-window title exactly):")
    for window in sorted(windows, key=lambda item: item["client_area"], reverse=True):
        left, top, right, bottom = window["client"]
        width, height = right - left, bottom - top
        state = "minimized" if window["minimized"] else "visible"
        print(f"- {window['title']!r} | client {width}x{height} | x={left}, y={top} | {state}")


def find_window(exact_title: str) -> dict:
    return find_bluestacks_window(exact_title)


def capture_region(sct: mss.mss, window_title: str | None, full_screen: bool) -> Image.Image:
    if full_screen:
        monitor = sct.monitors[1]  # primary monitor
        region = {
            "left": monitor["left"], "top": monitor["top"],
            "width": monitor["width"], "height": monitor["height"],
        }
    else:
        win = find_window(window_title or DEFAULT_WINDOW_TITLE)
        win_left, win_top, win_right, win_bottom = win["client"]
        region = {
            "left": int(win_left), "top": int(win_top),
            "width": int(win_right - win_left), "height": int(win_bottom - win_top),
        }

        # Clip the window rectangle to the virtual desktop to avoid invalid captures.
        bounds = sct.monitors[0]
        left = max(region["left"], bounds["left"])
        top = max(region["top"], bounds["top"])
        right = min(region["left"] + region["width"], bounds["left"] + bounds["width"])
        bottom = min(region["top"] + region["height"], bounds["top"] + bounds["height"])
        if right <= left or bottom <= top:
            raise RuntimeError("The BlueStacks window is outside the captured desktop area.")
        region = {"left": left, "top": top, "width": right - left, "height": bottom - top}

    shot = sct.grab(region)
    return Image.frombytes("RGB", shot.size, shot.rgb)


def crop_right_to_calibration(image: Image.Image) -> Image.Image:
    """Remove an expanded BlueStacks right toolbar that changes capture aspect."""
    calibration_path = ROOT / "output" / "arena_calibration.json"
    if not calibration_path.exists():
        return image
    try:
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        target_ratio = float(calibration["image_width"]) / float(calibration["image_height"])
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return image
    current_ratio = image.width / image.height
    if current_ratio <= target_ratio * 1.04:
        return image
    target_width = round(image.height * target_ratio)
    if target_width <= 0 or target_width >= image.width:
        return image
    print(f"Cropping {image.width - target_width}px from right BlueStacks toolbar: "
          f"{image.width}x{image.height} -> {target_width}x{image.height}")
    return image.crop((0, 0, target_width, image.height))


def annotate(image: Image.Image, predictions: list[dict[str, Any]]) -> Image.Image:
    result = image.copy()
    draw = ImageDraw.Draw(result)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()

    for pred in predictions:
        try:
            x = float(pred["x"])
            y = float(pred["y"])
            w = float(pred["width"])
            h = float(pred["height"])
            confidence = float(pred.get("confidence", 0.0))
            label = str(pred.get("class", pred.get("class_name", "object")))
        except (KeyError, TypeError, ValueError):
            continue

        x1, y1 = x - w / 2, y - h / 2
        x2, y2 = x + w / 2, y + h / 2
        draw.rectangle((x1, y1, x2, y2), outline="#00E676", width=3)
        text = f"{label} {confidence:.2f}"
        text_box = draw.textbbox((x1, max(0, y1 - 20)), text, font=font)
        draw.rectangle(text_box, fill="#101820")
        draw.text((x1, max(0, y1 - 20)), text, fill="white", font=font)
    return result


def append_jsonl(record: dict[str, Any], log_path: Path = LOG_FILE) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live BlueStacks YOLO observer")
    parser.add_argument("--window-title", default=DEFAULT_WINDOW_TITLE, help="Exact BlueStacks window title")
    parser.add_argument("--list-windows", action="store_true", help="List visible window titles and exit")
    parser.add_argument("--full-screen", action="store_true", help="Capture the primary monitor instead of finding the BlueStacks window")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between captures; default: 0.5")
    parser.add_argument("--save-frame-every", type=float, default=5.0, help="Save a timestamped annotated frame every N seconds; 0 disables")
    parser.add_argument("--log-output", type=Path, default=LOG_FILE,
                        help="Detection JSONL output path (default: output/detections_bluestacks.jsonl)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after this many frames; 0 runs until Ctrl+C (default).")
    parser.add_argument("--crop-right-to-calibration", action="store_true",
                        help="Crop an expanded right toolbar so the capture matches the saved arena aspect ratio.")
    parser.add_argument("--confidence", type=float, default=0.10, help="Detection confidence threshold")
    parser.add_argument("--model-id", default=os.getenv("CR_MODEL_ID", DEFAULT_MODEL_ID))
    parser.add_argument("--api-url", default=os.getenv("ROBOFLOW_API_URL", DEFAULT_API_URL))
    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than 0")
    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")

    if args.list_windows:
        list_windows()
        return 0

    if not args.full_screen:
        try:
            selected = find_window(args.window_title)
        except RuntimeError as exc:
            print(f"Cannot start observer: {exc}", file=sys.stderr)
            return 1
        left, top, right, bottom = selected["client"]
        print(
            f"Selected exact-title window: {selected['title']!r} "
            f"(client {right - left}x{bottom - top} at x={left}, y={top})"
        )

    api_key = os.getenv("ROBOFLOW_API_KEY")
    if not api_key:
        print("ROBOFLOW_API_KEY is not set in this terminal.")
        print("Set it with: set ROBOFLOW_API_KEY=YOUR_PRIVATE_KEY")
        return 2

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.save_frame_every > 0:
        FRAME_DIR.mkdir(parents=True, exist_ok=True)

    client = InferenceHTTPClient(api_url=args.api_url, api_key=api_key).configure(
        InferenceConfiguration(
            confidence_threshold=args.confidence,
            api_key_transport="header",
        )
    )

    print("Live observer starting")
    print(f"Model: {args.model_id}")
    print(f"Inference server: {args.api_url}")
    print(f"Saving detection log: {args.log_output}")
    print("Press Ctrl+C to stop. Keep the BlueStacks window visible and unminimized.")

    count = 0
    last_frame_save = 0.0
    started = time.monotonic()

    try:
        with mss.mss() as sct:
            while True:
                loop_start = time.monotonic()
                timestamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
                frame = capture_region(sct, args.window_title, args.full_screen)
                if args.crop_right_to_calibration:
                    frame = crop_right_to_calibration(frame)

                # The PIL image is passed directly to the same local inference SDK
                # used by the existing one-image test script.
                response = client.infer(frame, model_id=args.model_id)
                predictions = response.get("predictions", []) or []
                annotated = annotate(frame, predictions)
                annotated.save(LATEST_IMAGE, quality=88)

                count += 1
                elapsed = time.monotonic() - started
                record = {
                    "timestamp": timestamp,
                    "frame_number": count,
                    "image_width": frame.width,
                    "image_height": frame.height,
                    "detection_count": len(predictions),
                    "predictions": predictions,
                    "elapsed_seconds": round(elapsed, 3),
                }
                append_jsonl(record, args.log_output)

                now = time.monotonic()
                if args.save_frame_every > 0 and now - last_frame_save >= args.save_frame_every:
                    frame_path = FRAME_DIR / f"frame_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
                    annotated.save(frame_path, quality=88)
                    last_frame_save = now

                names: dict[str, int] = {}
                for pred in predictions:
                    name = str(pred.get("class", pred.get("class_name", "unknown")))
                    names[name] = names.get(name, 0) + 1
                summary = ", ".join(f"{name}: {n}" for name, n in sorted(names.items())) or "no detections"
                print(f"[{count:06d}] {len(predictions)} detections | {summary}")

                if args.max_frames and count >= args.max_frames:
                    break

                wait = args.interval - (time.monotonic() - loop_start)
                if wait > 0:
                    time.sleep(wait)

    except KeyboardInterrupt:
        print("\nObserver stopped by user.")
    except Exception as exc:
        print(f"\nObserver stopped: {exc}", file=sys.stderr)
        return 1

    print(f"Processed {count} frames. Latest annotated image: {LATEST_IMAGE}")
    print(f"Detection history: {args.log_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
