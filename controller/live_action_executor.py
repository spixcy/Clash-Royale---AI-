"""One-shot live action mapping with dry-run as the default.

Maps a valid action-space candidate through the arena calibration into the
BlueStacks/ADB screen. Real input requires the explicit --execute flag.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import cv2
import mss
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "game"))
sys.path.insert(0, str(ROOT / "controller"))

from bluestacks_window import find_window  # noqa: E402
from bluestacks_controller import ADB, DEVICE, BlueStacksController  # noqa: E402
from card_reader import CARD_BOXES  # noqa: E402

CALIBRATION_PATH = ROOT / "output" / "arena_calibration.json"
OBSERVATION_PATH = ROOT / "output" / "unified_observation.json"
ACTION_SPACE_PATH = ROOT / "output" / "action_space.json"
WINDOW_TITLE = "BlueStacks App Player"
MAX_OBSERVATION_AGE = 15.0
ADB_SCREEN_WIDTH = 900
ADB_SCREEN_HEIGHT = 1600
CARD_TO_ARENA_GAP = 0.15


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def observation_age(observation: dict) -> float | None:
    value = observation.get("battlefield", {}).get("source_timestamp")
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value)
        return max(0.0, (datetime.now().astimezone() - timestamp.astimezone()).total_seconds())
    except ValueError:
        return None


def capture_adb_screen() -> np.ndarray:
    """Capture using shell screencap + pull (more reliable than adb exec-out here)."""
    remote_path = f"/sdcard/cr_action_capture_{os.getpid()}_{time.time_ns()}.png"
    local_path = Path(tempfile.gettempdir()) / Path(remote_path).name
    try:
        subprocess.run(
            [ADB, "-s", DEVICE, "shell", "screencap", "-p", remote_path],
            check=True, capture_output=True, text=True, timeout=12,
        )
        subprocess.run(
            [ADB, "-s", DEVICE, "pull", remote_path, str(local_path)],
            check=True, capture_output=True, text=True, timeout=12,
        )
        image = cv2.imread(str(local_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("ADB pulled a screenshot, but OpenCV could not decode it.")
        return image
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"BlueStacks screenshot capture failed: {detail}") from exc
    finally:
        try:
            subprocess.run(
                [ADB, "-s", DEVICE, "shell", "rm", "-f", remote_path],
                check=False, capture_output=True, text=True, timeout=5,
            )
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            local_path.unlink(missing_ok=True)
        except OSError:
            pass


def capture_client() -> np.ndarray:
    window = find_window(WINDOW_TITLE)
    left, top, right, bottom = window["client"]
    region = {"left": left, "top": top, "width": right - left, "height": bottom - top}
    with mss.MSS() as sct:
        shot = sct.grab(region)
    image = np.asarray(Image.frombytes("RGB", shot.size, shot.rgb))[:, :, ::-1].copy()
    calibration = read_json(CALIBRATION_PATH)
    target_ratio = float(calibration["image_width"]) / float(calibration["image_height"])
    if image.shape[1] / image.shape[0] > target_ratio * 1.04:
        target_width = round(image.shape[0] * target_ratio)
        if 0 < target_width < image.shape[1]:
            image = image[:, :target_width].copy()
    return image


def estimate_adb_to_client(adb_bgr: np.ndarray, client_bgr: np.ndarray) -> tuple[np.ndarray, int, int, float]:
    sift = cv2.SIFT_create(nfeatures=3500)
    adb_gray = cv2.cvtColor(adb_bgr, cv2.COLOR_BGR2GRAY)
    client_gray = cv2.cvtColor(client_bgr, cv2.COLOR_BGR2GRAY)
    adb_points, adb_desc = sift.detectAndCompute(adb_gray, None)
    client_points, client_desc = sift.detectAndCompute(client_gray, None)
    if adb_desc is None or client_desc is None:
        raise RuntimeError("Could not find stable visual features in both screen captures.")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(adb_desc, client_desc, k=2)
    good = [first for first, second in pairs if first.distance < 0.7 * second.distance]
    if len(good) < 30:
        raise RuntimeError(f"Only {len(good)} matching screen features; refusing to map taps.")
    src = np.float32([adb_points[m.queryIdx].pt for m in good])
    dst = np.float32([client_points[m.trainIdx].pt for m in good])
    transform, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    inliers = int(mask.sum()) if mask is not None else 0
    ratio = inliers / len(good)
    if transform is None or inliers < 30 or ratio < 0.35:
        raise RuntimeError(f"Unreliable screen mapping: {inliers}/{len(good)} visual matches agreed.")
    return transform, len(good), inliers, ratio


def map_arena_to_adb(position: dict, calibration: dict, client: np.ndarray,
                     adb: np.ndarray, client_from_adb: np.ndarray) -> tuple[int, int]:
    calibration_width = int(calibration["image_width"])
    calibration_height = int(calibration["image_height"])
    names = ["arena_top_left", "arena_top_right", "arena_bottom_right", "arena_bottom_left"]
    coords = calibration["coordinates"]
    corners = np.float32([[coords[name]["x"], coords[name]["y"]] for name in names])
    unit_square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    arena_to_calibration = cv2.getPerspectiveTransform(unit_square, corners)
    normalized = np.float32([[[float(position["x"]), float(position["y"])]]])
    cal_point = cv2.perspectiveTransform(normalized, arena_to_calibration)[0, 0]

    client_point = np.float32([[[cal_point[0] * client.shape[1] / calibration_width,
                                 cal_point[1] * client.shape[0] / calibration_height]]])
    client_to_adb = np.linalg.inv(client_from_adb)
    adb_point = cv2.perspectiveTransform(client_point, client_to_adb)[0, 0]
    x, y = int(round(float(adb_point[0]))), int(round(float(adb_point[1])))
    if not (0 <= x < adb.shape[1] and 0 <= y < adb.shape[0]):
        raise RuntimeError(f"Mapped arena point landed outside ADB screen: ({x}, {y}).")
    return x, y


def main() -> int:
    parser = argparse.ArgumentParser(description="Dry-run or execute one validated troop deployment candidate.")
    parser.add_argument("--action-index", type=int, required=True,
                        help="Action index from output/action_space.json")
    parser.add_argument("--execute", action="store_true", help="Send the two taps to BlueStacks. Omit for dry-run.")
    args = parser.parse_args()

    calibration = read_json(CALIBRATION_PATH)
    observation = read_json(OBSERVATION_PATH)
    action_space = read_json(ACTION_SPACE_PATH)
    actions = action_space.get("actions", [])
    action = next((a for a in actions if a.get("action_index") == args.action_index), None)
    if action is None or not action.get("valid_candidate"):
        raise SystemExit(f"Action {args.action_index} is missing or invalid in the saved action space.")
    if action.get("action_type") != "deploy_troop":
        raise SystemExit("Only troop deployment candidates are handled by this one-shot executor.")

    age = observation_age(observation)
    if args.execute and (age is None or age > MAX_OBSERVATION_AGE or
                         observation.get("battlefield", {}).get("usable_for_decisions") is not True):
        raise SystemExit(f"Refusing live taps: battlefield observation is stale/unusable (age={age}).")

    slot = int(action["card_slot"])
    if slot not in CARD_BOXES:
        raise SystemExit(f"Invalid card slot: {slot}")
    x1, y1, x2, y2 = CARD_BOXES[slot]
    card_tap = ((x1 + x2) // 2, (y1 + y2) // 2)

    adb = capture_adb_screen()
    if adb.shape[1] != ADB_SCREEN_WIDTH or adb.shape[0] != ADB_SCREEN_HEIGHT:
        raise SystemExit(f"Unexpected ADB screen size {adb.shape[1]}x{adb.shape[0]}; "
                         f"expected {ADB_SCREEN_WIDTH}x{ADB_SCREEN_HEIGHT}.")
    client = capture_client()
    transform, matches, inliers, ratio = estimate_adb_to_client(adb, client)
    placement = map_arena_to_adb(action["arena_position"], calibration, client, adb, transform)

    print(f"Action {args.action_index}: slot {slot} {action['card']} -> {action['lane']} lane")
    print(f"Arena target: {action['arena_position']}; ADB placement: {placement}")
    print(f"Card-slot ADB tap: {card_tap}; screen mapping: {inliers}/{matches} inliers ({ratio:.1%})")
    print(f"Observation age: {age:.1f}s" if age is not None else "Observation age: unknown")

    controller = BlueStacksController(dry_run=not args.execute)
    controller.tap_sequence([card_tap, placement], interval=CARD_TO_ARENA_GAP)
    if args.execute:
        print("Two taps sent in one ADB shell session. Check BlueStacks to verify the placement.")
    else:
        print("Dry-run only. No BlueStacks input was sent. Add --execute only for a deliberate live test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
