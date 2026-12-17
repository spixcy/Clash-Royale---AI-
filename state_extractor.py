"""Turn the live YOLO JSONL log into a continuously updated game-state stream.

This is an observation/analytics component. It does not click or control the game.

Run from the Clash Royale model project folder while live_observer.py is running:
    python state_extractor.py

The script follows output/detections.jsonl and writes:
    output/state_history.jsonl  - one structured state per observed frame
    output/live_state.json      - latest state, replaced atomically
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "output" / "detections.jsonl"
DEFAULT_HISTORY = ROOT / "output" / "state_history.jsonl"
DEFAULT_LATEST = ROOT / "output" / "live_state.json"


def parse_timestamp(value: Any) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).timestamp()
        except ValueError:
            pass
    return time.time()


def clean_prediction(pred: dict[str, Any], image_width: int, image_height: int) -> dict[str, Any] | None:
    """Normalize one Roboflow prediction; skip malformed/out-of-frame boxes."""
    try:
        x = float(pred["x"])
        y = float(pred["y"])
        width = float(pred["width"])
        height = float(pred["height"])
        confidence = float(pred.get("confidence", 0.0))
        label = str(pred.get("class", pred.get("class_name", "unknown"))).strip()
    except (KeyError, TypeError, ValueError):
        return None

    if image_width <= 0 or image_height <= 0 or not label:
        return None
    if not all(math.isfinite(v) for v in (x, y, width, height, confidence)):
        return None

    # Roboflow object-detection coordinates are pixel-centred x/y and pixel width/height.
    x_norm = min(1.0, max(0.0, x / image_width))
    y_norm = min(1.0, max(0.0, y / image_height))
    return {
        "class": label,
        "confidence": round(confidence, 4),
        "x": round(x, 2),
        "y": round(y, 2),
        "width": round(width, 2),
        "height": round(height, 2),
        "x_norm": round(x_norm, 6),
        "y_norm": round(y_norm, 6),
    }


def screen_half(y_norm: float, split_y: float, uncertainty: float) -> str:
    """A positional guess only; not a guaranteed friendly/enemy classification."""
    if y_norm < split_y - uncertainty:
        return "upper_half"
    if y_norm > split_y + uncertainty:
        return "lower_half"
    return "center_band"


def direction_from_velocity(vx: float, vy: float, threshold: float = 0.012) -> str:
    horizontal = "right" if vx > threshold else "left" if vx < -threshold else ""
    vertical = "down" if vy > threshold else "up" if vy < -threshold else ""
    if horizontal and vertical:
        return f"{vertical}_{horizontal}"
    if vertical:
        return vertical
    if horizontal:
        return horizontal
    return "stationary_or_untracked"


class SimpleTracker:
    """Lightweight nearest-neighbour tracker, scoped by class label."""

    def __init__(self, max_distance: float, timeout_seconds: float):
        self.max_distance = max_distance
        self.timeout_seconds = timeout_seconds
        self.next_id = 1
        self.tracks: dict[int, dict[str, Any]] = {}

    def update(self, detections: list[dict[str, Any]], now: float) -> list[dict[str, Any]]:
        # Expire tracks not observed recently.
        self.tracks = {
            tid: track for tid, track in self.tracks.items()
            if now - track["last_seen"] <= self.timeout_seconds
        }

        # Greedy global matching by smallest distance, only for the same detected class.
        candidates: list[tuple[float, int, int]] = []
        for di, det in enumerate(detections):
            for tid, track in self.tracks.items():
                if det["class"] != track["class"]:
                    continue
                dx = det["x_norm"] - track["x_norm"]
                dy = det["y_norm"] - track["y_norm"]
                distance = math.hypot(dx, dy)
                if distance <= self.max_distance:
                    candidates.append((distance, di, tid))
        candidates.sort()

        matched_detections: set[int] = set()
        matched_tracks: set[int] = set()
        assignments: dict[int, int] = {}
        for _distance, di, tid in candidates:
            if di not in matched_detections and tid not in matched_tracks:
                assignments[di] = tid
                matched_detections.add(di)
                matched_tracks.add(tid)

        output: list[dict[str, Any]] = []
        for di, det in enumerate(detections):
            tid = assignments.get(di)
            if tid is None:
                tid = self.next_id
                self.next_id += 1
                track = {
                    "class": det["class"],
                    "x_norm": det["x_norm"],
                    "y_norm": det["y_norm"],
                    "last_seen": now,
                    "first_seen": now,
                    "vx": 0.0,
                    "vy": 0.0,
                    "observations": 1,
                }
                self.tracks[tid] = track
                direction = "new_track"
            else:
                track = self.tracks[tid]
                dt = max(0.001, now - track["last_seen"])
                vx = (det["x_norm"] - track["x_norm"]) / dt
                vy = (det["y_norm"] - track["y_norm"]) / dt
                track.update({
                    "x_norm": det["x_norm"],
                    "y_norm": det["y_norm"],
                    "last_seen": now,
                    "vx": vx,
                    "vy": vy,
                    "observations": track["observations"] + 1,
                })
                direction = direction_from_velocity(vx, vy)

            track = self.tracks[tid]
            item = dict(det)
            item.update({
                "track_id": tid,
                "direction_guess": direction,
                "velocity_x_norm_per_sec": round(track["vx"], 5),
                "velocity_y_norm_per_sec": round(track["vy"], 5),
                "track_observations": track["observations"],
                "track_age_seconds": round(max(0.0, now - track["first_seen"]), 2),
            })
            output.append(item)
        return output


def build_state(record: dict[str, Any], tracker: SimpleTracker,
                split_y: float, uncertainty: float) -> dict[str, Any]:
    width = int(record.get("image_width", 0) or 0)
    height = int(record.get("image_height", 0) or 0)
    now = parse_timestamp(record.get("timestamp"))

    cleaned = [
        item for raw in (record.get("predictions") or [])
        if isinstance(raw, dict)
        if (item := clean_prediction(raw, width, height)) is not None
    ]
    tracked = tracker.update(cleaned, now)

    by_class = Counter(item["class"] for item in tracked)
    by_half: dict[str, Counter[str]] = {
        "upper_half": Counter(), "center_band": Counter(), "lower_half": Counter()
    }
    for item in tracked:
        half = screen_half(item["y_norm"], split_y, uncertainty)
        item["screen_half_guess"] = half
        by_half[half][item["class"]] += 1

    # This deliberately keeps the terms "upper/lower" rather than declaring
    # friendly/enemy until the user calibrates the actual arena crop and orientation.
    return {
        "timestamp": record.get("timestamp"),
        "frame_number": record.get("frame_number"),
        "image": {"width": width, "height": height},
        "detection_count": len(tracked),
        "troops_or_objects": tracked,
        "counts_by_class": dict(sorted(by_class.items())),
        "counts_by_screen_half": {
            half: dict(sorted(counts.items())) for half, counts in by_half.items()
        },
        "calibration": {
            "split_y_normalized": split_y,
            "uncertainty_band": uncertainty,
            "note": "Upper/lower are screen-position guesses, not verified friendly/enemy labels."
        },
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert live YOLO detections into structured states")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--latest", type=Path, default=DEFAULT_LATEST)
    parser.add_argument("--split-y", type=float, default=0.50,
                        help="Normalized screen y dividing upper/lower halves (default 0.50)")
    parser.add_argument("--uncertainty", type=float, default=0.04,
                        help="Half-width of center band around split-y (default 0.04)")
    parser.add_argument("--max-match-distance", type=float, default=0.09,
                        help="Maximum normalized movement between observations for track matching")
    parser.add_argument("--track-timeout", type=float, default=2.0,
                        help="Seconds without observation before a track expires")
    parser.add_argument("--poll", type=float, default=0.15,
                        help="Seconds to wait for the next JSONL record")
    parser.add_argument("--from-beginning", action="store_true",
                        help="Process existing log contents before following new records")
    args = parser.parse_args()

    if not 0 <= args.split_y <= 1:
        parser.error("--split-y must be between 0 and 1")
    if not 0 <= args.uncertainty <= 0.5:
        parser.error("--uncertainty must be between 0 and 0.5")
    if args.max_match_distance <= 0 or args.track_timeout <= 0 or args.poll <= 0:
        parser.error("distance, timeout and poll values must be positive")

    args.history.parent.mkdir(parents=True, exist_ok=True)
    args.latest.parent.mkdir(parents=True, exist_ok=True)
    tracker = SimpleTracker(args.max_match_distance, args.track_timeout)

    print("State extractor starting")
    print(f"Reading: {args.input}")
    print(f"Writing history: {args.history}")
    print(f"Writing latest state: {args.latest}")
    print("Waiting for YOLO records. Press Ctrl+C to stop.")

    processed = 0
    try:
        while not args.input.exists():
            time.sleep(args.poll)
        with args.input.open("r", encoding="utf-8") as source, \
             args.history.open("a", encoding="utf-8") as history:
            if not args.from_beginning:
                source.seek(0, 2)  # start with new observations only
                print("Following new records only (use --from-beginning to replay the log).")
            while True:
                line = source.readline()
                if not line:
                    time.sleep(args.poll)
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        continue
                    state = build_state(record, tracker, args.split_y, args.uncertainty)
                    history.write(json.dumps(state, ensure_ascii=False) + "\n")
                    history.flush()
                    atomic_write_json(args.latest, state)
                    processed += 1

                    counts = state["counts_by_class"]
                    summary = ", ".join(f"{name}: {count}" for name, count in counts.items()) or "none"
                    upper = sum(state["counts_by_screen_half"]["upper_half"].values())
                    lower = sum(state["counts_by_screen_half"]["lower_half"].values())
                    center = sum(state["counts_by_screen_half"]["center_band"].values())
                    print(f"[state {processed:06d}] objects={state['detection_count']} | "
                          f"upper={upper}, center={center}, lower={lower} | {summary}")
                except json.JSONDecodeError:
                    # Ignore a partially written line and continue following the file.
                    continue
                except (OSError, TypeError, ValueError) as exc:
                    print(f"Skipped malformed record: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print(f"\nStopped. Structured states written: {processed}")
        print(f"Latest state: {args.latest}")
        print(f"History: {args.history}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
