"""Build one Clash Royale observation from the existing game readers.

Run from the project root:
    python game/unified_observation.py

Inputs:
    game/card_reader.py          - ADB screenshot + card recognition
    game/elixir_reader.py        - elixir estimate from that same screenshot
    output/live_spatial_state.json - calibrated battlefield state

Output:
    output/unified_observation.json

This is an observation builder only. It does not tap, deploy cards, or control
Clash Royale. Spatial data is marked stale when its source detection timestamp
is older than the configured limit.
"""

from __future__ import annotations

import argparse
import json
import sys
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

# When run as `python game/unified_observation.py`, Python puts the game/
# directory on sys.path, so these match the imports used by game_state_reader.py.
try:
    from card_reader import CARD_BOXES, capture_screen, load_references, match_card
    from elixir_reader import read_elixir
except ImportError as exc:  # give a useful setup error rather than a long traceback
    raise SystemExit(
        f"Could not import the existing game readers ({exc}). "
        "Run this file from the project root with: "
        "python game/unified_observation.py"
    ) from exc

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPATIAL_PATH = PROJECT_ROOT / "output" / "live_spatial_state.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "output" / "unified_observation.json"
EXPECTED_WIDTH = 900
EXPECTED_HEIGHT = 1600


def parse_iso_timestamp(value: Any) -> datetime | None:
    """Parse the ISO timestamp written by live_observer.py."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        # The capture scripts write local time. Treat legacy naive timestamps
        # as local time rather than silently interpreting them as UTC.
        return parsed.astimezone()
    return parsed


def read_spatial_state(path: Path, max_age_seconds: float) -> dict[str, Any]:
    """Load spatial data and report whether it is recent enough to trust."""
    if not path.exists():
        return {
            "status": "missing",
            "fresh": False,
            "usable_for_decisions": False,
            "source_file": str(path),
            "message": "Spatial state file was not found. Run spatial_state_extractor.py first.",
            "troop_count": 0,
            "troops": [],
        }

    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "status": "invalid",
            "fresh": False,
            "usable_for_decisions": False,
            "source_file": str(path),
            "message": f"Could not read spatial state: {exc}",
            "troop_count": 0,
            "troops": [],
        }

    if not isinstance(state, dict):
        return {
            "status": "invalid",
            "fresh": False,
            "usable_for_decisions": False,
            "source_file": str(path),
            "message": "Spatial state JSON must contain an object.",
            "troop_count": 0,
            "troops": [],
        }

    troops = state.get("troops", [])
    if not isinstance(troops, list):
        troops = []

    source_time = parse_iso_timestamp(state.get("timestamp"))
    age_seconds: float | None = None
    fresh = False
    if source_time is not None:
        now = datetime.now().astimezone()
        age_seconds = max(0.0, (now - source_time.astimezone()).total_seconds())
        fresh = age_seconds <= max_age_seconds

    if source_time is None:
        status = "timestamp_unknown"
        message = "Spatial state has no readable source timestamp; freshness cannot be verified."
    elif fresh:
        status = "fresh"
        message = "Spatial state is recent enough for this snapshot."
    else:
        status = "stale"
        message = (
            f"Spatial state is {age_seconds:.1f}s old; limit is "
            f"{max_age_seconds:.1f}s. Run live capture/state extraction again."
        )

    return {
        "status": status,
        "fresh": fresh,
        # Do not present old or undated battlefield coordinates as current input
        # to an eventual decision-making agent.
        "usable_for_decisions": fresh,
        "source_file": str(path),
        "source_timestamp": state.get("timestamp"),
        "age_seconds": round(age_seconds, 2) if age_seconds is not None else None,
        "frame_number": state.get("frame_number"),
        "source_image_size": state.get("source_image_size"),
        "calibration_size": state.get("calibration_size"),
        "river_position_normalized": state.get("river_position_normalized"),
        "troop_count": len(troops),
        "troops": troops,
        "message": message,
    }


def read_hand(screen: Any, references: dict[str, Any]) -> list[dict[str, Any]]:
    """Recognize the four card slots using the existing ORB-based reader."""
    hand: list[dict[str, Any]] = []
    height, width = screen.shape[:2]

    for slot, (x1, y1, x2, y2) in CARD_BOXES.items():
        if x1 < 0 or y1 < 0 or x2 > width or y2 > height or x2 <= x1 or y2 <= y1:
            hand.append({
                "slot": slot,
                "card": "unknown",
                "match_score": 0,
                "status": "invalid_crop",
            })
            continue

        crop = screen[y1:y2, x1:x2]
        crop_height, crop_width = crop.shape[:2]
        artwork = crop[
            int(crop_height * 0.08):int(crop_height * 0.78),
            int(crop_width * 0.08):int(crop_width * 0.92),
        ]
        card_name, score = match_card(artwork, references)
        hand.append({
            "slot": int(slot),
            "card": card_name,
            "match_score": int(score),
            "status": "recognized" if card_name not in {"unknown", "uncertain"} else "uncertain",
        })

    return hand


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(path)


def build_observation(
    spatial_path: Path,
    output_path: Path,
    max_spatial_age: float,
) -> dict[str, Any]:
    """Capture one UI frame and combine it with the latest spatial state."""
    screen = capture_screen()
    height, width = screen.shape[:2]
    if (width, height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
        raise ValueError(
            f"Card/elixir readers expect {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}, "
            f"but ADB returned {width}x{height}. Do not reuse their crop "
            "coordinates on a differently sized screenshot."
        )

    # Card and elixir readings use the exact same ADB screenshot.
    references = load_references()
    hand = read_hand(screen, references)
    elixir = read_elixir(screen)
    spatial = read_spatial_state(spatial_path, max_spatial_age)

    # Reward and terminal signals are read from this same fresh UI frame.
    try:
        from tower_health_reader import read_tower_health
        tower_health, _ = read_tower_health(screen)
    except (ImportError, RuntimeError, ValueError, SystemExit) as exc:
        tower_health = {"status": "unavailable", "error": str(exc), "towers": {}}
    try:
        from match_outcome_reader import read_match_signals
        match_signals, _ = read_match_signals(screen)
    except (ImportError, RuntimeError, ValueError, SystemExit) as exc:
        match_signals = {"screen_status": "unconfirmed", "outcome": None, "error": str(exc)}

    recognized_cards = sum(item["status"] == "recognized" for item in hand)
    captured_at = datetime.now().astimezone().isoformat(timespec="milliseconds")

    observation = {
        "schema_version": 1,
        "captured_at": captured_at,
        "observation_type": "snapshot",
        "screen": {
            "width": width,
            "height": height,
            "source": "BlueStacks ADB screenshot",
        },
        "elixir": {
            "value": elixir,
            "minimum": 0,
            "maximum": 10,
            "method": "HSV bar fill estimate",
        },
        "hand": {
            "slot_count": len(hand),
            "recognized_count": recognized_cards,
            "cards": hand,
            "method": "ORB reference-image matching",
        },
        "battlefield": spatial,
        "tower_health": tower_health,
        "match": match_signals,
        "notes": [
            "Card and elixir values come from one ADB screenshot.",
            "Battlefield coordinates come from the separate BlueStacks client capture and arena calibration.",
            "The 900x1600 UI screenshot and 542x923 battlefield capture are not mixed as pixel coordinates.",
            "Battlefield data is marked usable_for_decisions only when its source timestamp is fresh.",
            "This module observes the game; it does not control or deploy anything.",
        ],
    }

    atomic_write_json(output_path, observation)
    return observation


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a unified Clash Royale observation from existing readers."
    )
    parser.add_argument(
        "--spatial-state",
        type=Path,
        default=DEFAULT_SPATIAL_PATH,
        help="Path to live_spatial_state.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Where to write unified_observation.json",
    )
    parser.add_argument(
        "--max-spatial-age",
        type=float,
        default=15.0,
        help="Maximum age in seconds for battlefield data to be marked fresh (default: 15).",
    )
    args = parser.parse_args()

    if args.max_spatial_age <= 0:
        parser.error("--max-spatial-age must be greater than zero")

    try:
        observation = build_observation(
            spatial_path=args.spatial_state,
            output_path=args.output,
            max_spatial_age=args.max_spatial_age,
        )
    except FileNotFoundError as exc:
        print(f"Missing required file: {exc}", file=sys.stderr)
        return 1
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Could not build observation: {exc}", file=sys.stderr)
        return 1

    battlefield = observation["battlefield"]
    print("\n===== UNIFIED GAME OBSERVATION =====")
    print(f"Captured at: {observation['captured_at']}")
    print(f"Elixir: {observation['elixir']['value']} / 10")
    print(
        "Hand: "
        + ", ".join(
            f"{card['slot']}={card['card']} ({card['status']})"
            for card in observation["hand"]["cards"]
        )
    )
    print(
        f"Battlefield: {battlefield['status']} | "
        f"troops={battlefield['troop_count']} | "
        f"frame={battlefield.get('frame_number')}"
    )
    print(f"Battlefield note: {battlefield['message']}")
    print(f"Usable for decisions: {battlefield['usable_for_decisions']}")
    print(f"Saved: {args.output}")
    print("====================================\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
