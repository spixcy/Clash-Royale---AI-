"""Read match-result, crown totals, and three-crown destruction evidence.

R2/R3 prototype: it consumes a saved result screen and reports only what the
screen supports. It does not execute actions or assign DQN rewards.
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
import numpy as np
try:
    from ocr_runtime import get_ocr_engine
except ImportError:
    from game.ocr_runtime import get_ocr_engine

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "output" / "match_result.png"
DEFAULT_OUTPUT = ROOT / "output" / "match_signals.json"
DEFAULT_OVERLAY = ROOT / "output" / "match_signals_debug.jpg"

# Crown display regions in the end-of-match panel, normalized to the 900x1600
# BlueStacks image. Gold crowns are filled; blue plinths without gold are empty.
CROWN_X = ((0.145, 0.375), (0.375, 0.625), (0.625, 0.855))
TOP_CROWN_Y = (0.13, 0.25)
BOTTOM_CROWN_Y = (0.48, 0.55)
GOLD_HSV_LOW = np.array([10, 100, 100], dtype=np.uint8)
GOLD_HSV_HIGH = np.array([45, 255, 255], dtype=np.uint8)
GOLD_PIXEL_THRESHOLD = 5000


def _crop(image: Any, box: tuple[float, float, float, float]) -> Any:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    return image[round(y1*h):round(y2*h), round(x1*w):round(x2*w)]


def _texts(result: Any) -> list[tuple[str, float]]:
    if result is None:
        return []
    return [(str(t), float(s)) for t, s in zip(result.txts or [], result.scores or [])]


def _winner_text(engine: Any, image: Any) -> tuple[str | None, float | None]:
    # Stylized result headings are recognized more reliably in a tight crop.
    crop = _crop(image, (0.30, 0.075, 0.70, 0.15))
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    for text, score in _texts(engine(crop)):
        value = re.sub(r"[^a-z]", "", text.lower())
        if "winner" in value:
            return "win", score
        if any(word in value for word in ("defeat", "lost", "loser")):
            return "loss", score
        if any(word in value for word in ("draw", "tie")):
            return "draw", score
    return None, None


def _crown_row_counts(image: Any) -> tuple[list[int], list[dict[str, Any]]]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gold = cv2.inRange(hsv, GOLD_HSV_LOW, GOLD_HSV_HIGH)
    h, w = image.shape[:2]
    # Keep the calibrated threshold consistent when a 9:16 BlueStacks capture
    # is smaller than the 900x1600 reference size (for example 417x750).
    gold_pixel_threshold = max(1, round(GOLD_PIXEL_THRESHOLD * (w * h) / (900 * 1600)))
    counts: list[int] = []
    details: list[dict[str, Any]] = []
    for row_name, (y1n, y2n) in (("top", TOP_CROWN_Y), ("bottom", BOTTOM_CROWN_Y)):
        slots = []
        for index, (x1n, x2n) in enumerate(CROWN_X, start=1):
            x1, x2 = round(x1n*w), round(x2n*w)
            y1, y2 = round(y1n*h), round(y2n*h)
            pixels = int(cv2.countNonZero(gold[y1:y2, x1:x2]))
            slots.append({"slot": index, "gold_pixels": pixels, "filled": pixels >= gold_pixel_threshold})
        counts.append(sum(slot["filled"] for slot in slots))
        details.append({"position": row_name, "slots": slots})
    return counts, details


def read_match_signals(image: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if image is None:
        raise ValueError("Could not decode the result screenshot.")
    engine = get_ocr_engine()
    top_outcome, confidence = _winner_text(engine, image)
    h, w = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gold_mask = cv2.inRange(hsv, GOLD_HSV_LOW, GOLD_HSV_HIGH)
    crown_counts, crown_details = _crown_row_counts(image)

    if top_outcome is None:
        screen_status = "unconfirmed"
    else:
        screen_status = "result"

    # In the observed result layout, top is the opponent and bottom is the
    # local player. A 3-crown result means the losing King Tower was destroyed.
    top_player_crowns, bottom_player_crowns = crown_counts
    if screen_status != "result":
        top_player_crowns = None
        bottom_player_crowns = None
    winner_position: str | None = None
    if screen_status == "result" and top_player_crowns is not None and top_player_crowns != bottom_player_crowns:
        winner_position = "top" if top_player_crowns > bottom_player_crowns else "bottom"
    # The result banner can say "WINNER!" for the opponent shown at the top.
    # Top is opponent and bottom is the local player in this panel, so use the
    # crown-row winner to determine the local outcome.
    outcome: str | None = None
    if screen_status == "result":
        if top_outcome == "draw":
            outcome = "draw"
        elif top_outcome == "loss":
            outcome = "loss"
        elif winner_position == "top":
            outcome = "loss"
        elif winner_position == "bottom":
            outcome = "win"
    destroyed_king: str | None = None
    destruction_evidence = "not_inferred"
    if max(crown_counts) == 3 and winner_position is not None:
        destroyed_king = "friendly" if winner_position == "top" else "enemy"
        destruction_evidence = "losing_side_received_three_crowns"

    signal = {
        "schema_version": 1,
        "processed_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "source_image_size": {"width": w, "height": h},
        "screen_status": screen_status,
        "outcome": outcome,
        "result_heading": top_outcome,
        "outcome_confidence": round(confidence, 4) if confidence is not None else None,
        "crown_counts_by_position": {"top_opponent": top_player_crowns, "bottom_friendly": bottom_player_crowns},
        "winner_position": winner_position,
        "crown_slots": crown_details,
        "tower_destruction": {
            "destroyed_king_side": destroyed_king,
            "evidence": destruction_evidence,
            "princess_towers": "not determined from this result panel",
        },
        "reward_assigned": False,
        "notes": [
            "Crown slot color thresholds are calibrated against the supplied result screenshot.",
            "Three crowns identify destruction of the losing King Tower; other tower destruction needs a clear battlefield frame or tracked HP history.",
            "This reader does not create reward values or modify DQN transitions.",
        ],
    }
    regions = []
    for position, (y1n, y2n) in (("top", TOP_CROWN_Y), ("bottom", BOTTOM_CROWN_Y)):
        for index, (x1n, x2n) in enumerate(CROWN_X, start=1):
            regions.append((position, index, round(x1n*w), round(y1n*h), round(x2n*w), round(y2n*h)))
    return signal, regions


def write_overlay(image: Any, signal: dict[str, Any], regions: list[tuple[str, int, int, int, int, int]], path: Path) -> None:
    out = image.copy()
    for position, index, x1, y1, x2, y2 in regions:
        details = signal["crown_slots"][0 if position == "top" else 1]["slots"][index-1]
        color = (20, 210, 30) if details["filled"] else (0, 160, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 3)
        cv2.putText(out, f"{position[0].upper()}{index}:{int(details['filled'])}", (x1+3, y1+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, f"{position[0].upper()}{index}:{int(details['filled'])}", (x1+3, y1+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), out):
        raise OSError(f"Could not write overlay: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Read crown and match-result signals from a saved result screenshot.")
    parser.add_argument("--image", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--debug-overlay", type=Path, default=DEFAULT_OVERLAY)
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    try:
        signal, regions = read_match_signals(image)
        signal["source"] = str(args.image)
        write_overlay(image, signal, regions, args.debug_overlay)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(signal, indent=2) + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Match signal read failed: {exc}", file=sys.stderr)
        return 1
    print("\n===== MATCH SIGNALS (R2/R3 PROTOTYPE) =====")
    print(f"Result screen: {signal['screen_status']} ({signal['outcome'] or 'unknown'})")
    print(f"Crowns top/opponent-bottom/friendly: {signal['crown_counts_by_position']['top_opponent']}/{signal['crown_counts_by_position']['bottom_friendly']}")
    print(f"Winner position: {signal['winner_position'] or 'unknown'}")
    print(f"Three-crown King destruction: {signal['tower_destruction']['destroyed_king_side'] or 'not inferred'}")
    print(f"Saved: {args.output}")
    print(f"Debug overlay: {args.debug_overlay}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
