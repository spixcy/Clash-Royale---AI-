"""Generate a small, fixed discrete action space from a unified observation.

Run from the Clash Royale project root:
    python game/action_space.py

This module only produces candidate actions and an action mask. It does NOT
press keys, tap BlueStacks, deploy cards, or control the live game.

Version 1 supports troop deployment candidates on the friendly half. Spell
handling (for example Fireball targeting) is deliberately left unsupported
until a separate spell-targeting action design is added.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "output" / "unified_observation.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "output" / "action_space.json"

# Keep this list aligned with the card names returned by game/card_reader.py.
# Costs are editable game configuration, not learned model parameters.
CARD_COSTS = {
    "knight": 3,
    "archers": 3,
    "minions": 3,
    "spear_goblins": 2,
    "fireball": 4,
    "giant": 5,
    "mini_pekka": 4,
    "musketeer": 4,
}

SPELL_CARDS = {"fireball"}
SUPPORTED_TROOP_CARDS = set(CARD_COSTS) - SPELL_CARDS

# Three lanes by five rows = 15 deterministic deployment zones per card slot.
LANE_X = (("left", 0.18), ("center", 0.50), ("right", 0.82))
ZONE_COUNT_PER_SLOT = 15
CARD_SLOT_COUNT = 4
NO_OP_INDEX = CARD_SLOT_COUNT * ZONE_COUNT_PER_SLOT
TOTAL_ACTIONS = NO_OP_INDEX + 1


def parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    return parsed.astimezone() if parsed.tzinfo is None else parsed


def load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"Input observation not found: {path}\nRun python game/unified_observation.py first.") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Observation JSON is invalid ({path}): {exc}") from exc
    if not isinstance(data, dict):
        raise SystemExit("Unified observation must contain a JSON object.")
    return data


def build_zones(river_y: float | None) -> list[dict[str, Any]]:
    """Create 15 positions in the player's half, leaving a margin from the river."""
    if river_y is None or not 0.0 <= river_y <= 1.0:
        return []

    # Start 0.07 arena units behind the river and spread rows toward the back.
    first_y = river_y + 0.07
    last_y = 0.94
    if first_y >= last_y:
        return []

    row_values = [first_y + (last_y - first_y) * row / 4 for row in range(5)]
    zones: list[dict[str, Any]] = []
    zone_id = 0
    for row_index, y in enumerate(row_values):
        for lane, x in LANE_X:
            zones.append({
                "zone_id": zone_id,
                "row": row_index,
                "lane": lane,
                "arena_position": {"x": round(x, 4), "y": round(y, 4)},
                "side": "friendly",
            })
            zone_id += 1
    return zones


def assess_battlefield_freshness(
    battlefield: dict[str, Any], max_age_seconds: float
) -> tuple[bool, float | None, str]:
    source_time = parse_timestamp(battlefield.get("source_timestamp"))
    if source_time is None:
        return False, None, "Battlefield source timestamp is missing or invalid."
    age = max(0.0, (datetime.now().astimezone() - source_time).total_seconds())
    if age > max_age_seconds:
        return False, age, f"Battlefield data is {age:.1f}s old; limit is {max_age_seconds:.1f}s."
    if battlefield.get("usable_for_decisions") is not True:
        return False, age, "Unified observation marked battlefield data as unusable."
    return True, age, "Battlefield data is fresh."


def build_action_space(
    observation: dict[str, Any], max_spatial_age: float = 15.0
) -> dict[str, Any]:
    hand_block = observation.get("hand") or {}
    cards = hand_block.get("cards", []) if isinstance(hand_block, dict) else []
    if not isinstance(cards, list):
        cards = []
    card_by_slot = {
        int(item.get("slot", 0)): item
        for item in cards
        if isinstance(item, dict) and str(item.get("slot", "")).isdigit()
    }

    battlefield = observation.get("battlefield") or {}
    if not isinstance(battlefield, dict):
        battlefield = {}
    fresh, age_seconds, freshness_note = assess_battlefield_freshness(
        battlefield, max_spatial_age
    )

    elixir_block = observation.get("elixir") or {}
    try:
        elixir = float(elixir_block.get("value"))
    except (TypeError, ValueError, AttributeError):
        elixir = None

    river_y_raw = battlefield.get("river_position_normalized")
    try:
        river_y = float(river_y_raw) if river_y_raw is not None else None
    except (TypeError, ValueError):
        river_y = None
    zones = build_zones(river_y)
    zones_available = len(zones) == ZONE_COUNT_PER_SLOT

    actions: list[dict[str, Any]] = []
    action_mask = [False] * TOTAL_ACTIONS

    for slot in range(1, CARD_SLOT_COUNT + 1):
        card_info = card_by_slot.get(slot)
        card_name = str(card_info.get("card", "unknown")).strip().lower() if card_info else "unknown"
        card_status = str(card_info.get("status", "missing")) if card_info else "missing"
        cost = CARD_COSTS.get(card_name)

        for zone in zones:
            action_index = (slot - 1) * ZONE_COUNT_PER_SLOT + int(zone["zone_id"])
            reason = "candidate"
            valid = True

            if not fresh:
                valid, reason = False, "stale_or_unusable_battlefield"
            elif not zones_available:
                valid, reason = False, "missing_or_invalid_river_calibration"
            elif card_status != "recognized":
                valid, reason = False, f"card_not_recognized:{card_status}"
            elif card_name in SPELL_CARDS:
                valid, reason = False, "spell_targeting_not_implemented_in_v1"
            elif card_name not in SUPPORTED_TROOP_CARDS:
                valid, reason = False, "unsupported_card_type_or_unknown_cost"
            elif elixir is None:
                valid, reason = False, "elixir_unavailable"
            elif elixir < float(cost):
                valid, reason = False, "insufficient_elixir"

            if valid:
                action_mask[action_index] = True

            actions.append({
                "action_index": action_index,
                "action_type": "deploy_troop",
                "card_slot": slot,
                "card": card_name,
                "elixir_cost": cost,
                "zone_id": zone["zone_id"],
                "lane": zone["lane"],
                "arena_position": zone["arena_position"],
                "side": "friendly",
                "valid_candidate": valid,
                "reason": "basic_checks_passed" if valid else reason,
            })

    # No-op is always available, including when observations are stale.
    action_mask[NO_OP_INDEX] = True
    actions.append({
        "action_index": NO_OP_INDEX,
        "action_type": "no_op",
        "valid_candidate": True,
        "reason": "always_available",
    })

    troops = battlefield.get("troops", [])
    if not isinstance(troops, list):
        troops = []
    side_counts = {"friendly": 0, "enemy": 0, "river": 0, "outside_arena": 0, "unknown": 0}
    for troop in troops:
        if isinstance(troop, dict):
            side = str(troop.get("side", "unknown"))
            side_counts[side if side in side_counts else "unknown"] += 1

    valid_count = sum(action_mask)
    return {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        "source_observation": str(DEFAULT_INPUT),
        "action_space": {
            "name": "card_slot_x_friendly_deployment_zone_v1",
            "card_slot_count": CARD_SLOT_COUNT,
            "zones_per_card_slot": ZONE_COUNT_PER_SLOT,
            "no_op_index": NO_OP_INDEX,
            "total_actions": TOTAL_ACTIONS,
            "valid_candidate_count_including_no_op": valid_count,
            "action_mask": action_mask,
            "mask_note": "True means the project's basic checks passed; it is not a guarantee that the live game will accept the placement.",
        },
        "observation_status": {
            "battlefield_fresh": fresh,
            "battlefield_age_seconds": round(age_seconds, 2) if age_seconds is not None else None,
            "freshness_note": freshness_note,
            "elixir": elixir,
            "river_position_normalized": river_y,
            "troop_count": len(troops),
            "troop_counts_by_side": side_counts,
        },
        "zones": zones,
        "actions": actions,
        "limitations": [
            "This is a candidate action space for an eventual agent; it does not execute actions.",
            "Version 1 supports only recognized troop cards from CARD_COSTS.",
            "Fireball is excluded because spell targeting needs a separate arena-wide target design.",
            "Card costs must be checked against the current game/card configuration before training.",
            "A valid candidate is not guaranteed to satisfy every live-game placement rule.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a discrete action space from unified_observation.json")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-spatial-age", type=float, default=15.0)
    args = parser.parse_args()
    if args.max_spatial_age <= 0:
        parser.error("--max-spatial-age must be positive")

    observation = load_json(args.input)
    result = build_action_space(observation, args.max_spatial_age)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)

    status = result["observation_status"]
    print("\n===== CLASH ROYALE ACTION SPACE =====")
    print(f"Battlefield fresh: {status['battlefield_fresh']}")
    print(f"Battlefield age: {status['battlefield_age_seconds']}s")
    print(f"Elixir: {status['elixir']}")
    print(f"Visible troops: {status['troop_count']}")
    print(f"Action dimensions: {TOTAL_ACTIONS} (4 slots x 15 zones + no-op)")
    print(f"Valid candidates (including no-op): {result['action_space']['valid_candidate_count_including_no_op']}")
    print(f"No-op action index: {NO_OP_INDEX}")
    print(f"Saved: {args.output}")
    if not status["battlefield_fresh"]:
        print("Note: Only no-op is valid until fresh spatial data is available.")
    print("This script only creates candidate actions; it does not control BlueStacks.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
