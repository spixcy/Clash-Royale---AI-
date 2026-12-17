"""Proposal-only rule baseline for the existing 61-action space.

Run after refreshing unified_observation.json and action_space.json:
    python game/rule_based_agent.py

This file only writes a proposed action. It never controls BlueStacks.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OBSERVATION = PROJECT_ROOT / "output" / "unified_observation.json"
DEFAULT_ACTIONS = PROJECT_ROOT / "output" / "action_space.json"
DEFAULT_DECISION = PROJECT_ROOT / "output" / "baseline_decision.json"
DEFAULT_HISTORY = PROJECT_ROOT / "output" / "baseline_decisions.jsonl"
NO_OP_INDEX = 60
MAX_BATTLEFIELD_AGE_SECONDS = 15.0
LANE_ORDER = ("left", "center", "right")


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"Missing input file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"Expected a JSON object in {path}")
    return value


def parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        return None
    return result.astimezone() if result.tzinfo is None else result


def choose_action(
    observation: dict[str, Any], action_space: dict[str, Any],
    max_age_seconds: float = MAX_BATTLEFIELD_AGE_SECONDS,
) -> dict[str, Any]:
    actions = action_space.get("actions")
    mask = (action_space.get("action_space") or {}).get("action_mask")
    status = action_space.get("observation_status") or {}
    if not isinstance(actions, list) or not isinstance(mask, list):
        raise ValueError("Action-space JSON is missing its actions or action mask.")

    by_index = {int(a["action_index"]): a for a in actions if isinstance(a, dict) and "action_index" in a}
    noop = by_index.get(NO_OP_INDEX)
    if noop is None or len(mask) <= NO_OP_INDEX or mask[NO_OP_INDEX] is not True:
        raise ValueError("Expected no-op action 60 to exist and always be valid.")

    battlefield = observation.get("battlefield") or {}
    source_time = parse_timestamp(battlefield.get("source_timestamp")) if isinstance(battlefield, dict) else None
    observation_time = parse_timestamp(observation.get("captured_at"))
    action_space_time = parse_timestamp(action_space.get("created_at"))
    now = datetime.now().astimezone()
    age = max(0.0, (now - source_time.astimezone()).total_seconds()) if source_time else None
    action_age = max(0.0, (now - action_space_time.astimezone()).total_seconds()) if action_space_time else None
    same_cycle = (
        observation_time is not None and action_space_time is not None
        and action_space_time.astimezone() >= observation_time.astimezone()
        and action_age is not None and action_age <= max_age_seconds
    )
    fresh = (
        age is not None and age <= max_age_seconds
        and battlefield.get("fresh") is True
        and battlefield.get("usable_for_decisions") is True
        and status.get("battlefield_fresh") is True
        and same_cycle
    )

    reason = None
    chosen = noop
    if not fresh:
        reason = "battlefield_or_action_space_stale"
    else:
        valid_troops = [
            action for action in actions
            if isinstance(action, dict)
            and action.get("action_type") == "deploy_troop"
            and action.get("valid_candidate") is True
            and isinstance(action.get("action_index"), int)
            and action["action_index"] < len(mask)
            and mask[action["action_index"]] is True
        ]
        if not valid_troops:
            reason = "no_valid_troop_candidates"
        else:
            # Baseline resource rule: preserve elixir by choosing the cheapest
            # currently valid troop card; break ties by hand slot.
            cheapest_cost = min(float(a.get("elixir_cost") or 0) for a in valid_troops)
            cheapest = [a for a in valid_troops if float(a.get("elixir_cost") or 0) == cheapest_cost]
            slots = {int(a.get("card_slot", 0)) for a in cheapest}
            chosen_slot = min(slots)
            card_candidates = [a for a in cheapest if int(a.get("card_slot", 0)) == chosen_slot]

            troops = battlefield.get("troops", [])
            if not isinstance(troops, list):
                troops = []
            enemy_pressure = {lane: 0 for lane in LANE_ORDER}
            friendly_coverage = {lane: 0 for lane in LANE_ORDER}
            for troop in troops:
                if not isinstance(troop, dict):
                    continue
                lane = troop.get("lane")
                if lane not in LANE_ORDER:
                    continue
                if troop.get("side") in {"enemy", "river"}:
                    enemy_pressure[lane] += 1
                elif troop.get("side") == "friendly":
                    friendly_coverage[lane] += 1

            if sum(enemy_pressure.values()):
                lane = max(LANE_ORDER, key=lambda item: (enemy_pressure[item], -LANE_ORDER.index(item)))
                target_row = 0  # closest friendly deployment row to the river
                lane_reason = f"respond_to_pressure:{lane}"
            else:
                lane = min(LANE_ORDER, key=lambda item: (friendly_coverage[item], LANE_ORDER.index(item)))
                target_row = 2  # middle row when there is no detected enemy pressure
                lane_reason = f"cover_lightly_defended_lane:{lane}"

            zone_candidates = [a for a in card_candidates if a.get("lane") == lane and a.get("zone_id") is not None]
            if not zone_candidates:
                reason = "no_valid_candidate_in_selected_lane"
            else:
                chosen = min(zone_candidates, key=lambda a: (abs(int(a.get("zone_id", 0)) // 3 - target_row), int(a["action_index"])))
                reason = f"lowest_cost_valid_troop;{lane_reason};row={target_row}"

    return {
        "schema_version": 1,
        "created_at": now.isoformat(timespec="milliseconds"),
        "source_observation_captured_at": observation.get("captured_at"),
        "battlefield_source_timestamp": battlefield.get("source_timestamp") if isinstance(battlefield, dict) else None,
        "battlefield_age_seconds": round(age, 2) if age is not None else None,
        "selected_action": chosen,
        "decision_reason": reason,
        "execution_status": "proposal_only_not_executed",
        "policy": "cheapest_valid_troop_then_lane_pressure_or_coverage_v1",
        "limitations": [
            "This is a simple plumbing baseline, not a trained or strategically validated Clash Royale policy.",
            "It depends on detection, side/lane labels, calibration, card recognition, and action-space validity.",
            "It does not call the controller or perform any game input.",
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Choose a proposal-only rule-baseline action.")
    parser.add_argument("--observation", type=Path, default=DEFAULT_OBSERVATION)
    parser.add_argument("--actions", type=Path, default=DEFAULT_ACTIONS)
    parser.add_argument("--output", type=Path, default=DEFAULT_DECISION)
    parser.add_argument("--history", type=Path, default=DEFAULT_HISTORY)
    parser.add_argument("--max-battlefield-age", type=float, default=MAX_BATTLEFIELD_AGE_SECONDS)
    args = parser.parse_args()
    if args.max_battlefield_age <= 0:
        parser.error("--max-battlefield-age must be positive")

    observation = load_json(args.observation)
    action_space = load_json(args.actions)
    decision = choose_action(observation, action_space, args.max_battlefield_age)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + ".tmp")
    temp.write_text(json.dumps(decision, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temp.replace(args.output)
    args.history.parent.mkdir(parents=True, exist_ok=True)
    with args.history.open("a", encoding="utf-8") as history:
        history.write(json.dumps(decision, ensure_ascii=False) + "\n")

    selected = decision["selected_action"]
    if selected.get("action_type") == "no_op":
        print(f"Baseline proposal: no-op (index {selected['action_index']})")
    else:
        print(
            f"Baseline proposal: {selected['card']} -> {selected['lane']} lane, "
            f"zone {selected['zone_id']} (action {selected['action_index']})"
        )
    print(f"Reason: {decision['decision_reason']}")
    print(f"Execution: {decision['execution_status']}")
    print(f"Saved: {args.output}")
    print(f"History: {args.history}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
