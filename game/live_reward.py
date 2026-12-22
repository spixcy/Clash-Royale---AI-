"""Reward calculation from observed tower HP changes and confirmed results."""
from __future__ import annotations

from typing import Any


def _hp_by_tower(observation: dict[str, Any]) -> dict[str, int]:
    towers = (observation.get("tower_health") or {}).get("towers") or {}
    result: dict[str, int] = {}
    for key, reading in towers.items():
        hp = reading.get("hp") if isinstance(reading, dict) else None
        if isinstance(hp, (int, float)) and hp > 0:
            result[str(key)] = int(hp)
    return result


def calculate_reward(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Return conservative reward: enemy damage positive, friendly damage negative.

    HP deltas are scaled per 1000 HP. Unknown/hidden readings contribute zero;
    a confirmed result contributes +/-10 and terminates the episode.
    """
    old, new = _hp_by_tower(before), _hp_by_tower(after)
    parts: dict[str, float] = {}
    ignored_increases: dict[str, dict[str, int | str]] = {}
    for key in sorted(old.keys() & new.keys()):
        side = "friendly" if key.startswith("friendly_") else "enemy"
        delta = new[key] - old[key]
        # Clash Royale towers do not heal during a match. A rising OCR value is
        # therefore a misread (for example 522 -> 1469), not positive reward.
        if delta > 0:
            ignored_increases[key] = {
                "before_hp": old[key],
                "after_hp": new[key],
                "reason": "tower_hp_increased_unexpectedly",
            }
            continue
        parts[key] = round((delta if side == "friendly" else -delta) / 1000.0, 4)
    hp_reward = sum(parts.values())
    match = after.get("match") or {}
    outcome = match.get("outcome") if match.get("screen_status") == "result" else None
    terminal = outcome in {"win", "loss", "draw"}
    result_reward = {"win": 10.0, "loss": -10.0, "draw": 0.0}.get(outcome, 0.0)
    return {"reward": round(hp_reward + result_reward, 4), "hp_reward": round(hp_reward, 4),
            "tower_components": parts, "ignored_hp_increases": ignored_increases,
            "result_reward": result_reward,
            "outcome": outcome, "done": terminal,
            "reward_status": "verified" if terminal else
                ("hp_observed" if any(value != 0 for value in parts.values()) else
                 "ocr_inconsistent" if ignored_increases else "no_hp_delta_observed")}
