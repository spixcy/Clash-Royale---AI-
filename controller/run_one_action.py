"""Capture a fresh observation and dry-run or execute exactly one candidate.

The optional --reuse-current flag reuses a fresh post-action observation from
the preceding cycle, avoiding a duplicate pre-action capture/inference pass.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
MAX_OBSERVATION_AGE = 15.0


def run(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def refresh_observation(log_path: Path, frames: int, interval: float) -> None:
    run("live_observer.py", "--interval", str(interval), "--save-frame-every", "0",
        "--max-frames", str(frames), "--crop-right-to-calibration",
        "--log-output", str(log_path))
    run("spatial_state_extractor.py", "--input", str(log_path))
    run("game/unified_observation.py")
    run("game/action_space.py")


def current_observation_is_fresh() -> bool:
    """Only reuse a saved snapshot when it is explicitly usable and recent."""
    observation_path = ROOT / "output" / "unified_observation.json"
    action_space_path = ROOT / "output" / "action_space.json"
    try:
        observation = json.loads(observation_path.read_text(encoding="utf-8"))
        action_space = json.loads(action_space_path.read_text(encoding="utf-8"))
        timestamp_value = observation.get("battlefield", {}).get("source_timestamp")
        if not isinstance(timestamp_value, str):
            return False
        timestamp = datetime.fromisoformat(timestamp_value)
        age = max(0.0, (datetime.now().astimezone() - timestamp.astimezone()).total_seconds())
        usable = observation.get("battlefield", {}).get("usable_for_decisions") is True
        return usable and age <= MAX_OBSERVATION_AGE and isinstance(action_space.get("actions"), list)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Refresh perception and handle one live candidate action.")
    selector = parser.add_mutually_exclusive_group(required=True)
    selector.add_argument("--action-index", type=int,
                          help="Candidate index, such as 0 (slot 1, left lane, first row).")
    selector.add_argument("--random-legal", action="store_true",
                          help="Uniformly explore one currently valid troop card/zone action.")
    parser.add_argument("--execute", action="store_true",
                        help="Send the two taps; omitted means dry-run only.")
    parser.add_argument("--frames", type=int, default=1,
                        help="Fresh inference frames to collect before/after acting (default: 1).")
    parser.add_argument("--interval", type=float, default=0.1,
                        help="Seconds between inference frames (default: 0.1).")
    parser.add_argument("--reuse-current", action="store_true",
                        help="Reuse a fresh observation produced by the previous post-action refresh.")
    parser.add_argument("--no-transition-log", action="store_true",
                        help="Do not append the legacy pending-reward row (for callers that record a complete transition).")
    args = parser.parse_args()
    if args.frames <= 0 or args.interval <= 0:
        parser.error("--frames and --interval must be positive")

    if args.reuse_current and current_observation_is_fresh():
        print("Reusing the fresh post-action observation; skipping duplicate pre-action inference.", flush=True)
    else:
        if args.reuse_current:
            print("Cached observation is missing, stale or unusable; refreshing before acting.", flush=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = Path("output") / f"detections_one_action_{stamp}.jsonl"
        print(f"Collecting {args.frames} fresh frames into {log_path}", flush=True)
        refresh_observation(log_path, args.frames, args.interval)

    pre_observation = json.loads((ROOT / "output" / "unified_observation.json").read_text(encoding="utf-8"))
    action_data = json.loads((ROOT / "output" / "action_space.json").read_text(encoding="utf-8"))
    if args.random_legal:
        legal = [a for a in action_data.get("actions", [])
                 if a.get("valid_candidate") and a.get("action_type") == "deploy_troop"]
        if not legal:
            print("No legal troop deployment is available in this fresh observation; no taps sent.")
            return 3
        selected = random.SystemRandom().choice(legal)
        action_index = int(selected["action_index"])
        print(f"Exploration selected action {action_index} at random from {len(legal)} legal troop actions.")
    else:
        action_index = args.action_index
        selected = next((a for a in action_data.get("actions", [])
                         if a.get("action_index") == action_index and a.get("valid_candidate")), None)
    if selected is None:
        raise SystemExit(f"Action {action_index} is invalid in the fresh action space; no taps sent.")

    command = ["controller/live_action_executor.py", "--action-index", str(action_index)]
    if args.execute:
        command.append("--execute")
    run(*command)

    if args.execute:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        post_log = Path("output") / f"detections_after_action_{stamp}.jsonl"
        try:
            refresh_observation(post_log, args.frames, args.interval)
            post_observation = json.loads((ROOT / "output" / "unified_observation.json").read_text(encoding="utf-8"))
            post_refresh_ok = True
        except subprocess.CalledProcessError as exc:
            post_observation = None
            post_refresh_ok = False
            print(f"Post-action capture did not complete ({exc.returncode}); stopping before another action.")

        transition = {
            "transition_id": str(uuid4()),
            "recorded_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "source": "one_shot_live_test",
            "action_index": action_index,
            "action": selected,
            "observation_before": pre_observation,
            "observation_after": post_observation,
            "reward": None,
            "reward_status": "pending_outcome_signal",
            "done": None,
            "note": "Tower damage and match result are not yet read reliably; reward is intentionally unassigned.",
        }
        if not args.no_transition_log:
            transition_path = ROOT / "output" / "live_action_transitions.jsonl"
            with transition_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(transition, ensure_ascii=False, separators=(",", ":")) + "\n")
            print(f"Live transition recorded: {transition['transition_id']}")
            print(f"Reward pending; log: {transition_path}")
        if not post_refresh_ok:
            return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
