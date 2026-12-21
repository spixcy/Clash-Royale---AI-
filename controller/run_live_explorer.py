"""Capped live random-legal exploration using the one-shot pipeline.

After a successful live move, reuse the post-action observation as the next
pre-action state rather than launching a duplicate perception pass. No DQN
updates occur in this mode. Real input requires --execute.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ONE_ACTION = ROOT / "controller" / "run_one_action.py"


def main() -> int:
    parser = argparse.ArgumentParser(description="Explore valid troop placements in live BlueStacks.")
    parser.add_argument("--max-actions", type=int, default=1,
                        help="Hard cap on actions this run (default: 1).")
    parser.add_argument("--frames", type=int, default=1,
                        help="Fresh inference frames before and after each action (default: 1).")
    parser.add_argument("--interval", type=float, default=0.1,
                        help="Seconds between inference frames (default: 0.1).")
    parser.add_argument("--pause", type=float, default=0.0,
                        help="Extra wait between placements in seconds (default: 0).")
    parser.add_argument("--max-minutes", type=float, default=5.0,
                        help="Stop after this many minutes even if waiting for elixir (default: 5).")
    parser.add_argument("--execute", action="store_true",
                        help="Send live taps. Without this flag, each action is only dry-run.")
    args = parser.parse_args()
    if (args.max_actions <= 0 or args.frames <= 0 or args.interval <= 0 or
            args.pause < 0 or args.max_minutes <= 0):
        parser.error("max-actions, frames, interval, and max-minutes must be positive; pause cannot be negative")
    if args.execute and args.max_actions != 1:
        parser.error("live execution is limited to exactly one action per run; unattended multi-action play is disabled")

    mode = "LIVE INPUT ENABLED" if args.execute else "DRY RUN ONLY"
    print(f"Random-legal exploration: {mode}; cap={args.max_actions} actions.")
    print("Press Ctrl+C at any time to stop. No DQN updates occur in this mode.")
    completed = 0
    started = time.monotonic()
    reuse_post_observation = False
    try:
        while completed < args.max_actions and time.monotonic() - started < args.max_minutes * 60:
            index = completed + 1
            print(f"\n===== Exploration action {index}/{args.max_actions} =====", flush=True)
            command = [sys.executable, str(ONE_ACTION), "--random-legal",
                       "--frames", str(args.frames), "--interval", str(args.interval)]
            if args.execute:
                command.append("--execute")
            if reuse_post_observation:
                command.append("--reuse-current")

            result = subprocess.run(command, cwd=ROOT)
            if result.returncode == 3:
                print("No legal troop action right now. Waiting 1s, then capturing a fresh observation.", flush=True)
                reuse_post_observation = False
                time.sleep(1.0)
                continue
            if result.returncode != 0:
                print("Action cycle failed; stopping to avoid acting on an incomplete or stale state.")
                return result.returncode

            completed += 1
            # The post-action refresh is available only after an executed move.
            reuse_post_observation = bool(args.execute)
            if index < args.max_actions and args.pause:
                time.sleep(args.pause)
    except KeyboardInterrupt:
        print("\nExplorer stopped by user.")

    print(f"Exploration cycles completed: {completed}/{args.max_actions}")
    print("Transitions are in output/live_action_transitions.jsonl with reward pending.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
