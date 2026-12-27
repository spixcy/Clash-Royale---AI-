"""Run a capped single live match with legal epsilon-greedy DQN decisions.

Starts only inside an already-open battle; it never queues a match. Live taps
require --execute. Each action is followed by a fresh observation and a
transition with an HP/result-derived reward.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "game"))
from dqn_agent import ACTION_DIM, DQNAgent, encode_observation  # noqa: E402
from live_reward import calculate_reward  # noqa: E402
from unified_observation import (  # noqa: E402
    DEFAULT_OUTPUT_PATH as OBSERVATION_OUTPUT,
    DEFAULT_SPATIAL_PATH,
    build_observation,
)
from action_space import (  # noqa: E402
    DEFAULT_OUTPUT as ACTION_SPACE_OUTPUT,
    build_action_space,
)


def run(*args: str) -> None:
    result = subprocess.run([sys.executable, *args], cwd=ROOT, text=True,
                            capture_output=True, check=False)
    if result.returncode:
        detail = (result.stdout + "\n" + result.stderr).strip()
        tail = "\n".join(detail.splitlines()[-18:])
        raise RuntimeError(f"Step failed ({result.returncode}): {args[0]}\n{tail}")


def refresh(stamp: str) -> tuple[dict, dict]:
    log = Path("output") / f"dqn_match_{stamp}.jsonl"
    print("  reading game...", flush=True)
    run("live_observer.py", "--interval", "0.1", "--save-frame-every", "0", "--max-frames", "1",
        "--crop-right-to-calibration", "--log-output", str(log))
    run("spatial_state_extractor.py", "--input", str(log))
    # Keep observation construction in this process so RapidOCR models are
    # initialized once and shared between tower/result readers across cycles.
    obs = build_observation(DEFAULT_SPATIAL_PATH, OBSERVATION_OUTPUT, 15.0)
    space = build_action_space(obs, 15.0)
    ACTION_SPACE_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = ACTION_SPACE_OUTPUT.with_suffix(ACTION_SPACE_OUTPUT.suffix + ".tmp")
    temporary.write_text(json.dumps(space, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(ACTION_SPACE_OUTPUT)
    recognized = sum(c.get("status") == "recognized" for c in obs["hand"]["cards"])
    print(f"  elixir {obs['elixir']['value']:.1f}/10 | cards {recognized}/4 | "
          f"troops {space['observation_status']['troop_count']} | "
          f"legal actions {space['action_space']['valid_candidate_count_including_no_op']}", flush=True)
    return obs, space


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", help="Enable live BlueStacks taps.")
    p.add_argument("--max-minutes", type=float, default=6.0)
    p.add_argument("--checkpoint", type=Path, default=ROOT / "models/dqn_real_game_validated.pt")
    p.add_argument("--transitions", type=Path, default=ROOT / "output/live_action_transitions_validated.jsonl")
    p.add_argument("--batch-size", type=int, default=1,
                   help="Online updates per real transition (default 1 for one-match validation).")
    args = p.parse_args()
    if args.max_minutes <= 0 or args.batch_size <= 0:
        p.error("max-minutes and batch-size must be positive")
    if not args.execute:
        p.error("This one-match loop requires --execute; without it, no real-game transitions can be learned.")

    agent = DQNAgent(batch_size=args.batch_size)
    if args.checkpoint.exists():
        agent.load(args.checkpoint)
    started = time.monotonic()
    episode = f"match-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    print(f"Single-match live loop started ({episode}); Ctrl+C safely stops it.", flush=True)
    steps = 0
    last_action_context = None
    try:
        while time.monotonic() - started < args.max_minutes * 60:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            before, data = refresh(stamp)
            if (before.get("tower_health") or {}).get("status") == "unavailable":
                raise RuntimeError("Tower OCR is unavailable; stopping before more live actions. Check RapidOCR/ONNX Runtime.")
            if (before.get("match") or {}).get("error"):
                raise RuntimeError("Match-result OCR is unavailable; stopping before more live actions.")
            if (before.get("match") or {}).get("screen_status") == "result":
                if last_action_context:
                    terminal_reward = calculate_reward(last_action_context["observation_after"], before)
                    if not terminal_reward["done"]:
                        raise RuntimeError("Result screen was detected without a readable win/loss/draw; terminal reward was not guessed.")
                    result_state = encode_observation(before)
                    result_mask = data["action_space"]["action_mask"]
                    agent.apply_terminal_reward_to_last(
                        terminal_reward["reward"],
                        result_state,
                        result_mask
                    )
                    loss = agent.train_step()
                    row = {"episode_id": episode, "recorded_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                           "source": "real_game_dqn", "transition_type": "terminal_outcome_credit",
                           "action_index": last_action_context["action_index"],
                           "observation": last_action_context["observation_after"],
                           "action_space": last_action_context["action_space"],
                           "next_observation": before, "next_action_space": data,
                           **terminal_reward, "done": True, "training_loss": loss}
                    args.transitions.parent.mkdir(parents=True, exist_ok=True)
                    with args.transitions.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                    agent.save(args.checkpoint, training_source="real_game")
                    print(f"Terminal reward recorded: {terminal_reward['outcome']} reward={terminal_reward['reward']}", flush=True)
                print("Match result already visible; stopping.")
                break
            mask = data["action_space"]["action_mask"]
            if len(mask) != ACTION_DIM:
                raise RuntimeError("Action mask has the wrong size.")
            state = encode_observation(before)
            action = agent.select_action(state, mask, explore=True)
            if action == ACTION_DIM - 1:
                print("  waiting: no card deployed; observing after 1 second", flush=True)
                time.sleep(1)

                stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                after, next_data = refresh(stamp)

                result = calculate_reward(before, after)
                next_state = encode_observation(after)
                next_mask = next_data["action_space"]["action_mask"]

                agent.remember(
                    state,
                    action,
                    result["reward"],
                    next_state,
                    result["done"],
                    next_mask
                )

                loss = agent.train_step()

                row = {
                    "episode_id": episode,
                    "recorded_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                    "source": "real_game_dqn",
                    "action_index": action,
                    "observation": before,
                    "action_space": data,
                    "next_observation": after,
                    "next_action_space": next_data,
                    **result,
                    "done": result["done"],
                    "training_loss": loss
                }

                args.transitions.parent.mkdir(parents=True, exist_ok=True)
                with args.transitions.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

                agent.save(args.checkpoint, training_source="real_game")

                last_action_context = {
                    "action_index": action,
                    "observation_after": after,
                    "action_space": data
                }

                steps += 1

                print(
                    f"  wait | reward {result['reward']:+.3f} | "
                    f"{result['reward_status']} | "
                    f"loss {loss if loss is not None else 'warming up'}",
                    flush=True
                )

                if result["done"]:
                    print(f"Match ended: {result['outcome']}; stopping safely.")
                    break

                continue
            run("controller/live_action_executor.py", "--action-index", str(action), "--execute")
            post_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            after, next_data = refresh(post_stamp)
            result = calculate_reward(before, after)
            next_state = encode_observation(after)
            next_mask = next_data["action_space"]["action_mask"]
            agent.remember(state, action, result["reward"], next_state, result["done"], next_mask)
            loss = agent.train_step()
            row = {"episode_id": episode, "recorded_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                   "source": "real_game_dqn", "action_index": action, "observation": before,
                   "action_space": data, "next_observation": after, "next_action_space": next_data,
                   **result, "done": result["done"], "training_loss": loss}
            args.transitions.parent.mkdir(parents=True, exist_ok=True)
            with args.transitions.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            agent.save(args.checkpoint, training_source="real_game")
            last_action_context = {"action_index": action, "observation_after": after, "action_space": data}
            steps += 1
            print(f"  action {action:02d} | reward {result['reward']:+.3f} | "
                  f"{result['reward_status']} | loss {loss if loss is not None else 'warming up'}", flush=True)
            if result["done"]:
                print(f"Match ended: {result['outcome']}; stopping safely.")
                break
    except KeyboardInterrupt:
        print("Stop requested; saving checkpoint.")
    finally:
        if steps:
            agent.save(args.checkpoint, training_source="real_game")
    print(f"Saved real-game checkpoint: {args.checkpoint}; transitions: {args.transitions}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
