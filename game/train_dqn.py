"""Offline DQN trainer for recorded/simulated transition JSONL.

Each line in the input must contain:
  observation, action_space, action_index, reward,
  next_observation, next_action_space, done

The current detection/state logs alone do not contain action/reward pairs and
cannot be treated as DQN experience without a simulator or labeled episodes.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from dqn_agent import ACTION_DIM, DQNAgent, encode_observation

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "output" / "dqn_transitions.jsonl"
DEFAULT_CHECKPOINT = ROOT / "models" / "dqn_checkpoint.pt"


def action_mask(space: dict[str, Any]) -> list[bool]:
    mask = (space.get("action_space") or {}).get("action_mask")
    if not isinstance(mask, list) or len(mask) != ACTION_DIM:
        raise ValueError(f"Action space needs a {ACTION_DIM}-entry mask.")
    return [bool(v) for v in mask]


def load_transitions(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise SystemExit(
            f"Missing transition data: {path}\n"
            "Raw detections are not DQN transitions. Create records with an action, "
            "reward, next observation, and done flag from a simulator or labeled episode."
        )
    rows = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
            required = ("observation", "action_space", "action_index", "reward", "next_observation", "next_action_space", "done")
            missing = [key for key in required if key not in item]
            if missing:
                raise ValueError("missing fields: " + ", ".join(missing))
            action = int(item["action_index"])
            mask = action_mask(item["action_space"])
            if not 0 <= action < ACTION_DIM or not mask[action]:
                raise ValueError(f"action {action} is not valid in its recorded mask")
            action_mask(item["next_action_space"])
            rows.append(item)
        except (json.JSONDecodeError, TypeError, KeyError, ValueError) as exc:
            raise SystemExit(f"Bad transition at {path}:{line_number}: {exc}") from exc
    if not rows:
        raise SystemExit(f"No transitions found in {path}.")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Train the DQN from labeled or simulated transitions.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--resume", action="store_true", help="Resume weights, optimizer, epsilon, and replay from checkpoint.")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("epochs and batch-size must be positive")

    random.seed(args.seed)
    agent = DQNAgent(batch_size=args.batch_size)
    if args.resume:
        if not args.checkpoint.exists():
            raise SystemExit(f"Cannot resume; checkpoint does not exist: {args.checkpoint}")
        agent.load(args.checkpoint)

    rows = load_transitions(args.data)
    for row in rows:
        state = encode_observation(row["observation"])
        next_state = encode_observation(row["next_observation"])
        agent.remember(
            state=state,
            action=int(row["action_index"]),
            reward=float(row["reward"]),
            next_state=next_state,
            done=bool(row["done"]),
            next_mask=action_mask(row["next_action_space"]),
        )

    losses = []
    for epoch in range(args.epochs):
        indices = list(range(len(rows)))
        random.shuffle(indices)
        # Reuse offline transitions for multiple passes; epsilon-greedy is used
        # when gathering online/simulated actions, while this stage fits Q values.
        for _ in indices:
            loss = agent.train_step()
            if loss is not None:
                losses.append(loss)
        agent.save(args.checkpoint, include_replay=True)
        mean_loss = sum(losses[-len(indices):]) / max(1, len(losses[-len(indices):]))
        print(f"Epoch {epoch + 1}/{args.epochs}: mean_loss={mean_loss:.5f} epsilon={agent.epsilon:.4f} replay={len(agent.replay)}")

    print(f"Transitions loaded: {len(rows)}")
    print(f"Device: {agent.device}")
    print(f"Checkpoint saved: {args.checkpoint}")
    print("Training was offline; no BlueStacks input was sent.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
