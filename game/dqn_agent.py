"""DQN core for the project's 61-action observation/action interfaces.

This module selects and learns from actions only; it does not control BlueStacks.
The state encoder is versioned because changing its layout invalidates checkpoints.
"""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

STATE_ENCODER_VERSION = 2
CARD_VOCAB = (
    "knight", "archers", "minions", "spear_goblins",
    "fireball", "giant", "mini_pekka", "musketeer",
)
SLOTS = 4
LANES = ("left", "center", "right")
SIDES = ("friendly", "enemy", "river", "outside_arena")
STATE_DIM = 1 + SLOTS * (len(CARD_VOCAB) + 1) + 1 + 1 + 1 + 2 + len(SIDES) * len(LANES) + 4
ACTION_DIM = 61


def encode_observation(observation: dict[str, Any]) -> np.ndarray:
    """Encode unified_observation.json into a stable, normalized 56-float vector."""
    features: list[float] = []
    elixir = (observation.get("elixir") or {}).get("value")
    try:
        features.append(float(np.clip(float(elixir) / 10.0, 0.0, 1.0)))
    except (TypeError, ValueError):
        features.append(0.0)

    hand = (observation.get("hand") or {}).get("cards", [])
    by_slot = {int(c["slot"]): c for c in hand if isinstance(c, dict) and str(c.get("slot", "")).isdigit()}
    for slot in range(1, SLOTS + 1):
        card = by_slot.get(slot, {})
        name = str(card.get("card", "unknown")).strip().lower()
        for known in CARD_VOCAB:
            features.append(1.0 if name == known else 0.0)
        features.append(1.0 if card.get("status") == "recognized" and name in CARD_VOCAB else 0.0)

    battlefield = observation.get("battlefield") or {}
    features.append(1.0 if battlefield.get("usable_for_decisions") is True else 0.0)
    troops = battlefield.get("troops", [])
    troops = [t for t in troops if isinstance(t, dict)] if isinstance(troops, list) else []
    features.append(min(len(troops), 20) / 20.0)
    river = battlefield.get("river_position_normalized")
    try:
        features.append(float(np.clip(float(river), 0.0, 1.0)))
    except (TypeError, ValueError):
        features.append(0.5)
    readings = (observation.get("tower_health") or {}).get("towers") or {}
    for side in ("friendly", "enemy"):
        hp_values = [r.get("hp") for k, r in readings.items()
                     if k.startswith(side + "_") and isinstance(r, dict)
                     and isinstance(r.get("hp"), (int, float))]
        # HP maximum varies by tower level; this bounded absolute signal is
        # paired with reward deltas, which do not need a guessed max HP.
        features.append(float(np.clip(min(hp_values) / 10_000.0, 0.0, 1.0)) if hp_values else 1.0)

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {
        (side, lane): [] for side in SIDES for lane in LANES
    }
    for troop in troops:
        key = (str(troop.get("side", "")), str(troop.get("lane", "")))
        if key in groups:
            groups[key].append(troop)
    for side in SIDES:
        for lane in LANES:
            features.append(min(len(groups[(side, lane)]), 5) / 5.0)

    for side in ("friendly", "enemy"):
        positions = [t.get("arena_position", {}) for t in troops if t.get("side") == side]
        xs = [float(p["x"]) for p in positions if isinstance(p, dict) and isinstance(p.get("x"), (int, float))]
        ys = [float(p["y"]) for p in positions if isinstance(p, dict) and isinstance(p.get("y"), (int, float))]
        features.extend([
            float(np.clip(np.mean(xs), 0.0, 1.0)) if xs else 0.0,
            float(np.clip(np.mean(ys), 0.0, 1.0)) if ys else 0.0,
        ])

    state = np.asarray(features, dtype=np.float32)
    if state.shape != (STATE_DIM,):
        raise ValueError(f"State encoder v{STATE_ENCODER_VERSION} expected {STATE_DIM} features, got {state.shape}.")
    return state


@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    next_mask: np.ndarray


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000):
        self.data: deque[Transition] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.data)

    def add(self, state, action, reward, next_state, done, next_mask) -> None:
        state = np.asarray(state, dtype=np.float32)
        next_state = np.asarray(next_state, dtype=np.float32)
        mask = np.asarray(next_mask, dtype=np.bool_)
        if state.shape != (STATE_DIM,) or next_state.shape != (STATE_DIM,):
            raise ValueError(f"Transitions must use {STATE_DIM}-feature states.")
        if not 0 <= int(action) < ACTION_DIM or mask.shape != (ACTION_DIM,):
            raise ValueError(f"Action and next_mask must match the {ACTION_DIM}-action interface.")
        self.data.append(Transition(state, int(action), float(reward), next_state, bool(done), mask))

    def sample(self, batch_size: int) -> list[Transition]:
        return random.sample(self.data, batch_size)


class QNetwork(nn.Module):
    def __init__(self, state_dim: int = STATE_DIM, action_dim: int = ACTION_DIM):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, action_dim),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.layers(state)


class DQNAgent:
    def __init__(
        self,
        device: str | None = None,
        learning_rate: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.9995,
        replay_capacity: int = 50_000,
        batch_size: int = 64,
        target_update_steps: int = 500,
    ):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.online = QNetwork().to(self.device)
        self.target = QNetwork().to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.replay = ReplayBuffer(replay_capacity)
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_steps = target_update_steps
        self.gradient_steps = 0
        self.decision_steps = 0

    def select_action(self, state, valid_mask, explore: bool = True) -> int:
        mask = np.asarray(valid_mask, dtype=np.bool_)
        if mask.shape != (ACTION_DIM,):
            raise ValueError(f"Expected a {ACTION_DIM}-element action mask.")
        valid = np.flatnonzero(mask)
        if valid.size == 0:
            raise ValueError("No valid actions; action_space.json should always mark no-op valid.")
        if explore and random.random() < self.epsilon:
            action = int(random.choice(valid.tolist()))
        else:
            with torch.no_grad():
                q = self.online(torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0))[0]
                q[~torch.as_tensor(mask, device=self.device)] = -torch.inf
                action = int(torch.argmax(q).item())
        if explore:
            self.decision_steps += 1
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return action

    def remember(self, state, action, reward, next_state, done, next_mask) -> None:
        self.replay.add(state, action, reward, next_state, done, next_mask)

    def apply_terminal_reward_to_last(self, extra_reward, final_state, final_mask) -> None:
        if not self.replay.data:
            raise RuntimeError("Replay buffer is empty.")

        transition = self.replay.data[-1]

        if transition.done:
            raise RuntimeError("Last transition is already terminal.")

        final_state = np.asarray(final_state, dtype=np.float32)
        final_mask = np.asarray(final_mask, dtype=np.bool_)

        if final_state.shape != (STATE_DIM,) or final_mask.shape != (ACTION_DIM,):
            raise ValueError("Invalid terminal state or action mask.")

        # Add the match result reward to the previous action's reward.
        transition.reward += float(extra_reward)

        # Update the same transition instead of creating a duplicate.
        transition.next_state = final_state
        transition.done = True
        transition.next_mask = final_mask

    def train_step(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None
        batch = self.replay.sample(self.batch_size)
        states = torch.as_tensor(np.stack([t.state for t in batch]), device=self.device)
        actions = torch.as_tensor([t.action for t in batch], dtype=torch.int64, device=self.device).unsqueeze(1)
        rewards = torch.as_tensor([t.reward for t in batch], dtype=torch.float32, device=self.device)
        next_states = torch.as_tensor(np.stack([t.next_state for t in batch]), device=self.device)
        dones = torch.as_tensor([t.done for t in batch], dtype=torch.float32, device=self.device)
        next_masks = torch.as_tensor(np.stack([t.next_mask for t in batch]), dtype=torch.bool, device=self.device)

        current_q = self.online(states).gather(1, actions).squeeze(1)
        with torch.no_grad():
            next_q = self.target(next_states).masked_fill(~next_masks, -torch.inf).max(dim=1).values
            next_q = torch.nan_to_num(next_q, nan=0.0, neginf=0.0)
            targets = rewards + self.gamma * (1.0 - dones) * next_q
        loss = nn.functional.smooth_l1_loss(current_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.gradient_steps += 1
        if self.gradient_steps % self.target_update_steps == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.item())

    def save(self, path: Path, include_replay: bool = True, training_source: str | None = None) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 1,
            "state_encoder_version": STATE_ENCODER_VERSION,
            "state_dim": STATE_DIM,
            "action_dim": ACTION_DIM,
            "training_source": training_source or "unspecified",
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "gradient_steps": self.gradient_steps,
            "decision_steps": self.decision_steps,
            "replay": list(self.replay.data) if include_replay else None,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    def load(self, path: Path, load_replay: bool = True) -> None:
        payload = torch.load(path, map_location=self.device, weights_only=False)
        if payload.get("state_encoder_version") != STATE_ENCODER_VERSION or payload.get("action_dim") != ACTION_DIM:
            raise ValueError("Checkpoint state/action schema does not match this agent version.")
        self.online.load_state_dict(payload["online"])
        self.target.load_state_dict(payload["target"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.epsilon = float(payload.get("epsilon", self.epsilon))
        self.gradient_steps = int(payload.get("gradient_steps", 0))
        self.decision_steps = int(payload.get("decision_steps", 0))
        if load_replay and payload.get("replay") is not None:
            self.replay.data.clear()
            self.replay.data.extend(payload["replay"])
