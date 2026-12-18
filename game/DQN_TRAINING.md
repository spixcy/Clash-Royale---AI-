# DQN training notes

`dqn_agent.py` implements a PyTorch DQN for the current unified-observation and 61-action-mask interfaces. It has epsilon-greedy selection, replay, a target network, masked Bellman targets, gradient clipping, and resumable checkpoints. It never sends game input.

Run offline training with:

```cmd
python game\train_dqn.py --data output\dqn_transitions.jsonl --epochs 10 --checkpoint models\dqn_checkpoint.pt
```

Use `--resume` to restore the online/target networks, optimizer, epsilon counter, and replay buffer.

Each JSONL transition must contain:

```json
{"observation": {}, "action_space": {}, "action_index": 0, "reward": 0.0, "next_observation": {}, "next_action_space": {}, "done": false}
```

The observation objects must use the schema produced by `game/unified_observation.py`; action spaces must use the schema from `game/action_space.py`. `action_index` must be true in the recorded action mask. Rewards and transitions must come from a simulator or labeled episode. The existing detection/state logs do not record which action was taken or its reward, so they are not DQN experience by themselves.

The v1 56-feature state summarizes elixir, four card slots, battlefield freshness, river position, per-side/per-lane troop counts, and mean friendly/enemy positions. It does not yet include tower HP or match outcome. Spell action 30-slot blocks remain masked by the existing action-space code because Fireball targeting is not implemented.

Live execution is intentionally not wired. Do not use a checkpoint for gameplay until action-to-screen mapping and reward readers are validated.
