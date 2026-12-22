# DQN training notes

`dqn_agent.py` implements a PyTorch DQN for the current unified-observation and 61-action-mask interfaces. It has epsilon-greedy selection, replay, a target network, masked Bellman targets, gradient clipping, and resumable checkpoints. It never sends game input.

Generate clearly labeled toy transitions seeded from the current unified observation:

```cmd
python game\generate_simulated_transitions.py --episodes 50 --steps 12
```

This lane-combat toy exists only to exercise the data and DQN pipeline. It is not a faithful Clash Royale simulator and does not teach a policy that is ready for live matches. To let the DQN itself choose toy actions with epsilon-greedy and train online within the simulator, run:

```cmd
python game\train_dqn_simulated.py --episodes 100 --steps 12
```

To fit a fixed transition file offline instead, run:

```cmd
python game\train_dqn.py --data output\dqn_transitions_simulated.jsonl --epochs 10 --checkpoint models\dqn_checkpoint.pt
```

Use `--resume` to restore the online/target networks, optimizer, epsilon counter, and replay buffer.

Each JSONL transition must contain:

```json
{"observation": {}, "action_space": {}, "action_index": 0, "reward": 0.0, "next_observation": {}, "next_action_space": {}, "done": false}
```

The observation objects must use the schema produced by `game/unified_observation.py`; action spaces must use the schema from `game/action_space.py`. `action_index` must be true in the recorded action mask. Rewards and transitions must come from a simulator or labeled episode. The existing detection/state logs do not record which action was taken or its reward, so they are not DQN experience by themselves.

The v2 58-feature state summarizes elixir, four card slots, battlefield freshness, river position, two tower-health features, per-side/per-lane troop counts, and mean friendly/enemy positions. Real observations do not contain tower HP, so those features default to full health; only the toy simulator updates them. Spell action blocks remain masked because Fireball targeting is not implemented.

## One-match real-game validation

`controller/run_dqn_match.py` connects fresh observations, tower HP and result
signals, the legal action mask, epsilon-greedy selection, replay updates, reward
logging, and a checkpoint tagged `training_source=real_game`. It writes to
`output/live_action_transitions_validated.jsonl` and
`models/dqn_real_game_validated.pt`, keeping the earlier zero-reward run
separate. If the result screen appears during a no-op wait, it assigns the
terminal outcome to the last action and records a terminal transition. It stops
if reward OCR is unavailable instead of silently training on missing signals.
It assumes a
battle is already open and never queues one. It stops on a confirmed result,
Ctrl+C, or the time cap. Start a single match and run:

```cmd
python controller\run_dqn_match.py --execute --max-minutes 6
```

The one-match default uses batch size 1 so each real reward can update the
network. Review `output\live_action_transitions_validated.jsonl` for `source=real_game_dqn`,
`reward_status`, HP components, and terminal outcome before increasing play.
Earlier `one_shot_live_test` rows have no tower/result observations and cannot
be retroactively assigned verified rewards. The HP reward is conservative:
only numeric readings seen both before and after are compared; hidden or
unreadable values contribute zero. Impossible HP increases are recorded under
`ignored_hp_increases` and do not earn reward because towers do not heal during
a match. Match result adds +10 for win, -10 for loss,
and 0 for draw. The saved model starts from random weights unless a real-game
checkpoint already exists, so the first match is data collection and online
learning, not evidence of competent play.
