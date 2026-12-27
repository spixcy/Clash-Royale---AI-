# Clash Royale DQN

A Windows research project that observes Clash Royale in BlueStacks, builds a
legal card-placement action set, and trains a DQN from live match rewards. The
live loop is experimental: run one match at a time and inspect its log before
using a checkpoint for more play.

## How it works

1. BlueStacks shows the game. The observer captures its window and sends frames
   to the Roboflow model through a local Docker Inference Server.
2. ADB reads the hand and elixir. The battlefield reader maps detections into
   arena positions.
3. The action-space builder marks recognized, affordable troop placements as
   legal. Unsupported spell targeting stays disabled; no-op remains available.
4. The DQN chooses a legal action, the controller taps the card and placement,
   and a fresh observation follows.
5. Tower HP changes and confirmed match results create rewards. Transitions,
   replay, and the real-game checkpoint are saved locally.

## Setup (Windows)

Install Python 3.10, Git, Docker Desktop, and BlueStacks. Sign in to Roboflow
and make sure the project/model `clash-royale-bhjq1/2` is available to your API
key. Keep BlueStacks visible and unminimized while observing.

From PowerShell in this repository:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install mss pillow inference-sdk inference-cli onnxruntime
python -m pip install -r requirements-tower-ocr.txt
```

Enter the Roboflow key without echoing it. The key stays in this PowerShell
session and is inherited by the observer subprocess:

```powershell
$secureKey = Read-Host "Roboflow API key" -AsSecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secureKey)
try { $env:ROBOFLOW_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr) }
finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr); Remove-Variable secureKey }
```

Start the local CPU inference server in that window and wait for Docker to
finish pulling the image:

```powershell
inference server start
inference server status
```

The server listens on `127.0.0.1:9001`. The observer defaults to this address
and model ID. Optional overrides are `ROBOFLOW_API_URL` and `CR_MODEL_ID`.

## Run one live match

Start a battle in BlueStacks, then run:

```powershell
python controller\run_dqn_match.py --execute --max-minutes 6
```

The agent plays the match; it does not press Battle or queue another match. It
stops when it detects the result, reaches the time limit, or you press
**Ctrl+C**. Live actions are enabled only with `--execute`.

## Check the run

The current runner writes:

- `output/live_action_transitions_validated.jsonl` — one JSON object per
  action/wait transition, including reward, OCR evidence, and terminal outcome.
- `models/dqn_real_game_validated.pt` — the resumable real-game DQN checkpoint.
- `output/live_latest.jpg` — latest annotated BlueStacks observer frame.

Quick transition summary in PowerShell:

```powershell
$r = Get-Content output\live_action_transitions_validated.jsonl |
  ForEach-Object { $_ | ConvertFrom-Json } |
  Where-Object { $_.source -eq "real_game_dqn" }
$r | Group-Object reward_status | Select-Object Name, Count
$r | Select-Object -Last 8 action_index, reward, reward_status, done, outcome, transition_type
```

Rewards are positive for enemy tower damage, negative for friendly tower
damage, and +10/−10/0 for a confirmed win/loss/draw. Hidden or unreadable HP
is not guessed. Upward HP OCR jumps are discarded because towers do not heal in
a match. The result panel must identify both a result and local outcome before
the terminal reward is applied.

## Current limits

The DQN has only 61 actions: four hand slots × 15 friendly placement zones,
plus no-op. Fireball and other spell targeting are not implemented. Card, HUD,
troop, and HP OCR can still be wrong; check transition evidence and the result
before treating training as useful. A few matches do not prove the policy has
learned a reliable strategy. Simulated training files/checkpoints are separate
and are not learned Clash Royale skill.

For the DQN details and simulated training commands, see
[`game/DQN_TRAINING.md`](game/DQN_TRAINING.md).
