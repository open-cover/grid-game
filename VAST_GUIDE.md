# Vast.ai Training Guide (`grid-game`)

Copy-paste guide for running `grid-game` training on a Vast.ai Jupyter web terminal, keeping runs alive across disconnects, auto-syncing checkpoints to Hugging Face, keeping disk usage low, checking game outcome stats, and tweaking reward/LR schedules.

---

## 1. First-Time Setup on a Fresh Vast Box

Open the **Terminal** in Jupyter and run:

```bash
# 1. Install tmux (keeps runs alive if your browser/Wi-Fi disconnects)
apt-get update && apt-get install -y tmux

# 2. Clone the repo
git clone https://github.com/open-cover/grid-game.git
cd grid-game

# 3. Install JAX (CUDA 12), numpy, and the Hugging Face CLI
pip install -U "jax[cuda12]" numpy huggingface_hub
curl -LsSf https://hf.co/cli/install.sh | bash -s
export PATH="$HOME/.local/bin:$PATH"

# 4. Verify JAX sees your GPU
python3 -c "import jax; print(jax.devices())"
```

### Log in to Hugging Face
Get a **Write** token from https://huggingface.co/settings/tokens, then run:

```bash
hf auth login
hf auth whoami
```

---

## 2. Keeping Runs Alive (`tmux` Cheat Sheet)

**Never** run `train.py` directly in the raw Jupyter terminal—if your tab closes or your connection drops, the process dies. Always run inside `tmux`.

| Action | Command / Keys |
|---|---|
| Start a new session named `train` | `tmux new -s train` |
| Detach (leave it running in background) | Press `Ctrl+b`, release, then press `d` |
| Reattach after reconnecting | `tmux attach -t train` |
| List running sessions | `tmux ls` |
| Scroll up to read old output | `Ctrl+b` then `[` (arrow keys / PgUp; `q` to exit) |
| Kill a session completely | `tmux kill-session -t train` |

---

## 3. Starting, Stopping, and Resuming Training

### Start a new training run
```bash
tmux new -s train
cd ~/grid-game   # or wherever you cloned it
mkdir -p runs/exp1

python3 train.py \
  --run runs/exp1 \
  --size base \
  --num-envs 2048 \
  --save-every 50 \
  --iters 10000 \
  2>&1 | tee -a runs/exp1/stdout.log
```

Press `Ctrl+b` then `d` to detach and leave it running.

### Stop a run cleanly
1. Reattach: `tmux attach -t train`
2. Press `Ctrl+c`.

### Resume from the latest checkpoint
```bash
tmux attach -t train
LATEST=$(ls -v runs/exp1/ckpt*.pkl | tail -n 1)
echo "Resuming from: $LATEST"

python3 train.py \
  --run runs/exp1 \
  --resume "$LATEST" \
  --size base \
  --num-envs 2048 \
  --save-every 50 \
  --iters 10000 \
  2>&1 | tee -a runs/exp1/stdout.log
```

### Resume from a checkpoint downloaded from Hugging Face
If you spin up a brand new Vast box and want to continue an old run:
```bash
hf download YOUR_USER/YOUR_REPO --include "runs/exp1/*" --local-dir .
LATEST=$(ls -v runs/exp1/ckpt*.pkl | tail -n 1)
python3 train.py --run runs/exp1 --resume "$LATEST" --iters 10000
```

---

## 4. Auto-Sync Weights to Hugging Face & Clean Local Disk

Open a **second** `tmux` session so syncing runs alongside training without blocking it:

```bash
tmux new -s sync
cd ~/grid-game
```

Replace `YOUR_USER/YOUR_REPO` and `runs/exp1`, then paste and run:

```bash
REPO="YOUR_USER/YOUR_REPO"
RUN_DIR="runs/exp1"
KEEP_LOCAL=2   # Keep only the 2 newest ckpt*.pkl files on Vast disk

while true; do
  # 1. Upload checkpoints, config.json, and log.jsonl to HF (creates private repo if needed)
  hf upload "$REPO" "$RUN_DIR" "$RUN_DIR" --repo-type model --private \
    --exclude "*.tmp"

  # 2. Delete older local checkpoints so the Vast disk never fills up
  ls -v "$RUN_DIR"/ckpt*.pkl 2>/dev/null | head -n -"$KEEP_LOCAL" | xargs -r rm -f

  echo "[$(date)] Synced $RUN_DIR -> $REPO | Disk free: $(df -h . | awk 'NR==2{print $4}')"
  sleep 300   # Sync every 5 minutes
done
```

Detach with `Ctrl+b` then `d`.

- To check sync status later: `tmux attach -t sync`
- To stop syncing: `tmux kill-session -t sync`

---

## 5. Checking Game Outcome Percentages & Basic Stats

`train.py` writes one JSON record per iteration to `runs/<name>/log.jsonl` containing:
- `atk_win_rate`, `vip_kill_rate`, `forfeit_rate`
- `def_win_rate`, `timeout_rate`, `atk_elim_rate`
- `mean_play_turns`, `explored_frac`, `kills_per_game`, `episodes`, `decisions`

### Print the last 15 iterations as a clean table
```bash
python3 -c '
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print(f"{\"it\":>6} {\"dec(M)\":>7} | {\"atk%\":>5} {\"vip%\":>5} {\"forf%\":>5} | {\"def%\":>5} {\"to%\":>5} {\"elim%\":>5} | {\"turns\":>5} {\"expl%\":>5} {\"kills\":>5}")
print("-" * 78)
for r in rows[-15:]:
    print(f"{r[\"it\"]:6d} {r[\"decisions\"]/1e6:7.1f} | "
          f"{r[\"atk_win_rate\"]*100:5.1f} {r[\"vip_kill_rate\"]*100:5.1f} {r[\"forfeit_rate\"]*100:5.1f} | "
          f"{r[\"def_win_rate\"]*100:5.1f} {r[\"timeout_rate\"]*100:5.1f} {r[\"atk_elim_rate\"]*100:5.1f} | "
          f"{r[\"mean_play_turns\"]:5.1f} {r[\"explored_frac\"]*100:5.1f} {r[\"kills_per_game\"]:5.2f}")
' runs/exp1/log.jsonl
```

### Print average outcome percentages over the last 50 iterations
```bash
python3 -c '
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()][-50:]
avg = lambda k: sum(r[k] for r in rows) / len(rows)
print(f"Last {len(rows)} iters (up to it {rows[-1][\"it\"]}, {rows[-1][\"decisions\"]/1e6:.1f}M decisions):")
print(f"  Attack win:  {avg(\"atk_win_rate\")*100:5.1f}%  (VIP kill: {avg(\"vip_kill_rate\")*100:5.1f}%, Def forfeit: {avg(\"forfeit_rate\")*100:5.1f}%)")
print(f"  Defense win: {avg(\"def_win_rate\")*100:5.1f}%  (Timeout:  {avg(\"timeout_rate\")*100:5.1f}%, Atk elim:    {avg(\"atk_elim_rate\")*100:5.1f}%)")
print(f"  Mean turns:  {avg(\"mean_play_turns\"):5.1f}  | Explored: {avg(\"explored_frac\")*100:5.1f}% | Kills/game: {avg(\"kills_per_game\"):4.2f}")
' runs/exp1/log.jsonl
```

---

## 6. Tweaking Aux Reward Decay & Schedules

Every field in `TrainConfig` (`train.py`) is exposed as a CLI flag (replace `_` with `-`).

### Auxiliary Shaping Rewards & Decay
All aux reward coefficients default to `0.0` (off). When enabled, each weight decays hyperbolically with total decisions $d$:

$$\text{weight}(d) = \text{coef} \times \frac{1}{1 + d / \text{aux\_half\_decisions}}$$

- At $d = 0$: weight is $100\%$ of `coef`
- At $d = \text{aux\_half\_decisions}$: weight is $50\%$ of `coef`
- At $d = 3 \times \text{aux\_half\_decisions}$: weight is $25\%$ of `coef`
- Set `--aux-half-decisions 0` to **disable decay** (constant aux weight forever)

| Flag | Default | What it shapes |
|---|---|---|
| `--aux-explore-coef` | `0.0` | Attackers exploring new map cells |
| `--aux-kill-coef` | `0.0` | Killing an enemy unit |
| `--aux-death-coef` | `0.0` | Penalty when a teammate dies |
| `--aux-spawn-coef` | `0.0` | Attackers leaving the spawn box |
| `--aux-def-spot-coef` | `0.0` | Defenders spotting attackers |
| `--aux-tabs-inv-coef` | `0.0` | TABS inverse-count shaping |
| `--aux-tabs-ent-coef` | `0.0` | TABS entropy shaping |
| `--aux-half-decisions` | `1.5e9` | Decisions until aux weight drops to 50% (`0` = no decay) |

#### Example A: Light exploration + kill shaping that decays fairly fast (halves at 200M decisions)
```bash
python3 train.py \
  --run runs/exp_aux_fast \
  --aux-explore-coef 0.1 \
  --aux-kill-coef 0.05 \
  --aux-death-coef 0.02 \
  --aux-half-decisions 2e8
```

#### Example B: Constant shaping (no decay) for early debugging
```bash
python3 train.py \
  --run runs/exp_aux_const \
  --aux-explore-coef 0.1 \
  --aux-spawn-coef 0.05 \
  --aux-half-decisions 0
```

---

### Learning Rate & Temperature Schedules
Both use a power-law schedule:

$$\text{val} = \text{clip}\!\left(\frac{\text{coef}}{(\text{step} + 1)^{\text{decay}}},\ \text{floor},\ \text{ceil}\right), \quad \text{step} = \frac{\text{decisions}}{\text{schedule\_decisions}}$$

| Flag | Default | Meaning |
|---|---|---|
| `--lr-ceil` | `3e-4` | Max (starting) learning rate |
| `--lr-floor` | `5e-6` | Minimum learning rate |
| `--lr-decay` | `1.1` | Power-law exponent (higher = faster decay) |
| `--lr-coef` | `0.5` | Numerator scale |
| `--temperature-ceil` | `0.1` | Max (starting) KL/magnet temperature |
| `--temperature-floor` | `0.005` | Minimum temperature |
| `--temperature-decay` | `0.3` | Power-law exponent |
| `--temperature-coef` | `0.05` | Numerator scale |
| `--schedule-decisions` | `5e6` | Decisions per schedule step (larger = slower decay; `0` = use iter count) |

#### Example C: Slower LR decay & lower peak LR
```bash
python3 train.py \
  --run runs/exp_slow_lr \
  --lr-ceil 1.5e-4 \
  --lr-floor 1e-5 \
  --lr-decay 0.8 \
  --schedule-decisions 2e7
```

#### Example D: Variable team sizes + timer speed bonus
```bash
python3 train.py \
  --run runs/exp_mixed_teams \
  --min-attackers 1 \
  --min-defenders 1 \
  --timer-bonus 0.1 \
  --aux-explore-coef 0.05 \
  --aux-half-decisions 5e8
```
