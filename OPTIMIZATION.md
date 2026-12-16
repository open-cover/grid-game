# OPTIMIZATION.md — High-Throughput JAX Ataraxos Harness Context

Context document for continuing performance engineering and RL training on the 30×30 asymmetric VIP grid game (`~/grid`), targeting maximum throughput on an **RTX 4090 (24 GB VRAM)**.

---

## 1. Environment & References
- **Stack:** Pure JAX (`jax 0.12.1`, no Flax/Optax). Local dev machine is CPU-only; training & profiling run on an RTX 4090 box (`jax[cuda12]`).
- **Algorithm:** **Ataraxos** (arXiv 2511.07312) — near-on-policy 1-epoch clipped PPO + reverse KL to data policy + annealed reverse KL to magnet policy + terminal-only win/loss rewards + separate `td_lambda`/`gae_lambda` + advantage filtering + EMA.
- **Local reference material (outside repo):**
  - Paper & notes: `~/oak/docs/ataraxos-context.md`, `~/oak/common/docs/ataraxos.pdf`
  - PyTorch reference trainer: `~/birch/python/rl/train.py`, `~/birch/python/rl/buffer.py`
- **Game mechanics & caveats:** see `PLAN.md` and `config.py`.

---

## 2. Current Implementation Map

| File | Role | Key Optimizations Already In Place |
|---|---|---|
| `env.py` | 4-phase pure-JAX env (`PLACE_VIP`, `WALLS`, `SPAWN_DEF`, `PLAY`) | 32-bit row-packed `uint32` flood-fill in `_maybe_compute_reachable` (30× fewer elements under `vmap`); `top_k` attacker spawn; zero-dead-turn `auto_reset_step`. |
| `policy.py` | Patch-Transformer policy + value net & exact 4-phase log-prob/KL | `CompactObs` (~7.2 KB/step vs 61 KB float32 spatial obs, **8.5× less VRAM**); native batched `forward_batch`; `bfloat16` compute + `float32` master weights/heads; stacked Transformer blocks via `jax.lax.scan`; RMSNorm; fused `jax.nn.dot_product_attention` (SDPA); `NET_SIZES` (`tiny`, `small`, `base`, `large`); learned `[VAL]` token + Bernoulli win-logit `value_head`; `is_defend` context feature; exact Plackett-Luce (`PHASE_WALLS`), masked categorical (`PLACE_VIP`/`SPAWN_DEF`), and active-agent factorized (`PHASE_PLAY`) log-prob/KL/magnet. |
| `train.py` | Pure-JAX Ataraxos trainer | Single fused `@jax.jit(donate_argnums=(0,))` iteration (`train_step`); exact alternating-team zero-sum `TD(λ)` & `GAE(λ)`; static-shape `jax.lax.top_k` advantage filtering (`adv_filt_rate=0.75` → **4× less learner compute**); `π_data` recomputed via `stop_gradient` on only the kept 25% (zero 3600-dim logit buffer); global-norm clipped AdamW (`0.267`); power-law LR & magnet schedules; EMA weights; portable dict checkpoints (`ckpt*.pkl`); `log.jsonl`. |
| `bench_train.py` | Throughput profiler & 4090 sweep | Profiles separate `rollout_fn`, `learn_fn`, and fused `train_step` with `--sweep` across sizes/batch sizes. |
| `server.py` | Ant-farm web dashboard | Supports `--checkpoint ckpt*.pkl --weights ema|params` to spectate trained agents. |

### Network Presets (`policy.py:NET_SIZES`)
- `tiny`: `D=32, H=4, L=1, mlp=2x, bf16=False` (~0.03M params — CPU smoke tests)
- `small`: `D=128, H=4, L=3, mlp=4x, bf16=True` (~0.9M params)
- `base`: `D=192, H=6, L=4, mlp=4x, bf16=True` (~2.4M params)
- `large`: `D=256, H=8, L=6, mlp=4x, bf16=True` (~5.8M params)

---

## 3. Commands for the RTX 4090

```bash
# 1. Profile rollout vs learner split & sweep batch/net sizes:
.venv/bin/python bench_train.py --sweep

# Single config profile:
.venv/bin/python bench_train.py --size base --num-envs 2048 --rollout-steps 128 --minibatch 4096

# 2. Launch training (default: N=262,144 -> K=65,536 kept, 16 minibatches of 4096):
.venv/bin/python train.py --run runs/exp1 --size base --num-envs 2048 --rollout-steps 128 --minibatch 4096

# Resume from checkpoint:
.venv/bin/python train.py --run runs/exp1 --resume runs/exp1/ckpt100.pkl --size base --num-envs 2048 --rollout-steps 128 --minibatch 4096

# 3. Spectate checkpoint in dashboard:
.venv/bin/python server.py --checkpoint runs/exp1/ckpt100.pkl --weights ema
```

### CPU Sanity Check (fast, <15s)
```bash
.venv/bin/python train.py --run runs/_smoke --size tiny --num-envs 4 --rollout-steps 64 --minibatch 32 --iters 2
```

---

## 4. Highest-Leverage Next Optimizations (Profile First!)

Run `bench_train.py --sweep` on the 4090 first to see the exact `roll%` vs `learn%` split, then attack whichever dominates:

### A. If **Learner** Dominates (`learn% > 50%`)
1. **Eliminate wasted head & KL work across phases (`policy.py:forward_batch`, `eval_action_single`):**
   - Currently every transition computes **all 3 policy heads** (`action_head` 4×9, `wall_head` 30×30×5 = 4500, `spawn_head` 30×30×4 = 3600) AND **all 3 phase KL/log-softmax branches** (including 4×900 Plackett-Luce softmaxes and a 3600-way spawn softmax), even though ~75–85% of steps are `PHASE_PLAY`.
   - **Fix:** Partition or sort kept transitions by phase (or split into `play` vs `setup` minibatches) so `PHASE_PLAY` minibatches NEVER run `wall_head`, `spawn_head`, 900-way Plackett-Luce, or 3600-way spawn softmax/KL! That eliminates >90% of head/softmax FLOPs and memory traffic.
2. **Test `π_data` recomputation cost vs caching:**
   - Currently `learn_fn` runs an extra `stop_gradient(forward_batch(params_data, ...))` on the `K` kept transitions (~25–30% of learner time). On `PHASE_PLAY`, `old_logp` is only `4×9 = 36` `bf16` values (72 bytes/step!), so caching play logits directly in `RolloutBatch` and only recomputing `params_data` for setup steps (or comparing both) is an easy win.
3. **Token count alignment & SDPA kernel selection:**
   - Current sequence length is `42` (`36 + 4 + 1 + 1`), `head_dim = 32` (`small`/`base`/`large`). Check XLA HLO / profiler to verify cuDNN FlashAttention is firing for `jax.nn.dot_product_attention`, and test whether padding to `48` or `64` tokens improves Tensor Core utilization.
4. **Activation checkpointing (`jax.remat`) for `large` / bigger `minibatch`:**
   - Wrap `block_fn` in `jax.checkpoint` if `large` + `minibatch >= 4096` approaches 24 GB VRAM.
5. **XLA GPU flags & persistent compilation cache:**
   - Enable `JAX_COMPILATION_CACHE_DIR=/tmp/jax_cache` so restarts skip recompilation.
   - Benchmark `XLA_FLAGS="--xla_gpu_enable_latency_hiding_scheduler=true --xla_gpu_triton_gemm_any=true"`.

### B. If **Rollout** Dominates (`roll% > 50%`)
1. **Same wasted head/sampling work in `sample_from_logits`:**
   - Every env on every step runs `wall_head` (900 Gumbel + `top_k` + 4×900 Plackett-Luce `log_softmax`) and `spawn_head` (3600 `log_softmax` + `categorical`).
   - Also, `sample_from_logits` computes `pl_step` (4×900 `log_softmax`) and `spawn_logp_all` (3600 `log_softmax`) ONLY to record `old_logp`! Since `learn_fn` already recomputes `params_data` on the `K` kept transitions, `old_logp` can be taken directly from `eval_action_single(ref, ref, ...)` in the learner — removing ALL `log_softmax` calls from rollout!
2. **Double obs conversion during rollout:**
   - `rollout_fn` calls `extract_compact_obs(st)` and then `forward_batch` immediately calls `build_obs_tensors_from_compact(obs_t)`. Returning `(compact_obs, spatial, entities, context)` directly from `st` avoids redundant `at[].max` scatters and `one_hot`s.
3. **`auto_reset_step` computes full `reset()` (including `compute_all_visibility`) on EVERY env every step:**
   - Only ~0.4% of envs actually terminate on a given step (`done=True`), yet `jax.vmap(auto_reset_step)` runs `env.reset()` + `compute_all_visibility()` on all `B` envs every step.
   - **Fix:** `reset()` starts in `PHASE_PLACE_VIP` with an empty grid where visibility isn't even used until `PHASE_PLAY` (61 turns later!) — skipping `compute_all_visibility` in `reset()` (initializing `vis` to zeros) immediately eliminates half the raycasting work!
   - Similarly, in `env.step()`, `compute_all_visibility` is unused during setup (`next_phase != PHASE_PLAY`); gating or simplifying setup steps saves raycast bandwidth.
4. **Multi-step / lower-overhead RNG:**
   - Splitting `B` keys twice per step (`act_keys`, `rst_keys`) is cheap, but `jax.random.PRNGKey` (Threefry) vs `jax.random.key(..., impl='rbg')` (hardware-friendly RBG PRNG on GPU) can be noticeably faster for Gumbel noise on `(B, 900)`!

---

## 5. RL / Ataraxos Diagnostics to Watch
In `log.jsonl`, monitor:
- **`forfeit_rate`**: early in training, random wall placement may seal off the VIP (`PHASE_WALLS` forfeit). Watch that Defense learns to avoid forfeits quickly; if `gae_lambda=0.5` attenuates signal over 57 wall turns before `V` warms up, try `gae_lambda=0.8–0.95` or `td_lambda=0.95`.
- **`ent_play`, `ent_walls`, `ent_spawn`**: watch for premature entropy collapse (tune `temperature_coef`, `temperature_decay`, `temperature_floor`).
- **`kl_data` & `clip_frac`**: should be small and non-zero (`kl_data ~ 0.005–0.03`, `clip_frac ~ 0.02–0.15`). If `kl_data ≈ 0`, LR is too low or `minibatch` is too large relative to `K` (too few gradient steps per iteration).
- **`value_ev`**: explained variance of the value head; should climb steadily above 0.
- **`kept_frac`**: should sit at `1 - adv_filt_rate` (0.25) once value/advantages warm up.
- **Gameplay exploits**: watch dashboard replays (`server.py --checkpoint ...`) for the degenerate strategies listed in `PLAN.md` (snake-maze stall, spawn-choke, zombie breach, VIP kiting).
