"""Throughput profiler & 4090 sweep for the pure-JAX Ataraxos training harness.

Measures exact time split between:
  1. Rollout (vectorized env + actor inference)
  2. Learner (GAE + top-k advantage filter + 1-epoch minibatch PPO/KL/magnet + EMA)
  3. Fused full iteration (single JIT call with buffer donation)

Examples:
    # Single config profile on 4090:
    .venv/bin/python bench_train.py --size base --num-envs 2048 --rollout-steps 128 --minibatch 4096

    # 4090 throughput sweep across sizes & batch sizes:
    .venv/bin/python bench_train.py --sweep

    # Tiny CPU smoke check:
    .venv/bin/python bench_train.py --size tiny --num-envs 8 --rollout-steps 32 --minibatch 64 --iters 2
"""

import argparse
import time

import jax
import jax.numpy as jnp

from env import reset as env_reset
from policy import count_params, init_policy_params
from train import TrainConfig, TrainState, init_adam, make_train_fns, resolve_net_config


def profile_config(
    size: str,
    num_envs: int,
    rollout_steps: int,
    minibatch: int,
    bf16: str,
    adv_filt_rate: float,
    iters: int,
    split_profile: bool = True,
):
    cfg = TrainConfig(
        size=size,
        num_envs=num_envs,
        rollout_steps=rollout_steps,
        minibatch=minibatch,
        bf16=bf16,
        adv_filt_rate=adv_filt_rate,
    )
    net_cfg = resolve_net_config(cfg)
    train_step, rollout_fn, learn_fn, info = make_train_fns(cfg, net_cfg)

    key = jax.random.PRNGKey(0)
    k_pol, k_env, k_run = jax.random.split(key, 3)
    params = init_policy_params(k_pol, net_cfg)
    ema_params = jax.tree.map(jnp.copy, params)
    opt_state = init_adam(params)
    env_states = jax.jit(jax.vmap(env_reset, in_axes=(0, None)))(
        jax.random.split(k_env, num_envs), cfg.max_turns
    )
    jax.block_until_ready(env_states)

    n_params = count_params(params)

    roll_dt = 0.0
    learn_dt = 0.0
    if split_profile:
        # Warmup compile rollout & learn separately
        final_st, traj, last_vp_atk, last_vp_def, k_out = rollout_fn(params, env_states, k_run)
        jax.block_until_ready(last_vp_atk)
        p2, e2, o2, m2, _ = learn_fn(
            params, ema_params, opt_state, traj, last_vp_atk, last_vp_def,
            jnp.float32(0.0), k_out,
        )
        jax.block_until_ready(m2)

        t0 = time.perf_counter()
        for _ in range(iters):
            final_st, traj, last_vp_atk, last_vp_def, k_out = rollout_fn(params, final_st, k_out)
            jax.block_until_ready(last_vp_atk)
        roll_dt = (time.perf_counter() - t0) / iters

        t0 = time.perf_counter()
        for _ in range(iters):
            p2, e2, o2, m2, k_out = learn_fn(
                p2, e2, o2, traj, last_vp_atk, last_vp_def,
                jnp.float32(1.0), k_out,
            )
            jax.block_until_ready(m2)
        learn_dt = (time.perf_counter() - t0) / iters

    # Fused full iteration (with buffer donation)
    state = TrainState(
        params=params,
        ema_params=ema_params,
        opt_state=opt_state,
        env_states=env_states,
        rng_key=k_run,
        it=jnp.int32(0),
    )
    t_c0 = time.perf_counter()
    state, metrics = train_step(state, jnp.float32(0.0))
    jax.block_until_ready(metrics)
    t_compile = time.perf_counter() - t_c0

    t0 = time.perf_counter()
    for i in range(iters):
        state, metrics = train_step(state, jnp.float32(i + 1))
        jax.block_until_ready(metrics)
    fused_dt = (time.perf_counter() - t0) / iters

    sps = info["N"] / fused_dt
    roll_pct = 100.0 * roll_dt / max(roll_dt + learn_dt, 1e-9)
    learn_pct = 100.0 * learn_dt / max(roll_dt + learn_dt, 1e-9)
    print(
        f"size={size:5s} ({n_params/1e6:4.2f}M bf16={int(net_cfg.use_bf16)}) | "
        f"B={num_envs:4d} T={rollout_steps:3d} N={info['N']:7,d} K={info['K']:6,d} mb={minibatch:4d} | "
        f"compile={t_compile:5.1f}s | "
        f"fused={fused_dt*1000:6.1f}ms ({sps:9,.0f} env-steps/s) | "
        f"roll={roll_dt*1000:6.1f}ms ({roll_pct:4.1f}%) learn={learn_dt*1000:6.1f}ms ({learn_pct:4.1f}%)"
    )


def main():
    ap = argparse.ArgumentParser(description="Ataraxos JAX Throughput Profiler")
    ap.add_argument("--size", default="base")
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--rollout-steps", type=int, default=128)
    ap.add_argument("--minibatch", type=int, default=4096)
    ap.add_argument("--bf16", default="auto")
    ap.add_argument("--adv-filt-rate", type=float, default=0.75)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--no-split", action="store_true")
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    print(f"JAX {jax.__version__} | Devices: {jax.devices()}")
    if args.sweep:
        configs = [
            ("small", 1024, 128, 4096, "true"),
            ("small", 2048, 128, 4096, "true"),
            ("small", 4096, 128, 8192, "true"),
            ("base",  1024, 128, 4096, "true"),
            ("base",  2048, 128, 4096, "true"),
            ("base",  2048, 128, 8192, "true"),
            ("large", 1024, 128, 4096, "true"),
            ("large", 2048, 128, 4096, "true"),
        ]
        for sz, b, t, mb, bf16 in configs:
            try:
                profile_config(sz, b, t, mb, bf16, args.adv_filt_rate, args.iters, not args.no_split)
            except Exception as exc:
                print(f"FAILED size={sz} B={b} T={t} mb={mb}: {exc}")
    else:
        profile_config(
            args.size,
            args.num_envs,
            args.rollout_steps,
            args.minibatch,
            args.bf16,
            args.adv_filt_rate,
            args.iters,
            not args.no_split,
        )


if __name__ == "__main__":
    main()
