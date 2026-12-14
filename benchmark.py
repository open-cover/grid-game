"""Vectorized JAX throughput benchmark (env-only and env + Conv-Attention policy).

Run on laptop CPU with small batch (default 16), or on a 4090 with e.g.:
    .venv/bin/python benchmark.py --batch-size 1024 --steps 200
"""

import argparse
import time
import jax
import jax.numpy as jnp

from config import PHASE_SETUP, N_AGENTS
from env import reset, step, valid_placement_mask
from policy import init_policy_params, sample_actions


def _random_actions(state, key):
    k_play, k_place = jax.random.split(key)
    play_acts = jax.random.randint(k_play, (N_AGENTS,), 0, 8, dtype=jnp.int32)
    mask = valid_placement_mask(state).reshape(-1)
    scores = jnp.where(mask, jax.random.uniform(k_place, mask.shape), -1.0)
    place_idx = jnp.argmax(scores).astype(jnp.int32)
    setup_acts = jnp.zeros((N_AGENTS,), dtype=jnp.int32).at[0].set(place_idx)
    return jnp.where(state.phase == PHASE_SETUP, setup_acts, play_acts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=50)
    args = parser.parse_args()

    B, T = args.batch_size, args.steps
    print(f"JAX devices: {jax.devices()}")
    print(f"Benchmarking batch_size={B}, steps={T} ({B * T:,} total env steps)...")

    key = jax.random.PRNGKey(0)
    k_reset, k_pol, k_run = jax.random.split(key, 3)

    reset_vmap = jax.jit(jax.vmap(reset))
    states = reset_vmap(jax.random.split(k_reset, B))
    jax.block_until_ready(states)

    # 1. Env + LOS only (random uniform actions)
    @jax.jit
    def rollout_env_only(init_states, run_key):
        def body(carry, _):
            st, k = carry
            k, k_act = jax.random.split(k)
            act_keys = jax.random.split(k_act, B)
            acts = jax.vmap(_random_actions)(st, act_keys)
            nxt = jax.vmap(step)(st, acts)
            return (nxt, k), None

        (final_st, _), _ = jax.lax.scan(body, (init_states, run_key), None, length=T)
        return final_st

    # Warmup / compile
    t0 = time.perf_counter()
    out = rollout_env_only(states, k_run)
    jax.block_until_ready(out)
    t_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = rollout_env_only(states, k_run)
    jax.block_until_ready(out)
    dt = time.perf_counter() - t0
    print(f"[Env + LOS only]     compile={t_compile:.2f}s | run={dt:.3f}s | {(B * T) / dt:,.0f} env-steps/sec")

    # 2. Env + LOS + Conv-Attention policy
    params = init_policy_params(k_pol)

    @jax.jit
    def rollout_with_policy(init_states, pol_params, run_key):
        def body(carry, _):
            st, k = carry
            k, k_act = jax.random.split(k)
            act_keys = jax.random.split(k_act, B)
            acts = jax.vmap(sample_actions, in_axes=(None, 0, 0))(pol_params, st, act_keys)
            nxt = jax.vmap(step)(st, acts)
            return (nxt, k), None

        (final_st, _), _ = jax.lax.scan(body, (init_states, run_key), None, length=T)
        return final_st

    t0 = time.perf_counter()
    out = rollout_with_policy(states, params, k_run)
    jax.block_until_ready(out)
    t_compile = time.perf_counter() - t0

    t0 = time.perf_counter()
    out = rollout_with_policy(states, params, k_run)
    jax.block_until_ready(out)
    dt = time.perf_counter() - t0
    print(f"[Env + LOS + Policy] compile={t_compile:.2f}s | run={dt:.3f}s | {(B * T) / dt:,.0f} env-steps/sec")


if __name__ == "__main__":
    main()
