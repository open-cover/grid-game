"""Vectorized JAX throughput benchmark (env-only and env + Conv-Attention policy).

Run on laptop CPU with small batch (default 16), or on a 4090 with e.g.:
    .venv/bin/python benchmark.py --batch-size 1024 --steps 200
"""

import argparse
import time
import jax
import jax.numpy as jnp

from config import (
    N_AGENTS,
    N_ACTIONS,
    N_WALL_TYPES,
    PHASE_PLACE_VIP,
    PHASE_WALLS,
    PHASE_SPAWN_DEF,
    WALLS_PER_SETUP_TURN,
)
from env import (
    reset,
    step,
    active_wall_bucket,
    valid_vip_spawn_mask,
    valid_wall_cell_mask,
    valid_defender_spawn_mask,
)
from policy import init_policy_params, sample_actions


def _random_actions(state, key):
    k_play, k_wall, k_dir, k_spawn, k_sface = jax.random.split(key, 5)
    zeros = jnp.zeros((N_AGENTS,), dtype=jnp.int32)

    play_acts = jax.random.randint(k_play, (N_AGENTS,), 0, N_ACTIONS, dtype=jnp.int32)

    # Random valid wall batch
    w_mask = valid_wall_cell_mask(state).reshape(-1)
    w_scores = jnp.where(w_mask, jax.random.uniform(k_wall, w_mask.shape), -1.0)
    _, top_cells = jax.lax.top_k(w_scores, WALLS_PER_SETUP_TURN)
    rand_dirs = jax.random.randint(k_dir, (WALLS_PER_SETUP_TURN,), 0, 4, dtype=jnp.int32)
    bucket = active_wall_bucket(state.budget)
    variants = jnp.where(
        bucket == 0,
        jnp.zeros((WALLS_PER_SETUP_TURN,), dtype=jnp.int32),
        jnp.where(
            bucket == 1,
            jnp.ones((WALLS_PER_SETUP_TURN,), dtype=jnp.int32),
            2 + rand_dirs,
        ),
    )
    wall_acts = zeros.at[:WALLS_PER_SETUP_TURN].set(
        top_cells.astype(jnp.int32) * N_WALL_TYPES + variants
    )

    # Random valid VIP or defender spawn
    is_place_vip = state.phase == PHASE_PLACE_VIP
    s_mask = jnp.where(
        is_place_vip, valid_vip_spawn_mask(state), valid_defender_spawn_mask(state)
    ).reshape(-1)
    s_scores = jnp.where(s_mask, jax.random.uniform(k_spawn, s_mask.shape), -1.0)
    s_cell = jnp.argmax(s_scores).astype(jnp.int32)
    s_face = jax.random.randint(k_sface, (), 0, 4, dtype=jnp.int32)
    spawn_acts = zeros.at[0].set(s_cell * 4 + s_face)

    return jnp.where(
        state.phase == PHASE_WALLS,
        wall_acts,
        jnp.where(is_place_vip | (state.phase == PHASE_SPAWN_DEF), spawn_acts, play_acts),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--steps", type=int, default=80)
    args = parser.parse_args()

    B, T = args.batch_size, args.steps
    print(f"JAX devices: {jax.devices()}")
    print(f"Benchmarking batch_size={B}, steps={T} ({B * T:,} total env steps)...")

    key = jax.random.PRNGKey(0)
    k_reset, k_pol, k_run = jax.random.split(key, 3)

    reset_vmap = jax.jit(jax.vmap(reset))
    states = reset_vmap(jax.random.split(k_reset, B))
    jax.block_until_ready(states)

    # 1. Env + LOS only (random valid actions across all 3 phases)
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
