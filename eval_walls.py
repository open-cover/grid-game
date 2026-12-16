"""Zero-GPU-overhead wall architecture & order evaluator for saved checkpoints.

Rolls out setup phases (PLACE_VIP -> WALLS -> SPAWN_DEF) on CPU for a random baseline
and all ckpt*.pkl files in a run directory, measuring how structured/wall-y Defense's
forts are compared to random wall scatter.

Example (on 4090 box without touching GPU):
    JAX_PLATFORMS=cpu /venv/main/bin/python eval_walls.py --run runs/exp4 --episodes 32
"""

import argparse
from collections import deque
import glob
import os
import pickle
import re
import time

import jax
import jax.numpy as jnp
import numpy as np

from config import (
    GRID_SIZE,
    MOVE_DX,
    MOVE_DY,
    PHASE_PLAY,
    SPAWN_SIZE,
    TILE_EMPTY,
    TOTAL_SETUP_TURNS,
    VIP_INDEX,
)
from env import reset as env_reset, step as env_step
from policy import (
    NET_SIZES,
    NetConfig,
    extract_compact_obs,
    forward_batch,
    init_policy_params,
    sample_from_logits,
)


def _bfs_spawn_to_vip(grid: np.ndarray, vip_y: int, vip_x: int) -> int:
    """Exact 8-way shortest path from attacker spawn (0,0) to (vip_y, vip_x).

    Matches env.py diagonal corner-blocking: diagonal step (dy, dx) is blocked if
    both orthogonal side-sharing tiles (y+dy, x) and (y, x+dx) are walls.
    Returns -1 if unreachable.
    """
    H, W = grid.shape
    dist = np.full((H, W), -1, dtype=np.int32)
    q = deque()
    # Seed from inner attacker spawn [1:SPAWN_SIZE-1, 1:SPAWN_SIZE-1] or (0,0)
    dist[0, 0] = 0
    q.append((0, 0))
    while q:
        y, x = q.popleft()
        if y == vip_y and x == vip_x:
            return int(dist[y, x])
        d_next = dist[y, x] + 1
        for dy, dx in zip(MOVE_DY, MOVE_DX):
            ny, nx = y + dy, x + dx
            if not (0 <= ny < H and 0 <= nx < W):
                continue
            if dist[ny, nx] != -1 or grid[ny, nx] != TILE_EMPTY:
                continue
            if dy != 0 and dx != 0:
                if grid[y + dy, x] != TILE_EMPTY and grid[y, x + dx] != TILE_EMPTY:
                    continue
            dist[ny, nx] = d_next
            q.append((ny, nx))
    return -1


def _wall_components(wall_mask: np.ndarray) -> tuple[int, int]:
    """Return (n_wall_components, largest_wall_component) using 4-connectivity."""
    H, W = wall_mask.shape
    visited = np.zeros_like(wall_mask, dtype=bool)
    n_comp = 0
    largest = 0
    for sy in range(H):
        for sx in range(W):
            if not wall_mask[sy, sx] or visited[sy, sx]:
                continue
            n_comp += 1
            size = 0
            q = deque([(sy, sx)])
            visited[sy, sx] = True
            while q:
                y, x = q.popleft()
                size += 1
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < H and 0 <= nx < W and wall_mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        q.append((ny, nx))
            if size > largest:
                largest = size
    return n_comp, largest


def analyze_setup_batch(grids: np.ndarray, reachables: np.ndarray, vip_pos: np.ndarray, dones: np.ndarray) -> dict:
    """Compute wall architecture / order metrics across a batch of finished setups."""
    B = grids.shape[0]
    bfs_dists = []
    detours = []
    avg_nbrs = []
    n_comps = []
    largest_comps = []
    collinears = []
    vip_from_spawn = []
    wall_to_vip = []
    unreach_fracs = []
    forfeits = 0

    for i in range(B):
        if dones[i]:
            forfeits += 1
            continue
        g = grids[i]
        wall = g != TILE_EMPTY
        vy, vx = int(vip_pos[i, 0]), int(vip_pos[i, 1])
        direct = max(1, max(vy, vx))  # Chebyshev dist from (0, 0)
        vip_from_spawn.append(float(direct))

        bfs = _bfs_spawn_to_vip(g, vy, vx)
        if bfs > 0:
            bfs_dists.append(float(bfs))
            detours.append(float(bfs) / float(direct))

        # 4-connected wall neighbor count & straightness (N+S or E+W)
        up = np.pad(wall[:-1, :], ((1, 0), (0, 0)))
        dn = np.pad(wall[1:, :], ((0, 1), (0, 0)))
        lt = np.pad(wall[:, :-1], ((0, 0), (1, 0)))
        rt = np.pad(wall[:, 1:], ((0, 0), (0, 1)))
        nbr_cnt = (up.astype(np.int32) + dn + lt + rt)[wall]
        avg_nbrs.append(float(np.mean(nbr_cnt)) if nbr_cnt.size else 0.0)
        straight = ((up & dn) | (lt & rt))[wall]
        collinears.append(float(np.mean(straight)) if straight.size else 0.0)

        nc, lc = _wall_components(wall)
        n_comps.append(float(nc))
        largest_comps.append(float(lc))

        wy, wx = np.nonzero(wall)
        if wy.size:
            d_vip = np.sqrt((wy - vy) ** 2 + (wx - vx) ** 2)
            wall_to_vip.append(float(np.mean(d_vip)))

        empty = ~wall
        if np.any(empty):
            unreach_fracs.append(float(np.mean(~reachables[i][empty])))

    def _m(xs):
        return float(np.mean(xs)) if xs else float("nan")

    return {
        "forfeit_pct": 100.0 * forfeits / max(1, B),
        "vip_dist": _m(vip_from_spawn),
        "bfs_dist": _m(bfs_dists),
        "detour": _m(detours),
        "nbrs4": _m(avg_nbrs),
        "n_comp": _m(n_comps),
        "max_comp": _m(largest_comps),
        "straight_pct": 100.0 * _m(collinears),
        "wall_to_vip": _m(wall_to_vip),
        "unreach_pct": 100.0 * _m(unreach_fracs),
    }


def make_setup_rollout(net_cfg: NetConfig, n_envs: int):
    @jax.jit
    def _run(params, key):
        k_env, k_run = jax.random.split(key)
        st = jax.vmap(env_reset)(jax.random.split(k_env, n_envs))

        def step_fn(carry, _):
            s, k = carry
            k, k_act = jax.random.split(k)
            obs = jax.vmap(extract_compact_obs)(s)
            play_l, wall_r, spawn_r, _ = forward_batch(params, obs, net_cfg)
            acts, _ = jax.vmap(sample_from_logits)(
                play_l, wall_r, spawn_r, obs, jax.random.split(k_act, n_envs)
            )
            nxt = jax.vmap(env_step)(s, acts)
            return (nxt, k), None

        (final_st, _), _ = jax.lax.scan(step_fn, (st, k_run), None, length=TOTAL_SETUP_TURNS)
        return final_st.grid, final_st.reachable, final_st.pos[:, VIP_INDEX, :], final_st.done

    return _run


def _ckpt_num(p: str) -> int:
    m = re.search(r"ckpt(\d+)\.pkl$", os.path.basename(p))
    return int(m.group(1)) if m else -1


def main():
    ap = argparse.ArgumentParser(description="Evaluate wall architecture order across checkpoints")
    ap.add_argument("--run", required=True, help="Run directory containing ckpt*.pkl")
    ap.add_argument("--episodes", type=int, default=32, help="Setup rollouts per checkpoint")
    ap.add_argument("--weights", default="ema", choices=["ema", "params"])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    ckpts = sorted(glob.glob(os.path.join(args.run, "ckpt*.pkl")), key=_ckpt_num)
    if not ckpts:
        print(f"No checkpoints found in {args.run}")
        return

    with open(ckpts[0], "rb") as f:
        ck0 = pickle.load(f)
    nc = dict(ck0["net_config"])
    nc["use_bf16"] = nc.get("use_bf16", False) and (jax.default_backend() == "gpu")
    net_cfg = NetConfig(**nc)

    run_setup = make_setup_rollout(net_cfg, args.episodes)
    key = jax.random.PRNGKey(args.seed)

    print(f"Evaluating {args.episodes} setups/ckpt on {jax.devices()} ({args.run}, weights={args.weights})")
    print(
        f"{'ckpt':10s} | {'forf%':5s} | {'vip_d':5s} | {'bfs_d':5s} | {'detour':6s} | "
        f"{'nbrs4':5s} | {'n_cmp':5s} | {'max_c':5s} | {'strt%':5s} | {'w2vip':5s} | {'unrch%':6s}"
    )
    print("-" * 92)

    # Random baseline
    rand_params = init_policy_params(jax.random.PRNGKey(999), net_cfg)
    t0 = time.perf_counter()
    g, r, vp, d = run_setup(rand_params, key)
    m = analyze_setup_batch(np.asarray(g), np.asarray(r), np.asarray(vp), np.asarray(d))
    print(
        f"{'random':10s} | {m['forfeit_pct']:5.1f} | {m['vip_dist']:5.1f} | {m['bfs_dist']:5.1f} | "
        f"{m['detour']:6.2f} | {m['nbrs4']:5.2f} | {m['n_comp']:5.1f} | {m['max_comp']:5.1f} | "
        f"{m['straight_pct']:5.1f} | {m['wall_to_vip']:5.1f} | {m['unreach_pct']:6.2f}"
    )

    for path in ckpts:
        with open(path, "rb") as f:
            ck = pickle.load(f)
        key_name = "ema_params" if (args.weights == "ema" and "ema_params" in ck) else "params"
        params = jax.device_put(ck[key_name])
        g, r, vp, d = run_setup(params, key)
        m = analyze_setup_batch(np.asarray(g), np.asarray(r), np.asarray(vp), np.asarray(d))
        label = os.path.basename(path).replace(".pkl", "")
        print(
            f"{label:10s} | {m['forfeit_pct']:5.1f} | {m['vip_dist']:5.1f} | {m['bfs_dist']:5.1f} | "
            f"{m['detour']:6.2f} | {m['nbrs4']:5.2f} | {m['n_comp']:5.1f} | {m['max_comp']:5.1f} | "
            f"{m['straight_pct']:5.1f} | {m['wall_to_vip']:5.1f} | {m['unreach_pct']:6.2f}"
        )


if __name__ == "__main__":
    main()
