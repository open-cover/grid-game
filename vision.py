"""Branchless on-the-fly JAX raycast line-of-sight (no per-map precomputation).

Only the static ray geometry relative to (0, 0) is precomputed once at import time.
At runtime, LOS for any dynamic wall/glass layout is a vectorized gather + cumprod.
"""

import math
import numpy as np
import jax
import jax.numpy as jnp

from config import (
    GRID_SIZE,
    MAX_ATTACKERS,
    MAX_DEFENDERS,
    VISION_RADIUS,
    FOV_HALF_ANGLE_DEG,
    NUM_RAYS,
    TILE_OPAQUE,
    TILE_ONEWAY_N,
)


def _trace_dda_ray(dy: float, dx: float, radius: float) -> list[tuple[int, int]]:
    """Trace a 4-connected 2D grid DDA ray from cell center (0.5, 0.5).

    Every step crosses a single orthogonal cell boundary, so rays can never jump
    diagonally across a closed wall corner. If a ray hits an exact grid corner,
    both adjacent orthogonal cells are emitted first so either wall blocks it.
    """
    eps = 1e-9
    corner_eps = 1e-6
    y, x = 0, 0
    step_y = 1 if dy > eps else (-1 if dy < -eps else 0)
    step_x = 1 if dx > eps else (-1 if dx < -eps else 0)
    t_delta_y = abs(1.0 / dy) if step_y != 0 else math.inf
    t_delta_x = abs(1.0 / dx) if step_x != 0 else math.inf
    t_max_y = 0.5 * t_delta_y if step_y != 0 else math.inf
    t_max_x = 0.5 * t_delta_x if step_x != 0 else math.inf

    cells: list[tuple[int, int]] = []
    r_sq = radius * radius + 1e-6
    while min(t_max_x, t_max_y) <= radius + corner_eps:
        if abs(t_max_x - t_max_y) < corner_eps:
            # Exact corner crossing: include both orthogonal neighbors before the diagonal
            if (y * y + (x + step_x) * (x + step_x)) <= r_sq:
                cells.append((y, x + step_x))
            if ((y + step_y) * (y + step_y) + x * x) <= r_sq:
                cells.append((y + step_y, x))
            y += step_y
            x += step_x
            t_max_y += t_delta_y
            t_max_x += t_delta_x
        elif t_max_x < t_max_y:
            x += step_x
            t_max_x += t_delta_x
        else:
            y += step_y
            t_max_y += t_delta_y

        if (y * y + x * x) <= r_sq:
            cells.append((y, x))
        else:
            break
    return cells


def _build_ray_tables():
    """Precompute 2D DDA relative (dy, dx) offsets, valid masks, and unit ray dirs."""
    # Base angles in (y_down, x_right) screen coordinates:
    # N=(-1,0) -> -pi/2, E=(0,1) -> 0, S=(1,0) -> +pi/2, W=(0,-1) -> pi
    base_angles = [-math.pi / 2.0, 0.0, math.pi / 2.0, math.pi]
    half_rad = math.radians(FOV_HALF_ANGLE_DEG)
    rel_angles = np.linspace(-half_rad, half_rad, NUM_RAYS, dtype=np.float64)

    all_rays: list[list[list[tuple[int, int]]]] = []
    ray_dir_y = np.zeros((4, NUM_RAYS), dtype=np.float32)
    ray_dir_x = np.zeros((4, NUM_RAYS), dtype=np.float32)
    max_steps = 1

    for d, base in enumerate(base_angles):
        dir_rays: list[list[tuple[int, int]]] = []
        angles = base + rel_angles
        for r_idx, ang in enumerate(angles):
            sy = math.sin(float(ang))
            sx = math.cos(float(ang))
            ray_dir_y[d, r_idx] = sy
            ray_dir_x[d, r_idx] = sx
            cells = _trace_dda_ray(sy, sx, float(VISION_RADIUS))
            max_steps = max(max_steps, len(cells))
            dir_rays.append(cells)
        all_rays.append(dir_rays)

    ray_dy = np.zeros((4, NUM_RAYS, max_steps), dtype=np.int32)
    ray_dx = np.zeros((4, NUM_RAYS, max_steps), dtype=np.int32)
    ray_valid = np.zeros((4, NUM_RAYS, max_steps), dtype=np.bool_)

    for d in range(4):
        for r_idx, cells in enumerate(all_rays[d]):
            for s_idx, (cy, cx) in enumerate(cells):
                ray_dy[d, r_idx, s_idx] = cy
                ray_dx[d, r_idx, s_idx] = cx
                ray_valid[d, r_idx, s_idx] = True

    return (
        jnp.asarray(ray_dy),
        jnp.asarray(ray_dx),
        jnp.asarray(ray_valid),
        jnp.asarray(ray_dir_y),
        jnp.asarray(ray_dir_x),
    )


RAY_DY, RAY_DX, RAY_VALID, RAY_DIR_Y, RAY_DIR_X = _build_ray_tables()

# Normal vector (ny, nx) indexed by tile type (0..6).
# A ray passes through a 1-way glass tile iff dot(ray_dir, normal) > epsilon.
ONEWAY_NORMAL_Y = jnp.array([0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
ONEWAY_NORMAL_X = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0], dtype=jnp.float32)

# Direct left & right peripheral offsets indexed by facing (N=0, E=1, S=2, W=3)
_SIDE_DY = jnp.array([[0, 0], [-1, 1], [0, 0], [1, -1]], dtype=jnp.int32)
_SIDE_DX = jnp.array([[-1, 1], [0, 0], [1, -1], [0, 0]], dtype=jnp.int32)


def compute_agent_visibility(
    grid: jax.Array, pos: jax.Array, facing: jax.Array
) -> jax.Array:
    """Compute (H, W) boolean visibility mask for a single agent.

    Args:
        grid: (H, W) uint8 tile grid.
        pos: (2,) int32 [y, x].
        facing: scalar int32 in {0, 1, 2, 3}.

    Returns:
        (H, W) bool array of visible cells.
    """
    h, w = GRID_SIZE, GRID_SIZE
    y0, x0 = pos[0], pos[1]

    ys = y0 + RAY_DY[facing]  # (R, S)
    xs = x0 + RAY_DX[facing]  # (R, S)
    valid = RAY_VALID[facing]  # (R, S)
    in_bounds = valid & (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)

    ys_clip = jnp.clip(ys, 0, h - 1)
    xs_clip = jnp.clip(xs, 0, w - 1)
    tiles = grid[ys_clip, xs_clip]

    is_opaque = tiles == TILE_OPAQUE
    is_oneway = tiles >= TILE_ONEWAY_N

    ny = ONEWAY_NORMAL_Y[tiles]
    nx = ONEWAY_NORMAL_X[tiles]
    dot = RAY_DIR_Y[facing, :, None] * ny + RAY_DIR_X[facing, :, None] * nx
    # Grazing parallel rays (dot <= 0.05) are blocked to prevent sideways leaks.
    oneway_blocks = is_oneway & (dot <= 0.05)

    cell_blocks = (~in_bounds) | is_opaque | oneway_blocks

    # Agent sees up to AND including the first blocking tile along each ray.
    clear_through = jnp.cumprod(~cell_blocks, axis=-1).astype(jnp.bool_)
    step_vis = jnp.concatenate(
        [jnp.ones((NUM_RAYS, 1), dtype=jnp.bool_), clear_through[:, :-1]], axis=-1
    ) & in_bounds

    vis = jnp.zeros((h, w), dtype=jnp.bool_)
    vis = vis.at[ys_clip, xs_clip].max(step_vis)
    # Peripheral vision: agents also see the 2 cells directly left and right of their facing
    sy = y0 + _SIDE_DY[facing]
    sx = x0 + _SIDE_DX[facing]
    s_in = (sy >= 0) & (sy < h) & (sx >= 0) & (sx < w)
    vis = vis.at[jnp.clip(sy, 0, h - 1), jnp.clip(sx, 0, w - 1)].max(s_in)
    vis = vis.at[y0, x0].set(True)
    return vis


def compute_all_visibility(
    grid: jax.Array,
    pos: jax.Array,
    facing: jax.Array,
    alive: jax.Array | None = None,
) -> jax.Array:
    """Compute (N_AGENTS, H, W) boolean visibility masks for all agents.

    Living non-VIP defenders block Attacker line of sight just like opaque walls
    (Attackers can still see the defender's cell itself, but not behind them).
    """
    guard_pos = pos[MAX_ATTACKERS + 1 :]
    guard_alive = (
        alive[MAX_ATTACKERS + 1 :]
        if alive is not None
        else jnp.ones((MAX_DEFENDERS - 1,), dtype=jnp.bool_)
    )
    guard_occ = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    guard_occ = guard_occ.at[guard_pos[:, 0], guard_pos[:, 1]].max(guard_alive)
    atk_grid = jnp.where(guard_occ, jnp.uint8(TILE_OPAQUE), grid)

    atk_vis = jax.vmap(compute_agent_visibility, in_axes=(None, 0, 0))(
        atk_grid, pos[:MAX_ATTACKERS], facing[:MAX_ATTACKERS]
    )
    def_vis = jax.vmap(compute_agent_visibility, in_axes=(None, 0, 0))(
        grid, pos[MAX_ATTACKERS:], facing[MAX_ATTACKERS:]
    )
    vis = jnp.concatenate([atk_vis, def_vis], axis=0)
    if alive is not None:
        vis = vis & alive[:, None, None]
    return vis
