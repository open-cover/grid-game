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
    VISION_RADIUS,
    FOV_HALF_ANGLE_DEG,
    NUM_RAYS,
    RAY_STEP_SIZE,
    TILE_OPAQUE,
    TILE_ONEWAY_N,
)


def _build_ray_tables():
    """Precompute relative (dy, dx) cell offsets and unit ray directions for N/E/S/W."""
    # Base angles in (y_down, x_right) screen coordinates:
    # N=(-1,0) -> -pi/2, E=(0,1) -> 0, S=(1,0) -> +pi/2, W=(0,-1) -> pi
    base_angles = [-math.pi / 2.0, 0.0, math.pi / 2.0, math.pi]
    half_rad = math.radians(FOV_HALF_ANGLE_DEG)
    rel_angles = np.linspace(-half_rad, half_rad, NUM_RAYS, dtype=np.float32)

    num_steps = int(round(VISION_RADIUS / RAY_STEP_SIZE))
    radii = (np.arange(1, num_steps + 1, dtype=np.float32)) * RAY_STEP_SIZE

    ray_dy = np.zeros((4, NUM_RAYS, num_steps), dtype=np.int32)
    ray_dx = np.zeros((4, NUM_RAYS, num_steps), dtype=np.int32)
    ray_dir_y = np.zeros((4, NUM_RAYS), dtype=np.float32)
    ray_dir_x = np.zeros((4, NUM_RAYS), dtype=np.float32)

    for d, base in enumerate(base_angles):
        angles = base + rel_angles
        sy = np.sin(angles)
        sx = np.cos(angles)
        ray_dir_y[d] = sy
        ray_dir_x[d] = sx
        ray_dy[d] = np.rint(sy[:, None] * radii[None, :]).astype(np.int32)
        ray_dx[d] = np.rint(sx[:, None] * radii[None, :]).astype(np.int32)

    return (
        jnp.asarray(ray_dy),
        jnp.asarray(ray_dx),
        jnp.asarray(ray_dir_y),
        jnp.asarray(ray_dir_x),
    )


RAY_DY, RAY_DX, RAY_DIR_Y, RAY_DIR_X = _build_ray_tables()

# Normal vector (ny, nx) indexed by tile type (0..6).
# A ray passes through a 1-way glass tile iff dot(ray_dir, normal) > epsilon.
ONEWAY_NORMAL_Y = jnp.array([0.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
ONEWAY_NORMAL_X = jnp.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0], dtype=jnp.float32)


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
    in_bounds = (ys >= 0) & (ys < h) & (xs >= 0) & (xs < w)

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
    vis = vis.at[y0, x0].set(True)
    return vis


def compute_all_visibility(
    grid: jax.Array,
    pos: jax.Array,
    facing: jax.Array,
    alive: jax.Array | None = None,
) -> jax.Array:
    """Compute (N_AGENTS, H, W) boolean visibility masks for all agents."""
    vis = jax.vmap(compute_agent_visibility, in_axes=(None, 0, 0))(grid, pos, facing)
    if alive is not None:
        vis = vis & alive[:, None, None]
    return vis
