"""Pure-JAX 50x50 asymmetric grid environment skeleton.

Mechanics:
- Setup phase (PHASE_SETUP): Defenders place a fixed per-type budget of walls
  (opaque, 2-way glass, and 1-way glass) one cell per turn outside the 10x10
  attacker spawn and off occupied cells.
- Play phase (PHASE_PLAY): Alternating team turns where all dudes on active_team
  act simultaneously.
  - Actions per dude (0..7): 0..3 move N/E/S/W (keeps facing), 4..7 rotate to N/E/S/W.
  - Collisions: no overlapping dudes (moves into walls, bounds, occupied cells,
    or same-target conflicts stay put).
"""

from typing import NamedTuple
import jax
import jax.numpy as jnp

from config import (
    GRID_SIZE,
    SPAWN_SIZE,
    N_ATTACKERS,
    N_DEFENDERS,
    N_AGENTS,
    TEAM_ATTACK,
    TEAM_DEFEND,
    DIR_DY,
    DIR_DX,
    TILE_EMPTY,
    N_WALL_TYPES,
    PHASE_SETUP,
    PHASE_PLAY,
    WALL_BUDGET,
    DEFAULT_MAX_TURNS,
)
from vision import compute_all_visibility

_DIR_DY = jnp.array(DIR_DY, dtype=jnp.int32)
_DIR_DX = jnp.array(DIR_DX, dtype=jnp.int32)
_TEAM_IDS = jnp.array(
    [TEAM_ATTACK] * N_ATTACKERS + [TEAM_DEFEND] * N_DEFENDERS, dtype=jnp.int32
)

_YS = jnp.arange(GRID_SIZE)[:, None]
_XS = jnp.arange(GRID_SIZE)[None, :]
_IN_ATK_SPAWN = (_YS < SPAWN_SIZE) & (_XS < SPAWN_SIZE)  # (H, W) bool

# Maps wall variant index 0..5 (tiles 1..6) -> budget bucket 0..2:
# 0: opaque, 1: 2-way glass, 2: 1-way glass (N/E/S/W)
_WALL_BUDGET_BUCKET = jnp.array([0, 1, 2, 2, 2, 2], dtype=jnp.int32)
_DEFAULT_BUDGET = jnp.array(WALL_BUDGET, dtype=jnp.int32)


class EnvState(NamedTuple):
    grid: jax.Array         # (H, W) uint8
    pos: jax.Array          # (N_AGENTS, 2) int32 [y, x]
    facing: jax.Array       # (N_AGENTS,) int32 in 0..3
    team: jax.Array         # (N_AGENTS,) int32 in {0, 1}
    active_team: jax.Array  # () int32 in {0, 1}
    phase: jax.Array        # () int32 in {PHASE_SETUP, PHASE_PLAY}
    budget: jax.Array       # (3,) int32 remaining [opaque, glass_2way, oneway]
    turn: jax.Array         # () int32 total steps elapsed (setup + play)
    play_turn: jax.Array    # () int32 gameplay turns elapsed
    max_turns: jax.Array    # () int32 gameplay turn limit
    done: jax.Array         # () bool
    vis: jax.Array          # (N_AGENTS, H, W) bool


def valid_placement_mask(state: EnvState) -> jax.Array:
    """Return (H, W, N_WALL_TYPES) bool mask of legal wall placements."""
    occupied = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    occupied = occupied.at[state.pos[:, 0], state.pos[:, 1]].set(True)
    valid_cell = (state.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~occupied)
    valid_type = state.budget[_WALL_BUDGET_BUCKET] > 0  # (6,)
    return valid_cell[:, :, None] & valid_type[None, None, :]


def decode_placement(action_idx: jax.Array):
    """Decode flat placement index in 0..(H*W*N_WALL_TYPES - 1) -> (y, x, tile_type)."""
    variant = action_idx % N_WALL_TYPES
    cell_idx = action_idx // N_WALL_TYPES
    y = cell_idx // GRID_SIZE
    x = cell_idx % GRID_SIZE
    tile_type = (variant + 1).astype(jnp.uint8)
    return y, x, tile_type


def reset(
    key: jax.Array,
    max_turns: int = DEFAULT_MAX_TURNS,
    wall_budget=None,
) -> EnvState:
    """Reset environment with an empty grid, fresh spawns, and full defender wall budget."""
    k_atk, k_def, k_face = jax.random.split(key, 3)

    grid = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.uint8)

    # Spawn attackers on distinct cells inside [1:SPAWN_SIZE-1, 1:SPAWN_SIZE-1]
    inner = SPAWN_SIZE - 2
    atk_idx = jax.random.choice(k_atk, inner * inner, shape=(N_ATTACKERS,), replace=False)
    atk_pos = jnp.stack([1 + atk_idx // inner, 1 + atk_idx % inner], axis=-1).astype(
        jnp.int32
    )

    # Spawn defenders on distinct empty cells outside the 10x10 attacker spawn
    valid_def = ~_IN_ATK_SPAWN
    scores = jnp.where(
        valid_def, jax.random.uniform(k_def, (GRID_SIZE, GRID_SIZE)), -1.0
    )
    _, def_flat = jax.lax.top_k(scores.reshape(-1), N_DEFENDERS)
    def_pos = jnp.stack([def_flat // GRID_SIZE, def_flat % GRID_SIZE], axis=-1).astype(
        jnp.int32
    )

    pos = jnp.concatenate([atk_pos, def_pos], axis=0)
    facing = jax.random.randint(k_face, (N_AGENTS,), 0, 4, dtype=jnp.int32)
    vis = compute_all_visibility(grid, pos, facing)

    budget = (
        _DEFAULT_BUDGET
        if wall_budget is None
        else jnp.asarray(wall_budget, dtype=jnp.int32)
    )
    has_setup = jnp.sum(budget) > 0
    phase = jnp.where(has_setup, jnp.int32(PHASE_SETUP), jnp.int32(PHASE_PLAY))
    active_team = jnp.where(has_setup, jnp.int32(TEAM_DEFEND), jnp.int32(TEAM_ATTACK))

    return EnvState(
        grid=grid,
        pos=pos,
        facing=facing,
        team=_TEAM_IDS,
        active_team=active_team,
        phase=phase,
        budget=budget,
        turn=jnp.int32(0),
        play_turn=jnp.int32(0),
        max_turns=jnp.int32(max_turns),
        done=jnp.bool_(False),
        vis=vis,
    )


def step(state: EnvState, actions: jax.Array) -> EnvState:
    """Advance one turn (either a defender wall placement during setup or a team turn in play).

    Args:
        state: Current EnvState.
        actions: (N_AGENTS,) int32.
            - During PHASE_SETUP: actions[0] is the flat placement index in
              0..(GRID_SIZE * GRID_SIZE * N_WALL_TYPES - 1).
            - During PHASE_PLAY: actions are in 0..7; only active_team's actions apply.

    Returns:
        Next EnvState.
    """
    # --- Setup phase transition ---
    place_idx = actions[0]
    py, px, tile_type = decode_placement(place_idx)
    py_c = jnp.clip(py, 0, GRID_SIZE - 1)
    px_c = jnp.clip(px, 0, GRID_SIZE - 1)
    variant = jnp.clip(place_idx % N_WALL_TYPES, 0, N_WALL_TYPES - 1)
    bucket = _WALL_BUDGET_BUCKET[variant]

    mask = valid_placement_mask(state)
    in_range = (place_idx >= 0) & (place_idx < GRID_SIZE * GRID_SIZE * N_WALL_TYPES)
    can_place = in_range & mask[py_c, px_c, variant]

    setup_grid = jnp.where(can_place, state.grid.at[py_c, px_c].set(tile_type), state.grid)
    setup_budget = jnp.where(can_place, state.budget.at[bucket].add(-1), state.budget)
    setup_finished = jnp.sum(setup_budget) <= 0
    setup_next_phase = jnp.where(
        setup_finished, jnp.int32(PHASE_PLAY), jnp.int32(PHASE_SETUP)
    )
    setup_next_team = jnp.where(
        setup_finished, jnp.int32(TEAM_ATTACK), jnp.int32(TEAM_DEFEND)
    )

    # --- Play phase transition ---
    is_active = state.team == state.active_team
    is_move = is_active & (actions < 4)
    is_rot = is_active & (actions >= 4)

    play_new_facing = jnp.where(is_rot, actions - 4, state.facing)

    move_dir = jnp.where(is_move, actions, 0)
    dy = jnp.where(is_move, _DIR_DY[move_dir], 0)
    dx = jnp.where(is_move, _DIR_DX[move_dir], 0)

    cand_y = state.pos[:, 0] + dy
    cand_x = state.pos[:, 1] + dx

    in_bounds = (
        (cand_y >= 0) & (cand_y < GRID_SIZE) & (cand_x >= 0) & (cand_x < GRID_SIZE)
    )
    tile_ok = (
        state.grid[
            jnp.clip(cand_y, 0, GRID_SIZE - 1), jnp.clip(cand_x, 0, GRID_SIZE - 1)
        ]
        == TILE_EMPTY
    )
    wants_move = is_move & in_bounds & tile_ok

    # Candidate position before agent-agent collision resolution
    cand_pos = jnp.where(
        wants_move[:, None], jnp.stack([cand_y, cand_x], axis=-1), state.pos
    )

    # Reject moves into any currently occupied cell (other than self)
    eye = jnp.eye(N_AGENTS, dtype=jnp.bool_)
    hits_existing = jnp.any(
        (cand_pos[:, None, 0] == state.pos[None, :, 0])
        & (cand_pos[:, None, 1] == state.pos[None, :, 1])
        & (~eye),
        axis=1,
    )

    # Reject moves where 2+ agents target the same cell
    same_target = jnp.any(
        (cand_pos[:, None, 0] == cand_pos[None, :, 0])
        & (cand_pos[:, None, 1] == cand_pos[None, :, 1])
        & (~eye),
        axis=1,
    )

    can_move = wants_move & (~hits_existing) & (~same_target)
    play_new_pos = jnp.where(can_move[:, None], cand_pos, state.pos)
    play_next_turn = state.play_turn + 1
    play_next_done = play_next_turn >= state.max_turns

    # --- Select active phase branch ---
    is_setup = state.phase == PHASE_SETUP
    next_grid = jnp.where(is_setup, setup_grid, state.grid)
    next_pos = jnp.where(is_setup, state.pos, play_new_pos)
    next_facing = jnp.where(is_setup, state.facing, play_new_facing)
    next_active_team = jnp.where(is_setup, setup_next_team, 1 - state.active_team)
    next_phase = jnp.where(is_setup, setup_next_phase, state.phase)
    next_budget = jnp.where(is_setup, setup_budget, state.budget)
    next_turn = state.turn + 1
    next_play_turn = jnp.where(is_setup, state.play_turn, play_next_turn)
    next_done = jnp.where(is_setup, jnp.bool_(False), play_next_done)
    next_vis = compute_all_visibility(next_grid, next_pos, next_facing)

    # If episode is already done, keep state frozen (branchless for JAX vmap)
    already_done = state.done
    return EnvState(
        grid=jnp.where(already_done, state.grid, next_grid),
        pos=jnp.where(already_done, state.pos, next_pos),
        facing=jnp.where(already_done, state.facing, next_facing),
        team=state.team,
        active_team=jnp.where(already_done, state.active_team, next_active_team),
        phase=jnp.where(already_done, state.phase, next_phase),
        budget=jnp.where(already_done, state.budget, next_budget),
        turn=jnp.where(already_done, state.turn, next_turn),
        play_turn=jnp.where(already_done, state.play_turn, next_play_turn),
        max_turns=state.max_turns,
        done=already_done | next_done,
        vis=jnp.where(already_done, state.vis, next_vis),
    )
