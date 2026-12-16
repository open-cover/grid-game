"""Pure-JAX 30x30 asymmetric VIP grid environment.

Phases:
0. PHASE_PLACE_VIP: Attack places Defense's VIP (cell + facing) outside the
   attacker spawn + VIP_SPAWN_MIN_DIST buffer zone so Defense has room to build.
1. PHASE_WALLS: Defense places fixed per-type wall budgets in batches of
   WALLS_PER_SETUP_TURN (opaque -> 2-way glass -> 1-way glass) around the VIP.
   Once walls finish, a single flood-fill from attacker spawn computes all
   reachable cells. If the VIP is unreachable or fewer than (N_DEFENDERS - 1)
   reachable cells exist for guards, Defense forfeits immediately.
2. PHASE_SPAWN_DEF: Defense places its remaining guards (N_DEFENDERS - 1)
   with chosen cell and facing on reachable cells outside attacker spawn.
3. PHASE_PLAY: Alternating team turns (Attack -> Defense -> ...):
   - 0..7: move N/E/S/W/NE/SE/SW/NW (keeps facing; diagonal blocked if both side-sharing tiles are walls)
   - 8..11: rotate to face N/E/S/W
   - 12: fire along facing ray (range FIRE_RANGE, blocked by any wall/glass, and
     optionally by living teammates when ALLIES_BLOCK_FIRE is True):
     - Non-VIPs (both Attackers and Guards): lethal to VIP from any angle;
       lethal to non-VIP enemies only when not facing the shooter.
     - Firing applies team-specific recovery stun / cooldown and reveals the
       shooter's cell on the opposing team's heatmap if a surviving enemy is
       within GUNSHOT_HEAR_RADIUS (L2, ignoring walls).
     - VIP: unarmed (no-op).
   - Attack wins by eliminating the VIP; Defense wins if VIP survives max_turns
     or all Attackers are eliminated.
"""

from typing import NamedTuple
import jax
import jax.numpy as jnp

from config import (
    GRID_SIZE,
    SPAWN_SIZE,
    VIP_SPAWN_MIN_DIST,
    N_ATTACKERS,
    N_DEFENDERS,
    N_AGENTS,
    TEAM_ATTACK,
    TEAM_DEFEND,
    VIP_INDEX,
    DIR_DY,
    DIR_DX,
    N_MOVE_DIRS,
    MOVE_DY,
    MOVE_DX,
    ACTION_ROT_START,
    ACTION_FIRE,
    FIRE_RANGE,
    ALLIES_BLOCK_FIRE,
    ATK_FIRE_STUN,
    DEF_FIRE_STUN,
    ATK_FIRE_COOLDOWN,
    DEF_FIRE_COOLDOWN,
    GUNSHOT_HEAR_RADIUS,
    HEATMAP_DECAY,
    VIS_RECENCY_DECAY,
    TILE_EMPTY,
    N_WALL_TYPES,
    PHASE_PLACE_VIP,
    PHASE_WALLS,
    PHASE_SPAWN_DEF,
    PHASE_PLAY,
    WINNER_NONE,
    WINNER_ATTACK,
    WINNER_DEFEND,
    WALLS_PER_SETUP_TURN,
    WALL_BUDGET,
    FLOOD_FILL_STEPS,
    DEFAULT_MAX_TURNS,
)
from vision import compute_all_visibility

_DIR_DY = jnp.array(DIR_DY, dtype=jnp.int32)
_DIR_DX = jnp.array(DIR_DX, dtype=jnp.int32)
_MOVE_DY = jnp.array(MOVE_DY, dtype=jnp.int32)
_MOVE_DX = jnp.array(MOVE_DX, dtype=jnp.int32)
_TEAM_IDS = jnp.array(
    [TEAM_ATTACK] * N_ATTACKERS + [TEAM_DEFEND] * N_DEFENDERS, dtype=jnp.int32
)
_IS_VIP = jnp.arange(N_AGENTS, dtype=jnp.int32) == VIP_INDEX

_YS = jnp.arange(GRID_SIZE)[:, None]
_XS = jnp.arange(GRID_SIZE)[None, :]
_IN_ATK_SPAWN = (_YS < SPAWN_SIZE) & (_XS < SPAWN_SIZE)  # (H, W) bool
_IN_VIP_FORBIDDEN = (_YS < SPAWN_SIZE + VIP_SPAWN_MIN_DIST) & (
    _XS < SPAWN_SIZE + VIP_SPAWN_MIN_DIST
)  # (H, W) bool

# Maps wall variant index 0..5 (tiles 1..6) -> budget bucket 0..2
_WALL_BUDGET_BUCKET = jnp.array([0, 1, 2, 2, 2, 2], dtype=jnp.int32)
_DEFAULT_BUDGET = jnp.array(WALL_BUDGET, dtype=jnp.int32)
_FIRE_STEPS = jnp.arange(1, FIRE_RANGE + 1, dtype=jnp.int32)


class EnvState(NamedTuple):
    grid: jax.Array            # (H, W) uint8
    reachable: jax.Array       # (H, W) bool (valid after PHASE_WALLS completes)
    atk_explored: jax.Array    # (H, W) bool cumulative terrain explored by Attack
    atk_vis_recency: jax.Array # (H, W) float32 decaying Attack vision freshness (1.0=now)
    def_vis_recency: jax.Array # (H, W) float32 decaying Defense vision freshness (1.0=now)
    atk_vip_possible: jax.Array # (H, W) bool sound VIP possibility mask from Attack's info only
    atk_enemy_heat: jax.Array  # (H, W) float32 decaying last-seen non-VIP Guard map for Attack
    atk_vip_heat: jax.Array    # (H, W) float32 decaying last-seen VIP map for Attack
    def_enemy_heat: jax.Array  # (H, W) float32 decaying last-seen Attack map for Defense
    pos: jax.Array             # (N_AGENTS, 2) int32 [y, x]
    facing: jax.Array          # (N_AGENTS,) int32 in 0..3
    alive: jax.Array           # (N_AGENTS,) bool
    stun: jax.Array            # (N_AGENTS,) int32 remaining recovery/lockout turns
    fire_cd: jax.Array         # (N_AGENTS,) int32 remaining fire cooldown turns
    team: jax.Array         # (N_AGENTS,) int32 in {0, 1}
    active_team: jax.Array  # () int32 in {0, 1}
    phase: jax.Array        # () int32 in {PHASE_WALLS, PHASE_SPAWN_DEF, PHASE_PLAY}
    budget: jax.Array       # (3,) int32 remaining [opaque, glass_2way, oneway]
    def_placed: jax.Array   # () int32 count of defenders placed so far (0..N_DEFENDERS)
    turn: jax.Array         # () int32 total steps elapsed
    play_turn: jax.Array    # () int32 gameplay turns elapsed
    max_turns: jax.Array    # () int32 gameplay turn limit
    winner: jax.Array       # () int32 in {WINNER_NONE, WINNER_ATTACK, WINNER_DEFEND}
    done: jax.Array         # () bool
    vis: jax.Array          # (N_AGENTS, H, W) bool


def active_wall_bucket(budget: jax.Array) -> jax.Array:
    """Return active wall budget bucket: 0 (opaque) -> 1 (2-way) -> 2 (1-way)."""
    return jnp.where(
        budget[0] > 0,
        jnp.int32(0),
        jnp.where(budget[1] > 0, jnp.int32(1), jnp.int32(2)),
    )


def valid_vip_spawn_mask(state: EnvState) -> jax.Array:
    """Return (H, W) bool mask of legal cells for Attack to place the VIP."""
    return (state.grid == TILE_EMPTY) & (~_IN_VIP_FORBIDDEN)


def valid_wall_cell_mask(state: EnvState) -> jax.Array:
    """Return (H, W) bool mask of legal cells for wall placement (excludes spawn & VIP)."""
    vip_cell = (
        (_YS == state.pos[VIP_INDEX, 0])
        & (_XS == state.pos[VIP_INDEX, 1])
        & state.alive[VIP_INDEX]
    )
    return (state.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~vip_cell)


def valid_defender_spawn_mask(state: EnvState) -> jax.Array:
    """Return (H, W) bool mask of legal reachable cells for placing a defender."""
    occupied = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    # Only already-alive agents occupy cells (defenders start alive=False until placed)
    occupied = occupied.at[state.pos[:, 0], state.pos[:, 1]].max(state.alive)
    return state.reachable & (state.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~occupied)


def decode_placement(action_idx: jax.Array):
    """Decode flat wall placement index -> (y, x, tile_type, variant)."""
    variant = action_idx % N_WALL_TYPES
    cell_idx = action_idx // N_WALL_TYPES
    y = cell_idx // GRID_SIZE
    x = cell_idx % GRID_SIZE
    tile_type = (variant + 1).astype(jnp.uint8)
    return y, x, tile_type, variant


def decode_spawn(action_idx: jax.Array):
    """Decode flat defender spawn index (cell * 4 + facing) -> (y, x, facing)."""
    facing = action_idx % 4
    cell_idx = action_idx // 4
    y = cell_idx // GRID_SIZE
    x = cell_idx % GRID_SIZE
    return y, x, facing


_BIT_WEIGHTS = jnp.uint32(1) << jnp.arange(GRID_SIZE, dtype=jnp.uint32)
_IN_ATK_SPAWN_BITS = jnp.sum(
    _IN_ATK_SPAWN.astype(jnp.uint32) * _BIT_WEIGHTS[None, :], axis=1
)


def _dilate_one_step(mask: jax.Array, passable: jax.Array) -> jax.Array:
    """Expand a (H, W) bool mask by 1 legal player move (4 cardinal + non-corner-squeezing diagonal)."""
    if GRID_SIZE <= 32:
        pass_bits = jnp.sum(passable.astype(jnp.uint32) * _BIT_WEIGHTS[None, :], axis=1)
        r = jnp.sum(mask.astype(jnp.uint32) * _BIT_WEIGHTS[None, :], axis=1) & pass_bits
        zero_row = jnp.zeros((1,), dtype=jnp.uint32)
        h = (r | (r << jnp.uint32(1)) | (r >> jnp.uint32(1))) & pass_bits
        v = (
            r
            | jnp.concatenate([r[1:], zero_row])
            | jnp.concatenate([zero_row, r[:-1]])
        ) & pass_bits
        h_up = jnp.concatenate([h[1:], zero_row])
        h_dn = jnp.concatenate([zero_row, h[:-1]])
        nxt = (h | h_up | h_dn | v | (v << jnp.uint32(1)) | (v >> jnp.uint32(1))) & pass_bits
        return (nxt[:, None] & _BIT_WEIGHTS[None, :]) != 0

    r = mask & passable
    h = (
        r
        | jnp.pad(r[:, 1:], ((0, 0), (0, 1)))
        | jnp.pad(r[:, :-1], ((0, 0), (1, 0)))
    ) & passable
    v = (
        r
        | jnp.pad(r[1:, :], ((0, 1), (0, 0)))
        | jnp.pad(r[:-1, :], ((1, 0), (0, 0)))
    ) & passable
    return (
        h
        | jnp.pad(h[1:, :], ((0, 1), (0, 0)))
        | jnp.pad(h[:-1, :], ((1, 0), (0, 0)))
        | v
        | jnp.pad(v[:, 1:], ((0, 0), (0, 1)))
        | jnp.pad(v[:, :-1], ((0, 0), (1, 0)))
    ) & passable


def _maybe_compute_reachable(
    grid: jax.Array, prev_reachable: jax.Array, should_run: jax.Array
) -> jax.Array:
    """Run exact player-movement flood-fill from attacker spawn iff should_run is True.

    Each iteration expands by 1 legal player move (4 cardinal + 4 diagonal, where a
    diagonal step is legal iff at least one of the two side-sharing orthogonal tiles
    is passable — never squeezing through a checkerboard corner).
    Uses 32-bit row bitpacking when GRID_SIZE <= 32 (30x fewer elements than bool grid,
    critical for GPU throughput under vmap).
    """
    passable = grid == TILE_EMPTY
    if GRID_SIZE <= 32:
        pass_bits = jnp.sum(passable.astype(jnp.uint32) * _BIT_WEIGHTS[None, :], axis=1)
        init_bits = jnp.where(should_run, _IN_ATK_SPAWN_BITS & pass_bits, jnp.zeros((GRID_SIZE,), dtype=jnp.uint32))
        zero_row = jnp.zeros((1,), dtype=jnp.uint32)

        def cond(carry):
            _, changed, step_i = carry
            return changed & (step_i < FLOOD_FILL_STEPS)

        def body(carry):
            r, _, step_i = carry
            # 1-step passable horizontal and vertical expansions
            h = (r | (r << jnp.uint32(1)) | (r >> jnp.uint32(1))) & pass_bits
            v = (
                r
                | jnp.concatenate([r[1:], zero_row])
                | jnp.concatenate([zero_row, r[:-1]])
            ) & pass_bits
            # Combine: cardinal + legal diagonals (vertical from h, horizontal from v)
            h_up = jnp.concatenate([h[1:], zero_row])
            h_dn = jnp.concatenate([zero_row, h[:-1]])
            nxt = (h | h_up | h_dn | v | (v << jnp.uint32(1)) | (v >> jnp.uint32(1))) & pass_bits
            return nxt, jnp.any(nxt != r), step_i + 1

        reached_bits, _, _ = jax.lax.while_loop(
            cond, body, (init_bits, should_run, jnp.int32(0))
        )
        reached = (reached_bits[:, None] & _BIT_WEIGHTS[None, :]) != 0
        return jnp.where(should_run, reached, prev_reachable)

    init_reached = jnp.where(should_run, _IN_ATK_SPAWN & passable, prev_reachable)

    def cond(carry):
        _, changed, step_i = carry
        return changed & (step_i < FLOOD_FILL_STEPS)

    def body(carry):
        r, _, step_i = carry
        h = (
            r
            | jnp.pad(r[:, 1:], ((0, 0), (0, 1)))
            | jnp.pad(r[:, :-1], ((0, 0), (1, 0)))
        ) & passable
        v = (
            r
            | jnp.pad(r[1:, :], ((0, 1), (0, 0)))
            | jnp.pad(r[:-1, :], ((1, 0), (0, 0)))
        ) & passable
        nxt = (
            h
            | jnp.pad(h[1:, :], ((0, 1), (0, 0)))
            | jnp.pad(h[:-1, :], ((1, 0), (0, 0)))
            | v
            | jnp.pad(v[:, 1:], ((0, 0), (0, 1)))
            | jnp.pad(v[:, :-1], ((0, 0), (1, 0)))
        ) & passable
        return nxt, jnp.any(nxt != r), step_i + 1

    reached, _, _ = jax.lax.while_loop(
        cond, body, (init_reached, should_run, jnp.int32(0))
    )
    return reached


def reset(
    key: jax.Array,
    max_turns: int = DEFAULT_MAX_TURNS,
    wall_budget=None,
) -> EnvState:
    """Reset environment with empty grid, attacker spawns, and full defender setup."""
    k_atk, k_face = jax.random.split(key, 2)

    grid = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.uint8)

    # Spawn attackers on distinct cells inside [1:SPAWN_SIZE-1, 1:SPAWN_SIZE-1]
    inner = SPAWN_SIZE - 2
    _, atk_idx = jax.lax.top_k(jax.random.uniform(k_atk, (inner * inner,)), N_ATTACKERS)
    atk_pos = jnp.stack([1 + atk_idx // inner, 1 + atk_idx % inner], axis=-1).astype(
        jnp.int32
    )
    # Defenders start unplaced (alive=False) until PHASE_SPAWN_DEF
    def_pos = jnp.zeros((N_DEFENDERS, 2), dtype=jnp.int32)
    pos = jnp.concatenate([atk_pos, def_pos], axis=0)

    facing = jax.random.randint(k_face, (N_AGENTS,), 0, 4, dtype=jnp.int32)
    alive = jnp.array([True] * N_ATTACKERS + [False] * N_DEFENDERS, dtype=jnp.bool_)
    stun = jnp.zeros((N_AGENTS,), dtype=jnp.int32)
    fire_cd = jnp.zeros((N_AGENTS,), dtype=jnp.int32)

    budget = (
        _DEFAULT_BUDGET
        if wall_budget is None
        else jnp.asarray(wall_budget, dtype=jnp.int32)
    )
    phase = jnp.int32(PHASE_PLACE_VIP)
    # If zero walls, whole grid is already reachable after VIP placement
    reachable = jnp.ones((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)

    # Visibility is unused during setup phases (computed on transition into PHASE_PLAY).
    # Skipping compute_all_visibility here cuts auto_reset_step raycasting in half.
    vis = jnp.zeros((N_AGENTS, GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    zero_bool = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    zero_heat = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)

    return EnvState(
        grid=grid,
        reachable=reachable,
        atk_explored=zero_bool,
        atk_vis_recency=zero_heat,
        def_vis_recency=zero_heat,
        atk_vip_possible=zero_bool,
        atk_enemy_heat=zero_heat,
        atk_vip_heat=zero_heat,
        def_enemy_heat=zero_heat,
        pos=pos,
        facing=facing,
        alive=alive,
        stun=stun,
        fire_cd=fire_cd,
        team=_TEAM_IDS,
        active_team=jnp.int32(TEAM_ATTACK),
        phase=phase,
        budget=budget,
        def_placed=jnp.int32(0),
        turn=jnp.int32(0),
        play_turn=jnp.int32(0),
        max_turns=jnp.int32(max_turns),
        winner=jnp.int32(WINNER_NONE),
        done=jnp.bool_(False),
        vis=vis,
    )


def _apply_wall_batch(state: EnvState, wall_actions: jax.Array):
    """Apply up to WALLS_PER_SETUP_TURN wall placements sequentially."""
    vip_y = state.pos[VIP_INDEX, 0]
    vip_x = state.pos[VIP_INDEX, 1]
    vip_alive = state.alive[VIP_INDEX]

    def body(carry, action_idx):
        grid, budget = carry
        py, px, tile_type, variant = decode_placement(action_idx)
        py_c = jnp.clip(py, 0, GRID_SIZE - 1)
        px_c = jnp.clip(px, 0, GRID_SIZE - 1)
        var_c = jnp.clip(variant, 0, N_WALL_TYPES - 1)
        bucket = _WALL_BUDGET_BUCKET[var_c]

        in_range = (action_idx >= 0) & (action_idx < GRID_SIZE * GRID_SIZE * N_WALL_TYPES)
        on_vip = vip_alive & (py_c == vip_y) & (px_c == vip_x)
        cell_ok = (grid[py_c, px_c] == TILE_EMPTY) & (~_IN_ATK_SPAWN[py_c, px_c]) & (~on_vip)
        budget_ok = budget[bucket] > 0
        can_place = in_range & cell_ok & budget_ok

        grid = jnp.where(can_place, grid.at[py_c, px_c].set(tile_type), grid)
        budget = jnp.where(can_place, budget.at[bucket].add(-1), budget)
        return (grid, budget), None

    (new_grid, new_budget), _ = jax.lax.scan(
        body, (state.grid, state.budget), wall_actions
    )
    return new_grid, new_budget


def _has_target_in_fire_ray(
    grid: jax.Array,
    pos: jax.Array,
    facing: jax.Array,
    alive: jax.Array,
    team: jax.Array,
) -> jax.Array:
    """Return (N_AGENTS,) bool: whether each agent's clear firing ray contains a living enemy."""
    sy = pos[:, 0]
    sx = pos[:, 1]
    dy = _DIR_DY[facing]
    dx = _DIR_DX[facing]
    is_enemy = alive[None, :] & (team[:, None] != team[None, :])
    ey = pos[None, :, 0]
    ex = pos[None, :, 1]

    clear = jnp.ones((N_AGENTS,), dtype=jnp.bool_)
    can_hit = jnp.zeros((N_AGENTS,), dtype=jnp.bool_)
    for step_k in range(1, FIRE_RANGE + 1):
        ry = sy + dy * step_k
        rx = sx + dx * step_k
        in_b = (ry >= 0) & (ry < GRID_SIZE) & (rx >= 0) & (rx < GRID_SIZE)
        ry_c = jnp.clip(ry, 0, GRID_SIZE - 1)
        rx_c = jnp.clip(rx, 0, GRID_SIZE - 1)
        clear = clear & in_b & (grid[ry_c, rx_c] == TILE_EMPTY)
        enemy_here = jnp.any(
            (ey == ry_c[:, None]) & (ex == rx_c[:, None]) & is_enemy, axis=1
        )
        can_hit = can_hit | (clear & enemy_here)
    return can_hit


def _resolve_fire(
    grid: jax.Array,
    pos: jax.Array,
    facing: jax.Array,
    alive: jax.Array,
    team: jax.Array,
    firing: jax.Array,
):
    """Resolve 3-cell directional firing for non-VIP agents (blocked by any wall/glass)."""
    def single_shot(shooter_idx):
        sy, sx = pos[shooter_idx, 0], pos[shooter_idx, 1]
        sf = facing[shooter_idx]
        s_team = team[shooter_idx]
        did_fire = firing[shooter_idx] & (~_IS_VIP[shooter_idx])

        ry = sy + _DIR_DY[sf] * _FIRE_STEPS  # (R,)
        rx = sx + _DIR_DX[sf] * _FIRE_STEPS  # (R,)
        in_b = (ry >= 0) & (ry < GRID_SIZE) & (rx >= 0) & (rx < GRID_SIZE)
        ry_c = jnp.clip(ry, 0, GRID_SIZE - 1)
        rx_c = jnp.clip(rx, 0, GRID_SIZE - 1)

        # Any wall/glass blocks the shot; optionally living teammates block too (no friendly fire)
        cell_empty = in_b & (grid[ry_c, rx_c] == TILE_EMPTY)
        if ALLIES_BLOCK_FIRE:
            is_other_ally = (
                alive
                & (team == s_team)
                & (jnp.arange(N_AGENTS, dtype=jnp.int32) != shooter_idx)
            )
            ally_on_step = jnp.any(
                (pos[None, :, 0] == ry_c[:, None])
                & (pos[None, :, 1] == rx_c[:, None])
                & is_other_ally[None, :],
                axis=1,
            )
            cell_clear = cell_empty & (~ally_on_step)
        else:
            cell_clear = cell_empty
        ray_clear = jnp.cumprod(cell_clear, axis=0).astype(jnp.bool_)

        is_enemy = alive & (team != s_team)
        on_step = (
            (pos[None, :, 0] == ry_c[:, None])
            & (pos[None, :, 1] == rx_c[:, None])
            & ray_clear[:, None]
            & is_enemy[None, :]
        )
        step_has_hit = jnp.any(on_step, axis=1)
        first_step = jnp.argmax(step_has_hit)
        any_hit = did_fire & jnp.any(step_has_hit)

        hit_mask = on_step[first_step] & any_hit  # (N,) bool (at most 1 target)

        # Lethal to VIP from any angle; lethal to non-VIPs only when not facing shooter
        opposite_dir = (sf + 2) % 4
        target_facing_shooter = facing == opposite_dir
        kill_mask = hit_mask & (_IS_VIP | (~target_facing_shooter))
        return kill_mask, did_fire

    all_kills, did_fire_vec = jax.vmap(single_shot)(jnp.arange(N_AGENTS, dtype=jnp.int32))
    killed = jnp.any(all_kills, axis=0)
    new_alive = alive & (~killed)

    # Muzzle flash / gunshot sound reveals shooter's cell to the opposing team's heatmap
    # only if at least one surviving opposing unit is within GUNSHOT_HEAR_RADIUS (L2, ignores walls).
    dy_hear = pos[:, None, 0] - pos[None, :, 0]
    dx_hear = pos[:, None, 1] - pos[None, :, 1]
    in_hear_range = (dy_hear * dy_hear + dx_hear * dx_hear) <= (
        GUNSHOT_HEAR_RADIUS * GUNSHOT_HEAR_RADIUS
    )
    opp_alive = new_alive[None, :] & (team[:, None] != team[None, :])
    heard_by_opp = jnp.any(in_hear_range & opp_alive, axis=1)

    zero_f = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    atk_shot_f = (did_fire_vec & heard_by_opp & (team == TEAM_ATTACK)).astype(jnp.float32)
    def_shot_f = (did_fire_vec & heard_by_opp & (team == TEAM_DEFEND)).astype(jnp.float32)
    atk_gunfire_map = zero_f.at[pos[:, 0], pos[:, 1]].max(atk_shot_f)
    def_gunfire_map = zero_f.at[pos[:, 0], pos[:, 1]].max(def_shot_f)
    return new_alive, did_fire_vec, atk_gunfire_map, def_gunfire_map


def step(state: EnvState, actions: jax.Array) -> EnvState:
    """Advance one turn across PHASE_PLACE_VIP, PHASE_WALLS, PHASE_SPAWN_DEF, or PHASE_PLAY.

    Args:
        state: Current EnvState.
        actions: (N_AGENTS,) int32.
            - PHASE_PLACE_VIP: actions[0] is flat spawn index (cell * 4 + facing) for the VIP.
            - PHASE_WALLS: actions[:WALLS_PER_SETUP_TURN] are flat wall indices.
            - PHASE_SPAWN_DEF: actions[0] is flat spawn index (cell * 4 + facing) for a guard.
            - PHASE_PLAY: actions are in 0..12; only active_team's living unstunned dudes act.
    """
    is_place_vip = state.phase == PHASE_PLACE_VIP
    is_walls = state.phase == PHASE_WALLS
    is_spawn = state.phase == PHASE_SPAWN_DEF
    is_play = state.phase == PHASE_PLAY

    # --- 0. PHASE_PLACE_VIP (Attack places Defense's VIP) ---
    vy, vx, vf = decode_spawn(actions[0])
    vy_c = jnp.clip(vy, 0, GRID_SIZE - 1)
    vx_c = jnp.clip(vx, 0, GRID_SIZE - 1)
    vf_c = jnp.clip(vf, 0, 3)
    vip_mask = valid_vip_spawn_mask(state)
    can_place_vip = (
        (actions[0] >= 0)
        & (actions[0] < GRID_SIZE * GRID_SIZE * 4)
        & vip_mask[vy_c, vx_c]
    )
    v_pos = jnp.where(
        can_place_vip,
        state.pos.at[VIP_INDEX].set(jnp.array([vy_c, vx_c], dtype=jnp.int32)),
        state.pos,
    )
    v_facing = jnp.where(can_place_vip, state.facing.at[VIP_INDEX].set(vf_c), state.facing)
    v_alive = jnp.where(can_place_vip, state.alive.at[VIP_INDEX].set(True), state.alive)
    v_def_placed = jnp.where(can_place_vip, jnp.int32(1), state.def_placed)
    has_walls = jnp.sum(state.budget) > 0
    needs_guards = N_DEFENDERS > 1
    v_after_phase = jnp.where(
        has_walls,
        jnp.int32(PHASE_WALLS),
        jnp.int32(PHASE_SPAWN_DEF if needs_guards else PHASE_PLAY),
    )
    v_after_team = jnp.where(
        has_walls | needs_guards, jnp.int32(TEAM_DEFEND), jnp.int32(TEAM_ATTACK)
    )
    v_next_phase = jnp.where(can_place_vip, v_after_phase, jnp.int32(PHASE_PLACE_VIP))
    v_next_team = jnp.where(can_place_vip, v_after_team, jnp.int32(TEAM_ATTACK))

    # --- 1. PHASE_WALLS ---
    w_grid, w_budget = _apply_wall_batch(state, actions[:WALLS_PER_SETUP_TURN])
    walls_done = is_walls & (~state.done) & (jnp.sum(w_budget) <= 0)
    w_reachable = _maybe_compute_reachable(w_grid, state.reachable, walls_done)
    w_vip_y, w_vip_x = state.pos[VIP_INDEX, 0], state.pos[VIP_INDEX, 1]
    w_vip_reachable = w_reachable[w_vip_y, w_vip_x]
    w_vip_cell = (_YS == w_vip_y) & (_XS == w_vip_x) & state.alive[VIP_INDEX]
    n_valid_guard_cells = jnp.sum(
        w_reachable & (w_grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~w_vip_cell)
    )
    sealed_forfeit = walls_done & (
        (~w_vip_reachable) | (n_valid_guard_cells < (N_DEFENDERS - 1))
    )

    w_next_phase = jnp.where(
        walls_done & (~sealed_forfeit),
        jnp.int32(PHASE_SPAWN_DEF if needs_guards else PHASE_PLAY),
        jnp.int32(PHASE_WALLS),
    )
    w_next_team = jnp.where(
        walls_done & (~sealed_forfeit) & (~needs_guards),
        jnp.int32(TEAM_ATTACK),
        jnp.int32(TEAM_DEFEND),
    )
    w_winner = jnp.where(sealed_forfeit, jnp.int32(WINNER_ATTACK), state.winner)
    w_done = sealed_forfeit

    # --- 2. PHASE_SPAWN_DEF ---
    sy, sx, sf = decode_spawn(actions[0])
    sy_c = jnp.clip(sy, 0, GRID_SIZE - 1)
    sx_c = jnp.clip(sx, 0, GRID_SIZE - 1)
    sf_c = jnp.clip(sf, 0, 3)
    spawn_mask = valid_defender_spawn_mask(state)
    can_spawn = (
        (actions[0] >= 0)
        & (actions[0] < GRID_SIZE * GRID_SIZE * 4)
        & spawn_mask[sy_c, sx_c]
    )
    agent_slot = jnp.clip(N_ATTACKERS + state.def_placed, N_ATTACKERS, N_AGENTS - 1)
    s_pos = jnp.where(
        can_spawn,
        state.pos.at[agent_slot].set(jnp.array([sy_c, sx_c], dtype=jnp.int32)),
        state.pos,
    )
    s_facing = jnp.where(can_spawn, state.facing.at[agent_slot].set(sf_c), state.facing)
    s_alive = jnp.where(can_spawn, state.alive.at[agent_slot].set(True), state.alive)
    s_def_placed = jnp.where(can_spawn, state.def_placed + 1, state.def_placed)
    spawn_done = s_def_placed >= N_DEFENDERS
    s_next_phase = jnp.where(
        spawn_done, jnp.int32(PHASE_PLAY), jnp.int32(PHASE_SPAWN_DEF)
    )
    s_next_team = jnp.where(
        spawn_done, jnp.int32(TEAM_ATTACK), jnp.int32(TEAM_DEFEND)
    )

    # --- 3. PHASE_PLAY ---
    is_active_team = (state.team == state.active_team) & state.alive
    was_stunned = is_active_team & (state.stun > 0)
    can_act = is_active_team & (state.stun == 0)
    # Decrement recovery/lockout and fire cooldown on the active team's turn
    p_stun_dec = jnp.where(was_stunned, state.stun - 1, state.stun)
    p_cd_dec = jnp.where(
        is_active_team & (state.fire_cd > 0), state.fire_cd - 1, state.fire_cd
    )

    is_move = can_act & (actions < N_MOVE_DIRS)
    is_rot = can_act & (actions >= ACTION_ROT_START) & (actions < ACTION_FIRE)
    can_hit_fire = _has_target_in_fire_ray(
        state.grid, state.pos, state.facing, state.alive, state.team
    )
    is_fire = (
        can_act
        & (actions == ACTION_FIRE)
        & (state.fire_cd == 0)
        & (~_IS_VIP)
        & can_hit_fire
    )

    p_facing = jnp.where(is_rot, actions - ACTION_ROT_START, state.facing)

    move_dir = jnp.where(is_move, actions, 0)
    dy = jnp.where(is_move, _MOVE_DY[move_dir], 0)
    dx = jnp.where(is_move, _MOVE_DX[move_dir], 0)

    cur_y = state.pos[:, 0]
    cur_x = state.pos[:, 1]
    cand_y = cur_y + dy
    cand_x = cur_x + dx

    in_bounds = (
        (cand_y >= 0) & (cand_y < GRID_SIZE) & (cand_x >= 0) & (cand_x < GRID_SIZE)
    )
    cand_y_c = jnp.clip(cand_y, 0, GRID_SIZE - 1)
    cand_x_c = jnp.clip(cand_x, 0, GRID_SIZE - 1)
    tile_ok = state.grid[cand_y_c, cand_x_c] == TILE_EMPTY
    # Diagonal moves are blocked only if BOTH side-sharing orthogonal tiles are walls.
    side_a_ok = state.grid[cur_y, cand_x_c] == TILE_EMPTY
    side_b_ok = state.grid[cand_y_c, cur_x] == TILE_EMPTY
    corner_ok = side_a_ok | side_b_ok
    wants_move = is_move & in_bounds & tile_ok & corner_ok

    cand_pos = jnp.where(
        wants_move[:, None], jnp.stack([cand_y, cand_x], axis=-1), state.pos
    )

    # Reject moves into any living ally, or (for Defenders) any living enemy.
    # Attackers CAN step onto a living Defender's cell to kill them (breach/melee)
    # regardless of orientation, breaking head-on alcove standoffs.
    eye = jnp.eye(N_AGENTS, dtype=jnp.bool_)
    other_alive = (~eye) & state.alive[None, :]
    is_ally_other = other_alive & (state.team[:, None] == state.team[None, :])
    is_enemy_other = other_alive & (state.team[:, None] != state.team[None, :])
    blocks_move = is_ally_other | (is_enemy_other & (state.team[:, None] == TEAM_DEFEND))

    hits_existing = jnp.any(
        (cand_pos[:, None, 0] == state.pos[None, :, 0])
        & (cand_pos[:, None, 1] == state.pos[None, :, 1])
        & blocks_move,
        axis=1,
    )
    same_target = jnp.any(
        (cand_pos[:, None, 0] == cand_pos[None, :, 0])
        & (cand_pos[:, None, 1] == cand_pos[None, :, 1])
        & is_ally_other,
        axis=1,
    )

    can_move = wants_move & (~hits_existing) & (~same_target)
    p_pos = jnp.where(can_move[:, None], cand_pos, state.pos)

    atk_moved = can_move & (state.team == TEAM_ATTACK)
    stepped_on = jnp.any(
        atk_moved[:, None]
        & (p_pos[:, None, 0] == state.pos[None, :, 0])
        & (p_pos[:, None, 1] == state.pos[None, :, 1])
        & (state.team[None, :] == TEAM_DEFEND)
        & state.alive[None, :],
        axis=0,
    )
    p_alive_after_move = state.alive & (~stepped_on)

    p_alive, did_fire, atk_gunfire, def_gunfire = _resolve_fire(
        state.grid, p_pos, p_facing, p_alive_after_move, state.team, is_fire
    )
    # Asymmetric firing penalties (worse for Defense than Attack)
    fire_stun_cost = jnp.where(
        state.team == TEAM_DEFEND,
        jnp.int32(DEF_FIRE_STUN),
        jnp.int32(ATK_FIRE_STUN),
    )
    fire_cd_cost = jnp.where(
        state.team == TEAM_DEFEND,
        jnp.int32(DEF_FIRE_COOLDOWN),
        jnp.int32(ATK_FIRE_COOLDOWN),
    )
    p_stun = jnp.where(did_fire, jnp.maximum(p_stun_dec, fire_stun_cost), p_stun_dec)
    p_fire_cd = jnp.where(did_fire, jnp.maximum(p_cd_dec, fire_cd_cost), p_cd_dec)

    p_play_turn = state.play_turn + 1
    vip_dead = ~p_alive[VIP_INDEX]
    all_atk_dead = ~jnp.any(p_alive[:N_ATTACKERS])
    timed_out = p_play_turn >= state.max_turns
    def_wins = (~vip_dead) & (all_atk_dead | timed_out)
    p_winner = jnp.where(
        vip_dead,
        jnp.int32(WINNER_ATTACK),
        jnp.where(def_wins, jnp.int32(WINNER_DEFEND), jnp.int32(WINNER_NONE)),
    )
    p_done = vip_dead | def_wins

    # --- Select active phase branch ---
    next_grid = jnp.where(is_walls, w_grid, state.grid)
    next_reachable = jnp.where(is_walls, w_reachable, state.reachable)
    next_pos = jnp.where(
        is_place_vip, v_pos, jnp.where(is_spawn, s_pos, jnp.where(is_play, p_pos, state.pos))
    )
    next_facing = jnp.where(
        is_place_vip,
        v_facing,
        jnp.where(is_spawn, s_facing, jnp.where(is_play, p_facing, state.facing)),
    )
    next_alive = jnp.where(
        is_place_vip,
        v_alive,
        jnp.where(is_spawn, s_alive, jnp.where(is_play, p_alive, state.alive)),
    )
    next_stun = jnp.where(is_play, p_stun, state.stun)
    next_fire_cd = jnp.where(is_play, p_fire_cd, state.fire_cd)
    next_active_team = jnp.where(
        is_place_vip,
        v_next_team,
        jnp.where(
            is_walls,
            w_next_team,
            jnp.where(is_spawn, s_next_team, 1 - state.active_team),
        ),
    )
    next_phase = jnp.where(
        is_place_vip,
        v_next_phase,
        jnp.where(is_walls, w_next_phase, jnp.where(is_spawn, s_next_phase, state.phase)),
    )
    next_budget = jnp.where(is_walls, w_budget, state.budget)
    next_def_placed = jnp.where(
        is_place_vip, v_def_placed, jnp.where(is_spawn, s_def_placed, state.def_placed)
    )
    next_turn = state.turn + 1
    next_play_turn = jnp.where(is_play, p_play_turn, state.play_turn)
    next_winner = jnp.where(is_walls, w_winner, jnp.where(is_play, p_winner, state.winner))
    next_done = jnp.where(is_walls, w_done, jnp.where(is_play, p_done, jnp.bool_(False)))
    next_vis = compute_all_visibility(next_grid, next_pos, next_facing, alive=next_alive)
    atk_cur_vis = jnp.any(next_vis[:N_ATTACKERS], axis=0)
    def_cur_vis = jnp.any(next_vis[N_ATTACKERS:], axis=0)
    in_play = next_phase == PHASE_PLAY
    next_atk_explored = jnp.where(
        in_play,
        state.atk_explored | atk_cur_vis,
        state.atk_explored,
    )

    # Update decaying last-seen heatmaps, vision recency, and sound VIP possibility mask during PHASE_PLAY:
    # decay old pings -> clear currently visible cells -> stamp 1.0 on live sightings
    zero_f = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    zero_b = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)

    # Attack's enemy_heat tracks non-VIP Guards only (VIP has dedicated vip_heat + vip_possible)
    def_pos_live = next_pos[N_ATTACKERS:]
    guard_alive_f = (next_alive[N_ATTACKERS:] & (~_IS_VIP[N_ATTACKERS:])).astype(jnp.float32)
    live_guard_map = zero_f.at[def_pos_live[:, 0], def_pos_live[:, 1]].max(guard_alive_f)
    atk_sees_guard = live_guard_map * atk_cur_vis.astype(jnp.float32)

    vip_y, vip_x = next_pos[VIP_INDEX, 0], next_pos[VIP_INDEX, 1]
    vip_seen_now = next_alive[VIP_INDEX] & atk_cur_vis[vip_y, vip_x]
    atk_sees_vip = zero_f.at[vip_y, vip_x].set(vip_seen_now.astype(jnp.float32))
    vip_initial_ping = zero_f.at[vip_y, vip_x].set(next_alive[VIP_INDEX].astype(jnp.float32))
    vip_exact_mask = zero_b.at[vip_y, vip_x].set(next_alive[VIP_INDEX])

    atk_pos_live = next_pos[:N_ATTACKERS]
    atk_alive_f = next_alive[:N_ATTACKERS].astype(jnp.float32)
    live_atk_map = zero_f.at[atk_pos_live[:, 0], atk_pos_live[:, 1]].max(atk_alive_f)
    def_sees_atk = live_atk_map * def_cur_vis.astype(jnp.float32)

    def _update_heat(prev_h, cur_vis, live_sight):
        decayed = jnp.where(cur_vis, 0.0, prev_h * HEATMAP_DECAY)
        return jnp.maximum(decayed, live_sight)

    # Vision recency / freshness (1.0 when currently visible, decays when out of sight)
    next_atk_vis_recency = jnp.where(
        in_play,
        jnp.where(atk_cur_vis, 1.0, state.atk_vis_recency * VIS_RECENCY_DECAY),
        zero_f,
    )
    next_def_vis_recency = jnp.where(
        in_play,
        jnp.where(def_cur_vis, 1.0, state.def_vis_recency * VIS_RECENCY_DECAY),
        zero_f,
    )

    # Sound VIP possibility mask using ONLY Attack's known walls + initial placement + live vision:
    # Unexplored cells are assumed passable so unseen walls never leak.
    known_passable = ~(next_atk_explored & (next_grid != TILE_EMPTY))
    def_just_moved = is_play & (state.active_team == TEAM_DEFEND)
    vip_dilated = _dilate_one_step(state.atk_vip_possible, known_passable)
    vip_cand = jnp.where(def_just_moved, vip_dilated, state.atk_vip_possible & known_passable)
    vip_after_obs = jnp.where(vip_seen_now, vip_exact_mask, vip_cand & (~atk_cur_vis) & known_passable)
    next_atk_vip_possible = jnp.where(
        is_place_vip,
        vip_exact_mask,
        jnp.where(in_play, vip_after_obs, state.atk_vip_possible),
    )

    # Include gunfire/muzzle-flash pings on the opposing team's heatmap!
    atk_enemy_pings = jnp.maximum(
        atk_sees_guard, jnp.where(is_play, def_gunfire, zero_f)
    )
    def_enemy_pings = jnp.maximum(
        def_sees_atk, jnp.where(is_play, atk_gunfire, zero_f)
    )

    next_atk_enemy_heat = jnp.where(
        in_play, _update_heat(state.atk_enemy_heat, atk_cur_vis, atk_enemy_pings), zero_f
    )
    # Attack knows where it initially placed the VIP; hold that ping until PHASE_PLAY starts
    next_atk_vip_heat = jnp.where(
        is_place_vip,
        vip_initial_ping,
        jnp.where(
            is_play,
            _update_heat(state.atk_vip_heat, atk_cur_vis, atk_sees_vip),
            jnp.where(in_play, jnp.maximum(state.atk_vip_heat, atk_sees_vip), state.atk_vip_heat),
        ),
    )
    next_def_enemy_heat = jnp.where(
        in_play, _update_heat(state.def_enemy_heat, def_cur_vis, def_enemy_pings), zero_f
    )

    already_done = state.done
    return EnvState(
        grid=jnp.where(already_done, state.grid, next_grid),
        reachable=jnp.where(already_done, state.reachable, next_reachable),
        atk_explored=jnp.where(already_done, state.atk_explored, next_atk_explored),
        atk_vis_recency=jnp.where(already_done, state.atk_vis_recency, next_atk_vis_recency),
        def_vis_recency=jnp.where(already_done, state.def_vis_recency, next_def_vis_recency),
        atk_vip_possible=jnp.where(already_done, state.atk_vip_possible, next_atk_vip_possible),
        atk_enemy_heat=jnp.where(already_done, state.atk_enemy_heat, next_atk_enemy_heat),
        atk_vip_heat=jnp.where(already_done, state.atk_vip_heat, next_atk_vip_heat),
        def_enemy_heat=jnp.where(already_done, state.def_enemy_heat, next_def_enemy_heat),
        pos=jnp.where(already_done, state.pos, next_pos),
        facing=jnp.where(already_done, state.facing, next_facing),
        alive=jnp.where(already_done, state.alive, next_alive),
        stun=jnp.where(already_done, state.stun, next_stun),
        fire_cd=jnp.where(already_done, state.fire_cd, next_fire_cd),
        team=state.team,
        active_team=jnp.where(already_done, state.active_team, next_active_team),
        phase=jnp.where(already_done, state.phase, next_phase),
        budget=jnp.where(already_done, state.budget, next_budget),
        def_placed=jnp.where(already_done, state.def_placed, next_def_placed),
        turn=jnp.where(already_done, state.turn, next_turn),
        play_turn=jnp.where(already_done, state.play_turn, next_play_turn),
        max_turns=state.max_turns,
        winner=jnp.where(already_done, state.winner, next_winner),
        done=already_done | next_done,
        vis=jnp.where(already_done, state.vis, next_vis),
    )


def auto_reset_step(
    state: EnvState,
    actions: jax.Array,
    reset_key: jax.Array,
    max_turns: int = DEFAULT_MAX_TURNS,
    wall_budget=None,
):
    """Step once and immediately auto-reset if the episode terminated.

    Returns:
        (carry_state, done, winner, final_play_turn, sealed_forfeit)
        where carry_state is already reset when done is True (zero wasted dead turns).
    """
    next_state = step(state, actions)
    done = next_state.done
    winner = next_state.winner
    final_play_turn = next_state.play_turn
    sealed_forfeit = done & (state.phase == PHASE_WALLS)
    fresh = reset(reset_key, max_turns=max_turns, wall_budget=wall_budget)
    carry_state = jax.tree.map(lambda f, n: jnp.where(done, f, n), fresh, next_state)
    return carry_state, done, winner, final_play_turn, sealed_forfeit
