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
     - Firing applies team-specific cooldown (no sound pings).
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
    MAX_ATTACKERS,
    MAX_DEFENDERS,
    MAX_AGENTS,
    TEAM_ATTACK,
    TEAM_DEFEND,
    VIP_INDEX,
    DIR_DY,
    DIR_DX,
    N_MOVE_DIRS,
    MOVE_DY,
    MOVE_DX,
    ROT_KEEP,
    N_ROT_ACTIONS,
    ATK_ROT_COOLDOWN,
    DEF_ROT_COOLDOWN,
    VIP_ROT_COOLDOWN,
    VIP_MOVE_COOLDOWN,
    DEF_BLOCKER_TURNS,
    DEF_PLACES_VIP,
    VIP_REVEALED_AT_START,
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
    [TEAM_ATTACK] * MAX_ATTACKERS + [TEAM_DEFEND] * MAX_DEFENDERS, dtype=jnp.int32
)
_IS_VIP = jnp.arange(MAX_AGENTS, dtype=jnp.int32) == VIP_INDEX

_YS = jnp.arange(GRID_SIZE)[:, None]
_XS = jnp.arange(GRID_SIZE)[None, :]
_IN_ATK_SPAWN = (_YS < SPAWN_SIZE) & (_XS < SPAWN_SIZE)  # (H, W) bool
_IN_ATK_SPAWN_INNER = (
    (_YS >= 1) & (_YS < SPAWN_SIZE - 1) & (_XS >= 1) & (_XS < SPAWN_SIZE - 1)
)  # (H, W) bool (exact attacker spawn region)
_IN_VIP_FORBIDDEN = (_YS < SPAWN_SIZE + VIP_SPAWN_MIN_DIST) & (
    _XS < SPAWN_SIZE + VIP_SPAWN_MIN_DIST
)  # (H, W) bool
_DEF_GUARD_INIT_MASK = jnp.broadcast_to(
    (~_IN_ATK_SPAWN)[None, :, :], (MAX_DEFENDERS, GRID_SIZE, GRID_SIZE)
)

# Maps wall variant index 0..5 (tiles 1..6) -> budget bucket 0..2
_WALL_BUDGET_BUCKET = jnp.array([0, 1, 2, 2, 2, 2], dtype=jnp.int32)
_DEFAULT_BUDGET = jnp.array(WALL_BUDGET, dtype=jnp.int32)


class EnvState(NamedTuple):
    grid: jax.Array  # (H, W) uint8
    wall_group: (
        jax.Array
    )  # (H, W) bool active 8-adjacent wall stroke during PHASE_WALLS
    reachable: jax.Array  # (H, W) bool (valid after PHASE_WALLS completes)
    atk_explored: jax.Array  # (H, W) bool cumulative terrain explored by Attack
    atk_vis_recency: (
        jax.Array
    )  # (H, W) float32 decaying Attack vision freshness (1.0=now)
    def_vis_recency: (
        jax.Array
    )  # (H, W) float32 decaying Defense vision freshness (1.0=now)
    atk_def_possible: (
        jax.Array
    )  # (MAX_DEFENDERS, H, W) bool per-defender belief mask (ch 0=VIP)
    def_atk_possible: jax.Array  # (MAX_ATTACKERS, H, W) bool per-attacker belief mask
    atk_enemy_heat: (
        jax.Array
    )  # (MAX_DEFENDERS, 4, H, W) float32 per-defender x dir last-seen heat (ch 0=VIP)
    def_enemy_heat: (
        jax.Array
    )  # (MAX_ATTACKERS, 4, H, W) float32 per-attacker x dir last-seen heat
    pos: (
        jax.Array
    )  # (MAX_AGENTS, 2) int32 [y, x] (dead agents retain death cell; pre-killed at [0,0])
    facing: jax.Array  # (MAX_AGENTS,) int32 in 0..3
    alive: jax.Array  # (MAX_AGENTS,) bool
    dead: (
        jax.Array
    )  # (MAX_AGENTS,) bool (True for killed-in-play AND pre-killed slots; False for unplaced guards)
    rot_cd: jax.Array  # (MAX_AGENTS,) int32 remaining rotation cooldown turns
    move_cd: jax.Array  # (MAX_AGENTS,) int32 remaining movement cooldown turns (VIP)
    stationary_turns: (
        jax.Array
    )  # (MAX_AGENTS,) int32 consecutive stationary turns (non-VIP defenders)
    team: jax.Array  # (MAX_AGENTS,) int32 in {0, 1}
    n_attackers: (
        jax.Array
    )  # () int32 starting attacker count for this episode (1..MAX_ATTACKERS)
    n_defenders: (
        jax.Array
    )  # () int32 starting defender count for this episode (1..MAX_DEFENDERS)
    active_team: jax.Array  # () int32 in {0, 1}
    phase: (
        jax.Array
    )  # () int32 in {PHASE_PLACE_VIP, PHASE_WALLS, PHASE_SPAWN_DEF, PHASE_PLAY}
    budget: jax.Array  # (3,) int32 remaining [opaque, glass_2way, oneway]
    def_placed: jax.Array  # () int32 count of defenders placed so far (0..n_defenders)
    turn: jax.Array  # () int32 total steps elapsed
    play_turn: jax.Array  # () int32 gameplay turns elapsed
    max_turns: jax.Array  # () int32 gameplay turn limit
    winner: jax.Array  # () int32 in {WINNER_NONE, WINNER_ATTACK, WINNER_DEFEND}
    done: jax.Array  # () bool
    vis: jax.Array  # (MAX_AGENTS, H, W) bool
    vip_unseen_def_turns: (
        jax.Array
    )  # () int32 public Def turns since Attack last saw VIP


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


def dilate_8(mask: jax.Array) -> jax.Array:
    """Expand a (H, W) bool mask to its 8-adjacent (3x3) neighborhood."""
    h = (
        mask
        | jnp.pad(mask[:, 1:], ((0, 0), (0, 1)))
        | jnp.pad(mask[:, :-1], ((0, 0), (1, 0)))
    )
    return (
        h | jnp.pad(h[1:, :], ((0, 1), (0, 0))) | jnp.pad(h[:-1, :], ((1, 0), (0, 0)))
    )


def valid_wall_cell_mask(state: EnvState) -> jax.Array:
    """Return (H, W) bool mask of legal cells for wall placement (excludes spawn & VIP)."""
    vip_cell = (
        (_YS == state.pos[VIP_INDEX, 0])
        & (_XS == state.pos[VIP_INDEX, 1])
        & state.alive[VIP_INDEX]
    )
    return (state.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~vip_cell)


def valid_wall_adj_mask(state: EnvState) -> jax.Array:
    """Return (H, W) bool mask of legal cells 8-adjacent to the active wall group."""
    return dilate_8(state.wall_group) & valid_wall_cell_mask(state)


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
            r | jnp.concatenate([r[1:], zero_row]) | jnp.concatenate([zero_row, r[:-1]])
        ) & pass_bits
        h_up = jnp.concatenate([h[1:], zero_row])
        h_dn = jnp.concatenate([zero_row, h[:-1]])
        nxt = (
            h | h_up | h_dn | v | (v << jnp.uint32(1)) | (v >> jnp.uint32(1))
        ) & pass_bits
        return (nxt[:, None] & _BIT_WEIGHTS[None, :]) != 0

    r = mask & passable
    h = (
        r | jnp.pad(r[:, 1:], ((0, 0), (0, 1))) | jnp.pad(r[:, :-1], ((0, 0), (1, 0)))
    ) & passable
    v = (
        r | jnp.pad(r[1:, :], ((0, 1), (0, 0))) | jnp.pad(r[:-1, :], ((1, 0), (0, 0)))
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
        init_bits = jnp.where(
            should_run,
            _IN_ATK_SPAWN_BITS & pass_bits,
            jnp.zeros((GRID_SIZE,), dtype=jnp.uint32),
        )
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
            nxt = (
                h | h_up | h_dn | v | (v << jnp.uint32(1)) | (v >> jnp.uint32(1))
            ) & pass_bits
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


def is_blocker_mask(state: EnvState) -> jax.Array:
    """Return (MAX_AGENTS,) bool mask of living non-VIP defenders with blocker status."""
    return (
        state.alive
        & (state.team == TEAM_DEFEND)
        & (~_IS_VIP)
        & (state.stationary_turns >= DEF_BLOCKER_TURNS)
    )


def reset(
    key: jax.Array,
    max_turns: int = DEFAULT_MAX_TURNS,
    wall_budget=None,
    n_attackers: int | jax.Array = MAX_ATTACKERS,
    n_defenders: int | jax.Array = MAX_DEFENDERS,
    def_places_vip: bool = DEF_PLACES_VIP,
) -> EnvState:
    """Reset environment with random or Defense-placed VIP, attacker spawns, and Defense wall setup."""
    k_atk, k_vip, k_face = jax.random.split(key, 3)

    n_atk = jnp.clip(jnp.asarray(n_attackers, dtype=jnp.int32), 1, MAX_ATTACKERS)
    n_def = jnp.clip(jnp.asarray(n_defenders, dtype=jnp.int32), 1, MAX_DEFENDERS)
    atk_live_init = jnp.arange(MAX_ATTACKERS, dtype=jnp.int32) < n_atk
    atk_dead_init = ~atk_live_init
    def_dead_init = jnp.arange(MAX_DEFENDERS, dtype=jnp.int32) >= n_def

    grid = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.uint8)
    zero_bool = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)

    # Spawn living attackers on distinct cells inside [1:SPAWN_SIZE-1, 1:SPAWN_SIZE-1];
    # pre-killed attacker slots sit dead at [0, 0].
    inner = SPAWN_SIZE - 2
    _, atk_idx = jax.lax.top_k(
        jax.random.uniform(k_atk, (inner * inner,)), MAX_ATTACKERS
    )
    atk_spawn_pos = jnp.stack(
        [1 + atk_idx // inner, 1 + atk_idx % inner], axis=-1
    ).astype(jnp.int32)
    atk_pos = jnp.where(
        atk_live_init[:, None],
        atk_spawn_pos,
        jnp.zeros((MAX_ATTACKERS, 2), dtype=jnp.int32),
    )

    # Randomly place VIP uniformly outside _IN_VIP_FORBIDDEN when def_places_vip is False;
    # otherwise VIP starts unplaced and Defense places it in PHASE_PLACE_VIP.
    vip_scores = jnp.where(
        (~_IN_VIP_FORBIDDEN).reshape(-1),
        jax.random.uniform(k_vip, (GRID_SIZE * GRID_SIZE,)),
        -1.0,
    )
    vip_cell_idx = jnp.argmax(vip_scores).astype(jnp.int32)
    vip_y = vip_cell_idx // GRID_SIZE
    vip_x = vip_cell_idx % GRID_SIZE

    def_pos_rand = (
        jnp.zeros((MAX_DEFENDERS, 2), dtype=jnp.int32)
        .at[0]
        .set(jnp.array([vip_y, vip_x], dtype=jnp.int32))
    )
    def_pos = (
        jnp.zeros((MAX_DEFENDERS, 2), dtype=jnp.int32)
        if def_places_vip
        else def_pos_rand
    )
    pos = jnp.concatenate([atk_pos, def_pos], axis=0)

    facing = jax.random.randint(k_face, (MAX_AGENTS,), 0, 4, dtype=jnp.int32)
    vip_f = facing[VIP_INDEX]
    def_alive_init = (
        jnp.zeros((MAX_DEFENDERS,), dtype=jnp.bool_)
        if def_places_vip
        else jnp.zeros((MAX_DEFENDERS,), dtype=jnp.bool_).at[0].set(True)
    )
    alive = jnp.concatenate([atk_live_init, def_alive_init], axis=0)
    dead = jnp.concatenate([atk_dead_init, def_dead_init], axis=0)
    zero_agents = jnp.zeros((MAX_AGENTS,), dtype=jnp.int32)

    budget = (
        _DEFAULT_BUDGET
        if wall_budget is None
        else jnp.asarray(wall_budget, dtype=jnp.int32)
    )
    has_walls = jnp.sum(budget) > 0
    needs_guards = n_def > 1
    if def_places_vip:
        phase = jnp.int32(PHASE_PLACE_VIP)
        active_team = jnp.int32(TEAM_DEFEND)
        def_placed = jnp.int32(0)
    else:
        phase = jnp.where(
            has_walls,
            jnp.int32(PHASE_WALLS),
            jnp.where(needs_guards, jnp.int32(PHASE_SPAWN_DEF), jnp.int32(PHASE_PLAY)),
        )
        active_team = jnp.where(
            has_walls | needs_guards, jnp.int32(TEAM_DEFEND), jnp.int32(TEAM_ATTACK)
        )
        def_placed = jnp.int32(1)
    # If zero walls, whole grid is already reachable
    reachable = jnp.ones((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)

    # Visibility is unused during setup phases (computed on transition into PHASE_PLAY).
    in_play_init = phase == PHASE_PLAY
    init_vis = compute_all_visibility(grid, pos, facing, alive=alive)
    vis = jnp.where(
        in_play_init,
        init_vis,
        jnp.zeros((MAX_AGENTS, GRID_SIZE, GRID_SIZE), dtype=jnp.bool_),
    )
    atk_cur_vis = jnp.any(vis[:MAX_ATTACKERS], axis=0)
    def_cur_vis = jnp.any(vis[MAX_ATTACKERS:], axis=0)

    zero_f2d = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    atk_explored = jnp.where(in_play_init, atk_cur_vis, zero_bool)
    atk_vis_recency = jnp.where(in_play_init, atk_cur_vis.astype(jnp.float32), zero_f2d)
    def_vis_recency = jnp.where(in_play_init, def_cur_vis.astype(jnp.float32), zero_f2d)

    atk_def_possible = (
        jnp.zeros((MAX_DEFENDERS, GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
        if def_places_vip
        else (
            jnp.zeros((MAX_DEFENDERS, GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
            .at[0, vip_y, vip_x]
            .set(True)
            if VIP_REVEALED_AT_START
            else _DEF_GUARD_INIT_MASK
        )
    )
    def_atk_possible = jnp.where(
        atk_live_init[:, None, None],
        _IN_ATK_SPAWN_INNER[None, :, :],
        jnp.bool_(False),
    )
    atk_enemy_heat = (
        jnp.zeros((MAX_DEFENDERS, 4, GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
        if (def_places_vip or not VIP_REVEALED_AT_START)
        else jnp.zeros((MAX_DEFENDERS, 4, GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
        .at[0, vip_f, vip_y, vip_x]
        .set(1.0)
    )
    def_enemy_heat = jnp.zeros(
        (MAX_ATTACKERS, 4, GRID_SIZE, GRID_SIZE), dtype=jnp.float32
    )

    return EnvState(
        grid=grid,
        wall_group=zero_bool,
        reachable=reachable,
        atk_explored=atk_explored,
        atk_vis_recency=atk_vis_recency,
        def_vis_recency=def_vis_recency,
        atk_def_possible=atk_def_possible,
        def_atk_possible=def_atk_possible,
        atk_enemy_heat=atk_enemy_heat,
        def_enemy_heat=def_enemy_heat,
        pos=pos,
        facing=facing,
        alive=alive,
        dead=dead,
        rot_cd=zero_agents,
        move_cd=zero_agents,
        stationary_turns=zero_agents,
        team=_TEAM_IDS,
        n_attackers=n_atk,
        n_defenders=n_def,
        active_team=active_team,
        phase=phase,
        budget=budget,
        def_placed=def_placed,
        turn=jnp.int32(0),
        play_turn=jnp.int32(0),
        max_turns=jnp.int32(max_turns),
        winner=jnp.int32(WINNER_NONE),
        done=jnp.bool_(False),
        vis=vis,
        vip_unseen_def_turns=jnp.int32(0),
    )


def _apply_wall_stroke(
    state: EnvState, wall_action: jax.Array, new_group_flag: jax.Array
):
    """Apply a single wall placement with 8-adjacent wall-group stroke semantics."""
    zero_b = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    prev_bucket = active_wall_bucket(state.budget)
    valid_all = valid_wall_cell_mask(state)
    adj_mask = dilate_8(state.wall_group) & valid_all
    has_active_group = jnp.any(state.wall_group) & jnp.any(adj_mask)
    starts_new = (~has_active_group) | (new_group_flag != 0)
    allowed_mask = jnp.where(starts_new, valid_all, adj_mask)

    py, px, tile_type, variant = decode_placement(wall_action)
    py_c = jnp.clip(py, 0, GRID_SIZE - 1)
    px_c = jnp.clip(px, 0, GRID_SIZE - 1)
    var_c = jnp.clip(variant, 0, N_WALL_TYPES - 1)
    bucket = _WALL_BUDGET_BUCKET[var_c]

    in_range = (wall_action >= 0) & (wall_action < GRID_SIZE * GRID_SIZE * N_WALL_TYPES)
    cell_ok = allowed_mask[py_c, px_c]
    budget_ok = (state.budget[bucket] > 0) & (bucket == prev_bucket)
    group_tile = jnp.max(
        jnp.where(state.wall_group, state.grid.astype(jnp.int32), 3)
    ).astype(jnp.uint8)
    dir_ok = starts_new | (prev_bucket != 2) | (tile_type == group_tile)
    can_place = in_range & cell_ok & budget_ok & dir_ok

    grid = jnp.where(can_place, state.grid.at[py_c, px_c].set(tile_type), state.grid)
    budget = jnp.where(can_place, state.budget.at[bucket].add(-1), state.budget)

    next_bucket = active_wall_bucket(budget)
    bucket_changed = (next_bucket != prev_bucket) | (jnp.sum(budget) <= 0)
    base_group = jnp.where(starts_new, zero_b, state.wall_group)
    updated_group = base_group.at[py_c, px_c].set(True)
    wall_group = jnp.where(
        can_place,
        jnp.where(bucket_changed, zero_b, updated_group),
        state.wall_group,
    )
    return grid, budget, wall_group


def _update_per_dude_heat(
    prev_heat: jax.Array,
    cur_vis: jax.Array,
    opp_pos: jax.Array,
    opp_facing: jax.Array,
    opp_alive: jax.Array,
    decay: jax.Array,
) -> jax.Array:
    """Update per-enemy directional decaying heatmap (K, 4, H, W).

    - Dead enemy -> all zeros (death location is shown in public enemy_dead).
    - Currently visible living enemy -> 1-hot 1.0 at (facing, y, x), clearing stale ghosts.
    - Unseen living enemy -> decay old heat and zero out currently visible cells.
    """
    k = prev_heat.shape[0]
    seen_now = opp_alive & cur_vis[opp_pos[:, 0], opp_pos[:, 1]]
    decayed = jnp.where(cur_vis[None, None, :, :], 0.0, prev_heat * decay)
    idx = jnp.arange(k, dtype=jnp.int32)
    live_oh = (
        jnp.zeros_like(prev_heat)
        .at[idx, opp_facing, opp_pos[:, 0], opp_pos[:, 1]]
        .set(seen_now.astype(jnp.float32))
    )
    out = jnp.where(seen_now[:, None, None, None], live_oh, decayed)
    return jnp.where(opp_alive[:, None, None, None], out, 0.0)


def _update_per_dude_possible(
    prev_possible: jax.Array,
    should_dilate: jax.Array,
    passable: jax.Array,
    cur_vis: jax.Array,
    opp_pos: jax.Array,
    opp_alive: jax.Array,
) -> jax.Array:
    """Update per-enemy sound belief miasma mask (K, H, W) bool."""
    k = prev_possible.shape[0]
    dilated = jax.vmap(_dilate_one_step, in_axes=(0, None))(prev_possible, passable)
    cand = jnp.where(should_dilate, dilated, prev_possible & passable[None, :, :])
    seen_now = opp_alive & cur_vis[opp_pos[:, 0], opp_pos[:, 1]]
    idx = jnp.arange(k, dtype=jnp.int32)
    exact = (
        jnp.zeros_like(prev_possible).at[idx, opp_pos[:, 0], opp_pos[:, 1]].set(True)
    )
    after_obs = jnp.where(
        seen_now[:, None, None],
        exact,
        cand & (~cur_vis[None, :, :]) & passable[None, :, :],
    )
    return jnp.where(opp_alive[:, None, None], after_obs, False)


def step(state: EnvState, actions: jax.Array) -> EnvState:
    """Advance one turn across PHASE_PLACE_VIP, PHASE_WALLS, PHASE_SPAWN_DEF, or PHASE_PLAY.

    Args:
        state: Current EnvState.
        actions: (N_AGENTS,) int32.
            - PHASE_PLACE_VIP: actions[0] is flat spawn index (cell * 4 + facing) for the VIP.
            - PHASE_WALLS: actions[:WALLS_PER_SETUP_TURN] are flat wall indices.
            - PHASE_SPAWN_DEF: actions[0] is flat spawn index (cell * 4 + facing) for a guard.
            - PHASE_PLAY: actions are in 0..12; only active_team's living dudes act.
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
    v_facing = jnp.where(
        can_place_vip, state.facing.at[VIP_INDEX].set(vf_c), state.facing
    )
    v_alive = jnp.where(can_place_vip, state.alive.at[VIP_INDEX].set(True), state.alive)
    v_def_placed = jnp.where(can_place_vip, jnp.int32(1), state.def_placed)
    has_walls = jnp.sum(state.budget) > 0
    needs_guards = state.n_defenders > 1
    v_after_phase = jnp.where(
        has_walls,
        jnp.int32(PHASE_WALLS),
        jnp.where(needs_guards, jnp.int32(PHASE_SPAWN_DEF), jnp.int32(PHASE_PLAY)),
    )
    v_after_team = jnp.where(
        has_walls | needs_guards, jnp.int32(TEAM_DEFEND), jnp.int32(TEAM_ATTACK)
    )
    v_next_phase = jnp.where(can_place_vip, v_after_phase, jnp.int32(PHASE_PLACE_VIP))
    v_next_team = jnp.where(can_place_vip, v_after_team, jnp.int32(TEAM_DEFEND))

    # --- 1. PHASE_WALLS ---
    w_grid, w_budget, w_group = _apply_wall_stroke(state, actions[0], actions[1])
    walls_done = is_walls & (~state.done) & (jnp.sum(w_budget) <= 0)
    w_reachable = _maybe_compute_reachable(w_grid, state.reachable, walls_done)
    w_vip_y, w_vip_x = state.pos[VIP_INDEX, 0], state.pos[VIP_INDEX, 1]
    w_vip_reachable = w_reachable[w_vip_y, w_vip_x]
    w_vip_cell = (_YS == w_vip_y) & (_XS == w_vip_x) & state.alive[VIP_INDEX]
    n_valid_guard_cells = jnp.sum(
        w_reachable & (w_grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~w_vip_cell)
    )
    sealed_forfeit = walls_done & (
        (~w_vip_reachable) | (n_valid_guard_cells < (state.n_defenders - 1))
    )

    w_next_phase = jnp.where(
        walls_done & (~sealed_forfeit),
        jnp.where(needs_guards, jnp.int32(PHASE_SPAWN_DEF), jnp.int32(PHASE_PLAY)),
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
    agent_slot = jnp.clip(
        MAX_ATTACKERS + state.def_placed, MAX_ATTACKERS, MAX_AGENTS - 1
    )
    s_pos = jnp.where(
        can_spawn,
        state.pos.at[agent_slot].set(jnp.array([sy_c, sx_c], dtype=jnp.int32)),
        state.pos,
    )
    s_facing = jnp.where(can_spawn, state.facing.at[agent_slot].set(sf_c), state.facing)
    s_alive = jnp.where(can_spawn, state.alive.at[agent_slot].set(True), state.alive)
    s_def_placed = jnp.where(can_spawn, state.def_placed + 1, state.def_placed)
    spawn_done = s_def_placed >= state.n_defenders
    s_next_phase = jnp.where(
        spawn_done, jnp.int32(PHASE_PLAY), jnp.int32(PHASE_SPAWN_DEF)
    )
    s_next_team = jnp.where(spawn_done, jnp.int32(TEAM_ATTACK), jnp.int32(TEAM_DEFEND))

    # --- 3. PHASE_PLAY ---
    is_active_team = (state.team == state.active_team) & state.alive
    # Decode packed play actions: act = move_act * N_ROT_ACTIONS + rot_act
    move_act = actions // N_ROT_ACTIONS
    rot_act = actions % N_ROT_ACTIONS

    # Decrement rotation & movement cooldowns on the active team's turn
    p_rot_cd_dec = jnp.where(
        is_active_team & (state.rot_cd > 0), state.rot_cd - 1, state.rot_cd
    )
    p_move_cd_dec = jnp.where(
        is_active_team & (state.move_cd > 0), state.move_cd - 1, state.move_cd
    )

    # Simultaneous rotation (only triggers cooldown when facing actually changes)
    wants_rot = (
        is_active_team
        & (rot_act < ROT_KEEP)
        & (rot_act != state.facing)
        & (state.rot_cd == 0)
    )
    p_facing = jnp.where(wants_rot, rot_act, state.facing)
    rot_cd_cost = jnp.where(
        _IS_VIP,
        jnp.int32(VIP_ROT_COOLDOWN),
        jnp.where(
            state.team == TEAM_DEFEND,
            jnp.int32(DEF_ROT_COOLDOWN),
            jnp.int32(ATK_ROT_COOLDOWN),
        ),
    )
    p_rot_cd = jnp.where(
        wants_rot, jnp.maximum(p_rot_cd_dec, rot_cd_cost), p_rot_cd_dec
    )

    # Simultaneous movement (VIP has movement cooldown; non-VIPs can move every turn)
    is_move = is_active_team & (move_act < N_MOVE_DIRS) & (state.move_cd == 0)
    move_dir = jnp.where(is_move, move_act, 0)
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

    # Reject moves into any living ally (no tile sharing for either team).
    # Stepping into an enemy is allowed and resolves contact combat below.
    eye = jnp.eye(MAX_AGENTS, dtype=jnp.bool_)
    other_alive = (~eye) & state.alive[None, :]
    is_ally_other = other_alive & (state.team[:, None] == state.team[None, :])

    hits_existing = jnp.any(
        (cand_pos[:, None, 0] == state.pos[None, :, 0])
        & (cand_pos[:, None, 1] == state.pos[None, :, 1])
        & is_ally_other,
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
    move_cd_cost = jnp.where(_IS_VIP, jnp.int32(VIP_MOVE_COOLDOWN), jnp.int32(0))
    p_move_cd = jnp.where(
        can_move, jnp.maximum(p_move_cd_dec, move_cd_cost), p_move_cd_dec
    )

    # Contact combat:
    # - Attacker steps into non-blocking Defender (guard or VIP) -> Defender dies
    # - Attacker steps into blocking Defender -> Attacker dies
    # - Defender (guard or VIP) steps into Attacker -> Defender dies (moving drops blocker status)
    is_blocker = is_blocker_mask(state)
    atk_moved = can_move & (state.team == TEAM_ATTACK)
    atk_hit_def = (
        atk_moved[:, None]
        & (p_pos[:, None, 0] == state.pos[None, :, 0])
        & (p_pos[:, None, 1] == state.pos[None, :, 1])
        & (state.team[None, :] == TEAM_DEFEND)
        & state.alive[None, :]
    )
    atk_died_on_blocker = jnp.any(atk_hit_def & is_blocker[None, :], axis=1)
    def_died_to_atk = jnp.any(atk_hit_def & (~is_blocker[None, :]), axis=0)

    def_moved = can_move & (state.team == TEAM_DEFEND)
    def_hit_atk = (
        def_moved[:, None]
        & (p_pos[:, None, 0] == state.pos[None, :, 0])
        & (p_pos[:, None, 1] == state.pos[None, :, 1])
        & (state.team[None, :] == TEAM_ATTACK)
        & state.alive[None, :]
    )
    def_died_to_contact = jnp.any(def_hit_atk, axis=1)

    p_alive = (
        state.alive
        & (~atk_died_on_blocker)
        & (~def_died_to_atk)
        & (~def_died_to_contact)
    )
    p_dead = state.dead | (state.alive & (~p_alive))

    # Update consecutive stationary turns for living non-VIP defenders on Defense's turn
    is_active_guard = (
        is_active_team & (state.team == TEAM_DEFEND) & (~_IS_VIP) & p_alive
    )
    p_stationary = jnp.where(
        is_active_guard,
        jnp.where(can_move, jnp.int32(0), state.stationary_turns + 1),
        jnp.where(p_alive, state.stationary_turns, jnp.int32(0)),
    )

    p_play_turn = state.play_turn + 1
    vip_dead = ~p_alive[VIP_INDEX]
    all_atk_dead = ~jnp.any(p_alive[:MAX_ATTACKERS])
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
    next_wall_group = jnp.where(is_walls, w_group, state.wall_group)
    next_reachable = jnp.where(is_walls, w_reachable, state.reachable)
    next_pos = jnp.where(
        is_place_vip,
        v_pos,
        jnp.where(is_spawn, s_pos, jnp.where(is_play, p_pos, state.pos)),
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
    next_dead = jnp.where(is_play, p_dead, state.dead)
    next_rot_cd = jnp.where(is_play, p_rot_cd, state.rot_cd)
    next_move_cd = jnp.where(is_play, p_move_cd, state.move_cd)
    next_stationary = jnp.where(is_play, p_stationary, state.stationary_turns)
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
        jnp.where(
            is_walls, w_next_phase, jnp.where(is_spawn, s_next_phase, state.phase)
        ),
    )
    next_budget = jnp.where(is_walls, w_budget, state.budget)
    next_def_placed = jnp.where(
        is_place_vip, v_def_placed, jnp.where(is_spawn, s_def_placed, state.def_placed)
    )
    next_turn = state.turn + 1
    next_play_turn = jnp.where(is_play, p_play_turn, state.play_turn)
    next_winner = jnp.where(
        is_walls, w_winner, jnp.where(is_play, p_winner, state.winner)
    )
    next_done = jnp.where(
        is_walls, w_done, jnp.where(is_play, p_done, jnp.bool_(False))
    )
    next_vis = compute_all_visibility(
        next_grid, next_pos, next_facing, alive=next_alive
    )
    atk_cur_vis = jnp.any(next_vis[:MAX_ATTACKERS], axis=0)
    def_cur_vis = jnp.any(next_vis[MAX_ATTACKERS:], axis=0)
    in_play = next_phase == PHASE_PLAY
    entering_play = (~is_play) & in_play
    next_atk_explored = jnp.where(
        in_play,
        state.atk_explored | atk_cur_vis,
        state.atk_explored,
    )

    zero_f = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    zero_b = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)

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

    # Per-dude sound belief miasma masks (direction-agnostic, 0/1, zeroed on death)
    known_passable = ~(next_atk_explored & (next_grid != TILE_EMPTY))
    full_passable = next_grid == TILE_EMPTY
    def_just_moved = is_play & (state.active_team == TEAM_DEFEND)
    atk_just_moved = is_play & (state.active_team == TEAM_ATTACK)

    vip_y, vip_x, vip_f = (
        next_pos[VIP_INDEX, 0],
        next_pos[VIP_INDEX, 1],
        next_facing[VIP_INDEX],
    )
    vip_exact_2d = zero_b.at[vip_y, vip_x].set(next_alive[VIP_INDEX])
    vip_init_2d = vip_exact_2d if VIP_REVEALED_AT_START else _DEF_GUARD_INIT_MASK[0]
    atk_poss_after_vip = state.atk_def_possible.at[0].set(vip_init_2d)
    atk_poss_setup = jnp.where(is_place_vip, atk_poss_after_vip, state.atk_def_possible)
    # On entering PHASE_PLAY, guards (ch 1..) start as 1 everywhere outside attacker spawn; ch 0 keeps VIP init.
    atk_poss_entry = _DEF_GUARD_INIT_MASK.at[0].set(atk_poss_setup[0])
    atk_poss_base = jnp.where(entering_play, atk_poss_entry, atk_poss_setup)
    # VIP miasma dilates on public cadence 1/(VIP_MOVE_COOLDOWN+1) since last sighting (sound + zero-leak)
    vip_dilate = def_just_moved & (
        (state.vip_unseen_def_turns % (VIP_MOVE_COOLDOWN + 1)) == 0
    )
    def_dilate_per_unit = (
        jnp.full((MAX_DEFENDERS,), def_just_moved, dtype=jnp.bool_)
        .at[0]
        .set(vip_dilate)[:, None, None]
    )
    atk_poss_play = _update_per_dude_possible(
        atk_poss_base,
        def_dilate_per_unit,
        known_passable,
        atk_cur_vis,
        next_pos[MAX_ATTACKERS:],
        next_alive[MAX_ATTACKERS:],
    )
    next_atk_def_possible = jnp.where(in_play, atk_poss_play, atk_poss_setup)

    vip_seen_now = next_alive[VIP_INDEX] & atk_cur_vis[vip_y, vip_x]
    next_vip_unseen = jnp.where(
        in_play,
        jnp.where(
            vip_seen_now,
            jnp.int32(0),
            jnp.where(
                def_just_moved,
                state.vip_unseen_def_turns + 1,
                state.vip_unseen_def_turns,
            ),
        ),
        jnp.int32(0),
    )

    def_poss_play = _update_per_dude_possible(
        state.def_atk_possible,
        atk_just_moved,
        full_passable,
        def_cur_vis,
        next_pos[:MAX_ATTACKERS],
        next_alive[:MAX_ATTACKERS],
    )
    next_def_atk_possible = jnp.where(in_play, def_poss_play, state.def_atk_possible)

    # Per-dude directional decaying heatmaps (vision only; zeroed on death; VIP initial placement held until PHASE_PLAY)
    heat_decay = jnp.where(is_play, jnp.float32(HEATMAP_DECAY), jnp.float32(1.0))
    vip_init_heat = (
        jnp.zeros((4, GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
        .at[vip_f, vip_y, vip_x]
        .set(next_alive[VIP_INDEX].astype(jnp.float32))
        if VIP_REVEALED_AT_START
        else jnp.zeros((4, GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    )
    atk_heat_setup = jnp.where(
        is_place_vip,
        state.atk_enemy_heat.at[0].set(vip_init_heat),
        state.atk_enemy_heat,
    )
    atk_heat_play = _update_per_dude_heat(
        atk_heat_setup,
        atk_cur_vis,
        next_pos[MAX_ATTACKERS:],
        next_facing[MAX_ATTACKERS:],
        next_alive[MAX_ATTACKERS:],
        heat_decay,
    )
    next_atk_enemy_heat = jnp.where(in_play, atk_heat_play, atk_heat_setup)

    def_heat_play = _update_per_dude_heat(
        state.def_enemy_heat,
        def_cur_vis,
        next_pos[:MAX_ATTACKERS],
        next_facing[:MAX_ATTACKERS],
        next_alive[:MAX_ATTACKERS],
        heat_decay,
    )
    next_def_enemy_heat = jnp.where(in_play, def_heat_play, state.def_enemy_heat)

    already_done = state.done
    return EnvState(
        grid=jnp.where(already_done, state.grid, next_grid),
        wall_group=jnp.where(already_done, state.wall_group, next_wall_group),
        reachable=jnp.where(already_done, state.reachable, next_reachable),
        atk_explored=jnp.where(already_done, state.atk_explored, next_atk_explored),
        atk_vis_recency=jnp.where(
            already_done, state.atk_vis_recency, next_atk_vis_recency
        ),
        def_vis_recency=jnp.where(
            already_done, state.def_vis_recency, next_def_vis_recency
        ),
        atk_def_possible=jnp.where(
            already_done, state.atk_def_possible, next_atk_def_possible
        ),
        def_atk_possible=jnp.where(
            already_done, state.def_atk_possible, next_def_atk_possible
        ),
        atk_enemy_heat=jnp.where(
            already_done, state.atk_enemy_heat, next_atk_enemy_heat
        ),
        def_enemy_heat=jnp.where(
            already_done, state.def_enemy_heat, next_def_enemy_heat
        ),
        pos=jnp.where(already_done, state.pos, next_pos),
        facing=jnp.where(already_done, state.facing, next_facing),
        alive=jnp.where(already_done, state.alive, next_alive),
        dead=jnp.where(already_done, state.dead, next_dead),
        rot_cd=jnp.where(already_done, state.rot_cd, next_rot_cd),
        move_cd=jnp.where(already_done, state.move_cd, next_move_cd),
        stationary_turns=jnp.where(
            already_done, state.stationary_turns, next_stationary
        ),
        team=state.team,
        n_attackers=state.n_attackers,
        n_defenders=state.n_defenders,
        active_team=jnp.where(already_done, state.active_team, next_active_team),
        phase=jnp.where(already_done, state.phase, next_phase),
        budget=jnp.where(already_done, state.budget, next_budget),
        def_placed=jnp.where(already_done, state.def_placed, next_def_placed),
        turn=jnp.where(already_done, state.turn, next_turn),
        play_turn=jnp.where(already_done, state.play_turn, next_play_turn),
        max_turns=state.max_turns,
        winner=jnp.where(already_done, state.winner, next_winner),
        done=already_done | next_done,
        vis=jnp.where(
            already_done,
            state.vis,
            jnp.where(in_play, next_vis, jnp.zeros_like(next_vis)),
        ),
        vip_unseen_def_turns=jnp.where(
            already_done, state.vip_unseen_def_turns, next_vip_unseen
        ),
    )


def step_setup(state: EnvState, actions: jax.Array) -> EnvState:
    """Fast setup-only step (PHASE_PLACE_VIP / PHASE_WALLS / PHASE_SPAWN_DEF).

    Skips PHASE_PLAY physics, raycast visibility, belief miasma, and heatmaps
    (all of which are initialized fresh by clone_setup_for_playout before play).
    """
    is_place_vip = state.phase == PHASE_PLACE_VIP
    is_walls = state.phase == PHASE_WALLS
    is_spawn = state.phase == PHASE_SPAWN_DEF

    # --- 0. PHASE_PLACE_VIP ---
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
    v_facing = jnp.where(
        can_place_vip, state.facing.at[VIP_INDEX].set(vf_c), state.facing
    )
    v_alive = jnp.where(can_place_vip, state.alive.at[VIP_INDEX].set(True), state.alive)
    v_def_placed = jnp.where(can_place_vip, jnp.int32(1), state.def_placed)
    has_walls = jnp.sum(state.budget) > 0
    needs_guards = state.n_defenders > 1
    v_after_phase = jnp.where(
        has_walls,
        jnp.int32(PHASE_WALLS),
        jnp.where(needs_guards, jnp.int32(PHASE_SPAWN_DEF), jnp.int32(PHASE_PLAY)),
    )
    v_after_team = jnp.where(
        has_walls | needs_guards, jnp.int32(TEAM_DEFEND), jnp.int32(TEAM_ATTACK)
    )
    v_next_phase = jnp.where(can_place_vip, v_after_phase, jnp.int32(PHASE_PLACE_VIP))
    v_next_team = jnp.where(can_place_vip, v_after_team, jnp.int32(TEAM_DEFEND))

    # --- 1. PHASE_WALLS ---
    w_grid, w_budget, w_group = _apply_wall_stroke(state, actions[0], actions[1])
    walls_done = is_walls & (~state.done) & (jnp.sum(w_budget) <= 0)
    w_reachable = _maybe_compute_reachable(w_grid, state.reachable, walls_done)
    w_vip_y, w_vip_x = state.pos[VIP_INDEX, 0], state.pos[VIP_INDEX, 1]
    w_vip_reachable = w_reachable[w_vip_y, w_vip_x]
    w_vip_cell = (_YS == w_vip_y) & (_XS == w_vip_x) & state.alive[VIP_INDEX]
    n_valid_guard_cells = jnp.sum(
        w_reachable & (w_grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~w_vip_cell)
    )
    sealed_forfeit = walls_done & (
        (~w_vip_reachable) | (n_valid_guard_cells < (state.n_defenders - 1))
    )
    w_next_phase = jnp.where(
        walls_done & (~sealed_forfeit),
        jnp.where(needs_guards, jnp.int32(PHASE_SPAWN_DEF), jnp.int32(PHASE_PLAY)),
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
    agent_slot = jnp.clip(
        MAX_ATTACKERS + state.def_placed, MAX_ATTACKERS, MAX_AGENTS - 1
    )
    s_pos = jnp.where(
        can_spawn,
        state.pos.at[agent_slot].set(jnp.array([sy_c, sx_c], dtype=jnp.int32)),
        state.pos,
    )
    s_facing = jnp.where(can_spawn, state.facing.at[agent_slot].set(sf_c), state.facing)
    s_alive = jnp.where(can_spawn, state.alive.at[agent_slot].set(True), state.alive)
    s_def_placed = jnp.where(can_spawn, state.def_placed + 1, state.def_placed)
    spawn_done = s_def_placed >= state.n_defenders
    s_next_phase = jnp.where(
        spawn_done, jnp.int32(PHASE_PLAY), jnp.int32(PHASE_SPAWN_DEF)
    )
    s_next_team = jnp.where(spawn_done, jnp.int32(TEAM_ATTACK), jnp.int32(TEAM_DEFEND))

    # Combine setup phases (if already in PHASE_PLAY or done, leave state unchanged)
    active_setup = (~state.done) & (is_place_vip | is_walls | is_spawn)
    next_grid = jnp.where(is_walls, w_grid, state.grid)
    next_wall_group = jnp.where(is_walls, w_group, state.wall_group)
    next_reachable = jnp.where(is_walls, w_reachable, state.reachable)
    next_budget = jnp.where(is_walls, w_budget, state.budget)
    next_pos = jnp.where(is_place_vip, v_pos, jnp.where(is_spawn, s_pos, state.pos))
    next_facing = jnp.where(
        is_place_vip, v_facing, jnp.where(is_spawn, s_facing, state.facing)
    )
    next_alive = jnp.where(
        is_place_vip, v_alive, jnp.where(is_spawn, s_alive, state.alive)
    )
    next_def_placed = jnp.where(
        is_place_vip, v_def_placed, jnp.where(is_spawn, s_def_placed, state.def_placed)
    )
    next_phase = jnp.where(
        is_place_vip, v_next_phase, jnp.where(is_walls, w_next_phase, s_next_phase)
    )
    next_active_team = jnp.where(
        is_place_vip, v_next_team, jnp.where(is_walls, w_next_team, s_next_team)
    )
    next_winner = jnp.where(is_walls, w_winner, state.winner)
    next_done = jnp.where(is_walls, w_done, jnp.bool_(False))
    next_turn = state.turn + 1

    return state._replace(
        grid=jnp.where(active_setup, next_grid, state.grid),
        wall_group=jnp.where(active_setup, next_wall_group, state.wall_group),
        reachable=jnp.where(active_setup, next_reachable, state.reachable),
        pos=jnp.where(active_setup, next_pos, state.pos),
        facing=jnp.where(active_setup, next_facing, state.facing),
        alive=jnp.where(active_setup, next_alive, state.alive),
        active_team=jnp.where(active_setup, next_active_team, state.active_team),
        phase=jnp.where(active_setup, next_phase, state.phase),
        budget=jnp.where(active_setup, next_budget, state.budget),
        def_placed=jnp.where(active_setup, next_def_placed, state.def_placed),
        turn=jnp.where(active_setup, next_turn, state.turn),
        winner=jnp.where(active_setup, next_winner, state.winner),
        done=state.done | (active_setup & next_done),
    )


def auto_reset_step(
    state: EnvState,
    actions: jax.Array,
    reset_key: jax.Array,
    max_turns: int = DEFAULT_MAX_TURNS,
    wall_budget=None,
    min_attackers: int = MAX_ATTACKERS,
    max_attackers: int = MAX_ATTACKERS,
    min_defenders: int = MAX_DEFENDERS,
    max_defenders: int = MAX_DEFENDERS,
    def_places_vip: bool = DEF_PLACES_VIP,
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
    if min_attackers == max_attackers and min_defenders == max_defenders:
        n_atk = max_attackers
        n_def = max_defenders
        k_rst = reset_key
    else:
        k_rst, k_na, k_nd = jax.random.split(reset_key, 3)
        n_atk = jax.random.randint(
            k_na, (), min_attackers, max_attackers + 1, dtype=jnp.int32
        )
        n_def = jax.random.randint(
            k_nd, (), min_defenders, max_defenders + 1, dtype=jnp.int32
        )
    fresh = reset(
        k_rst,
        max_turns=max_turns,
        wall_budget=wall_budget,
        n_attackers=n_atk,
        n_defenders=n_def,
        def_places_vip=def_places_vip,
    )
    carry_state = jax.tree.map(lambda f, n: jnp.where(done, f, n), fresh, next_state)
    return carry_state, done, winner, final_play_turn, sealed_forfeit


def clone_setup_for_playout(state: EnvState, key: jax.Array) -> EnvState:
    """Re-randomize living attackers' spawn positions & facings on a post-setup EnvState.

    Preserves the exact built grid, VIP, and guard positions/facings while giving each
    reused playout fresh initial attacker placement, vision, exploration, and belief state.
    If the setup already forfeited (state.done == True), returns state unchanged.
    """
    k_atk, k_face = jax.random.split(key, 2)
    atk_live = state.alive[:MAX_ATTACKERS]

    inner = SPAWN_SIZE - 2
    _, atk_idx = jax.lax.top_k(
        jax.random.uniform(k_atk, (inner * inner,)), MAX_ATTACKERS
    )
    atk_spawn_pos = jnp.stack(
        [1 + atk_idx // inner, 1 + atk_idx % inner], axis=-1
    ).astype(jnp.int32)
    new_atk_pos = jnp.where(
        atk_live[:, None],
        atk_spawn_pos,
        jnp.zeros((MAX_ATTACKERS, 2), dtype=jnp.int32),
    )
    new_pos = state.pos.at[:MAX_ATTACKERS].set(new_atk_pos)
    new_atk_face = jax.random.randint(k_face, (MAX_ATTACKERS,), 0, 4, dtype=jnp.int32)
    new_facing = state.facing.at[:MAX_ATTACKERS].set(new_atk_face)

    new_vis = compute_all_visibility(state.grid, new_pos, new_facing, alive=state.alive)
    atk_cur_vis = jnp.any(new_vis[:MAX_ATTACKERS], axis=0)
    def_cur_vis = jnp.any(new_vis[MAX_ATTACKERS:], axis=0)

    new_atk_explored = atk_cur_vis
    new_atk_rec = atk_cur_vis.astype(jnp.float32)
    new_def_rec = def_cur_vis.astype(jnp.float32)

    known_passable = ~(new_atk_explored & (state.grid != TILE_EMPTY))
    full_passable = state.grid == TILE_EMPTY

    vip_y, vip_x, vip_f = (
        new_pos[VIP_INDEX, 0],
        new_pos[VIP_INDEX, 1],
        new_facing[VIP_INDEX],
    )
    zero_b = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    vip_exact_2d = zero_b.at[vip_y, vip_x].set(state.alive[VIP_INDEX])
    atk_poss_base = (
        _DEF_GUARD_INIT_MASK.at[0].set(vip_exact_2d)
        if VIP_REVEALED_AT_START
        else _DEF_GUARD_INIT_MASK
    )
    new_atk_def_possible = _update_per_dude_possible(
        atk_poss_base,
        jnp.bool_(False),
        known_passable,
        atk_cur_vis,
        new_pos[MAX_ATTACKERS:],
        state.alive[MAX_ATTACKERS:],
    )
    def_poss_base = jnp.where(
        atk_live[:, None, None], _IN_ATK_SPAWN_INNER[None, :, :], jnp.bool_(False)
    )
    new_def_atk_possible = _update_per_dude_possible(
        def_poss_base,
        jnp.bool_(False),
        full_passable,
        def_cur_vis,
        new_pos[:MAX_ATTACKERS],
        state.alive[:MAX_ATTACKERS],
    )

    vip_init_heat = (
        jnp.zeros((4, GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
        .at[vip_f, vip_y, vip_x]
        .set(state.alive[VIP_INDEX].astype(jnp.float32))
        if VIP_REVEALED_AT_START
        else jnp.zeros((4, GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    )
    atk_heat_base = jnp.zeros_like(state.atk_enemy_heat).at[0].set(vip_init_heat)
    new_atk_enemy_heat = _update_per_dude_heat(
        atk_heat_base,
        atk_cur_vis,
        new_pos[MAX_ATTACKERS:],
        new_facing[MAX_ATTACKERS:],
        state.alive[MAX_ATTACKERS:],
        jnp.float32(1.0),
    )
    new_def_enemy_heat = _update_per_dude_heat(
        jnp.zeros_like(state.def_enemy_heat),
        def_cur_vis,
        new_pos[:MAX_ATTACKERS],
        new_facing[:MAX_ATTACKERS],
        state.alive[:MAX_ATTACKERS],
        jnp.float32(1.0),
    )

    cloned = state._replace(
        pos=new_pos,
        facing=new_facing,
        vis=new_vis,
        atk_explored=new_atk_explored,
        atk_vis_recency=new_atk_rec,
        def_vis_recency=new_def_rec,
        atk_def_possible=new_atk_def_possible,
        def_atk_possible=new_def_atk_possible,
        atk_enemy_heat=new_atk_enemy_heat,
        def_enemy_heat=new_def_enemy_heat,
        vip_unseen_def_turns=jnp.int32(0),
    )
    return jax.tree.map(lambda o, c: jnp.where(state.done, o, c), state, cloned)
