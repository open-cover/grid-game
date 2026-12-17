"""High-throughput pure-JAX 3-network Pure-Spatial U-Net + 2D-RoPE Transformer policies.

Three completely independent networks with strict information hygiene and ZERO token-only inputs:
- `params["atk"]`   (`atk_play`):  Pure-spatial (30, 30, 57) -> U-Net + 10x10 2D-RoPE Transformer
  -> exact per-unit cell readout via ally_live mask -> shared Attack action MLP + value head.
- `params["def"]`   (`def_play`):  Pure-spatial (30, 30, 56) -> U-Net + 10x10 2D-RoPE Transformer
  -> exact per-unit cell readout via ally_live mask -> dedicated VIP MLP + shared Guard MLP + value.
- `params["setup"]` (`def_setup`): Pure-spatial (30, 30, 37) -> U-Net + 10x10 2D-RoPE Transformer
  -> 1-wall-per-step 8-adjacent stroke wall head (cell + 1-way dir + new_group gate),
     guard spawn head, and setup value head.
"""

from dataclasses import dataclass
import math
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
    MOVE_DY,
    MOVE_DX,
    N_MOVE_DIRS,
    ACTION_STAY,
    N_MOVE_ACTIONS,
    ROT_KEEP,
    N_ROT_ACTIONS,
    ATK_ROT_COOLDOWN,
    DEF_ROT_COOLDOWN,
    VIP_MOVE_COOLDOWN,
    DEF_BLOCKER_TURNS,
    DEF_BLOCKER_MAX_TURNS,
    N_WALL_TYPES,
    TEAM_ATTACK,
    VIP_INDEX,
    TILE_EMPTY,
    TILE_OPAQUE,
    TILE_GLASS_2WAY,
    TILE_ONEWAY_N,
    TILE_ONEWAY_E,
    TILE_ONEWAY_S,
    TILE_ONEWAY_W,
    PHASE_PLACE_VIP,
    PHASE_WALLS,
    PHASE_SPAWN_DEF,
    PHASE_PLAY,
    BUDGET_OPAQUE,
    BUDGET_GLASS_2WAY,
    BUDGET_ONEWAY,
    SETUP_NEW_GROUP_MAGNET_P,
    PATCH_SIZE,
    EMBED_DIM,
    NUM_HEADS,
    FINE_CHANNELS,
)
from env import (
    EnvState,
    active_wall_bucket,
    dilate_8,
    is_blocker_mask,
)

N_PLAY_HEAD_LOGITS = N_MOVE_ACTIONS + N_ROT_ACTIONS  # 9 + 5 = 14

# Pure-spatial channel counts (zero token-only inputs)
# Attack play: vis, explored, recency, 6 known walls, atk_spawn (10)
#            + ally_live (MAX_ATTACKERS * 4) + ally_dead (MAX_ATTACKERS)
#            + enemy_heat (MAX_DEFENDERS * 4) + enemy_possible (MAX_DEFENDERS) + enemy_dead (MAX_DEFENDERS)
#            + time_frac, ally_rot_cd_map, visible_enemy_blockers (3)
ATK_OBS_CHANNELS = 10 + 5 * MAX_ATTACKERS + 6 * MAX_DEFENDERS + 3  # 57
ATK_ALLY_LIVE_START = 10

# Defense play: vis, recency, 6 full walls, atk_spawn (9)
#             + ally_live (MAX_DEFENDERS * 4) + ally_dead (MAX_DEFENDERS)
#             + enemy_heat (MAX_ATTACKERS * 4) + enemy_possible (MAX_ATTACKERS) + enemy_dead (MAX_ATTACKERS)
#             + time_frac, ally_rot_cd_map, ally_move_cd_map, ally_blocker_map, ally_stat_frac_map (5)
DEF_OBS_CHANNELS = 9 + 5 * MAX_DEFENDERS + 6 * MAX_ATTACKERS + 5  # 58
DEF_ALLY_LIVE_START = 9

# Defense setup: 6 full walls, atk_spawn, reachable, wall_group, wall_adj (10)
#              + ally_live (MAX_DEFENDERS * 4) + ally_dead (MAX_DEFENDERS)
#              + active_bucket_oh (3) + budget_frac (3) + is_spawn_phase (1)
SETUP_OBS_CHANNELS = 10 + 5 * MAX_DEFENDERS + 7  # 37

GRID_DOWN = GRID_SIZE // PATCH_SIZE  # 30 // 3 = 10
NUM_GLOBAL_TOKENS = GRID_DOWN * GRID_DOWN  # 100

_ATK_MAX_ROT_CD = float(max(1, ATK_ROT_COOLDOWN))
_DEF_MAX_ROT_CD = float(max(1, DEF_ROT_COOLDOWN))
_VIP_MAX_MOVE_CD = float(max(1, VIP_MOVE_COOLDOWN))
_DEF_MAX_STAT_TURNS = float(max(1, DEF_BLOCKER_TURNS + DEF_BLOCKER_MAX_TURNS))

_YS = jnp.arange(GRID_SIZE)[:, None]
_XS = jnp.arange(GRID_SIZE)[None, :]
_IN_ATK_SPAWN = (_YS < SPAWN_SIZE) & (_XS < SPAWN_SIZE)
_IN_VIP_FORBIDDEN = (_YS < SPAWN_SIZE + VIP_SPAWN_MIN_DIST) & (
    _XS < SPAWN_SIZE + VIP_SPAWN_MIN_DIST
)
_ATK_SPAWN_F32 = _IN_ATK_SPAWN.astype(jnp.float32)

# Static CoordConv channels in [-1, 1]
_COORD_Y = jnp.broadcast_to(
    jnp.linspace(-1.0, 1.0, GRID_SIZE, dtype=jnp.float32)[:, None],
    (GRID_SIZE, GRID_SIZE),
)
_COORD_X = jnp.broadcast_to(
    jnp.linspace(-1.0, 1.0, GRID_SIZE, dtype=jnp.float32)[None, :],
    (GRID_SIZE, GRID_SIZE),
)
_COORD_CONV = jnp.stack([_COORD_Y, _COORD_X], axis=-1)  # (30, 30, 2)

_BUDGET_NORM = jnp.array(
    [max(1, BUDGET_OPAQUE), max(1, BUDGET_GLASS_2WAY), max(1, BUDGET_ONEWAY)],
    dtype=jnp.float32,
)
_DEF_IS_VIP_BOOL = jnp.arange(MAX_DEFENDERS, dtype=jnp.int32) == (
    VIP_INDEX - MAX_ATTACKERS
)
_BIT_WEIGHTS = jnp.uint32(1) << jnp.arange(GRID_SIZE, dtype=jnp.uint32)
_MOVE_DY = jnp.array(MOVE_DY, dtype=jnp.int32)
_MOVE_DX = jnp.array(MOVE_DX, dtype=jnp.int32)

# Magnet log-probs for new_group Bernoulli gate
_MAG_NG_LP1 = math.log(max(1e-6, min(1.0 - 1e-6, SETUP_NEW_GROUP_MAGNET_P)))
_MAG_NG_LP0 = math.log(max(1e-6, min(1.0 - 1e-6, 1.0 - SETUP_NEW_GROUP_MAGNET_P)))


def _pack_bool_grid(mask: jax.Array) -> jax.Array:
    """Pack (..., 30, 30) bool grid into (..., 30) uint32 row bitmask."""
    return jnp.sum(mask.astype(jnp.uint32) * _BIT_WEIGHTS, axis=-1)


def _unpack_bool_grid(bits: jax.Array) -> jax.Array:
    """Unpack (..., 30) uint32 row bitmask -> (..., 30, 30) bool grid."""
    return (bits[..., None] & _BIT_WEIGHTS) != 0


def _pack_u8_unit(x: jax.Array) -> jax.Array:
    """Quantize [0, 1] float32 grid -> uint8."""
    return jnp.clip(jnp.rint(x * 255.0), 0.0, 255.0).astype(jnp.uint8)


def _unpack_u8_unit(u: jax.Array) -> jax.Array:
    """Dequantize uint8 grid -> [0, 1] float32."""
    return u.astype(jnp.float32) * (1.0 / 255.0)


@dataclass(frozen=True)
class NetConfig:
    fine_channels: int = FINE_CHANNELS
    stem_blocks: int = 1
    embed_dim: int = EMBED_DIM
    num_heads: int = NUM_HEADS
    num_layers: int = 1
    mlp_mult: int = 2
    use_bf16: bool = False


NET_SIZES: dict[str, NetConfig] = {
    "tiny": NetConfig(
        fine_channels=16,
        stem_blocks=1,
        embed_dim=32,
        num_heads=4,
        num_layers=1,
        mlp_mult=2,
        use_bf16=False,
    ),
    "small": NetConfig(
        fine_channels=32,
        stem_blocks=2,
        embed_dim=128,
        num_heads=4,
        num_layers=3,
        mlp_mult=3,
        use_bf16=True,
    ),
    "base": NetConfig(
        fine_channels=48,
        stem_blocks=2,
        embed_dim=192,
        num_heads=6,
        num_layers=4,
        mlp_mult=3,
        use_bf16=True,
    ),
    "large": NetConfig(
        fine_channels=64,
        stem_blocks=3,
        embed_dim=256,
        num_heads=8,
        num_layers=6,
        mlp_mult=3,
        use_bf16=True,
    ),
}


# --- Compact Information-Hygienic Observations ---


class AtkObs(NamedTuple):
    """Strictly Attack-only compact play observation."""

    known_grid: jax.Array  # (H, W) uint8 (masked by atk_explored)
    team_vis_bits: jax.Array  # (H,) uint32
    atk_explored_bits: jax.Array  # (H,) uint32
    vis_recency: jax.Array  # (H, W) uint8
    enemy_heat: jax.Array  # (MAX_DEFENDERS, 4, H, W) uint8
    enemy_possible_bits: jax.Array  # (MAX_DEFENDERS, H) uint32
    enemy_dead: jax.Array  # (MAX_DEFENDERS,) bool
    enemy_dead_pos: jax.Array  # (MAX_DEFENDERS, 2) int8
    ally_pos: jax.Array  # (MAX_ATTACKERS, 2) int8
    ally_facing: jax.Array  # (MAX_ATTACKERS,) int8
    ally_alive: jax.Array  # (MAX_ATTACKERS,) bool
    ally_dead: jax.Array  # (MAX_ATTACKERS,) bool
    ally_rot_cd: jax.Array  # (MAX_ATTACKERS,) int8
    enemy_blocker_bits: jax.Array  # (H,) uint32 (currently visible blocking defenders)
    play_turn: jax.Array  # () int16
    max_turns: jax.Array  # () int16


class DefObs(NamedTuple):
    """Strictly Defense-only compact play observation."""

    grid: jax.Array  # (H, W) uint8
    team_vis_bits: jax.Array  # (H,) uint32
    vis_recency: jax.Array  # (H, W) uint8
    enemy_heat: jax.Array  # (MAX_ATTACKERS, 4, H, W) uint8
    enemy_possible_bits: jax.Array  # (MAX_ATTACKERS, H) uint32
    enemy_dead: jax.Array  # (MAX_ATTACKERS,) bool
    enemy_dead_pos: jax.Array  # (MAX_ATTACKERS, 2) int8
    ally_pos: jax.Array  # (MAX_DEFENDERS, 2) int8
    ally_facing: jax.Array  # (MAX_DEFENDERS,) int8
    ally_alive: jax.Array  # (MAX_DEFENDERS,) bool
    ally_dead: jax.Array  # (MAX_DEFENDERS,) bool
    ally_rot_cd: jax.Array  # (MAX_DEFENDERS,) int8
    ally_move_cd: jax.Array  # (MAX_DEFENDERS,) int8
    ally_stationary: jax.Array  # (MAX_DEFENDERS,) int8
    play_turn: jax.Array  # () int16
    max_turns: jax.Array  # () int16


class SetupObs(NamedTuple):
    """Compact Defense setup observation (PHASE_WALLS and PHASE_SPAWN_DEF only)."""

    grid: jax.Array  # (H, W) uint8
    wall_group_bits: jax.Array  # (H,) uint32
    reachable_bits: jax.Array  # (H,) uint32
    ally_pos: jax.Array  # (MAX_DEFENDERS, 2) int8
    ally_facing: jax.Array  # (MAX_DEFENDERS,) int8
    ally_alive: jax.Array  # (MAX_DEFENDERS,) bool
    ally_dead: jax.Array  # (MAX_DEFENDERS,) bool
    phase: jax.Array  # () int8
    budget: jax.Array  # (3,) int16
    def_placed: jax.Array  # () int8


def extract_atk_obs(state: EnvState) -> AtkObs:
    """Extract strictly Attack-only compact play observation from EnvState."""
    atk_vis = jnp.any(state.vis[:MAX_ATTACKERS], axis=0)
    known_grid = jnp.where(state.atk_explored, state.grid, jnp.uint8(TILE_EMPTY))
    def_dead = state.dead[MAX_ATTACKERS:]
    def_dead_pos = jnp.where(
        def_dead[:, None], state.pos[MAX_ATTACKERS:], jnp.int32(0)
    ).astype(jnp.int8)
    def_blockers = is_blocker_mask(state)[MAX_ATTACKERS:]
    def_pos = state.pos[MAX_ATTACKERS:]
    blocker_grid = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    blocker_grid = blocker_grid.at[def_pos[:, 0], def_pos[:, 1]].max(def_blockers)
    vis_blocker_grid = blocker_grid & atk_vis

    return AtkObs(
        known_grid=known_grid,
        team_vis_bits=_pack_bool_grid(atk_vis),
        atk_explored_bits=_pack_bool_grid(state.atk_explored),
        vis_recency=_pack_u8_unit(state.atk_vis_recency),
        enemy_heat=_pack_u8_unit(state.atk_enemy_heat),
        enemy_possible_bits=_pack_bool_grid(state.atk_def_possible),
        enemy_dead=def_dead,
        enemy_dead_pos=def_dead_pos,
        ally_pos=state.pos[:MAX_ATTACKERS].astype(jnp.int8),
        ally_facing=state.facing[:MAX_ATTACKERS].astype(jnp.int8),
        ally_alive=state.alive[:MAX_ATTACKERS],
        ally_dead=state.dead[:MAX_ATTACKERS],
        ally_rot_cd=state.rot_cd[:MAX_ATTACKERS].astype(jnp.int8),
        enemy_blocker_bits=_pack_bool_grid(vis_blocker_grid),
        play_turn=state.play_turn.astype(jnp.int16),
        max_turns=state.max_turns.astype(jnp.int16),
    )


def extract_def_obs(state: EnvState) -> DefObs:
    """Extract strictly Defense-only compact play observation from EnvState."""
    def_vis = jnp.any(state.vis[MAX_ATTACKERS:], axis=0)
    atk_dead = state.dead[:MAX_ATTACKERS]
    atk_dead_pos = jnp.where(
        atk_dead[:, None], state.pos[:MAX_ATTACKERS], jnp.int32(0)
    ).astype(jnp.int8)

    return DefObs(
        grid=state.grid,
        team_vis_bits=_pack_bool_grid(def_vis),
        vis_recency=_pack_u8_unit(state.def_vis_recency),
        enemy_heat=_pack_u8_unit(state.def_enemy_heat),
        enemy_possible_bits=_pack_bool_grid(state.def_atk_possible),
        enemy_dead=atk_dead,
        enemy_dead_pos=atk_dead_pos,
        ally_pos=state.pos[MAX_ATTACKERS:].astype(jnp.int8),
        ally_facing=state.facing[MAX_ATTACKERS:].astype(jnp.int8),
        ally_alive=state.alive[MAX_ATTACKERS:],
        ally_dead=state.dead[MAX_ATTACKERS:],
        ally_rot_cd=state.rot_cd[MAX_ATTACKERS:].astype(jnp.int8),
        ally_move_cd=state.move_cd[MAX_ATTACKERS:].astype(jnp.int8),
        ally_stationary=state.stationary_turns[MAX_ATTACKERS:].astype(jnp.int8),
        play_turn=state.play_turn.astype(jnp.int16),
        max_turns=state.max_turns.astype(jnp.int16),
    )


def extract_setup_obs(state: EnvState) -> SetupObs:
    """Extract compact Defense setup observation from EnvState."""
    is_spawn = state.phase == PHASE_SPAWN_DEF
    zero_bits = jnp.zeros((GRID_SIZE,), dtype=jnp.uint32)
    return SetupObs(
        grid=state.grid,
        wall_group_bits=_pack_bool_grid(state.wall_group),
        reachable_bits=jnp.where(is_spawn, _pack_bool_grid(state.reachable), zero_bits),
        ally_pos=state.pos[MAX_ATTACKERS:].astype(jnp.int8),
        ally_facing=state.facing[MAX_ATTACKERS:].astype(jnp.int8),
        ally_alive=state.alive[MAX_ATTACKERS:],
        ally_dead=state.dead[MAX_ATTACKERS:],
        phase=state.phase.astype(jnp.int8),
        budget=state.budget.astype(jnp.int16),
        def_placed=state.def_placed.astype(jnp.int8),
    )


# --- Pure-Spatial Input Builders (30, 30, C) ---


def _build_ally_live_planes(
    ally_pos: jax.Array, ally_facing: jax.Array, ally_alive: jax.Array
) -> jax.Array:
    """Return (K * 4, H, W) float32 one-hot (identity x facing x cell) for living allies."""
    k = ally_pos.shape[0]
    idx = jnp.arange(k, dtype=jnp.int32)
    pos = ally_pos.astype(jnp.int32)
    fac = ally_facing.astype(jnp.int32)
    planes = jnp.zeros((k, 4, GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    planes = planes.at[idx, fac, pos[:, 0], pos[:, 1]].set(
        ally_alive.astype(jnp.float32)
    )
    return planes.reshape(k * 4, GRID_SIZE, GRID_SIZE)


def _build_dead_planes(dead_pos: jax.Array, dead_mask: jax.Array) -> jax.Array:
    """Return (K, H, W) float32 one-hot death squares for dead/pre-killed units."""
    k = dead_pos.shape[0]
    idx = jnp.arange(k, dtype=jnp.int32)
    pos = dead_pos.astype(jnp.int32)
    planes = jnp.zeros((k, GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    return planes.at[idx, pos[:, 0], pos[:, 1]].set(dead_mask.astype(jnp.float32))


def _stamp_unit_scalar(
    pos: jax.Array, alive: jax.Array, values: jax.Array
) -> jax.Array:
    """Stamp per-unit scalar values at living unit cells -> (H, W) float32."""
    p = pos.astype(jnp.int32)
    vals = jnp.where(alive, values, 0.0)
    return (
        jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
        .at[p[:, 0], p[:, 1]]
        .max(vals)
    )


def build_atk_spatial(obs: AtkObs) -> jax.Array:
    """Unpack AtkObs -> pure-spatial (30, 30, ATK_OBS_CHANNELS) float32."""
    obs_mask = _unpack_bool_grid(obs.team_vis_bits)
    explored = _unpack_bool_grid(obs.atk_explored_bits)

    base_planes = jnp.stack(
        [
            obs_mask.astype(jnp.float32),
            explored.astype(jnp.float32),
            _unpack_u8_unit(obs.vis_recency),
            (obs.known_grid == TILE_OPAQUE).astype(jnp.float32),
            (obs.known_grid == TILE_GLASS_2WAY).astype(jnp.float32),
            (obs.known_grid == TILE_ONEWAY_N).astype(jnp.float32),
            (obs.known_grid == TILE_ONEWAY_E).astype(jnp.float32),
            (obs.known_grid == TILE_ONEWAY_S).astype(jnp.float32),
            (obs.known_grid == TILE_ONEWAY_W).astype(jnp.float32),
            _ATK_SPAWN_F32,
        ],
        axis=0,
    )  # (10, H, W)
    ally_live = _build_ally_live_planes(obs.ally_pos, obs.ally_facing, obs.ally_alive)
    ally_dead = _build_dead_planes(obs.ally_pos, obs.ally_dead)
    enemy_heat = _unpack_u8_unit(obs.enemy_heat).reshape(
        MAX_DEFENDERS * 4, GRID_SIZE, GRID_SIZE
    )
    enemy_possible = _unpack_bool_grid(obs.enemy_possible_bits).astype(jnp.float32)
    enemy_dead = _build_dead_planes(obs.enemy_dead_pos, obs.enemy_dead)

    time_frac = obs.play_turn.astype(jnp.float32) / jnp.maximum(
        1.0, obs.max_turns.astype(jnp.float32)
    )
    time_plane = jnp.full((GRID_SIZE, GRID_SIZE), time_frac, dtype=jnp.float32)
    rot_cd_plane = _stamp_unit_scalar(
        obs.ally_pos,
        obs.ally_alive,
        obs.ally_rot_cd.astype(jnp.float32) / _ATK_MAX_ROT_CD,
    )
    blocker_plane = _unpack_bool_grid(obs.enemy_blocker_bits).astype(jnp.float32)
    extra = jnp.stack([time_plane, rot_cd_plane, blocker_plane], axis=0)

    return jnp.transpose(
        jnp.concatenate(
            [
                base_planes,
                ally_live,
                ally_dead,
                enemy_heat,
                enemy_possible,
                enemy_dead,
                extra,
            ],
            axis=0,
        ),
        (1, 2, 0),
    )


def build_def_spatial(obs: DefObs) -> jax.Array:
    """Unpack DefObs -> pure-spatial (30, 30, DEF_OBS_CHANNELS) float32."""
    obs_mask = _unpack_bool_grid(obs.team_vis_bits)

    base_planes = jnp.stack(
        [
            obs_mask.astype(jnp.float32),
            _unpack_u8_unit(obs.vis_recency),
            (obs.grid == TILE_OPAQUE).astype(jnp.float32),
            (obs.grid == TILE_GLASS_2WAY).astype(jnp.float32),
            (obs.grid == TILE_ONEWAY_N).astype(jnp.float32),
            (obs.grid == TILE_ONEWAY_E).astype(jnp.float32),
            (obs.grid == TILE_ONEWAY_S).astype(jnp.float32),
            (obs.grid == TILE_ONEWAY_W).astype(jnp.float32),
            _ATK_SPAWN_F32,
        ],
        axis=0,
    )  # (9, H, W)
    ally_live = _build_ally_live_planes(obs.ally_pos, obs.ally_facing, obs.ally_alive)
    ally_dead = _build_dead_planes(obs.ally_pos, obs.ally_dead)
    enemy_heat = _unpack_u8_unit(obs.enemy_heat).reshape(
        MAX_ATTACKERS * 4, GRID_SIZE, GRID_SIZE
    )
    enemy_possible = _unpack_bool_grid(obs.enemy_possible_bits).astype(jnp.float32)
    enemy_dead = _build_dead_planes(obs.enemy_dead_pos, obs.enemy_dead)

    time_frac = obs.play_turn.astype(jnp.float32) / jnp.maximum(
        1.0, obs.max_turns.astype(jnp.float32)
    )
    time_plane = jnp.full((GRID_SIZE, GRID_SIZE), time_frac, dtype=jnp.float32)
    rot_cd_plane = _stamp_unit_scalar(
        obs.ally_pos,
        obs.ally_alive,
        obs.ally_rot_cd.astype(jnp.float32) / _DEF_MAX_ROT_CD,
    )
    move_cd_plane = _stamp_unit_scalar(
        obs.ally_pos,
        obs.ally_alive,
        obs.ally_move_cd.astype(jnp.float32) / _VIP_MAX_MOVE_CD,
    )
    is_live_guard = obs.ally_alive & (~_DEF_IS_VIP_BOOL)
    blocker_plane = _stamp_unit_scalar(
        obs.ally_pos,
        is_live_guard,
        (obs.ally_stationary >= DEF_BLOCKER_TURNS).astype(jnp.float32),
    )
    stat_frac_plane = _stamp_unit_scalar(
        obs.ally_pos,
        is_live_guard,
        jnp.minimum(obs.ally_stationary.astype(jnp.float32) / _DEF_MAX_STAT_TURNS, 1.0),
    )
    extra = jnp.stack(
        [time_plane, rot_cd_plane, move_cd_plane, blocker_plane, stat_frac_plane],
        axis=0,
    )

    return jnp.transpose(
        jnp.concatenate(
            [
                base_planes,
                ally_live,
                ally_dead,
                enemy_heat,
                enemy_possible,
                enemy_dead,
                extra,
            ],
            axis=0,
        ),
        (1, 2, 0),
    )


def _setup_valid_wall_mask(obs: SetupObs) -> jax.Array:
    vip_cell = (
        (_YS == obs.ally_pos[0, 0].astype(jnp.int32))
        & (_XS == obs.ally_pos[0, 1].astype(jnp.int32))
        & obs.ally_alive[0]
    )
    return (obs.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~vip_cell)


def _setup_valid_guard_spawn_mask(obs: SetupObs) -> jax.Array:
    occupied = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    ap = obs.ally_pos.astype(jnp.int32)
    occupied = occupied.at[ap[:, 0], ap[:, 1]].max(obs.ally_alive)
    reachable = _unpack_bool_grid(obs.reachable_bits)
    return reachable & (obs.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~occupied)


def build_setup_spatial(obs: SetupObs) -> jax.Array:
    """Unpack SetupObs -> pure-spatial (30, 30, SETUP_OBS_CHANNELS) float32."""
    is_spawn = (obs.phase == PHASE_SPAWN_DEF) | (obs.phase == PHASE_PLACE_VIP)
    reachable = _unpack_bool_grid(obs.reachable_bits)
    wall_group = _unpack_bool_grid(obs.wall_group_bits)
    wall_adj = dilate_8(wall_group) & _setup_valid_wall_mask(obs)

    base_planes = jnp.stack(
        [
            (obs.grid == TILE_OPAQUE).astype(jnp.float32),
            (obs.grid == TILE_GLASS_2WAY).astype(jnp.float32),
            (obs.grid == TILE_ONEWAY_N).astype(jnp.float32),
            (obs.grid == TILE_ONEWAY_E).astype(jnp.float32),
            (obs.grid == TILE_ONEWAY_S).astype(jnp.float32),
            (obs.grid == TILE_ONEWAY_W).astype(jnp.float32),
            _ATK_SPAWN_F32,
            reachable.astype(jnp.float32),
            wall_group.astype(jnp.float32),
            wall_adj.astype(jnp.float32),
        ],
        axis=0,
    )  # (10, H, W)
    ally_live = _build_ally_live_planes(obs.ally_pos, obs.ally_facing, obs.ally_alive)
    ally_dead = _build_dead_planes(obs.ally_pos, obs.ally_dead)

    bucket = active_wall_bucket(obs.budget.astype(jnp.int32))
    bucket_oh = jax.nn.one_hot(bucket, 3, dtype=jnp.float32) * (~is_spawn).astype(
        jnp.float32
    )
    budget_frac = obs.budget.astype(jnp.float32) / _BUDGET_NORM
    scalars = jnp.concatenate(
        [bucket_oh, budget_frac, jnp.array([is_spawn.astype(jnp.float32)])]
    )
    scalar_planes = jnp.broadcast_to(scalars[:, None, None], (7, GRID_SIZE, GRID_SIZE))

    return jnp.transpose(
        jnp.concatenate([base_planes, ally_live, ally_dead, scalar_planes], axis=0),
        (1, 2, 0),
    )


# --- 2D Rotary Positional Embeddings (2D RoPE on 10x10 global grid) ---


def _build_2d_rope_tables(head_dim: int, grid_h: int = GRID_DOWN):
    """Precompute (N_tok, 1, head_dim // 2) cos/sin tables for 2D RoPE."""
    assert (
        head_dim % 4 == 0
    ), f"head_dim ({head_dim}) must be divisible by 4 for 2D RoPE"
    quarter = head_dim // 4
    inv_freq = 1.0 / (
        1000.0 ** (jnp.arange(0, quarter, dtype=jnp.float32) / float(quarter))
    )
    coords = jnp.arange(grid_h, dtype=jnp.float32)
    gy = jnp.repeat(coords, grid_h)  # (100,)
    gx = jnp.tile(coords, grid_h)  # (100,)
    ang_y = gy[:, None] * inv_freq[None, :]  # (100, quarter)
    ang_x = gx[:, None] * inv_freq[None, :]  # (100, quarter)
    ang = jnp.concatenate([ang_y, ang_x], axis=-1)  # (100, head_dim // 2)
    return jnp.cos(ang)[None, :, None, :], jnp.sin(ang)[None, :, None, :]


def _apply_2d_rope(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    """Apply 2D RoPE to x of shape (B, N, H, head_dim)."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return jnp.stack([y1, y2], axis=-1).reshape(x.shape)


# --- Parameter Initialization ---


def _init_linear(
    key: jax.Array, in_dim: int, out_dim: int, scale: float | None = None
) -> dict:
    s = (1.0 / math.sqrt(in_dim)) if scale is None else scale
    return {
        "w": jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32) * s,
        "b": jnp.zeros((out_dim,), dtype=jnp.float32),
    }


def _init_stacked_linear(
    key: jax.Array, n_layers: int, in_dim: int, out_dim: int, scale: float | None = None
) -> dict:
    s = (1.0 / math.sqrt(in_dim)) if scale is None else scale
    return {
        "w": jax.random.normal(key, (n_layers, in_dim, out_dim), dtype=jnp.float32) * s,
        "b": jnp.zeros((n_layers, out_dim), dtype=jnp.float32),
    }


def _init_conv(
    key: jax.Array, kh: int, kw: int, in_c: int, out_c: int, scale: float | None = None
) -> dict:
    fan_in = kh * kw * in_c
    s = (1.0 / math.sqrt(fan_in)) if scale is None else scale
    return {
        "w": jax.random.normal(key, (kh, kw, in_c, out_c), dtype=jnp.float32) * s,
        "b": jnp.zeros((out_c,), dtype=jnp.float32),
    }


def _init_res_conv_block(key: jax.Array, c: int, resid_scale: float) -> dict:
    k1, k2 = jax.random.split(key, 2)
    return {
        "g1": jnp.ones((c,), dtype=jnp.float32),
        "c1": _init_conv(k1, 3, 3, c, c),
        "g2": jnp.ones((c,), dtype=jnp.float32),
        "c2": _init_conv(k2, 3, 3, c, c, scale=resid_scale),
    }


def _init_unet_backbone(key: jax.Array, obs_channels: int, cfg: NetConfig) -> dict:
    c_f = cfg.fine_channels
    d = cfg.embed_dim
    n_layers = cfg.num_layers
    mlp_dim = d * cfg.mlp_mult
    n_stem = cfg.stem_blocks
    in_c = obs_channels + 2  # + CoordConv (y, x)

    keys = jax.random.split(key, 10 + n_stem)
    stem_resid = 1.0 / math.sqrt(2.0 * max(1, n_stem + 1) * 9 * c_f)
    tf_resid = 1.0 / math.sqrt(2.0 * max(1, n_layers) * d)
    mlp2_resid = 1.0 / math.sqrt(2.0 * max(1, n_layers) * mlp_dim)

    stem_blocks = [
        _init_res_conv_block(keys[10 + i], c_f, stem_resid) for i in range(n_stem)
    ]

    return {
        "stem_in": _init_conv(keys[0], 1, 1, in_c, c_f),
        "stem_blocks": stem_blocks,
        "down_norm_g": jnp.ones((c_f,), dtype=jnp.float32),
        "down_conv": _init_conv(keys[1], PATCH_SIZE, PATCH_SIZE, c_f, d),
        "blocks": {
            "norm1_g": jnp.ones((n_layers, d), dtype=jnp.float32),
            "qkv": _init_stacked_linear(keys[2], n_layers, d, 3 * d),
            "attn_out": _init_stacked_linear(keys[3], n_layers, d, d, scale=tf_resid),
            "norm2_g": jnp.ones((n_layers, d), dtype=jnp.float32),
            "mlp_1": _init_stacked_linear(keys[4], n_layers, d, mlp_dim),
            "mlp_2": _init_stacked_linear(
                keys[5], n_layers, mlp_dim, d, scale=mlp2_resid
            ),
        },
        "tf_norm_g": jnp.ones((d,), dtype=jnp.float32),
        "up_proj": _init_linear(keys[6], d, c_f),
        "fuse_proj": _init_linear(keys[7], 2 * c_f, c_f),
        "dec_block": _init_res_conv_block(keys[8], c_f, stem_resid),
        "out_norm_g": jnp.ones((c_f,), dtype=jnp.float32),
    }


def _init_mlp_head(key: jax.Array, in_dim: int, hid_dim: int, out_dim: int) -> dict:
    k1, k2 = jax.random.split(key, 2)
    return {
        "fc1": _init_linear(k1, in_dim, hid_dim),
        "fc2": _init_linear(k2, hid_dim, out_dim, scale=0.02),
    }


def init_atk_params(key: jax.Array, cfg: NetConfig | None = None) -> dict:
    """Initialize standalone pure-spatial Attack play network."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    c_f = cfg.fine_channels
    k_bb, k_act, k_val = jax.random.split(key, 3)
    p = _init_unet_backbone(k_bb, ATK_OBS_CHANNELS, cfg)
    p["action_head"] = _init_mlp_head(k_act, c_f, 2 * c_f, N_PLAY_HEAD_LOGITS)
    p["value_head"] = _init_mlp_head(k_val, 2 * c_f, 2 * c_f, 1)
    return p


def init_def_params(key: jax.Array, cfg: NetConfig | None = None) -> dict:
    """Initialize standalone pure-spatial Defense play network (separate VIP & Guard heads)."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    c_f = cfg.fine_channels
    k_bb, k_vip, k_grd, k_val = jax.random.split(key, 4)
    p = _init_unet_backbone(k_bb, DEF_OBS_CHANNELS, cfg)
    p["vip_action_head"] = _init_mlp_head(k_vip, c_f, 2 * c_f, N_PLAY_HEAD_LOGITS)
    p["guard_action_head"] = _init_mlp_head(k_grd, c_f, 2 * c_f, N_PLAY_HEAD_LOGITS)
    p["value_head"] = _init_mlp_head(k_val, 2 * c_f, 2 * c_f, 1)
    return p


def init_setup_params(key: jax.Array, cfg: NetConfig | None = None) -> dict:
    """Initialize standalone pure-spatial Defense setup network (walls + guard spawns)."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    c_f = cfg.fine_channels
    k_bb, k_wall, k_ng, k_spwn, k_val = jax.random.split(key, 5)
    p = _init_unet_backbone(k_bb, SETUP_OBS_CHANNELS, cfg)
    p["wall_head"] = _init_linear(k_wall, c_f, 5, scale=0.02)
    p["new_group_head"] = _init_mlp_head(k_ng, 2 * c_f, 2 * c_f, 1)
    p["guard_spawn_head"] = _init_linear(k_spwn, c_f, 4, scale=0.02)
    p["value_head"] = _init_mlp_head(k_val, 2 * c_f, 2 * c_f, 1)
    return p


def init_policy_params(key: jax.Array, cfg: NetConfig | None = None) -> dict:
    """Initialize 3-network parameter PyTree: {'atk': ..., 'def': ..., 'setup': ...}."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    k_atk, k_def, k_set = jax.random.split(key, 3)
    return {
        "atk": init_atk_params(k_atk, cfg),
        "def": init_def_params(k_def, cfg),
        "setup": init_setup_params(k_set, cfg),
    }


# --- Forward Passes ---


def _rms_norm(x: jax.Array, g: jax.Array, eps: float = 1e-5) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype) * g


def _conv2d(x: jax.Array, c: dict, strides=(1, 1), padding="SAME") -> jax.Array:
    y = jax.lax.conv_general_dilated(
        x,
        c["w"],
        window_strides=strides,
        padding=padding,
        dimension_numbers=("NHWC", "HWIO", "NHWC"),
    )
    return y + c["b"]


def _res_conv_block(x: jax.Array, blk: dict) -> jax.Array:
    h = jax.nn.gelu(_rms_norm(x, blk["g1"]), approximate=True)
    h = _conv2d(h, blk["c1"], strides=(1, 1), padding="SAME")
    h = jax.nn.gelu(_rms_norm(h, blk["g2"]), approximate=True)
    h = _conv2d(h, blk["c2"], strides=(1, 1), padding="SAME")
    return x + h


def _mlp_head(x: jax.Array, head: dict) -> jax.Array:
    h = jax.nn.gelu(x @ head["fc1"]["w"] + head["fc1"]["b"], approximate=True)
    return h @ head["fc2"]["w"] + head["fc2"]["b"]


def _global_avg_max_pool(f_out: jax.Array) -> jax.Array:
    """(B, H, W, C) -> (B, 2*C) concatenated global average and max pooling."""
    mean_p = jnp.mean(f_out, axis=(1, 2))
    max_p = jnp.max(f_out, axis=(1, 2))
    return jnp.concatenate([mean_p, max_p], axis=-1)


def _run_unet_backbone(params: dict, spatial: jax.Array, cfg: NetConfig) -> jax.Array:
    """Pure-spatial U-Net + 10x10 2D-RoPE Transformer -> full-res F_out (B, 30, 30, C_fine)."""
    b = spatial.shape[0]
    d = cfg.embed_dim
    num_heads = cfg.num_heads
    head_dim = d // num_heads

    compute_dtype = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    p = jax.tree.map(lambda a: a.astype(compute_dtype), params)

    coords = jnp.broadcast_to(_COORD_CONV[None, :, :, :], (b, GRID_SIZE, GRID_SIZE, 2))
    x_in = jnp.concatenate([spatial, coords], axis=-1).astype(compute_dtype)

    # 1. Full-res 30x30 tactical conv stem
    f_fine = _conv2d(x_in, p["stem_in"], strides=(1, 1), padding="SAME")
    for blk in p["stem_blocks"]:
        f_fine = _res_conv_block(f_fine, blk)

    # 2. Stride-3 downsample -> 10x10 = 100 global spatial tokens
    x_down = _conv2d(
        _rms_norm(f_fine, p["down_norm_g"]),
        p["down_conv"],
        strides=(PATCH_SIZE, PATCH_SIZE),
        padding="VALID",
    )  # (B, 10, 10, D)
    tok = x_down.reshape(b, NUM_GLOBAL_TOKENS, d)

    # 3. Global 2D-RoPE Transformer
    rope_cos, rope_sin = _build_2d_rope_tables(head_dim, GRID_DOWN)
    rope_cos = rope_cos.astype(compute_dtype)
    rope_sin = rope_sin.astype(compute_dtype)
    attn_impl = "cudnn" if (cfg.use_bf16 and jax.default_backend() == "gpu") else None

    blks = p["blocks"]
    for i in range(cfg.num_layers):
        blk_i = jax.tree.map(lambda a: a[i], blks)
        h = _rms_norm(tok, blk_i["norm1_g"])
        qkv = (h @ blk_i["qkv"]["w"] + blk_i["qkv"]["b"]).reshape(
            b, NUM_GLOBAL_TOKENS, 3, num_heads, head_dim
        )
        q = _apply_2d_rope(qkv[:, :, 0], rope_cos, rope_sin)
        k = _apply_2d_rope(qkv[:, :, 1], rope_cos, rope_sin)
        v = qkv[:, :, 2]
        attn_out = jax.nn.dot_product_attention(q, k, v, implementation=attn_impl)
        attn_out = attn_out.reshape(b, NUM_GLOBAL_TOKENS, d)
        tok_mid = tok + (attn_out @ blk_i["attn_out"]["w"] + blk_i["attn_out"]["b"])

        h2 = _rms_norm(tok_mid, blk_i["norm2_g"])
        mlp_h = jax.nn.gelu(
            h2 @ blk_i["mlp_1"]["w"] + blk_i["mlp_1"]["b"], approximate=True
        )
        tok = tok_mid + (mlp_h @ blk_i["mlp_2"]["w"] + blk_i["mlp_2"]["b"])

    tok = _rms_norm(tok, p["tf_norm_g"])

    # 4. U-Net upsample 10x10 -> 30x30 + skip fusion with F_fine
    up = (tok @ p["up_proj"]["w"] + p["up_proj"]["b"]).reshape(
        b, GRID_DOWN, GRID_DOWN, cfg.fine_channels
    )
    up = jnp.repeat(
        jnp.repeat(up, PATCH_SIZE, axis=1), PATCH_SIZE, axis=2
    )  # (B, 30, 30, C_fine)
    fused = jnp.concatenate([f_fine, up], axis=-1)
    fused = fused @ p["fuse_proj"]["w"] + p["fuse_proj"]["b"]
    f_out = _res_conv_block(fused, p["dec_block"])
    return _rms_norm(f_out, p["out_norm_g"])


def forward_atk(atk_params: dict, atk_obs: AtkObs, cfg: NetConfig):
    """Run Attack play net -> (play_logits (B, 4, 13), value_logit (B,))."""
    spatial = jax.vmap(build_atk_spatial)(atk_obs)  # (B, 30, 30, 57)
    f_out = _run_unet_backbone(atk_params, spatial, cfg)

    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    b = spatial.shape[0]
    # Direct cell readout at living ally coordinates (exact match to ally_live 1-hot mask)
    b_idx = jnp.arange(b, dtype=jnp.int32)[:, None]
    pos = atk_obs.ally_pos.astype(jnp.int32)
    unit_feats = f_out[b_idx, pos[:, :, 0], pos[:, :, 1]] * atk_obs.ally_alive[
        :, :, None
    ].astype(
        dt
    )  # (B, 4, C_fine)

    ah = jax.tree.map(lambda a: a.astype(dt), atk_params["action_head"])
    vh = jax.tree.map(lambda a: a.astype(dt), atk_params["value_head"])
    play_logits = _mlp_head(unit_feats, ah).astype(jnp.float32)
    g_pool = _global_avg_max_pool(f_out)
    value_logit = _mlp_head(g_pool, vh).squeeze(-1).astype(jnp.float32)
    return play_logits, value_logit


def forward_def(def_params: dict, def_obs: DefObs, cfg: NetConfig):
    """Run Defense play net -> (play_logits (B, 4, 13), value_logit (B,))."""
    spatial = jax.vmap(build_def_spatial)(def_obs)  # (B, 30, 30, 56)
    f_out = _run_unet_backbone(def_params, spatial, cfg)

    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    b = spatial.shape[0]
    b_idx = jnp.arange(b, dtype=jnp.int32)[:, None]
    pos = def_obs.ally_pos.astype(jnp.int32)
    unit_feats = f_out[b_idx, pos[:, :, 0], pos[:, :, 1]] * def_obs.ally_alive[
        :, :, None
    ].astype(
        dt
    )  # (B, 4, C_fine)

    vip_h = jax.tree.map(lambda a: a.astype(dt), def_params["vip_action_head"])
    grd_h = jax.tree.map(lambda a: a.astype(dt), def_params["guard_action_head"])
    vh = jax.tree.map(lambda a: a.astype(dt), def_params["value_head"])

    vip_logits = _mlp_head(unit_feats[:, :1, :], vip_h)
    grd_logits = _mlp_head(unit_feats[:, 1:, :], grd_h)
    play_logits = jnp.concatenate([vip_logits, grd_logits], axis=1).astype(jnp.float32)
    g_pool = _global_avg_max_pool(f_out)
    value_logit = _mlp_head(g_pool, vh).squeeze(-1).astype(jnp.float32)
    return play_logits, value_logit


def forward_setup(setup_params: dict, setup_obs: SetupObs, cfg: NetConfig):
    """Run Defense setup net -> (wall_raw (B,30,30,5), ng_logit (B,), spawn_raw (B,30,30,4), val_logit (B,))."""
    spatial = jax.vmap(build_setup_spatial)(setup_obs)  # (B, 30, 30, 37)
    f_out = _run_unet_backbone(setup_params, spatial, cfg)

    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    wh = jax.tree.map(lambda a: a.astype(dt), setup_params["wall_head"])
    ngh = jax.tree.map(lambda a: a.astype(dt), setup_params["new_group_head"])
    sh = jax.tree.map(lambda a: a.astype(dt), setup_params["guard_spawn_head"])
    vh = jax.tree.map(lambda a: a.astype(dt), setup_params["value_head"])

    wall_raw = (f_out @ wh["w"] + wh["b"]).astype(jnp.float32)
    spawn_raw = (f_out @ sh["w"] + sh["b"]).astype(jnp.float32)
    g_pool = _global_avg_max_pool(f_out)
    ng_logit = _mlp_head(g_pool, ngh).squeeze(-1).astype(jnp.float32)
    val_logit = _mlp_head(g_pool, vh).squeeze(-1).astype(jnp.float32)
    return wall_raw, ng_logit, spawn_raw, val_logit


# --- Factorized Move + Rotate Legal Masks (Play) ---


def _rot_legal_mask(ally_rot_cd: jax.Array) -> jax.Array:
    """Return (K, N_ROT_ACTIONS) bool: all 5 when off cooldown, only ROT_KEEP when on cooldown."""
    can_rot = ally_rot_cd == 0
    all_rot = jnp.ones((ally_rot_cd.shape[0], N_ROT_ACTIONS), dtype=jnp.bool_)
    only_keep = (
        jnp.zeros((ally_rot_cd.shape[0], N_ROT_ACTIONS), dtype=jnp.bool_)
        .at[:, ROT_KEEP]
        .set(True)
    )
    return jnp.where(can_rot[:, None], all_rot, only_keep)


def _atk_play_legal_masks(obs: AtkObs):
    move_legal = jnp.ones((MAX_ATTACKERS, N_MOVE_ACTIONS), dtype=jnp.bool_)
    rot_legal = _rot_legal_mask(obs.ally_rot_cd)
    return move_legal, rot_legal


def _def_play_legal_masks(obs: DefObs):
    # Compute which of the 8 move dirs are open for each defender (for forced-move check)
    pos = obs.ally_pos.astype(jnp.int32)
    cy = pos[:, 0:1]  # (K, 1)
    cx = pos[:, 1:2]
    ny = cy + _MOVE_DY[None, :]  # (K, 8)
    nx = cx + _MOVE_DX[None, :]
    in_b = (ny >= 0) & (ny < GRID_SIZE) & (nx >= 0) & (nx < GRID_SIZE)
    ny_c = jnp.clip(ny, 0, GRID_SIZE - 1)
    nx_c = jnp.clip(nx, 0, GRID_SIZE - 1)
    tile_ok = obs.grid[ny_c, nx_c] == TILE_EMPTY
    side_a_ok = obs.grid[jnp.broadcast_to(cy, ny_c.shape), nx_c] == TILE_EMPTY
    side_b_ok = obs.grid[ny_c, jnp.broadcast_to(cx, nx_c.shape)] == TILE_EMPTY
    corner_ok = side_a_ok | side_b_ok

    eye = jnp.eye(MAX_DEFENDERS, dtype=jnp.bool_)
    other_alive = (~eye) & obs.ally_alive[None, :]
    hits_ally = jnp.any(
        (ny_c[:, None, :] == pos[None, :, 0:1])
        & (nx_c[:, None, :] == pos[None, :, 1:2])
        & other_alive[:, :, None],
        axis=1,
    )
    dir_open = in_b & tile_ok & corner_ok & (~hits_ally)  # (K, 8)
    has_open_dir = jnp.any(dir_open, axis=-1)

    # Start with all 9 move actions legal
    move_legal = jnp.ones((MAX_DEFENDERS, N_MOVE_ACTIONS), dtype=jnp.bool_)
    # VIP (or any unit) on movement cooldown: only ACTION_STAY is legal
    only_stay = (
        jnp.zeros((MAX_DEFENDERS, N_MOVE_ACTIONS), dtype=jnp.bool_)
        .at[:, ACTION_STAY]
        .set(True)
    )
    move_legal = jnp.where((obs.ally_move_cd > 0)[:, None], only_stay, move_legal)
    # Non-VIP guard forced to move after DEF_BLOCKER_TURNS + DEF_BLOCKER_MAX_TURNS stationary turns
    forced_move = (
        (~_DEF_IS_VIP_BOOL)
        & (obs.ally_move_cd == 0)
        & (obs.ally_stationary >= (DEF_BLOCKER_TURNS + DEF_BLOCKER_MAX_TURNS))
        & has_open_dir
    )
    forced_mask = jnp.concatenate(
        [dir_open, jnp.zeros((MAX_DEFENDERS, 1), dtype=jnp.bool_)], axis=-1
    )
    move_legal = jnp.where(forced_move[:, None], forced_mask, move_legal)

    rot_legal = _rot_legal_mask(obs.ally_rot_cd)
    return move_legal, rot_legal


# --- Action Sampling ---


def _sample_factorized_play(
    play_logits: jax.Array, move_legal: jax.Array, rot_legal: jax.Array, key: jax.Array
):
    k_move, k_rot = jax.random.split(key, 2)
    move_logits = jnp.where(move_legal, play_logits[:, :N_MOVE_ACTIONS], -1e9)
    rot_logits = jnp.where(rot_legal, play_logits[:, N_MOVE_ACTIONS:], -1e9)
    move_act = jax.random.categorical(k_move, move_logits, axis=-1).astype(jnp.int32)
    rot_act = jax.random.categorical(k_rot, rot_logits, axis=-1).astype(jnp.int32)
    return move_act * N_ROT_ACTIONS + rot_act


def sample_atk_play(play_logits: jax.Array, obs: AtkObs, key: jax.Array):
    zeros = jnp.zeros((MAX_AGENTS,), dtype=jnp.int32)
    move_legal, rot_legal = _atk_play_legal_masks(obs)
    active_actions = _sample_factorized_play(play_logits, move_legal, rot_legal, key)
    actions = zeros.at[:MAX_ATTACKERS].set(active_actions)
    return actions, jnp.any(obs.ally_alive)


def sample_def_play(play_logits: jax.Array, obs: DefObs, key: jax.Array):
    zeros = jnp.zeros((MAX_AGENTS,), dtype=jnp.int32)
    move_legal, rot_legal = _def_play_legal_masks(obs)
    active_actions = _sample_factorized_play(play_logits, move_legal, rot_legal, key)
    actions = zeros.at[MAX_ATTACKERS:].set(active_actions)
    return actions, jnp.any(obs.ally_alive)


def sample_setup(
    wall_raw: jax.Array,
    ng_logit: jax.Array,
    spawn_raw: jax.Array,
    obs: SetupObs,
    key: jax.Array,
):
    """Sample fused 1-step stroke wall action or guard spawn action."""
    k_ng, k_cell, k_dir, k_spawn = jax.random.split(key, 4)
    zeros = jnp.zeros((MAX_AGENTS,), dtype=jnp.int32)

    # PHASE_WALLS: fused (new_group, cell, optional 1-way dir)
    valid_all = _setup_valid_wall_mask(obs)
    wall_group = _unpack_bool_grid(obs.wall_group_bits)
    adj_mask = dilate_8(wall_group) & valid_all
    has_group = jnp.any(wall_group) & jnp.any(adj_mask)

    sampled_new = jax.random.bernoulli(k_ng, jax.nn.sigmoid(ng_logit))
    new_group = jnp.where(has_group, sampled_new, jnp.bool_(True))
    cell_mask = jnp.where(new_group, valid_all, adj_mask).reshape(-1)
    cell_logits = jnp.where(cell_mask, wall_raw[:, :, 0].reshape(-1), -1e9)
    cell_idx = jax.random.categorical(k_cell, cell_logits).astype(jnp.int32)

    dir_logits = wall_raw[:, :, 1:].reshape(-1, 4)[cell_idx]
    sampled_dir = jax.random.categorical(k_dir, dir_logits).astype(jnp.int32)
    group_dir = jnp.clip(
        jnp.max(jnp.where(wall_group, obs.grid.astype(jnp.int32), 3)) - 3, 0, 3
    )
    chosen_dir = jnp.where(new_group, sampled_dir, group_dir)
    bucket = active_wall_bucket(obs.budget.astype(jnp.int32))
    variant = jnp.where(
        bucket == 0,
        jnp.int32(0),
        jnp.where(bucket == 1, jnp.int32(1), jnp.int32(2) + chosen_dir),
    )
    wall_act_0 = cell_idx * N_WALL_TYPES + variant
    wall_actions = zeros.at[0].set(wall_act_0).at[1].set(new_group.astype(jnp.int32))

    # PHASE_PLACE_VIP / PHASE_SPAWN_DEF (unified spawn head)
    is_place_vip = obs.phase == PHASE_PLACE_VIP
    spawn_mask = jnp.where(
        is_place_vip, ~_IN_VIP_FORBIDDEN, _setup_valid_guard_spawn_mask(obs)
    )
    spawn_logits = jnp.where(spawn_mask[:, :, None], spawn_raw, -1e9).reshape(-1)
    spawn_idx = jax.random.categorical(k_spawn, spawn_logits).astype(jnp.int32)
    spawn_actions = zeros.at[0].set(spawn_idx)

    is_walls = obs.phase == PHASE_WALLS
    actions = jnp.where(is_walls, wall_actions, spawn_actions)
    return actions, jnp.bool_(True)


# --- Exact Action Evaluation (PPO + Reverse KL + Magnet) ---


def _eval_head_stats(
    logits: jax.Array,
    ref_logits: jax.Array,
    legal: jax.Array,
    chosen: jax.Array,
    can_act_f: jax.Array,
):
    lp = jax.nn.log_softmax(jnp.where(legal, logits, -1e9), axis=-1)
    p = jnp.where(legal, jnp.exp(lp), 0.0)
    ref_lp = jax.nn.log_softmax(jnp.where(legal, ref_logits, -1e9), axis=-1)
    n_legal = jnp.maximum(
        jnp.sum(legal, axis=-1, keepdims=True).astype(jnp.float32), 1.0
    )
    mag_lp = jnp.where(legal, -jnp.log(n_legal), -1e9)

    idx = jnp.arange(legal.shape[0])
    logp = jnp.sum(can_act_f * lp[idx, chosen])
    old_logp = jnp.sum(can_act_f * ref_lp[idx, chosen])
    kl_data = jnp.sum(
        can_act_f * jnp.sum(jnp.where(legal, p * (lp - ref_lp), 0.0), axis=-1)
    )
    kl_mag = jnp.sum(
        can_act_f * jnp.sum(jnp.where(legal, p * (lp - mag_lp), 0.0), axis=-1)
    )
    ent = jnp.sum(can_act_f * (-jnp.sum(jnp.where(legal, p * lp, 0.0), axis=-1)))
    return logp, old_logp, kl_data, kl_mag, ent


def _eval_play_common(
    play_logits: jax.Array,
    ref_play_logits: jax.Array,
    move_legal: jax.Array,
    rot_legal: jax.Array,
    can_act: jax.Array,
    active_acts: jax.Array,
    magnet_kind: str,
):
    del magnet_kind  # uniform magnet over legal move & rotate actions
    can_act_f = can_act.astype(jnp.float32)
    move_acts = jnp.clip(active_acts // N_ROT_ACTIONS, 0, N_MOVE_ACTIONS - 1)
    rot_acts = jnp.clip(active_acts % N_ROT_ACTIONS, 0, N_ROT_ACTIONS - 1)

    m_stats = _eval_head_stats(
        play_logits[:, :N_MOVE_ACTIONS],
        ref_play_logits[:, :N_MOVE_ACTIONS],
        move_legal,
        move_acts,
        can_act_f,
    )
    r_stats = _eval_head_stats(
        play_logits[:, N_MOVE_ACTIONS:],
        ref_play_logits[:, N_MOVE_ACTIONS:],
        rot_legal,
        rot_acts,
        can_act_f,
    )
    return tuple(m + r for m, r in zip(m_stats, r_stats))


def eval_atk_play_single(
    play_logits: jax.Array,
    ref_play_logits: jax.Array,
    obs: AtkObs,
    actions: jax.Array,
    magnet_kind: str = "uniform",
):
    move_legal, rot_legal = _atk_play_legal_masks(obs)
    return _eval_play_common(
        play_logits,
        ref_play_logits,
        move_legal,
        rot_legal,
        obs.ally_alive,
        actions[:MAX_ATTACKERS],
        magnet_kind,
    )


def eval_def_play_single(
    play_logits: jax.Array,
    ref_play_logits: jax.Array,
    obs: DefObs,
    actions: jax.Array,
    magnet_kind: str = "uniform",
):
    move_legal, rot_legal = _def_play_legal_masks(obs)
    return _eval_play_common(
        play_logits,
        ref_play_logits,
        move_legal,
        rot_legal,
        obs.ally_alive,
        actions[MAX_ATTACKERS:],
        magnet_kind,
    )


def _masked_cat_stats(
    logits: jax.Array, ref_logits: jax.Array, mask: jax.Array, chosen: jax.Array
):
    """Exact logp, old_logp, kl_data, kl_mag (uniform), entropy for a masked flat categorical."""
    has_any = jnp.any(mask)
    safe_mask = jnp.where(has_any, mask, mask.at[0].set(True))
    lp = jax.nn.log_softmax(jnp.where(safe_mask, logits, -1e9))
    p = jnp.where(safe_mask, jnp.exp(lp), 0.0)
    ref_lp = jax.nn.log_softmax(jnp.where(safe_mask, ref_logits, -1e9))
    n_leg = jnp.maximum(jnp.sum(safe_mask).astype(jnp.float32), 1.0)
    mag_lp = -jnp.log(n_leg)

    kl_d = jnp.where(
        has_any, jnp.sum(jnp.where(safe_mask, p * (lp - ref_lp), 0.0)), 0.0
    )
    kl_m = jnp.where(
        has_any, jnp.sum(jnp.where(safe_mask, p * (lp - mag_lp), 0.0)), 0.0
    )
    ent = jnp.where(has_any, -jnp.sum(jnp.where(safe_mask, p * lp, 0.0)), 0.0)
    return lp[chosen], ref_lp[chosen], kl_d, kl_m, ent


def eval_setup_single(
    wall_raw: jax.Array,
    ng_logit: jax.Array,
    spawn_raw: jax.Array,
    ref_wall_raw: jax.Array,
    ref_ng_logit: jax.Array,
    ref_spawn_raw: jax.Array,
    obs: SetupObs,
    actions: jax.Array,
):
    """Exact logp, old_logp, reverse KL to data, reverse KL to magnet, and entropy for def_setup."""
    # --- PHASE_WALLS: exact hierarchical (new_group -> cell -> optional 1-way dir) ---
    wall_act = actions[0]
    chosen_cell = jnp.clip(wall_act // N_WALL_TYPES, 0, GRID_SIZE * GRID_SIZE - 1)
    chosen_var = jnp.clip(wall_act % N_WALL_TYPES, 0, N_WALL_TYPES - 1)
    chosen_dir = jnp.clip(chosen_var - 2, 0, 3)
    chosen_new = actions[1] != 0

    valid_all = _setup_valid_wall_mask(obs)
    wall_group = _unpack_bool_grid(obs.wall_group_bits)
    adj_mask = dilate_8(wall_group) & valid_all
    has_group = jnp.any(wall_group) & jnp.any(adj_mask)

    # 1. new_group Bernoulli gate
    lp_ng1 = jax.nn.log_sigmoid(ng_logit)
    lp_ng0 = jax.nn.log_sigmoid(-ng_logit)
    p_ng1 = jax.nn.sigmoid(ng_logit)
    p_ng0 = 1.0 - p_ng1
    ref_lp_ng1 = jax.nn.log_sigmoid(ref_ng_logit)
    ref_lp_ng0 = jax.nn.log_sigmoid(-ref_ng_logit)

    ng_logp = jnp.where(has_group, jnp.where(chosen_new, lp_ng1, lp_ng0), 0.0)
    ng_old_logp = jnp.where(
        has_group, jnp.where(chosen_new, ref_lp_ng1, ref_lp_ng0), 0.0
    )
    ng_kl_d = jnp.where(
        has_group, p_ng1 * (lp_ng1 - ref_lp_ng1) + p_ng0 * (lp_ng0 - ref_lp_ng0), 0.0
    )
    ng_kl_m = jnp.where(
        has_group, p_ng1 * (lp_ng1 - _MAG_NG_LP1) + p_ng0 * (lp_ng0 - _MAG_NG_LP0), 0.0
    )
    ng_ent = jnp.where(has_group, -(p_ng1 * lp_ng1 + p_ng0 * lp_ng0), 0.0)

    # 2. cell categorical conditioned on new_group
    cell_logits = wall_raw[:, :, 0].reshape(-1)
    ref_cell_logits = ref_wall_raw[:, :, 0].reshape(-1)
    lp_all, ref_lp_all, kl_d_all, kl_m_all, ent_all = _masked_cat_stats(
        cell_logits, ref_cell_logits, valid_all.reshape(-1), chosen_cell
    )
    lp_adj, ref_lp_adj, kl_d_adj, kl_m_adj, ent_adj = _masked_cat_stats(
        cell_logits, ref_cell_logits, adj_mask.reshape(-1), chosen_cell
    )
    eff_new = (~has_group) | chosen_new
    w1 = jnp.where(has_group, p_ng1, 1.0)
    w0 = jnp.where(has_group, p_ng0, 0.0)
    c_logp = jnp.where(eff_new, lp_all, lp_adj)
    c_old_logp = jnp.where(eff_new, ref_lp_all, ref_lp_adj)
    c_kl_d = w1 * kl_d_all + w0 * kl_d_adj
    c_kl_m = w1 * kl_m_all + w0 * kl_m_adj
    c_ent = w1 * ent_all + w0 * ent_adj

    # 3. 1-way direction categorical (when active wall bucket == 2 and starting a new group)
    is_oneway = active_wall_bucket(obs.budget.astype(jnp.int32)) == 2
    needs_dir = is_oneway & eff_new
    dir_w = jnp.where(is_oneway, w1, 0.0)
    d_logits = wall_raw[:, :, 1:].reshape(-1, 4)[chosen_cell]
    ref_d_logits = ref_wall_raw[:, :, 1:].reshape(-1, 4)[chosen_cell]
    d_lp = jax.nn.log_softmax(d_logits)
    d_p = jnp.exp(d_lp)
    ref_d_lp = jax.nn.log_softmax(ref_d_logits)

    w_logp = ng_logp + c_logp + jnp.where(needs_dir, d_lp[chosen_dir], 0.0)
    w_old_logp = (
        ng_old_logp + c_old_logp + jnp.where(needs_dir, ref_d_lp[chosen_dir], 0.0)
    )
    w_kl_d = ng_kl_d + c_kl_d + dir_w * jnp.sum(d_p * (d_lp - ref_d_lp))
    w_kl_m = ng_kl_m + c_kl_m + dir_w * jnp.sum(d_p * (d_lp + math.log(4.0)))
    w_ent = ng_ent + c_ent + dir_w * (-jnp.sum(d_p * d_lp))

    # --- PHASE_PLACE_VIP / PHASE_SPAWN_DEF (unified spawn head) ---
    is_place_vip = obs.phase == PHASE_PLACE_VIP
    spawn_2d = jnp.where(
        is_place_vip, ~_IN_VIP_FORBIDDEN, _setup_valid_guard_spawn_mask(obs)
    )
    spawn_mask = jnp.broadcast_to(
        spawn_2d[:, :, None], (GRID_SIZE, GRID_SIZE, 4)
    ).reshape(-1)
    spawn_act = jnp.clip(actions[0], 0, GRID_SIZE * GRID_SIZE * 4 - 1)
    s_logp, s_old_logp, s_kl_d, s_kl_m, s_ent = _masked_cat_stats(
        spawn_raw.reshape(-1), ref_spawn_raw.reshape(-1), spawn_mask, spawn_act
    )

    is_walls = obs.phase == PHASE_WALLS
    return (
        jnp.where(is_walls, w_logp, s_logp),
        jnp.where(is_walls, w_old_logp, s_old_logp),
        jnp.where(is_walls, w_kl_d, s_kl_d),
        jnp.where(is_walls, w_kl_m, s_kl_m),
        jnp.where(is_walls, w_ent, s_ent),
    )


# --- Single-state convenience wrapper (used by server.py, eval_walls.py, benchmark.py) ---


def sample_actions(
    params: dict, state: EnvState, key: jax.Array, cfg: NetConfig | None = None
) -> jax.Array:
    """Sample full (MAX_AGENTS,) action vector for a single EnvState using the right net."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]

    def _run_setup(_):
        obs = extract_setup_obs(state)
        obs_b = jax.tree.map(lambda a: a[None, ...], obs)
        wr, ng, sr, _ = forward_setup(params["setup"], obs_b, cfg)
        acts, _ = sample_setup(wr[0], ng[0], sr[0], obs, key)
        return acts

    def _run_play(_):
        def _atk(_):
            obs = extract_atk_obs(state)
            obs_b = jax.tree.map(lambda a: a[None, ...], obs)
            pl, _ = forward_atk(params["atk"], obs_b, cfg)
            acts, _ = sample_atk_play(pl[0], obs, key)
            return acts

        def _def(_):
            obs = extract_def_obs(state)
            obs_b = jax.tree.map(lambda a: a[None, ...], obs)
            pl, _ = forward_def(params["def"], obs_b, cfg)
            acts, _ = sample_def_play(pl[0], obs, key)
            return acts

        return jax.lax.cond(state.active_team == TEAM_ATTACK, _atk, _def, None)

    is_setup = state.phase != PHASE_PLAY
    return jax.lax.cond(is_setup, _run_setup, _run_play, None)


def count_params(params: dict) -> int:
    return sum(int(x.size) for x in jax.tree.leaves(params))
