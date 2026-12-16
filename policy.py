"""High-throughput pure-JAX dual-network Patch-Transformer policies for 4-phase VIP game.

Completely separate Attack and Defense networks with strict information hygiene:
- Attack network (`params["atk"]`) sees ONLY `AtkObs` (explored terrain only, Attack team
  vision, Attack heatmaps, sound VIP belief mask, live visible enemy facing only, and
  Attack entity tokens). Heads: `action_head`, `vip_place_head`, `value_head`.
- Defense network (`params["def"]`) sees ONLY `DefObs` (full wall grid, Defense team
  vision, Defense enemy heatmap, live visible attacker facing only, separate VIP and Guard
  maps, reachable mask during guard spawn, and Defense entity tokens). Heads:
  `action_head`, `wall_head`, `guard_spawn_head`, `value_head`.

Neither observation PyTree ever stores hidden opponent state (unexplored walls for Attack,
or unseen enemy positions/facings for either team).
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
    N_ATTACKERS,
    N_DEFENDERS,
    N_AGENTS,
    DIR_DY,
    DIR_DX,
    N_MOVE_DIRS,
    N_ACTIONS,
    ACTION_FIRE,
    FIRE_RANGE,
    ATK_FIRE_COOLDOWN,
    DEF_FIRE_COOLDOWN,
    N_WALL_TYPES,
    TEAM_ATTACK,
    TEAM_DEFEND,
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
    WALLS_PER_SETUP_TURN,
    BUDGET_OPAQUE,
    BUDGET_GLASS_2WAY,
    BUDGET_ONEWAY,
    PATCH_SIZE,
    EMBED_DIM,
    NUM_HEADS,
)
from env import (
    EnvState,
    active_wall_bucket,
    valid_vip_spawn_mask,
)

# Attack network input dimensions
ATK_OBS_CHANNELS = 19  # vis, explored, recency, 6 known walls, ally, guard_heat, vip_heat, vip_possible, atk_spawn, vip_place_mask, 4 live enemy facing
ATK_ENTITY_DIM = 9     # [y/H, x/W, one_hot(facing, 4), is_alive, is_stunned, fire_cd_frac]
ATK_CONTEXT_DIM = 4    # [is_place_vip, is_play, play_turn_frac, enemy_alive_frac]

# Defense network input dimensions
DEF_OBS_CHANNELS = 17  # vis, recency, 6 full walls, vip_map, guard_map, enemy_heat, atk_spawn, reachable, 4 live enemy facing
DEF_ENTITY_DIM = 10    # [y/H, x/W, one_hot(facing, 4), is_alive, is_vip, is_stunned, fire_cd_frac]
DEF_CONTEXT_DIM = 9    # [one_hot(def_phase, 3), budget_frac(3), def_placed_frac, play_turn_frac, enemy_alive_frac]

NUM_PATCHES = (GRID_SIZE // PATCH_SIZE) ** 2  # 36
_ATK_MAX_FIRE_CD = float(max(1, ATK_FIRE_COOLDOWN))
_DEF_MAX_FIRE_CD = float(max(1, DEF_FIRE_COOLDOWN))

_YS = jnp.arange(GRID_SIZE)[:, None]
_XS = jnp.arange(GRID_SIZE)[None, :]
_IN_ATK_SPAWN = (_YS < SPAWN_SIZE) & (_XS < SPAWN_SIZE)
_IN_VIP_FORBIDDEN = (_YS < SPAWN_SIZE + VIP_SPAWN_MIN_DIST) & (
    _XS < SPAWN_SIZE + VIP_SPAWN_MIN_DIST
)
_ATK_SPAWN_F32 = _IN_ATK_SPAWN.astype(jnp.float32)
_BUDGET_NORM = jnp.array(
    [max(1, BUDGET_OPAQUE), max(1, BUDGET_GLASS_2WAY), max(1, BUDGET_ONEWAY)],
    dtype=jnp.float32,
)
_DEF_IS_VIP = (
    jnp.arange(N_DEFENDERS, dtype=jnp.int32) == (VIP_INDEX - N_ATTACKERS)
).astype(jnp.float32)
_DEF_IS_VIP_BOOL = jnp.arange(N_DEFENDERS, dtype=jnp.int32) == (VIP_INDEX - N_ATTACKERS)
_FACE_BITS = jnp.array([1, 2, 4, 8], dtype=jnp.uint8)
_BIT_WEIGHTS = jnp.uint32(1) << jnp.arange(GRID_SIZE, dtype=jnp.uint32)
_DIR_DY = jnp.array(DIR_DY, dtype=jnp.int32)
_DIR_DX = jnp.array(DIR_DX, dtype=jnp.int32)

# Precomputed hierarchical magnet log-probs: uniform over {move, rotate, [fire]} and uniform within each group.
_MAG_HIER_FIRE_LP = jnp.array(
    [math.log(1.0 / (3.0 * N_MOVE_DIRS))] * N_MOVE_DIRS
    + [math.log(1.0 / 12.0)] * 4
    + [math.log(1.0 / 3.0)],
    dtype=jnp.float32,
)
_MAG_HIER_NOFIRE_LP = jnp.array(
    [math.log(1.0 / (2.0 * N_MOVE_DIRS))] * N_MOVE_DIRS
    + [math.log(1.0 / 8.0)] * 4
    + [-1e9],
    dtype=jnp.float32,
)


def _pack_bool_grid(mask: jax.Array) -> jax.Array:
    """Pack (30, 30) bool grid into (30,) uint32 row bitmask (7.5x smaller)."""
    return jnp.sum(mask.astype(jnp.uint32) * _BIT_WEIGHTS[None, :], axis=1)


def _unpack_bool_grid(bits: jax.Array) -> jax.Array:
    """Unpack (30,) uint32 row bitmask -> (30, 30) bool grid."""
    return (bits[:, None] & _BIT_WEIGHTS[None, :]) != 0


def _pack_u8_unit(x: jax.Array) -> jax.Array:
    """Quantize [0, 1] float32 grid -> uint8 (2x smaller than float16)."""
    return jnp.clip(jnp.rint(x * 255.0), 0.0, 255.0).astype(jnp.uint8)


def _unpack_u8_unit(u: jax.Array) -> jax.Array:
    """Dequantize uint8 grid -> [0, 1] float32."""
    return u.astype(jnp.float32) * (1.0 / 255.0)


@dataclass(frozen=True)
class NetConfig:
    embed_dim: int = EMBED_DIM
    num_heads: int = NUM_HEADS
    num_layers: int = 1
    mlp_mult: int = 2
    use_bf16: bool = False


NET_SIZES: dict[str, NetConfig] = {
    "tiny": NetConfig(embed_dim=32, num_heads=4, num_layers=1, mlp_mult=2, use_bf16=False),
    "small": NetConfig(embed_dim=128, num_heads=4, num_layers=3, mlp_mult=4, use_bf16=True),
    "base": NetConfig(embed_dim=192, num_heads=6, num_layers=4, mlp_mult=4, use_bf16=True),
    "large": NetConfig(embed_dim=256, num_heads=8, num_layers=6, mlp_mult=4, use_bf16=True),
}


class AtkObs(NamedTuple):
    """Information-hygienic compact Attack observation (~4.9 KB).

    Contains ZERO unexplored walls and ZERO unseen defender positions/facings.
    """

    known_grid: jax.Array         # (H, W) uint8 (masked by atk_explored)
    team_vis_bits: jax.Array      # (H,) uint32 row-packed bool
    atk_explored_bits: jax.Array  # (H,) uint32 row-packed bool
    vis_recency: jax.Array        # (H, W) uint8 quantized [0, 1]
    enemy_heat: jax.Array         # (H, W) uint8 quantized [0, 1] (non-VIP guards + gunfire)
    vip_heat: jax.Array           # (H, W) uint8 quantized [0, 1] (initial VIP + last-seen VIP)
    vip_possible_bits: jax.Array  # (H,) uint32 row-packed bool (sound VIP belief mask)
    enemy_face: jax.Array         # (H, W) uint8 4-bit bitmask of currently visible enemies' facing
    ally_pos: jax.Array           # (4, 2) int8
    ally_facing: jax.Array        # (4,) int8
    ally_alive: jax.Array         # (4,) bool
    ally_stun: jax.Array          # (4,) int8
    ally_cd: jax.Array            # (4,) int8
    enemy_alive_count: jax.Array  # () int8 (public count of living defenders)
    phase: jax.Array              # () int8
    play_turn: jax.Array          # () int16
    max_turns: jax.Array          # () int16


class DefObs(NamedTuple):
    """Information-hygienic compact Defense observation (~3.9 KB).

    Contains ZERO unseen attacker positions/facings and ZERO Attack belief/exploration state.
    """

    grid: jax.Array               # (H, W) uint8 (full wall layout built by Defense)
    team_vis_bits: jax.Array      # (H,) uint32 row-packed bool
    vis_recency: jax.Array        # (H, W) uint8 quantized [0, 1]
    enemy_heat: jax.Array         # (H, W) uint8 quantized [0, 1] (last-seen Attackers + gunfire)
    enemy_face: jax.Array         # (H, W) uint8 4-bit bitmask of currently visible Attackers' facing
    reachable_bits: jax.Array     # (H,) uint32 row-packed bool (valid during PHASE_SPAWN_DEF)
    ally_pos: jax.Array           # (4, 2) int8 (slot 0 = VIP, slots 1..3 = Guards)
    ally_facing: jax.Array        # (4,) int8
    ally_alive: jax.Array         # (4,) bool
    ally_stun: jax.Array          # (4,) int8
    ally_cd: jax.Array            # (4,) int8
    enemy_alive_count: jax.Array  # () int8 (public count of living attackers)
    phase: jax.Array              # () int8
    budget: jax.Array             # (3,) int16
    def_placed: jax.Array         # () int8
    play_turn: jax.Array          # () int16
    max_turns: jax.Array          # () int16


def _pack_visible_enemy_facing(
    enemy_pos: jax.Array,
    enemy_facing: jax.Array,
    enemy_alive: jax.Array,
    team_vis: jax.Array,
    in_play: jax.Array,
) -> jax.Array:
    """Return (H, W) uint8 4-bit bitmask of currently visible living enemies' facings."""
    live_vis = enemy_alive & team_vis[enemy_pos[:, 0], enemy_pos[:, 1]] & in_play
    bits = jnp.where(live_vis, _FACE_BITS[enemy_facing], jnp.uint8(0))
    face_map = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.uint8)
    # Bitwise-OR via scatter-or (at most 1 agent per cell, so max/add/or are identical)
    return face_map.at[enemy_pos[:, 0], enemy_pos[:, 1]].max(bits)


def extract_atk_obs(state: EnvState) -> AtkObs:
    """Extract strictly Attack-only compact observation from EnvState."""
    in_play = state.phase == PHASE_PLAY
    zero_b = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    zero_u8 = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.uint8)
    zero_bits = jnp.zeros((GRID_SIZE,), dtype=jnp.uint32)

    atk_vis = jnp.where(in_play, jnp.any(state.vis[:N_ATTACKERS], axis=0), zero_b)
    atk_explored = jnp.where(in_play, state.atk_explored, zero_b)
    known_grid = jnp.where(atk_explored, state.grid, jnp.uint8(TILE_EMPTY))

    enemy_face = _pack_visible_enemy_facing(
        state.pos[N_ATTACKERS:],
        state.facing[N_ATTACKERS:],
        state.alive[N_ATTACKERS:],
        atk_vis,
        in_play,
    )

    return AtkObs(
        known_grid=known_grid,
        team_vis_bits=jnp.where(in_play, _pack_bool_grid(atk_vis), zero_bits),
        atk_explored_bits=jnp.where(in_play, _pack_bool_grid(atk_explored), zero_bits),
        vis_recency=jnp.where(in_play, _pack_u8_unit(state.atk_vis_recency), zero_u8),
        enemy_heat=jnp.where(in_play, _pack_u8_unit(state.atk_enemy_heat), zero_u8),
        vip_heat=jnp.where(in_play, _pack_u8_unit(state.atk_vip_heat), zero_u8),
        vip_possible_bits=jnp.where(in_play, _pack_bool_grid(state.atk_vip_possible), zero_bits),
        enemy_face=enemy_face,
        ally_pos=state.pos[:N_ATTACKERS].astype(jnp.int8),
        ally_facing=state.facing[:N_ATTACKERS].astype(jnp.int8),
        ally_alive=state.alive[:N_ATTACKERS],
        ally_stun=state.stun[:N_ATTACKERS].astype(jnp.int8),
        ally_cd=state.fire_cd[:N_ATTACKERS].astype(jnp.int8),
        enemy_alive_count=jnp.sum(state.alive[N_ATTACKERS:]).astype(jnp.int8),
        phase=state.phase.astype(jnp.int8),
        play_turn=state.play_turn.astype(jnp.int16),
        max_turns=state.max_turns.astype(jnp.int16),
    )


def extract_def_obs(state: EnvState) -> DefObs:
    """Extract strictly Defense-only compact observation from EnvState."""
    in_play = state.phase == PHASE_PLAY
    is_spawn = state.phase == PHASE_SPAWN_DEF
    zero_b = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    zero_u8 = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.uint8)
    zero_bits = jnp.zeros((GRID_SIZE,), dtype=jnp.uint32)

    def_vis = jnp.where(in_play, jnp.any(state.vis[N_ATTACKERS:], axis=0), zero_b)
    enemy_face = _pack_visible_enemy_facing(
        state.pos[:N_ATTACKERS],
        state.facing[:N_ATTACKERS],
        state.alive[:N_ATTACKERS],
        def_vis,
        in_play,
    )

    return DefObs(
        grid=state.grid,
        team_vis_bits=jnp.where(in_play, _pack_bool_grid(def_vis), zero_bits),
        vis_recency=jnp.where(in_play, _pack_u8_unit(state.def_vis_recency), zero_u8),
        enemy_heat=jnp.where(in_play, _pack_u8_unit(state.def_enemy_heat), zero_u8),
        enemy_face=enemy_face,
        reachable_bits=jnp.where(is_spawn, _pack_bool_grid(state.reachable), zero_bits),
        ally_pos=state.pos[N_ATTACKERS:].astype(jnp.int8),
        ally_facing=state.facing[N_ATTACKERS:].astype(jnp.int8),
        ally_alive=state.alive[N_ATTACKERS:],
        ally_stun=state.stun[N_ATTACKERS:].astype(jnp.int8),
        ally_cd=state.fire_cd[N_ATTACKERS:].astype(jnp.int8),
        enemy_alive_count=jnp.sum(state.alive[:N_ATTACKERS]).astype(jnp.int8),
        phase=state.phase.astype(jnp.int8),
        budget=state.budget.astype(jnp.int16),
        def_placed=state.def_placed.astype(jnp.int8),
        play_turn=state.play_turn.astype(jnp.int16),
        max_turns=state.max_turns.astype(jnp.int16),
    )


def _unpack_face_bits(face_bits: jax.Array):
    """(H, W) uint8 bitmask -> 4 float32 (H, W) planes."""
    return (
        ((face_bits & jnp.uint8(1)) != 0).astype(jnp.float32),
        ((face_bits & jnp.uint8(2)) != 0).astype(jnp.float32),
        ((face_bits & jnp.uint8(4)) != 0).astype(jnp.float32),
        ((face_bits & jnp.uint8(8)) != 0).astype(jnp.float32),
    )


def build_atk_tensors(obs: AtkObs):
    """Unpack AtkObs -> (spatial (30,30,19), entities (4,9), context (1,3))."""
    is_place_vip = obs.phase == PHASE_PLACE_VIP
    is_play = obs.phase == PHASE_PLAY
    ones = jnp.ones((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)

    obs_mask = jnp.where(is_place_vip, ones, _unpack_bool_grid(obs.team_vis_bits))
    explored = jnp.where(is_place_vip, ones, _unpack_bool_grid(obs.atk_explored_bits))
    vip_possible = _unpack_bool_grid(obs.vip_possible_bits)

    vis_opaque = obs.known_grid == TILE_OPAQUE
    vis_glass2 = obs.known_grid == TILE_GLASS_2WAY
    vis_ow_n = obs.known_grid == TILE_ONEWAY_N
    vis_ow_e = obs.known_grid == TILE_ONEWAY_E
    vis_ow_s = obs.known_grid == TILE_ONEWAY_S
    vis_ow_w = obs.known_grid == TILE_ONEWAY_W

    ally_pos = obs.ally_pos.astype(jnp.int32)
    ally_map = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    ally_map = ally_map.at[ally_pos[:, 0], ally_pos[:, 1]].max(
        obs.ally_alive.astype(jnp.float32)
    )

    vip_place_mask = jnp.where(
        is_place_vip,
        ~_IN_VIP_FORBIDDEN,
        jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_),
    )
    ef0, ef1, ef2, ef3 = _unpack_face_bits(obs.enemy_face)

    spatial = jnp.stack(
        [
            obs_mask.astype(jnp.float32),
            explored.astype(jnp.float32),
            _unpack_u8_unit(obs.vis_recency),
            vis_opaque.astype(jnp.float32),
            vis_glass2.astype(jnp.float32),
            vis_ow_n.astype(jnp.float32),
            vis_ow_e.astype(jnp.float32),
            vis_ow_s.astype(jnp.float32),
            vis_ow_w.astype(jnp.float32),
            ally_map,
            _unpack_u8_unit(obs.enemy_heat),
            _unpack_u8_unit(obs.vip_heat),
            vip_possible.astype(jnp.float32),
            _ATK_SPAWN_F32,
            vip_place_mask.astype(jnp.float32),
            ef0,
            ef1,
            ef2,
            ef3,
        ],
        axis=-1,
    )

    facing_oh = jax.nn.one_hot(obs.ally_facing.astype(jnp.int32), 4, dtype=jnp.float32)
    coords = ally_pos.astype(jnp.float32) / float(GRID_SIZE)
    entities = jnp.concatenate(
        [
            coords,
            facing_oh,
            obs.ally_alive.astype(jnp.float32)[:, None],
            (obs.ally_stun > 0).astype(jnp.float32)[:, None],
            (obs.ally_cd.astype(jnp.float32) / _ATK_MAX_FIRE_CD)[:, None],
        ],
        axis=-1,
    )  # (4, 9)

    time_frac = obs.play_turn.astype(jnp.float32) / jnp.maximum(
        1.0, obs.max_turns.astype(jnp.float32)
    )
    enemy_alive_frac = obs.enemy_alive_count.astype(jnp.float32) / float(N_DEFENDERS)
    context = jnp.array(
        [
            is_place_vip.astype(jnp.float32),
            is_play.astype(jnp.float32),
            time_frac,
            enemy_alive_frac,
        ],
        dtype=jnp.float32,
    )[None, :]  # (1, 4)
    return spatial, entities, context


def build_def_tensors(obs: DefObs):
    """Unpack DefObs -> (spatial (30,30,17), entities (4,10), context (1,8))."""
    is_setup = obs.phase != PHASE_PLAY
    ones = jnp.ones((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    obs_mask = jnp.where(is_setup, ones, _unpack_bool_grid(obs.team_vis_bits))
    reachable = _unpack_bool_grid(obs.reachable_bits)

    w_opaque = obs.grid == TILE_OPAQUE
    w_glass2 = obs.grid == TILE_GLASS_2WAY
    w_ow_n = obs.grid == TILE_ONEWAY_N
    w_ow_e = obs.grid == TILE_ONEWAY_E
    w_ow_s = obs.grid == TILE_ONEWAY_S
    w_ow_w = obs.grid == TILE_ONEWAY_W

    ally_pos = obs.ally_pos.astype(jnp.int32)
    vip_map = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32).at[
        ally_pos[0, 0], ally_pos[0, 1]
    ].set(obs.ally_alive[0].astype(jnp.float32))
    guard_map = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32).at[
        ally_pos[1:, 0], ally_pos[1:, 1]
    ].max(obs.ally_alive[1:].astype(jnp.float32))

    ef0, ef1, ef2, ef3 = _unpack_face_bits(obs.enemy_face)

    spatial = jnp.stack(
        [
            obs_mask.astype(jnp.float32),
            _unpack_u8_unit(obs.vis_recency),
            w_opaque.astype(jnp.float32),
            w_glass2.astype(jnp.float32),
            w_ow_n.astype(jnp.float32),
            w_ow_e.astype(jnp.float32),
            w_ow_s.astype(jnp.float32),
            w_ow_w.astype(jnp.float32),
            vip_map,
            guard_map,
            _unpack_u8_unit(obs.enemy_heat),
            _ATK_SPAWN_F32,
            reachable.astype(jnp.float32),
            ef0,
            ef1,
            ef2,
            ef3,
        ],
        axis=-1,
    )

    facing_oh = jax.nn.one_hot(obs.ally_facing.astype(jnp.int32), 4, dtype=jnp.float32)
    coords = ally_pos.astype(jnp.float32) / float(GRID_SIZE)
    entities = jnp.concatenate(
        [
            coords,
            facing_oh,
            obs.ally_alive.astype(jnp.float32)[:, None],
            _DEF_IS_VIP[:, None],
            (obs.ally_stun > 0).astype(jnp.float32)[:, None],
            (obs.ally_cd.astype(jnp.float32) / _DEF_MAX_FIRE_CD)[:, None],
        ],
        axis=-1,
    )  # (4, 10)

    # Defense phases: PHASE_WALLS=1 -> 0, PHASE_SPAWN_DEF=2 -> 1, PHASE_PLAY=3 -> 2
    def_phase_idx = jnp.clip(obs.phase.astype(jnp.int32) - 1, 0, 2)
    phase_oh = jax.nn.one_hot(def_phase_idx, 3, dtype=jnp.float32)
    budget_frac = obs.budget.astype(jnp.float32) / _BUDGET_NORM
    def_frac = jnp.array(
        [obs.def_placed.astype(jnp.float32) / float(N_DEFENDERS)], dtype=jnp.float32
    )
    time_frac = jnp.array(
        [
            obs.play_turn.astype(jnp.float32)
            / jnp.maximum(1.0, obs.max_turns.astype(jnp.float32))
        ],
        dtype=jnp.float32,
    )
    enemy_alive_frac = jnp.array(
        [obs.enemy_alive_count.astype(jnp.float32) / float(N_ATTACKERS)],
        dtype=jnp.float32,
    )
    context = jnp.concatenate(
        [phase_oh, budget_frac, def_frac, time_frac, enemy_alive_frac]
    )[None, :]  # (1, 9)
    return spatial, entities, context


# --- Parameter initialization ---

def _init_backbone(
    key: jax.Array,
    obs_channels: int,
    entity_dim: int,
    context_dim: int,
    cfg: NetConfig,
) -> dict:
    d = cfg.embed_dim
    n_layers = cfg.num_layers
    mlp_dim = d * cfg.mlp_mult
    patch_in = PATCH_SIZE * PATCH_SIZE * obs_channels
    keys = jax.random.split(key, 10)

    def linear(k, in_dim, out_dim, scale=None):
        s = (1.0 / math.sqrt(in_dim)) if scale is None else scale
        return {
            "w": jax.random.normal(k, (in_dim, out_dim), dtype=jnp.float32) * s,
            "b": jnp.zeros((out_dim,), dtype=jnp.float32),
        }

    def stacked_linear(k, in_dim, out_dim, scale=None):
        s = (1.0 / math.sqrt(in_dim)) if scale is None else scale
        return {
            "w": jax.random.normal(k, (n_layers, in_dim, out_dim), dtype=jnp.float32) * s,
            "b": jnp.zeros((n_layers, out_dim), dtype=jnp.float32),
        }

    resid_scale = 1.0 / math.sqrt(2.0 * max(1, n_layers) * d)
    mlp2_scale = 1.0 / math.sqrt(2.0 * max(1, n_layers) * mlp_dim)

    return {
        "patch_proj": linear(keys[0], patch_in, d),
        "pos_embed": jax.random.normal(keys[1], (NUM_PATCHES, d), dtype=jnp.float32) * 0.02,
        "entity_proj": linear(keys[2], entity_dim, d),
        "context_proj": linear(keys[3], context_dim, d),
        "val_token": jax.random.normal(keys[4], (1, d), dtype=jnp.float32) * 0.02,
        "blocks": {
            "norm1_g": jnp.ones((n_layers, d), dtype=jnp.float32),
            "qkv": stacked_linear(keys[5], d, 3 * d),
            "attn_out": stacked_linear(keys[6], d, d, scale=resid_scale),
            "norm2_g": jnp.ones((n_layers, d), dtype=jnp.float32),
            "mlp_1": stacked_linear(keys[7], d, mlp_dim),
            "mlp_2": stacked_linear(keys[8], mlp_dim, d, scale=mlp2_scale),
        },
        "final_norm_g": jnp.ones((d,), dtype=jnp.float32),
    }


def _init_head(key: jax.Array, in_dim: int, out_dim: int, scale: float = 0.02) -> dict:
    return {
        "w": jax.random.normal(key, (in_dim, out_dim), dtype=jnp.float32) * scale,
        "b": jnp.zeros((out_dim,), dtype=jnp.float32),
    }


def init_atk_params(key: jax.Array, cfg: NetConfig | None = None) -> dict:
    """Initialize standalone Attack Patch-Transformer policy & value network."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    d = cfg.embed_dim
    spawn_out = PATCH_SIZE * PATCH_SIZE * 4
    k_bb, k_act, k_vip, k_val = jax.random.split(key, 4)
    p = _init_backbone(k_bb, ATK_OBS_CHANNELS, ATK_ENTITY_DIM, ATK_CONTEXT_DIM, cfg)
    p["action_head"] = _init_head(k_act, d, N_ACTIONS)
    p["vip_place_head"] = _init_head(k_vip, d, spawn_out)
    p["value_head"] = _init_head(k_val, d, 1)
    return p


def init_def_params(key: jax.Array, cfg: NetConfig | None = None) -> dict:
    """Initialize standalone Defense Patch-Transformer policy & value network."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    d = cfg.embed_dim
    wall_out = PATCH_SIZE * PATCH_SIZE * 5
    spawn_out = PATCH_SIZE * PATCH_SIZE * 4
    k_bb, k_act, k_wall, k_spwn, k_val = jax.random.split(key, 5)
    p = _init_backbone(k_bb, DEF_OBS_CHANNELS, DEF_ENTITY_DIM, DEF_CONTEXT_DIM, cfg)
    p["action_head"] = _init_head(k_act, d, N_ACTIONS)
    p["wall_head"] = _init_head(k_wall, d, wall_out)
    p["guard_spawn_head"] = _init_head(k_spwn, d, spawn_out)
    p["value_head"] = _init_head(k_val, d, 1)
    return p


def init_policy_params(key: jax.Array, cfg: NetConfig | None = None) -> dict:
    """Initialize dual-network parameter PyTree: {'atk': ..., 'def': ...}."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    k_atk, k_def = jax.random.split(key, 2)
    return {
        "atk": init_atk_params(k_atk, cfg),
        "def": init_def_params(k_def, cfg),
    }


# --- Forward passes ---

def _rms_norm(x: jax.Array, g: jax.Array, eps: float = 1e-5) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype) * g


def _unpatchify_batch(spat_out: jax.Array, head_params: dict, out_channels: int) -> jax.Array:
    b = spat_out.shape[0]
    gh = GRID_SIZE // PATCH_SIZE
    raw = spat_out @ head_params["w"] + head_params["b"]
    raw = raw.reshape(b, gh, gh, PATCH_SIZE, PATCH_SIZE, out_channels)
    return jnp.transpose(raw, (0, 1, 3, 2, 4, 5)).reshape(
        b, GRID_SIZE, GRID_SIZE, out_channels
    )


def _run_transformer(
    params: dict,
    spatial: jax.Array,
    entities: jax.Array,
    context: jax.Array,
    obs_channels: int,
    cfg: NetConfig,
):
    b = spatial.shape[0]
    gh = GRID_SIZE // PATCH_SIZE
    d = cfg.embed_dim
    num_heads = cfg.num_heads
    head_dim = d // num_heads

    compute_dtype = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    p = jax.tree.map(lambda a: a.astype(compute_dtype), params)

    patches = spatial.reshape(b, gh, PATCH_SIZE, gh, PATCH_SIZE, obs_channels)
    patches = jnp.transpose(patches, (0, 1, 3, 2, 4, 5)).reshape(b, NUM_PATCHES, -1)
    patches = patches.astype(compute_dtype)
    entities = entities.astype(compute_dtype)
    context = context.astype(compute_dtype)

    spatial_tokens = patches @ p["patch_proj"]["w"] + p["patch_proj"]["b"] + p["pos_embed"][None, :, :]
    entity_tokens = entities @ p["entity_proj"]["w"] + p["entity_proj"]["b"]
    context_token = context @ p["context_proj"]["w"] + p["context_proj"]["b"]
    val_token = jnp.broadcast_to(p["val_token"][None, :, :], (b, 1, d))

    x = jnp.concatenate([spatial_tokens, entity_tokens, context_token, val_token], axis=1)
    n_tok = x.shape[1]
    attn_impl = "cudnn" if (cfg.use_bf16 and jax.default_backend() == "gpu") else None

    def block_fn(x_in, blk):
        h = _rms_norm(x_in, blk["norm1_g"])
        qkv = h @ blk["qkv"]["w"] + blk["qkv"]["b"]
        qkv = qkv.reshape(b, n_tok, 3, num_heads, head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        attn_out = jax.nn.dot_product_attention(q, k, v, implementation=attn_impl)
        attn_out = attn_out.reshape(b, n_tok, d)
        x_mid = x_in + (attn_out @ blk["attn_out"]["w"] + blk["attn_out"]["b"])

        h2 = _rms_norm(x_mid, blk["norm2_g"])
        mlp_h = jax.nn.gelu(h2 @ blk["mlp_1"]["w"] + blk["mlp_1"]["b"], approximate=True)
        return x_mid + (mlp_h @ blk["mlp_2"]["w"] + blk["mlp_2"]["b"])

    blks = p["blocks"]
    for i in range(cfg.num_layers):
        blk_i = jax.tree.map(lambda a: a[i], blks)
        x = block_fn(x, blk_i)
    x = _rms_norm(x, p["final_norm_g"])

    spat_out = x[:, :NUM_PATCHES, :]
    ent_out = x[:, NUM_PATCHES : NUM_PATCHES + N_ATTACKERS, :]
    val_out = x[:, -1, :]
    return spat_out, ent_out, val_out


def forward_atk_backbone(atk_params: dict, atk_obs: AtkObs, cfg: NetConfig):
    spatial, entities, context = jax.vmap(build_atk_tensors)(atk_obs)
    return _run_transformer(atk_params, spatial, entities, context, ATK_OBS_CHANNELS, cfg)


def forward_def_backbone(def_params: dict, def_obs: DefObs, cfg: NetConfig):
    spatial, entities, context = jax.vmap(build_def_tensors)(def_obs)
    return _run_transformer(def_params, spatial, entities, context, DEF_OBS_CHANNELS, cfg)


def readout_play_value(team_params: dict, ent_out: jax.Array, val_out: jax.Array, cfg: NetConfig):
    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    ah_w, ah_b = team_params["action_head"]["w"].astype(dt), team_params["action_head"]["b"].astype(dt)
    vh_w, vh_b = team_params["value_head"]["w"].astype(dt), team_params["value_head"]["b"].astype(dt)
    play_logits = (ent_out @ ah_w + ah_b).astype(jnp.float32)
    value_logit = (val_out @ vh_w + vh_b).squeeze(-1).astype(jnp.float32)
    return play_logits, value_logit


def readout_value(team_params: dict, val_out: jax.Array, cfg: NetConfig) -> jax.Array:
    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    vh_w, vh_b = team_params["value_head"]["w"].astype(dt), team_params["value_head"]["b"].astype(dt)
    return (val_out @ vh_w + vh_b).squeeze(-1).astype(jnp.float32)


def readout_vip_place(atk_params: dict, spat_out: jax.Array, cfg: NetConfig) -> jax.Array:
    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    vh = {
        "w": atk_params["vip_place_head"]["w"].astype(dt),
        "b": atk_params["vip_place_head"]["b"].astype(dt),
    }
    return _unpatchify_batch(spat_out, vh, 4).astype(jnp.float32)


def readout_wall(def_params: dict, spat_out: jax.Array, cfg: NetConfig) -> jax.Array:
    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    wh = {
        "w": def_params["wall_head"]["w"].astype(dt),
        "b": def_params["wall_head"]["b"].astype(dt),
    }
    return _unpatchify_batch(spat_out, wh, 5).astype(jnp.float32)


def readout_guard_spawn(def_params: dict, spat_out: jax.Array, cfg: NetConfig) -> jax.Array:
    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    sh = {
        "w": def_params["guard_spawn_head"]["w"].astype(dt),
        "b": def_params["guard_spawn_head"]["b"].astype(dt),
    }
    return _unpatchify_batch(spat_out, sh, 4).astype(jnp.float32)


# --- Legal masks from AtkObs / DefObs (exact match to env.py) ---

def _atk_valid_vip_mask(obs: AtkObs) -> jax.Array:
    return (obs.known_grid == TILE_EMPTY) & (~_IN_VIP_FORBIDDEN)


def _def_valid_wall_mask(obs: DefObs) -> jax.Array:
    vip_cell = (
        (_YS == obs.ally_pos[0, 0].astype(jnp.int32))
        & (_XS == obs.ally_pos[0, 1].astype(jnp.int32))
        & obs.ally_alive[0]
    )
    return (obs.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~vip_cell)


def _def_valid_guard_spawn_mask(obs: DefObs) -> jax.Array:
    occupied = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    ap = obs.ally_pos.astype(jnp.int32)
    occupied = occupied.at[ap[:, 0], ap[:, 1]].max(obs.ally_alive)
    reachable = _unpack_bool_grid(obs.reachable_bits)
    return reachable & (obs.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~occupied)


def _can_hit_along_ray(
    grid: jax.Array,
    enemy_face: jax.Array,
    ally_pos: jax.Array,
    ally_facing: jax.Array,
) -> jax.Array:
    """Return (N_team,) bool: whether each agent's clear firing ray can hit a visible enemy.

    Strictly information-hygienic: uses only the team's known grid and live visible
    enemy_face map (non-zero for any living visible enemy regardless of facing/defense).
    Empty tiles never block vision and FIRE_RANGE <= VISION_RADIUS, so every cell on a
    clear firing ray is guaranteed visible to the shooter.
    """
    pos = ally_pos.astype(jnp.int32)
    sf = ally_facing.astype(jnp.int32)
    sy = pos[:, 0]
    sx = pos[:, 1]
    dy = _DIR_DY[sf]
    dx = _DIR_DX[sf]

    clear = jnp.ones(sf.shape, dtype=jnp.bool_)
    can_hit = jnp.zeros(sf.shape, dtype=jnp.bool_)
    for step_k in range(1, FIRE_RANGE + 1):
        ry = sy + dy * step_k
        rx = sx + dx * step_k
        in_b = (ry >= 0) & (ry < GRID_SIZE) & (rx >= 0) & (rx < GRID_SIZE)
        ry_c = jnp.clip(ry, 0, GRID_SIZE - 1)
        rx_c = jnp.clip(rx, 0, GRID_SIZE - 1)
        clear = clear & in_b & (grid[ry_c, rx_c] == TILE_EMPTY)
        can_hit = can_hit | (clear & (enemy_face[ry_c, rx_c] != 0))
    return can_hit


def _atk_play_legal_mask(obs: AtkObs) -> jax.Array:
    can_fire = (obs.ally_cd == 0) & _can_hit_along_ray(
        obs.known_grid, obs.enemy_face, obs.ally_pos, obs.ally_facing
    )
    legal = jnp.ones((N_ATTACKERS, N_ACTIONS), dtype=jnp.bool_)
    return legal.at[:, ACTION_FIRE].set(can_fire)


def _def_play_legal_mask(obs: DefObs) -> jax.Array:
    can_fire = (
        (obs.ally_cd == 0)
        & (~_DEF_IS_VIP_BOOL)
        & _can_hit_along_ray(
            obs.grid, obs.enemy_face, obs.ally_pos, obs.ally_facing
        )
    )
    legal = jnp.ones((N_DEFENDERS, N_ACTIONS), dtype=jnp.bool_)
    return legal.at[:, ACTION_FIRE].set(can_fire)


def _play_magnet_logp(legal: jax.Array, kind: str) -> jax.Array:
    """Magnet log-probs (N_team, N_ACTIONS) for PHASE_PLAY: 'hierarchical', 'low_fire', or 'uniform'."""
    if kind == "uniform":
        n_legal = jnp.maximum(jnp.sum(legal, axis=-1, keepdims=True).astype(jnp.float32), 1.0)
        return jnp.where(legal, -jnp.log(n_legal), -1e9)
    if kind == "low_fire":
        can_fire = legal[:, ACTION_FIRE : ACTION_FIRE + 1]
        fire_mass = jnp.where(can_fire, 0.01, 0.0)
        non_fire_p = (1.0 - fire_mass) / float(N_MOVE_DIRS + 4)
        probs = jnp.concatenate(
            [
                jnp.broadcast_to(non_fire_p, (legal.shape[0], N_MOVE_DIRS + 4)),
                fire_mass,
            ],
            axis=-1,
        )
        return jnp.where(legal, jnp.log(jnp.maximum(probs, 1e-12)), -1e9)
    # Default 'hierarchical': uniform over {move, rotate, [fire]} and uniform within each category.
    can_fire = legal[:, ACTION_FIRE : ACTION_FIRE + 1]
    return jnp.where(can_fire, _MAG_HIER_FIRE_LP, _MAG_HIER_NOFIRE_LP)


# --- Action sampling ---

def sample_atk_play_only(play_logits: jax.Array, obs: AtkObs, key: jax.Array):
    zeros = jnp.zeros((N_AGENTS,), dtype=jnp.int32)
    legal = _atk_play_legal_mask(obs)
    masked = jnp.where(legal, play_logits, -1e9)
    active_actions = jax.random.categorical(key, masked, axis=-1).astype(jnp.int32)
    actions = zeros.at[:N_ATTACKERS].set(active_actions)
    can_act = obs.ally_alive & (obs.ally_stun == 0)
    return actions, jnp.any(can_act)


def sample_atk_full(
    play_logits: jax.Array,
    vip_place_raw: jax.Array,
    obs: AtkObs,
    key: jax.Array,
):
    k_play, k_vip = jax.random.split(key, 2)
    zeros = jnp.zeros((N_AGENTS,), dtype=jnp.int32)
    play_actions, play_has_dec = sample_atk_play_only(play_logits, obs, k_play)

    vip_mask = _atk_valid_vip_mask(obs)
    vip_logits = jnp.where(vip_mask[:, :, None], vip_place_raw, -1e9).reshape(-1)
    vip_idx = jax.random.categorical(k_vip, vip_logits).astype(jnp.int32)
    vip_actions = zeros.at[0].set(vip_idx)

    is_place_vip = obs.phase == PHASE_PLACE_VIP
    actions = jnp.where(is_place_vip, vip_actions, play_actions)
    has_dec = jnp.where(is_place_vip, jnp.bool_(True), play_has_dec)
    return actions, has_dec


def sample_def_play_only(play_logits: jax.Array, obs: DefObs, key: jax.Array):
    zeros = jnp.zeros((N_AGENTS,), dtype=jnp.int32)
    legal = _def_play_legal_mask(obs)
    masked = jnp.where(legal, play_logits, -1e9)
    active_actions = jax.random.categorical(key, masked, axis=-1).astype(jnp.int32)
    actions = zeros.at[N_ATTACKERS:].set(active_actions)
    can_act = obs.ally_alive & (obs.ally_stun == 0)
    return actions, jnp.any(can_act)


def sample_def_full(
    play_logits: jax.Array,
    wall_raw: jax.Array,
    guard_spawn_raw: jax.Array,
    obs: DefObs,
    key: jax.Array,
):
    k_play, k_wall, k_dir, k_spawn = jax.random.split(key, 4)
    zeros = jnp.zeros((N_AGENTS,), dtype=jnp.int32)

    play_actions, play_has_dec = sample_def_play_only(play_logits, obs, k_play)

    # PHASE_WALLS (Plackett-Luce via Gumbel-Top-K)
    cell_logits = wall_raw[:, :, 0].reshape(-1)
    dir_logits = wall_raw[:, :, 1:].reshape(-1, 4)
    wall_mask = _def_valid_wall_mask(obs).reshape(-1)
    u = jax.random.uniform(k_wall, (GRID_SIZE * GRID_SIZE,), minval=1e-6, maxval=1.0 - 1e-6)
    gumbel = -jnp.log(-jnp.log(u))
    noisy_scores = jnp.where(wall_mask, cell_logits + gumbel, -1e9)
    _, top_cells = jax.lax.top_k(noisy_scores, WALLS_PER_SETUP_TURN)

    flat_dir_logits = dir_logits[top_cells]
    chosen_dirs = jax.random.categorical(k_dir, flat_dir_logits, axis=-1).astype(jnp.int32)
    bucket = active_wall_bucket(obs.budget.astype(jnp.int32))
    variants = jnp.where(
        bucket == 0,
        jnp.zeros((WALLS_PER_SETUP_TURN,), dtype=jnp.int32),
        jnp.where(
            bucket == 1,
            jnp.ones((WALLS_PER_SETUP_TURN,), dtype=jnp.int32),
            2 + chosen_dirs,
        ),
    )
    wall_actions = zeros.at[:WALLS_PER_SETUP_TURN].set(
        top_cells.astype(jnp.int32) * N_WALL_TYPES + variants
    )

    # PHASE_SPAWN_DEF
    spawn_mask = _def_valid_guard_spawn_mask(obs)
    spawn_logits = jnp.where(spawn_mask[:, :, None], guard_spawn_raw, -1e9).reshape(-1)
    spawn_idx = jax.random.categorical(k_spawn, spawn_logits).astype(jnp.int32)
    spawn_actions = zeros.at[0].set(spawn_idx)

    is_walls = obs.phase == PHASE_WALLS
    is_spawn = obs.phase == PHASE_SPAWN_DEF
    actions = jnp.where(
        is_walls, wall_actions, jnp.where(is_spawn, spawn_actions, play_actions)
    )
    has_dec = jnp.where(is_walls | is_spawn, jnp.bool_(True), play_has_dec)
    return actions, has_dec


# --- Exact action evaluation (PPO + reverse KL + magnet) ---

def _eval_play_common(
    play_logits: jax.Array,
    ref_play_logits: jax.Array,
    legal_play: jax.Array,
    can_act: jax.Array,
    active_acts: jax.Array,
    magnet_kind: str,
):
    can_act_f = can_act.astype(jnp.float32)
    lp_play = jax.nn.log_softmax(jnp.where(legal_play, play_logits, -1e9), axis=-1)
    p_play = jnp.where(legal_play, jnp.exp(lp_play), 0.0)
    ref_lp_play = jax.nn.log_softmax(jnp.where(legal_play, ref_play_logits, -1e9), axis=-1)
    mag_lp_play = _play_magnet_logp(legal_play, magnet_kind)

    idx = jnp.arange(N_ATTACKERS)
    clipped_acts = jnp.clip(active_acts, 0, N_ACTIONS - 1)
    logp = jnp.sum(can_act_f * lp_play[idx, clipped_acts])
    old_logp = jnp.sum(can_act_f * ref_lp_play[idx, clipped_acts])
    kl_data = jnp.sum(
        can_act_f * jnp.sum(jnp.where(legal_play, p_play * (lp_play - ref_lp_play), 0.0), axis=-1)
    )
    kl_mag = jnp.sum(
        can_act_f * jnp.sum(jnp.where(legal_play, p_play * (lp_play - mag_lp_play), 0.0), axis=-1)
    )
    ent = jnp.sum(
        can_act_f * (-jnp.sum(jnp.where(legal_play, p_play * lp_play, 0.0), axis=-1))
    )
    return logp, old_logp, kl_data, kl_mag, ent


def _eval_spatial_spawn(
    spawn_raw: jax.Array,
    ref_spawn_raw: jax.Array,
    spawn_mask: jax.Array,
    actions: jax.Array,
):
    spawn_mask_flat = jnp.broadcast_to(spawn_mask[:, :, None], (GRID_SIZE, GRID_SIZE, 4)).reshape(-1)
    s_lp = jax.nn.log_softmax(jnp.where(spawn_mask_flat, spawn_raw.reshape(-1), -1e9))
    s_p = jnp.where(spawn_mask_flat, jnp.exp(s_lp), 0.0)
    ref_s_lp = jax.nn.log_softmax(jnp.where(spawn_mask_flat, ref_spawn_raw.reshape(-1), -1e9))
    n_leg = jnp.maximum(jnp.sum(spawn_mask_flat).astype(jnp.float32), 1.0)
    mag_lp = -jnp.log(n_leg)

    spawn_act = jnp.clip(actions[0], 0, GRID_SIZE * GRID_SIZE * 4 - 1)
    return (
        s_lp[spawn_act],
        ref_s_lp[spawn_act],
        jnp.sum(jnp.where(spawn_mask_flat, s_p * (s_lp - ref_s_lp), 0.0)),
        jnp.sum(jnp.where(spawn_mask_flat, s_p * (s_lp - mag_lp), 0.0)),
        -jnp.sum(jnp.where(spawn_mask_flat, s_p * s_lp, 0.0)),
    )


def eval_atk_play_single(
    play_logits: jax.Array,
    ref_play_logits: jax.Array,
    obs: AtkObs,
    actions: jax.Array,
    magnet_kind: str = "hierarchical",
):
    return _eval_play_common(
        play_logits,
        ref_play_logits,
        _atk_play_legal_mask(obs),
        obs.ally_alive & (obs.ally_stun == 0),
        actions[:N_ATTACKERS],
        magnet_kind,
    )


def eval_atk_action_single(
    play_logits: jax.Array,
    vip_place_raw: jax.Array,
    ref_play_logits: jax.Array,
    ref_vip_place_raw: jax.Array,
    obs: AtkObs,
    actions: jax.Array,
    magnet_kind: str = "hierarchical",
):
    play_out = eval_atk_play_single(play_logits, ref_play_logits, obs, actions, magnet_kind)
    vip_out = _eval_spatial_spawn(
        vip_place_raw, ref_vip_place_raw, _atk_valid_vip_mask(obs), actions
    )
    is_place_vip = obs.phase == PHASE_PLACE_VIP
    return tuple(jnp.where(is_place_vip, v, p) for p, v in zip(play_out, vip_out))


def eval_def_play_single(
    play_logits: jax.Array,
    ref_play_logits: jax.Array,
    obs: DefObs,
    actions: jax.Array,
    magnet_kind: str = "hierarchical",
):
    return _eval_play_common(
        play_logits,
        ref_play_logits,
        _def_play_legal_mask(obs),
        obs.ally_alive & (obs.ally_stun == 0),
        actions[N_ATTACKERS:],
        magnet_kind,
    )


def eval_def_wall_single(
    wall_raw: jax.Array,
    ref_wall_raw: jax.Array,
    obs: DefObs,
    actions: jax.Array,
):
    wall_acts = actions[:WALLS_PER_SETUP_TURN]
    chosen_cells = jnp.clip(wall_acts // N_WALL_TYPES, 0, GRID_SIZE * GRID_SIZE - 1)
    chosen_vars = jnp.clip(wall_acts % N_WALL_TYPES, 0, N_WALL_TYPES - 1)
    chosen_dirs = jnp.clip(chosen_vars - 2, 0, 3)

    cell_logits = wall_raw[:, :, 0].reshape(-1)
    ref_cell_logits = ref_wall_raw[:, :, 0].reshape(-1)
    dir_logits = wall_raw[:, :, 1:].reshape(-1, 4)[chosen_cells]
    ref_dir_logits = ref_wall_raw[:, :, 1:].reshape(-1, 4)[chosen_cells]
    wall_mask = _def_valid_wall_mask(obs).reshape(-1)

    def pl_eval_step(mask, c_idx):
        lp = jax.nn.log_softmax(jnp.where(mask, cell_logits, -1e9))
        p = jnp.where(mask, jnp.exp(lp), 0.0)
        ref_lp = jax.nn.log_softmax(jnp.where(mask, ref_cell_logits, -1e9))
        n_leg = jnp.maximum(jnp.sum(mask).astype(jnp.float32), 1.0)
        mag_lp = -jnp.log(n_leg)
        kl_d = jnp.sum(jnp.where(mask, p * (lp - ref_lp), 0.0))
        kl_m = jnp.sum(jnp.where(mask, p * (lp - mag_lp), 0.0))
        ent = -jnp.sum(jnp.where(mask, p * lp, 0.0))
        return mask.at[c_idx].set(False), (lp[c_idx], ref_lp[c_idx], kl_d, kl_m, ent)

    _, (pl_lp, pl_ref_lp, pl_kl_d, pl_kl_m, pl_ent) = jax.lax.scan(
        pl_eval_step, wall_mask, chosen_cells
    )
    wall_logp = jnp.sum(pl_lp)
    wall_old_logp = jnp.sum(pl_ref_lp)
    wall_kl_data = jnp.sum(pl_kl_d)
    wall_kl_mag = jnp.sum(pl_kl_m)
    wall_ent = jnp.sum(pl_ent)

    d_lp = jax.nn.log_softmax(dir_logits, axis=-1)
    d_p = jnp.exp(d_lp)
    ref_d_lp = jax.nn.log_softmax(ref_dir_logits, axis=-1)
    is_oneway = active_wall_bucket(obs.budget.astype(jnp.int32)) == 2
    idx_w = jnp.arange(WALLS_PER_SETUP_TURN)
    wall_logp = wall_logp + jnp.where(is_oneway, jnp.sum(d_lp[idx_w, chosen_dirs]), 0.0)
    wall_old_logp = wall_old_logp + jnp.where(is_oneway, jnp.sum(ref_d_lp[idx_w, chosen_dirs]), 0.0)
    wall_kl_data = wall_kl_data + jnp.where(is_oneway, jnp.sum(d_p * (d_lp - ref_d_lp)), 0.0)
    wall_kl_mag = wall_kl_mag + jnp.where(is_oneway, jnp.sum(d_p * (d_lp + math.log(4.0))), 0.0)
    wall_ent = wall_ent + jnp.where(is_oneway, -jnp.sum(d_p * d_lp), 0.0)
    return wall_logp, wall_old_logp, wall_kl_data, wall_kl_mag, wall_ent


def eval_def_action_single(
    play_logits: jax.Array,
    wall_raw: jax.Array,
    guard_spawn_raw: jax.Array,
    ref_play_logits: jax.Array,
    ref_wall_raw: jax.Array,
    ref_guard_spawn_raw: jax.Array,
    obs: DefObs,
    actions: jax.Array,
    magnet_kind: str = "hierarchical",
):
    play_out = eval_def_play_single(play_logits, ref_play_logits, obs, actions, magnet_kind)
    wall_out = eval_def_wall_single(wall_raw, ref_wall_raw, obs, actions)
    spawn_out = _eval_spatial_spawn(
        guard_spawn_raw, ref_guard_spawn_raw, _def_valid_guard_spawn_mask(obs), actions
    )
    is_walls = obs.phase == PHASE_WALLS
    is_spawn = obs.phase == PHASE_SPAWN_DEF
    return tuple(
        jnp.where(is_walls, w, jnp.where(is_spawn, s, p))
        for p, w, s in zip(play_out, wall_out, spawn_out)
    )


# --- Single-state convenience wrappers (used by server.py, eval_walls.py, benchmark.py) ---

def sample_actions(
    params: dict, state: EnvState, key: jax.Array, cfg: NetConfig | None = None
) -> jax.Array:
    """Sample full (N_AGENTS,) action vector for a single EnvState using the active team's net."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]

    def _run_atk(_):
        obs = extract_atk_obs(state)
        obs_b = jax.tree.map(lambda a: a[None, ...], obs)
        sp, ent, val = forward_atk_backbone(params["atk"], obs_b, cfg)
        pl, _ = readout_play_value(params["atk"], ent, val, cfg)
        vp = readout_vip_place(params["atk"], sp, cfg)
        acts, _ = sample_atk_full(pl[0], vp[0], obs, key)
        return acts

    def _run_def(_):
        obs = extract_def_obs(state)
        obs_b = jax.tree.map(lambda a: a[None, ...], obs)
        sp, ent, val = forward_def_backbone(params["def"], obs_b, cfg)
        pl, _ = readout_play_value(params["def"], ent, val, cfg)
        wr = readout_wall(params["def"], sp, cfg)
        gs = readout_guard_spawn(params["def"], sp, cfg)
        acts, _ = sample_def_full(pl[0], wr[0], gs[0], obs, key)
        return acts

    return jax.lax.cond(state.active_team == TEAM_ATTACK, _run_atk, _run_def, None)


def count_params(params: dict) -> int:
    return sum(int(x.size) for x in jax.tree.leaves(params))
