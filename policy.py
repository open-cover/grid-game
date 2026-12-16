"""High-throughput pure-JAX Patch-Transformer policy & value network for 4-phase VIP game.

Designed for maximum RTX 4090 throughput (BF16 Tensor Cores, fused SDPA, stacked scan
layers, compact rollout observations) and exact Ataraxos PPO + KL + magnet evaluation.

Architecture (30x30 grid):
- 5x5 patchify stem: (30, 30, 19) -> (6, 6, D) = 36 spatial tokens + learned pos_embed
- + 4 entity tokens for active team's agents (10 features each)
- + 1 context token (10 features: phase one-hot, budget fracs, def_placed, time, is_defend)
- + 1 learned value token
- = 42 tokens total -> L stacked Pre-RMSNorm Transformer blocks (fused SDPA + GELU MLP)
- 4 readout heads (outputs cast to fp32):
  1. action_head: 4 entity tokens -> (4, 9) play actions
  2. wall_head: 36 spatial tokens -> (30, 30, 5) cell score + 1-way dir logits
  3. spawn_head: 36 spatial tokens -> (30, 30, 4) VIP / defender spawn (y, x, facing)
  4. value_head: 1 value token -> () Bernoulli win-logit for active_team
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
    N_MOVE_DIRS,
    N_ACTIONS,
    ACTION_FIRE,
    ATK_FIRE_COOLDOWN,
    DEF_FIRE_COOLDOWN,
    N_WALL_TYPES,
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
    valid_wall_cell_mask,
    valid_defender_spawn_mask,
)

OBS_CHANNELS = 19  # 15 base channels (incl. vis_recency + vip_possible) + 4 live enemy facing channels
ENTITY_DIM = 10    # [y/H, x/W, one_hot(facing, 4), is_alive, is_vip, is_stunned, fire_cd_frac]
CONTEXT_DIM = 10   # [one_hot(phase, 4), budget_frac(3), def_placed_frac, play_turn_frac, is_defend]
NUM_PATCHES = (GRID_SIZE // PATCH_SIZE) ** 2  # 36
_MAX_FIRE_CD = float(max(1, ATK_FIRE_COOLDOWN, DEF_FIRE_COOLDOWN))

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
_IS_VIP_ALL = (jnp.arange(N_AGENTS, dtype=jnp.int32) == VIP_INDEX).astype(jnp.float32)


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


class CompactObs(NamedTuple):
    """~9.9 KB compact observation for rollout buffers (~7x smaller than float32 spatial obs)."""

    grid: jax.Array           # (H, W) uint8
    team_vis: jax.Array       # (H, W) bool
    terrain_known: jax.Array  # (H, W) bool
    vis_recency: jax.Array    # (H, W) float16
    vip_possible: jax.Array   # (H, W) bool
    reach_ch: jax.Array       # (H, W) bool
    enemy_heat: jax.Array     # (H, W) float16
    vip_heat: jax.Array       # (H, W) float16
    ally_pos: jax.Array       # (4, 2) int8
    ally_facing: jax.Array    # (4,) int8
    ally_alive: jax.Array     # (4,) bool
    ally_stun: jax.Array      # (4,) int8
    ally_cd: jax.Array        # (4,) int8
    enemy_pos: jax.Array      # (4, 2) int8
    enemy_facing: jax.Array   # (4,) int8
    enemy_alive: jax.Array    # (4,) bool
    vip_pos: jax.Array        # (2,) int8
    vip_alive: jax.Array      # () bool
    active_team: jax.Array    # () int8
    phase: jax.Array          # () int8
    budget: jax.Array         # (3,) int16
    def_placed: jax.Array     # () int8
    play_turn: jax.Array      # () int16
    max_turns: jax.Array      # () int16


def extract_compact_obs(state: EnvState) -> CompactObs:
    """Pack EnvState into ~7.2 KB CompactObs for high-batch GPU rollout storage."""
    is_setup = state.phase != PHASE_PLAY
    is_place_vip = state.phase == PHASE_PLACE_VIP
    is_spawn = state.phase == PHASE_SPAWN_DEF

    start = state.active_team * N_ATTACKERS
    ally_pos = jax.lax.dynamic_slice(state.pos, (start, 0), (N_ATTACKERS, 2))
    ally_facing = jax.lax.dynamic_slice(state.facing, (start,), (N_ATTACKERS,))
    ally_alive = jax.lax.dynamic_slice(state.alive, (start,), (N_ATTACKERS,))
    ally_stun = jax.lax.dynamic_slice(state.stun, (start,), (N_ATTACKERS,))
    ally_cd = jax.lax.dynamic_slice(state.fire_cd, (start,), (N_ATTACKERS,))
    ally_vis = jax.lax.dynamic_slice(
        state.vis, (start, 0, 0), (N_ATTACKERS, GRID_SIZE, GRID_SIZE)
    )

    enemy_start = (1 - state.active_team) * N_ATTACKERS
    enemy_pos = jax.lax.dynamic_slice(state.pos, (enemy_start, 0), (N_ATTACKERS, 2))
    enemy_facing = jax.lax.dynamic_slice(state.facing, (enemy_start,), (N_ATTACKERS,))
    enemy_alive = jax.lax.dynamic_slice(state.alive, (enemy_start,), (N_ATTACKERS,))

    team_vis = jnp.any(ally_vis, axis=0)
    terrain_known = jnp.where(
        is_setup | (state.active_team == TEAM_DEFEND),
        jnp.ones_like(team_vis),
        state.atk_explored,
    )
    vis_recency = jnp.where(
        is_setup,
        jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float16),
        jnp.where(
            state.active_team == TEAM_DEFEND,
            state.def_vis_recency.astype(jnp.float16),
            state.atk_vis_recency.astype(jnp.float16),
        ),
    )
    enemy_heat = jnp.where(
        is_setup,
        jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float16),
        jnp.where(
            state.active_team == TEAM_DEFEND,
            state.def_enemy_heat.astype(jnp.float16),
            state.atk_enemy_heat.astype(jnp.float16),
        ),
    )
    vip_y, vip_x = state.pos[VIP_INDEX, 0], state.pos[VIP_INDEX, 1]
    def_vip_bool = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_).at[
        vip_y, vip_x
    ].set(state.alive[VIP_INDEX])
    def_vip_map = def_vip_bool.astype(jnp.float16)
    vip_heat = jnp.where(
        state.active_team == TEAM_DEFEND,
        def_vip_map,
        jnp.where(
            is_setup,
            jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float16),
            state.atk_vip_heat.astype(jnp.float16),
        ),
    )
    vip_possible = jnp.where(
        state.active_team == TEAM_DEFEND,
        def_vip_bool,
        jnp.where(
            is_setup,
            jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_),
            state.atk_vip_possible,
        ),
    )
    reach_ch = jnp.where(
        is_place_vip,
        valid_vip_spawn_mask(state),
        jnp.where(
            is_spawn,
            state.reachable,
            jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_),
        ),
    )
    return CompactObs(
        grid=state.grid,
        team_vis=team_vis,
        terrain_known=terrain_known,
        vis_recency=vis_recency,
        vip_possible=vip_possible,
        reach_ch=reach_ch,
        enemy_heat=enemy_heat,
        vip_heat=vip_heat,
        ally_pos=ally_pos.astype(jnp.int8),
        ally_facing=ally_facing.astype(jnp.int8),
        ally_alive=ally_alive,
        ally_stun=ally_stun.astype(jnp.int8),
        ally_cd=ally_cd.astype(jnp.int8),
        enemy_pos=enemy_pos.astype(jnp.int8),
        enemy_facing=enemy_facing.astype(jnp.int8),
        enemy_alive=enemy_alive,
        vip_pos=state.pos[VIP_INDEX].astype(jnp.int8),
        vip_alive=state.alive[VIP_INDEX],
        active_team=state.active_team.astype(jnp.int8),
        phase=state.phase.astype(jnp.int8),
        budget=state.budget.astype(jnp.int16),
        def_placed=state.def_placed.astype(jnp.int8),
        play_turn=state.play_turn.astype(jnp.int16),
        max_turns=state.max_turns.astype(jnp.int16),
    )


def build_obs_tensors_from_compact(obs: CompactObs):
    """Unpack single CompactObs -> (spatial (30,30,19), entities (4,10), context (1,10))."""
    is_setup = obs.phase != PHASE_PLAY
    obs_mask = jnp.where(is_setup, jnp.ones_like(obs.team_vis), obs.team_vis)

    vis_opaque = obs.terrain_known & (obs.grid == TILE_OPAQUE)
    vis_glass2 = obs.terrain_known & (obs.grid == TILE_GLASS_2WAY)
    vis_ow_n = obs.terrain_known & (obs.grid == TILE_ONEWAY_N)
    vis_ow_e = obs.terrain_known & (obs.grid == TILE_ONEWAY_E)
    vis_ow_s = obs.terrain_known & (obs.grid == TILE_ONEWAY_S)
    vis_ow_w = obs.terrain_known & (obs.grid == TILE_ONEWAY_W)

    ally_pos = obs.ally_pos.astype(jnp.int32)
    ally_map = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    ally_map = ally_map.at[ally_pos[:, 0], ally_pos[:, 1]].max(
        obs.ally_alive.astype(jnp.float32)
    )

    enemy_pos = obs.enemy_pos.astype(jnp.int32)
    enemy_live_vis = (
        obs.enemy_alive & obs.team_vis[enemy_pos[:, 0], enemy_pos[:, 1]] & (~is_setup)
    )
    enemy_face_oh = (
        jax.nn.one_hot(obs.enemy_facing.astype(jnp.int32), 4, dtype=jnp.float32)
        * enemy_live_vis.astype(jnp.float32)[:, None]
    )
    enemy_face_map = jnp.zeros((GRID_SIZE, GRID_SIZE, 4), dtype=jnp.float32)
    enemy_face_map = enemy_face_map.at[enemy_pos[:, 0], enemy_pos[:, 1], :].max(
        enemy_face_oh
    )

    spatial = jnp.stack(
        [
            obs_mask.astype(jnp.float32),
            obs.terrain_known.astype(jnp.float32),
            obs.vis_recency.astype(jnp.float32),
            vis_opaque.astype(jnp.float32),
            vis_glass2.astype(jnp.float32),
            vis_ow_n.astype(jnp.float32),
            vis_ow_e.astype(jnp.float32),
            vis_ow_s.astype(jnp.float32),
            vis_ow_w.astype(jnp.float32),
            ally_map,
            obs.enemy_heat.astype(jnp.float32),
            obs.vip_heat.astype(jnp.float32),
            obs.vip_possible.astype(jnp.float32),
            _ATK_SPAWN_F32,
            obs.reach_ch.astype(jnp.float32),
            enemy_face_map[:, :, 0],
            enemy_face_map[:, :, 1],
            enemy_face_map[:, :, 2],
            enemy_face_map[:, :, 3],
        ],
        axis=-1,
    )

    start = obs.active_team.astype(jnp.int32) * N_ATTACKERS
    ally_vip = jax.lax.dynamic_slice(_IS_VIP_ALL, (start,), (N_ATTACKERS,))
    facing_oh = jax.nn.one_hot(obs.ally_facing.astype(jnp.int32), 4, dtype=jnp.float32)
    coords = ally_pos.astype(jnp.float32) / float(GRID_SIZE)
    entities = jnp.concatenate(
        [
            coords,
            facing_oh,
            obs.ally_alive.astype(jnp.float32)[:, None],
            ally_vip[:, None],
            (obs.ally_stun > 0).astype(jnp.float32)[:, None],
            (obs.ally_cd.astype(jnp.float32) / _MAX_FIRE_CD)[:, None],
        ],
        axis=-1,
    )  # (4, 10)

    phase_oh = jax.nn.one_hot(obs.phase.astype(jnp.int32), 4, dtype=jnp.float32)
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
    is_defend = jnp.array(
        [(obs.active_team == TEAM_DEFEND).astype(jnp.float32)], dtype=jnp.float32
    )
    context = jnp.concatenate(
        [phase_oh, budget_frac, def_frac, time_frac, is_defend]
    )[None, :]  # (1, 10)
    return spatial, entities, context


def build_active_team_obs(state: EnvState):
    """Build spatial obs (30, 30, 19), entity features (4, 10), and context (1, 10)."""
    return build_obs_tensors_from_compact(extract_compact_obs(state))


def init_policy_params(key: jax.Array, cfg: NetConfig | None = None) -> dict:
    """Initialize FP32 master weights for the stacked Patch-Transformer policy & value net."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    d = cfg.embed_dim
    n_layers = cfg.num_layers
    mlp_dim = d * cfg.mlp_mult
    patch_in = PATCH_SIZE * PATCH_SIZE * OBS_CHANNELS
    wall_out = PATCH_SIZE * PATCH_SIZE * 5   # 1 cell score + 4 one-way dir logits
    spawn_out = PATCH_SIZE * PATCH_SIZE * 4  # 4 facing directions per cell

    keys = jax.random.split(key, 16)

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

    # Residual branch scaling 1/sqrt(2*L) keeps activations well-conditioned at init
    resid_scale = 1.0 / math.sqrt(2.0 * max(1, n_layers) * d)
    mlp2_scale = 1.0 / math.sqrt(2.0 * max(1, n_layers) * mlp_dim)

    return {
        "patch_proj": linear(keys[0], patch_in, d),
        "pos_embed": jax.random.normal(keys[1], (NUM_PATCHES, d), dtype=jnp.float32) * 0.02,
        "entity_proj": linear(keys[2], ENTITY_DIM, d),
        "context_proj": linear(keys[3], CONTEXT_DIM, d),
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
        # Small RL head init so initial policies are near-uniform and value starts near 0.5
        "action_head": linear(keys[9], d, N_ACTIONS, scale=0.02),
        "wall_head": linear(keys[10], d, wall_out, scale=0.02),
        "spawn_head": linear(keys[11], d, spawn_out, scale=0.02),
        "value_head": linear(keys[12], d, 1, scale=0.02),
    }


def _rms_norm(x: jax.Array, g: jax.Array, eps: float = 1e-5) -> jax.Array:
    """Fast RMSNorm with fp32 variance accumulation for bf16 numerical stability."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms).astype(x.dtype) * g


def _unpatchify_batch(spat_out: jax.Array, head_params: dict, out_channels: int) -> jax.Array:
    """(B, 36, D) -> (B, 30, 30, out_channels)."""
    b = spat_out.shape[0]
    gh = GRID_SIZE // PATCH_SIZE
    raw = spat_out @ head_params["w"] + head_params["b"]
    raw = raw.reshape(b, gh, gh, PATCH_SIZE, PATCH_SIZE, out_channels)
    return jnp.transpose(raw, (0, 1, 3, 2, 4, 5)).reshape(
        b, GRID_SIZE, GRID_SIZE, out_channels
    )


def forward_backbone(params: dict, compact_obs: CompactObs, cfg: NetConfig):
    """Run patch stem + L stacked Transformer blocks + final RMSNorm.

    Returns (spat_out (B, 36, D), ent_out (B, 4, D), val_out (B, D)) in compute_dtype.
    """
    spatial, entities, context = jax.vmap(build_obs_tensors_from_compact)(compact_obs)
    b = spatial.shape[0]
    gh = GRID_SIZE // PATCH_SIZE
    d = cfg.embed_dim
    num_heads = cfg.num_heads
    head_dim = d // num_heads

    compute_dtype = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    p = jax.tree.map(lambda a: a.astype(compute_dtype), params)

    patches = spatial.reshape(b, gh, PATCH_SIZE, gh, PATCH_SIZE, OBS_CHANNELS)
    patches = jnp.transpose(patches, (0, 1, 3, 2, 4, 5)).reshape(b, NUM_PATCHES, -1)
    patches = patches.astype(compute_dtype)
    entities = entities.astype(compute_dtype)
    context = context.astype(compute_dtype)

    spatial_tokens = patches @ p["patch_proj"]["w"] + p["patch_proj"]["b"] + p["pos_embed"][None, :, :]
    entity_tokens = entities @ p["entity_proj"]["w"] + p["entity_proj"]["b"]
    context_token = context @ p["context_proj"]["w"] + p["context_proj"]["b"]
    val_token = jnp.broadcast_to(p["val_token"][None, :, :], (b, 1, d))

    x = jnp.concatenate([spatial_tokens, entity_tokens, context_token, val_token], axis=1)  # (B, 42, D)
    n_tok = x.shape[1]

    attn_impl = "cudnn" if (cfg.use_bf16 and jax.default_backend() == "gpu") else None

    def block_fn(x_in, blk):
        h = _rms_norm(x_in, blk["norm1_g"])
        qkv = h @ blk["qkv"]["w"] + blk["qkv"]["b"]  # (B, T, 3*D)
        qkv = qkv.reshape(b, n_tok, 3, num_heads, head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # (B, T, H, Dh)
        attn_out = jax.nn.dot_product_attention(q, k, v, implementation=attn_impl)
        attn_out = attn_out.reshape(b, n_tok, d)
        x_mid = x_in + (attn_out @ blk["attn_out"]["w"] + blk["attn_out"]["b"])

        h2 = _rms_norm(x_mid, blk["norm2_g"])
        mlp_h = jax.nn.gelu(h2 @ blk["mlp_1"]["w"] + blk["mlp_1"]["b"], approximate=True)
        return x_mid + (mlp_h @ blk["mlp_2"]["w"] + blk["mlp_2"]["b"])

    # Unrolling L=1..6 blocks avoids lax.scan tape copies and enables cross-layer XLA fusion
    # (~1.75x faster fwd+bwd on RTX 4090) while keeping stacked param PyTrees unchanged.
    blks = p["blocks"]
    for i in range(cfg.num_layers):
        blk_i = jax.tree.map(lambda a: a[i], blks)
        x = block_fn(x, blk_i)
    x = _rms_norm(x, p["final_norm_g"])

    spat_out = x[:, :NUM_PATCHES, :]
    ent_out = x[:, NUM_PATCHES : NUM_PATCHES + N_ATTACKERS, :]
    val_out = x[:, -1, :]
    return spat_out, ent_out, val_out


def readout_play_value(params: dict, ent_out: jax.Array, val_out: jax.Array, cfg: NetConfig):
    """Compute fp32 (play_logits (B, 4, 9), value_logit (B,)) from backbone outputs."""
    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    ah_w, ah_b = params["action_head"]["w"].astype(dt), params["action_head"]["b"].astype(dt)
    vh_w, vh_b = params["value_head"]["w"].astype(dt), params["value_head"]["b"].astype(dt)
    play_logits = (ent_out @ ah_w + ah_b).astype(jnp.float32)
    value_logit = (val_out @ vh_w + vh_b).squeeze(-1).astype(jnp.float32)
    return play_logits, value_logit


def readout_value(params: dict, val_out: jax.Array, cfg: NetConfig) -> jax.Array:
    """Compute fp32 value_logit (B,) from backbone value token."""
    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    vh_w, vh_b = params["value_head"]["w"].astype(dt), params["value_head"]["b"].astype(dt)
    return (val_out @ vh_w + vh_b).squeeze(-1).astype(jnp.float32)


def readout_wall(params: dict, spat_out: jax.Array, cfg: NetConfig) -> jax.Array:
    """Compute fp32 wall_raw (B, 30, 30, 5) from backbone spatial tokens."""
    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    wh = {"w": params["wall_head"]["w"].astype(dt), "b": params["wall_head"]["b"].astype(dt)}
    return _unpatchify_batch(spat_out, wh, 5).astype(jnp.float32)


def readout_spawn(params: dict, spat_out: jax.Array, cfg: NetConfig) -> jax.Array:
    """Compute fp32 spawn_raw (B, 30, 30, 4) from backbone spatial tokens."""
    dt = jnp.bfloat16 if cfg.use_bf16 else jnp.float32
    sh = {"w": params["spawn_head"]["w"].astype(dt), "b": params["spawn_head"]["b"].astype(dt)}
    return _unpatchify_batch(spat_out, sh, 4).astype(jnp.float32)


def forward_batch(params: dict, compact_obs: CompactObs, cfg: NetConfig):
    """Batched forward pass over CompactObs with leading dim B.

    Returns fp32 tuple:
        (play_logits (B, 4, 9), wall_raw (B, 30, 30, 5), spawn_raw (B, 30, 30, 4), value_logit (B,))
    """
    spat_out, ent_out, val_out = forward_backbone(params, compact_obs, cfg)
    play_logits, value_logit = readout_play_value(params, ent_out, val_out, cfg)
    wall_raw = readout_wall(params, spat_out, cfg)
    spawn_raw = readout_spawn(params, spat_out, cfg)
    return play_logits, wall_raw, spawn_raw, value_logit


# --- Legal masks from CompactObs (exact match to env.py) ---

def _compact_valid_vip_mask(obs: CompactObs) -> jax.Array:
    return (obs.grid == TILE_EMPTY) & (~_IN_VIP_FORBIDDEN)


def _compact_valid_wall_mask(obs: CompactObs) -> jax.Array:
    vip_cell = (
        (_YS == obs.vip_pos[0].astype(jnp.int32))
        & (_XS == obs.vip_pos[1].astype(jnp.int32))
        & obs.vip_alive
    )
    return (obs.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~vip_cell)


def _compact_valid_def_spawn_mask(obs: CompactObs) -> jax.Array:
    occupied = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.bool_)
    ap = obs.ally_pos.astype(jnp.int32)
    ep = obs.enemy_pos.astype(jnp.int32)
    occupied = occupied.at[ap[:, 0], ap[:, 1]].max(obs.ally_alive)
    occupied = occupied.at[ep[:, 0], ep[:, 1]].max(obs.enemy_alive)
    return obs.reach_ch & (obs.grid == TILE_EMPTY) & (~_IN_ATK_SPAWN) & (~occupied)


def _play_legal_mask(obs: CompactObs) -> jax.Array:
    """Return (4, N_ACTIONS) bool mask of legal play actions for active team's 4 agents."""
    start = obs.active_team.astype(jnp.int32) * N_ATTACKERS
    ally_vip = jax.lax.dynamic_slice(_IS_VIP_ALL, (start,), (N_ATTACKERS,)) > 0.5
    cannot_fire = (obs.ally_cd > 0) | ally_vip
    legal = jnp.ones((N_ATTACKERS, N_ACTIONS), dtype=jnp.bool_)
    return legal.at[:, ACTION_FIRE].set(~cannot_fire)


def _play_magnet_logp(legal: jax.Array, kind: str) -> jax.Array:
    """Magnet log-probs (4, N_ACTIONS) for PHASE_PLAY: 'low_fire', 'uniform', or 'hierarchical'."""
    if kind == "uniform":
        n_legal = jnp.maximum(jnp.sum(legal, axis=-1, keepdims=True).astype(jnp.float32), 1.0)
        return jnp.where(legal, -jnp.log(n_legal), -1e9)
    if kind == "low_fire":
        # Low (1%) mass on FIRE when legal; remaining 99% (or 100%) uniform over all 12 move+rotate actions
        can_fire = legal[:, ACTION_FIRE : ACTION_FIRE + 1]
        fire_mass = jnp.where(can_fire, 0.01, 0.0)
        non_fire_p = (1.0 - fire_mass) / float(N_MOVE_DIRS + 4)
        probs = jnp.concatenate(
            [
                jnp.broadcast_to(non_fire_p, (N_ATTACKERS, N_MOVE_DIRS + 4)),
                fire_mass,
            ],
            axis=-1,
        )
        return jnp.where(legal, jnp.log(jnp.maximum(probs, 1e-12)), -1e9)
    # Hierarchical: equal probability mass to {move (0..7), rotate (8..11), fire (12)} when legal
    can_fire = legal[:, ACTION_FIRE : ACTION_FIRE + 1]
    n_groups = 2.0 + can_fire.astype(jnp.float32)  # 3.0 if can_fire else 2.0
    move_p = 1.0 / (float(N_MOVE_DIRS) * n_groups)
    rot_p = 1.0 / (4.0 * n_groups)
    fire_p = jnp.where(can_fire, 1.0 / n_groups, 0.0)
    probs = jnp.concatenate(
        [
            jnp.broadcast_to(move_p, (N_ATTACKERS, N_MOVE_DIRS)),
            jnp.broadcast_to(rot_p, (N_ATTACKERS, 4)),
            fire_p,
        ],
        axis=-1,
    )
    return jnp.where(legal, jnp.log(jnp.maximum(probs, 1e-12)), -1e9)


def sample_play_only(
    play_logits: jax.Array,
    obs: CompactObs,
    key: jax.Array,
):
    """Fast path: sample (N_AGENTS,) action vector and has_decision for PHASE_PLAY."""
    zeros = jnp.zeros((N_AGENTS,), dtype=jnp.int32)
    start = obs.active_team.astype(jnp.int32) * N_ATTACKERS
    legal_play = _play_legal_mask(obs)
    masked_play = jnp.where(legal_play, play_logits, -1e9)
    active_actions = jax.random.categorical(key, masked_play, axis=-1).astype(jnp.int32)
    play_actions = jax.lax.dynamic_update_slice(zeros, active_actions, (start,))
    can_act = obs.ally_alive & (obs.ally_stun == 0)
    return play_actions, jnp.any(can_act)


def sample_from_logits(
    play_logits: jax.Array,
    wall_raw: jax.Array,
    spawn_raw: jax.Array,
    obs: CompactObs,
    key: jax.Array,
):
    """Sample (N_AGENTS,) action vector and has_decision for a single CompactObs.

    Note: Does not compute log_softmax/old_logp (old_logp is computed exactly from
    cached/recomputed pi_data logits in the learner, avoiding 4x900 + 3600 softmaxes
    on every rollout step).
    """
    k_play, k_wall, k_dir, k_spawn = jax.random.split(key, 4)
    zeros = jnp.zeros((N_AGENTS,), dtype=jnp.int32)

    # --- 1. PHASE_PLAY ---
    play_actions, play_has_dec = sample_play_only(play_logits, obs, k_play)

    # --- 2. PHASE_WALLS (Plackett-Luce via Gumbel-Top-K) ---
    cell_logits = wall_raw[:, :, 0].reshape(-1)   # (900,)
    dir_logits = wall_raw[:, :, 1:].reshape(-1, 4)  # (900, 4)
    wall_mask = _compact_valid_wall_mask(obs).reshape(-1)
    u = jax.random.uniform(k_wall, (GRID_SIZE * GRID_SIZE,), minval=1e-6, maxval=1.0 - 1e-6)
    gumbel = -jnp.log(-jnp.log(u))
    noisy_scores = jnp.where(wall_mask, cell_logits + gumbel, -1e9)
    _, top_cells = jax.lax.top_k(noisy_scores, WALLS_PER_SETUP_TURN)  # (K,)

    flat_dir_logits = dir_logits[top_cells]  # (K, 4)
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

    # --- 3. PHASE_PLACE_VIP & PHASE_SPAWN_DEF ---
    is_place_vip = obs.phase == PHASE_PLACE_VIP
    spawn_mask = jnp.where(
        is_place_vip, _compact_valid_vip_mask(obs), _compact_valid_def_spawn_mask(obs)
    )
    spawn_logits = jnp.where(spawn_mask[:, :, None], spawn_raw, -1e9).reshape(-1)
    spawn_idx = jax.random.categorical(k_spawn, spawn_logits).astype(jnp.int32)
    spawn_actions = zeros.at[0].set(spawn_idx)

    is_walls = obs.phase == PHASE_WALLS
    is_spawn_any = is_place_vip | (obs.phase == PHASE_SPAWN_DEF)

    actions = jnp.where(
        is_walls, wall_actions, jnp.where(is_spawn_any, spawn_actions, play_actions)
    )
    has_decision = jnp.where(is_walls | is_spawn_any, jnp.bool_(True), play_has_dec)
    return actions, has_decision


def eval_play_single(
    play_logits: jax.Array,
    ref_play_logits: jax.Array,
    obs: CompactObs,
    actions: jax.Array,
    magnet_kind: str = "hierarchical",
):
    """Exact (logp, old_logp, kl_data, kl_magnet, entropy) for PHASE_PLAY."""
    legal_play = _play_legal_mask(obs)
    can_act = obs.ally_alive & (obs.ally_stun == 0)
    can_act_f = can_act.astype(jnp.float32)

    lp_play = jax.nn.log_softmax(jnp.where(legal_play, play_logits, -1e9), axis=-1)
    p_play = jnp.where(legal_play, jnp.exp(lp_play), 0.0)
    ref_lp_play = jax.nn.log_softmax(jnp.where(legal_play, ref_play_logits, -1e9), axis=-1)
    mag_lp_play = _play_magnet_logp(legal_play, magnet_kind)

    active_acts = jnp.where(
        obs.active_team == 0, actions[:N_ATTACKERS], actions[N_ATTACKERS:]
    )
    idx = jnp.arange(N_ATTACKERS)
    clipped_acts = jnp.clip(active_acts, 0, N_ACTIONS - 1)
    play_logp = jnp.sum(can_act_f * lp_play[idx, clipped_acts])
    play_old_logp = jnp.sum(can_act_f * ref_lp_play[idx, clipped_acts])
    play_kl_data = jnp.sum(
        can_act_f * jnp.sum(jnp.where(legal_play, p_play * (lp_play - ref_lp_play), 0.0), axis=-1)
    )
    play_kl_mag = jnp.sum(
        can_act_f * jnp.sum(jnp.where(legal_play, p_play * (lp_play - mag_lp_play), 0.0), axis=-1)
    )
    play_ent = jnp.sum(
        can_act_f * (-jnp.sum(jnp.where(legal_play, p_play * lp_play, 0.0), axis=-1))
    )
    return play_logp, play_old_logp, play_kl_data, play_kl_mag, play_ent


def eval_wall_single(
    wall_raw: jax.Array,
    ref_wall_raw: jax.Array,
    obs: CompactObs,
    actions: jax.Array,
):
    """Exact Plackett-Luce (logp, old_logp, kl_data, kl_magnet, entropy) for PHASE_WALLS."""
    wall_acts = actions[:WALLS_PER_SETUP_TURN]
    chosen_cells = jnp.clip(wall_acts // N_WALL_TYPES, 0, GRID_SIZE * GRID_SIZE - 1)
    chosen_vars = jnp.clip(wall_acts % N_WALL_TYPES, 0, N_WALL_TYPES - 1)
    chosen_dirs = jnp.clip(chosen_vars - 2, 0, 3)

    cell_logits = wall_raw[:, :, 0].reshape(-1)
    ref_cell_logits = ref_wall_raw[:, :, 0].reshape(-1)
    dir_logits = wall_raw[:, :, 1:].reshape(-1, 4)[chosen_cells]          # (K, 4)
    ref_dir_logits = ref_wall_raw[:, :, 1:].reshape(-1, 4)[chosen_cells]  # (K, 4)
    wall_mask = _compact_valid_wall_mask(obs).reshape(-1)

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


def eval_spawn_single(
    spawn_raw: jax.Array,
    ref_spawn_raw: jax.Array,
    obs: CompactObs,
    actions: jax.Array,
):
    """Exact (logp, old_logp, kl_data, kl_magnet, entropy) for VIP/defender spawn phases."""
    is_place_vip = obs.phase == PHASE_PLACE_VIP
    spawn_mask = jnp.where(
        is_place_vip, _compact_valid_vip_mask(obs), _compact_valid_def_spawn_mask(obs)
    )
    spawn_mask_flat = jnp.broadcast_to(spawn_mask[:, :, None], (GRID_SIZE, GRID_SIZE, 4)).reshape(-1)
    s_lp = jax.nn.log_softmax(jnp.where(spawn_mask_flat, spawn_raw.reshape(-1), -1e9))
    s_p = jnp.where(spawn_mask_flat, jnp.exp(s_lp), 0.0)
    ref_s_lp = jax.nn.log_softmax(jnp.where(spawn_mask_flat, ref_spawn_raw.reshape(-1), -1e9))
    n_spawn_leg = jnp.maximum(jnp.sum(spawn_mask_flat).astype(jnp.float32), 1.0)
    mag_s_lp = -jnp.log(n_spawn_leg)

    spawn_act = jnp.clip(actions[0], 0, GRID_SIZE * GRID_SIZE * 4 - 1)
    spawn_logp = s_lp[spawn_act]
    spawn_old_logp = ref_s_lp[spawn_act]
    spawn_kl_data = jnp.sum(jnp.where(spawn_mask_flat, s_p * (s_lp - ref_s_lp), 0.0))
    spawn_kl_mag = jnp.sum(jnp.where(spawn_mask_flat, s_p * (s_lp - mag_s_lp), 0.0))
    spawn_ent = -jnp.sum(jnp.where(spawn_mask_flat, s_p * s_lp, 0.0))
    return spawn_logp, spawn_old_logp, spawn_kl_data, spawn_kl_mag, spawn_ent


def eval_action_single(
    play_logits: jax.Array,
    wall_raw: jax.Array,
    spawn_raw: jax.Array,
    ref_play_logits: jax.Array,
    ref_wall_raw: jax.Array,
    ref_spawn_raw: jax.Array,
    obs: CompactObs,
    actions: jax.Array,
    magnet_kind: str = "hierarchical",
):
    """Compute exact (log_prob, old_log_prob, kl_data, kl_magnet, entropy) for one transition.

    Both KLs are reverse KL(pi_theta || ref) as in Ataraxos.
    """
    play_out = eval_play_single(play_logits, ref_play_logits, obs, actions, magnet_kind)
    wall_out = eval_wall_single(wall_raw, ref_wall_raw, obs, actions)
    spawn_out = eval_spawn_single(spawn_raw, ref_spawn_raw, obs, actions)

    is_walls = obs.phase == PHASE_WALLS
    is_spawn_any = (obs.phase == PHASE_PLACE_VIP) | (obs.phase == PHASE_SPAWN_DEF)

    return tuple(
        jnp.where(is_walls, w, jnp.where(is_spawn_any, s, p))
        for p, w, s in zip(play_out, wall_out, spawn_out)
    )


# --- Single-state convenience wrappers (used by server.py & benchmark.py) ---

def sample_actions(
    params: dict, state: EnvState, key: jax.Array, cfg: NetConfig | None = None
) -> jax.Array:
    """Sample full (N_AGENTS,) action vector for a single EnvState."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    obs = extract_compact_obs(state)
    obs_b = jax.tree.map(lambda a: a[None, ...], obs)
    play_l, wall_r, spawn_r, _ = forward_batch(params, obs_b, cfg)
    actions, _ = sample_from_logits(play_l[0], wall_r[0], spawn_r[0], obs, key)
    return actions


def policy_logits(params: dict, state: EnvState, cfg: NetConfig | None = None) -> jax.Array:
    """Compute (N_ATTACKERS, N_ACTIONS) play-phase logits for the active team."""
    if cfg is None:
        cfg = NET_SIZES["tiny"]
    obs = extract_compact_obs(state)
    obs_b = jax.tree.map(lambda a: a[None, ...], obs)
    play_l, _, _, _ = forward_batch(params, obs_b, cfg)
    return play_l[0]


def count_params(params: dict) -> int:
    return sum(int(x.size) for x in jax.tree.leaves(params))
