"""Lightweight pure-JAX Conv-stem + Self-Attention policy with wall placement head.

Architecture:
- 5x5 patchify conv stem: (50, 50, 10) -> (10, 10, D) = 100 spatial tokens
- + 4 entity tokens for the active team's dudes
- + 1 context token (phase + normalized remaining wall budget)
- = 105 tokens total
- 1 Multi-Head Self-Attention + MLP Transformer block
- Movement head on the 4 entity tokens -> (4, 8) action logits (PHASE_PLAY)
- Placement head on the 100 spatial tokens -> (50, 50, 6) masked wall logits (PHASE_SETUP)

Pure JAX (no Flax/Optax dependency) to keep laptop RAM and startup minimal.
"""

import math
import jax
import jax.numpy as jnp

from config import (
    GRID_SIZE,
    SPAWN_SIZE,
    N_ATTACKERS,
    N_AGENTS,
    N_ACTIONS,
    N_WALL_TYPES,
    TILE_OPAQUE,
    TILE_GLASS_2WAY,
    TILE_ONEWAY_N,
    TILE_ONEWAY_E,
    TILE_ONEWAY_S,
    TILE_ONEWAY_W,
    PHASE_SETUP,
    BUDGET_OPAQUE,
    BUDGET_GLASS_2WAY,
    BUDGET_ONEWAY,
    PATCH_SIZE,
    EMBED_DIM,
    NUM_HEADS,
)
from env import EnvState, valid_placement_mask

OBS_CHANNELS = 10
ENTITY_DIM = 6   # [y/H, x/W, one_hot(facing, 4)]
CONTEXT_DIM = 4  # [is_setup, budget_opaque_frac, budget_glass2_frac, budget_oneway_frac]
NUM_PATCHES = (GRID_SIZE // PATCH_SIZE) ** 2  # 100

_YS = jnp.arange(GRID_SIZE)[:, None]
_XS = jnp.arange(GRID_SIZE)[None, :]
_ATK_SPAWN_F32 = ((_YS < SPAWN_SIZE) & (_XS < SPAWN_SIZE)).astype(jnp.float32)
_BUDGET_NORM = jnp.array(
    [max(1, BUDGET_OPAQUE), max(1, BUDGET_GLASS_2WAY), max(1, BUDGET_ONEWAY)],
    dtype=jnp.float32,
)


def init_policy_params(key: jax.Array) -> dict:
    """Randomly initialize the Conv-stem + Attention policy and placement head."""
    keys = jax.random.split(key, 12)
    d = EMBED_DIM
    patch_in = PATCH_SIZE * PATCH_SIZE * OBS_CHANNELS
    place_out = PATCH_SIZE * PATCH_SIZE * N_WALL_TYPES

    def linear(k, in_dim, out_dim, scale=None):
        s = (1.0 / math.sqrt(in_dim)) if scale is None else scale
        return {
            "w": jax.random.normal(k, (in_dim, out_dim), dtype=jnp.float32) * s,
            "b": jnp.zeros((out_dim,), dtype=jnp.float32),
        }

    return {
        "patch_proj": linear(keys[0], patch_in, d),
        "pos_embed": jax.random.normal(keys[1], (NUM_PATCHES, d), dtype=jnp.float32)
        * 0.02,
        "entity_proj": linear(keys[2], ENTITY_DIM, d),
        "context_proj": linear(keys[3], CONTEXT_DIM, d),
        "qkv": linear(keys[4], d, 3 * d),
        "attn_out": linear(keys[5], d, d),
        "mlp_1": linear(keys[6], d, 2 * d),
        "mlp_2": linear(keys[7], 2 * d, d),
        # Standard RL small policy-head init (~0.01-0.05) so initial logits don't
        # saturate softmax into deterministic stuck actions.
        "action_head": linear(keys[8], d, N_ACTIONS, scale=0.05),
        "placement_head": linear(keys[9], d, place_out, scale=0.05),
    }


def _layer_norm(x: jax.Array, eps: float = 1e-5) -> jax.Array:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + eps)


def build_active_team_obs(state: EnvState):
    """Build spatial obs (50, 50, 10), entity features (4, 6), and context (1, 4)."""
    is_setup = state.phase == PHASE_SETUP

    # Slice active team indices: [0..3] for team 0, [4..7] for team 1
    start = state.active_team * N_ATTACKERS
    ally_pos = jax.lax.dynamic_slice(state.pos, (start, 0), (N_ATTACKERS, 2))
    ally_facing = jax.lax.dynamic_slice(state.facing, (start,), (N_ATTACKERS,))
    ally_vis = jax.lax.dynamic_slice(
        state.vis, (start, 0, 0), (N_ATTACKERS, GRID_SIZE, GRID_SIZE)
    )

    enemy_start = (1 - state.active_team) * N_ATTACKERS
    enemy_pos = jax.lax.dynamic_slice(state.pos, (enemy_start, 0), (N_ATTACKERS, 2))

    team_vis = jnp.any(ally_vis, axis=0)  # (H, W) bool
    # During setup, defenders see the full map layout (but not attacker positions)
    obs_mask = jnp.where(is_setup, jnp.ones_like(team_vis), team_vis)

    vis_opaque = obs_mask & (state.grid == TILE_OPAQUE)
    vis_glass2 = obs_mask & (state.grid == TILE_GLASS_2WAY)
    vis_ow_n = obs_mask & (state.grid == TILE_ONEWAY_N)
    vis_ow_e = obs_mask & (state.grid == TILE_ONEWAY_E)
    vis_ow_s = obs_mask & (state.grid == TILE_ONEWAY_S)
    vis_ow_w = obs_mask & (state.grid == TILE_ONEWAY_W)

    ally_map = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    ally_map = ally_map.at[ally_pos[:, 0], ally_pos[:, 1]].set(1.0)

    enemy_map = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    enemy_map = enemy_map.at[enemy_pos[:, 0], enemy_pos[:, 1]].set(1.0)
    enemy_map = jnp.where(
        is_setup,
        jnp.zeros_like(enemy_map),
        enemy_map * team_vis.astype(jnp.float32),
    )

    spatial = jnp.stack(
        [
            obs_mask.astype(jnp.float32),
            vis_opaque.astype(jnp.float32),
            vis_glass2.astype(jnp.float32),
            vis_ow_n.astype(jnp.float32),
            vis_ow_e.astype(jnp.float32),
            vis_ow_s.astype(jnp.float32),
            vis_ow_w.astype(jnp.float32),
            ally_map,
            enemy_map,
            _ATK_SPAWN_F32,
        ],
        axis=-1,
    )

    facing_oh = jax.nn.one_hot(ally_facing, 4, dtype=jnp.float32)
    coords = ally_pos.astype(jnp.float32) / float(GRID_SIZE)
    entities = jnp.concatenate([coords, facing_oh], axis=-1)  # (4, 6)

    budget_frac = state.budget.astype(jnp.float32) / _BUDGET_NORM
    context = jnp.concatenate(
        [jnp.array([is_setup.astype(jnp.float32)], dtype=jnp.float32), budget_frac]
    )[None, :]  # (1, 4)
    return spatial, entities, context


def _forward_backbone(params: dict, state: EnvState):
    """Run shared Conv-stem + Transformer block; return (spatial_tokens, entity_tokens)."""
    spatial, entities, context = build_active_team_obs(state)

    # 5x5 patchify: (50, 50, C) -> (10, 10, 5, 5, C) -> (100, 25*C)
    gh = GRID_SIZE // PATCH_SIZE
    patches = spatial.reshape(gh, PATCH_SIZE, gh, PATCH_SIZE, OBS_CHANNELS)
    patches = jnp.transpose(patches, (0, 2, 1, 3, 4)).reshape(NUM_PATCHES, -1)

    p = params["patch_proj"]
    spatial_tokens = patches @ p["w"] + p["b"] + params["pos_embed"]

    ep = params["entity_proj"]
    entity_tokens = entities @ ep["w"] + ep["b"]

    cp = params["context_proj"]
    context_token = context @ cp["w"] + cp["b"]

    x = jnp.concatenate([spatial_tokens, entity_tokens, context_token], axis=0)  # (105, D)

    # Pre-LN Multi-Head Self-Attention
    h = _layer_norm(x)
    qkv_p = params["qkv"]
    qkv = h @ qkv_p["w"] + qkv_p["b"]
    n_tok = x.shape[0]
    head_dim = EMBED_DIM // NUM_HEADS
    qkv = qkv.reshape(n_tok, 3, NUM_HEADS, head_dim)
    q = jnp.transpose(qkv[:, 0], (1, 0, 2))  # (H, T, Dh)
    k = jnp.transpose(qkv[:, 1], (1, 0, 2))
    v = jnp.transpose(qkv[:, 2], (1, 0, 2))

    attn_scores = jnp.einsum("htd,hsd->hts", q, k) / math.sqrt(head_dim)
    attn_weights = jax.nn.softmax(attn_scores, axis=-1)
    attn_out = jnp.einsum("hts,hsd->htd", attn_weights, v)
    attn_out = jnp.transpose(attn_out, (1, 0, 2)).reshape(n_tok, EMBED_DIM)

    ao = params["attn_out"]
    x = x + (attn_out @ ao["w"] + ao["b"])

    # Pre-LN MLP
    h = _layer_norm(x)
    m1, m2 = params["mlp_1"], params["mlp_2"]
    x = x + (jax.nn.gelu(h @ m1["w"] + m1["b"]) @ m2["w"] + m2["b"])

    spat_out = _layer_norm(x[:NUM_PATCHES])
    ent_out = _layer_norm(x[NUM_PATCHES : NUM_PATCHES + N_ATTACKERS])
    return spat_out, ent_out


def _placement_logits_from_spatial(
    params: dict, spat_out: jax.Array, state: EnvState
) -> jax.Array:
    """Decode (100, D) spatial tokens -> masked (H, W, N_WALL_TYPES) placement logits."""
    gh = GRID_SIZE // PATCH_SIZE
    ph = params["placement_head"]
    raw = spat_out @ ph["w"] + ph["b"]  # (100, 25 * 6)
    raw = raw.reshape(gh, gh, PATCH_SIZE, PATCH_SIZE, N_WALL_TYPES)
    raw = jnp.transpose(raw, (0, 2, 1, 3, 4)).reshape(
        GRID_SIZE, GRID_SIZE, N_WALL_TYPES
    )
    mask = valid_placement_mask(state)
    return jnp.where(mask, raw, -1e9)


def policy_logits(params: dict, state: EnvState) -> jax.Array:
    """Compute (N_ATTACKERS, N_ACTIONS) movement/rotation logits for the active team."""
    _, ent_out = _forward_backbone(params, state)
    ah = params["action_head"]
    return ent_out @ ah["w"] + ah["b"]


def placement_logits(params: dict, state: EnvState) -> jax.Array:
    """Compute masked (GRID_SIZE, GRID_SIZE, N_WALL_TYPES) wall placement logits."""
    spat_out, _ = _forward_backbone(params, state)
    return _placement_logits_from_spatial(params, spat_out, state)


def sample_actions(
    params: dict, state: EnvState, key: jax.Array
) -> jax.Array:
    """Sample full (N_AGENTS,) action vector for either setup or play phase."""
    k_play, k_place = jax.random.split(key)
    spat_out, ent_out = _forward_backbone(params, state)

    # Play-phase actions for active team
    ah = params["action_head"]
    active_logits = ent_out @ ah["w"] + ah["b"]  # (4, 8)
    play_keys = jax.random.split(k_play, N_ATTACKERS)
    active_actions = jax.vmap(jax.random.categorical)(play_keys, active_logits).astype(
        jnp.int32
    )
    zeros = jnp.zeros((N_AGENTS,), dtype=jnp.int32)
    start = state.active_team * N_ATTACKERS
    play_actions = jax.lax.dynamic_update_slice(zeros, active_actions, (start,))

    # Setup-phase wall placement action (encoded in slot 0)
    place_logits = _placement_logits_from_spatial(params, spat_out, state)
    place_idx = jax.random.categorical(k_place, place_logits.reshape(-1)).astype(
        jnp.int32
    )
    setup_actions = zeros.at[0].set(place_idx)

    return jnp.where(state.phase == PHASE_SETUP, setup_actions, play_actions)
