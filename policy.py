"""Lightweight pure-JAX Conv-stem + Self-Attention policy for 3-phase VIP game.

Architecture (30x30 grid):
- 5x5 patchify stem: (30, 30, 17) -> (6, 6, D) = 36 spatial tokens
- + 4 entity tokens for active team's dudes (10 features each)
- + 1 context token (phase one-hot + remaining budgets + spawn progress + time frac)
- = 41 tokens total -> Pre-LN Multi-Head Self-Attention + MLP Transformer block
- 3 readout heads:
  1. action_head: 4 entity tokens -> (4, 9) play actions (move/rotate/strike)
  2. wall_head: 36 spatial tokens -> (30, 30, 5) cell score + 1-way dir logits
     (samples WALLS_PER_SETUP_TURN distinct cells via Gumbel-Top-K)
  3. spawn_head: 36 spatial tokens -> (30, 30, 4) masked defender spawn (y, x, facing)
"""

import math
import jax
import jax.numpy as jnp

from config import (
    GRID_SIZE,
    SPAWN_SIZE,
    N_ATTACKERS,
    N_DEFENDERS,
    N_AGENTS,
    N_ACTIONS,
    ACTION_FIRE,
    ATK_FIRE_COOLDOWN,
    DEF_FIRE_COOLDOWN,
    N_WALL_TYPES,
    TEAM_DEFEND,
    VIP_INDEX,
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

OBS_CHANNELS = 17  # 13 base channels + 4 live-only visible enemy facing channels (N/E/S/W)
ENTITY_DIM = 10  # [y/H, x/W, one_hot(facing, 4), is_alive, is_vip, is_stunned, fire_cd_frac]
CONTEXT_DIM = 9  # [one_hot(phase, 4), budget_frac(3), def_placed_frac, play_turn_frac]
NUM_PATCHES = (GRID_SIZE // PATCH_SIZE) ** 2  # 36
_MAX_FIRE_CD = float(max(1, ATK_FIRE_COOLDOWN, DEF_FIRE_COOLDOWN))

_YS = jnp.arange(GRID_SIZE)[:, None]
_XS = jnp.arange(GRID_SIZE)[None, :]
_ATK_SPAWN_F32 = ((_YS < SPAWN_SIZE) & (_XS < SPAWN_SIZE)).astype(jnp.float32)
_BUDGET_NORM = jnp.array(
    [max(1, BUDGET_OPAQUE), max(1, BUDGET_GLASS_2WAY), max(1, BUDGET_ONEWAY)],
    dtype=jnp.float32,
)
_IS_VIP_ALL = (jnp.arange(N_AGENTS, dtype=jnp.int32) == VIP_INDEX).astype(jnp.float32)


def init_policy_params(key: jax.Array) -> dict:
    """Randomly initialize the Conv-stem + Attention policy and setup heads."""
    keys = jax.random.split(key, 14)
    d = EMBED_DIM
    patch_in = PATCH_SIZE * PATCH_SIZE * OBS_CHANNELS
    wall_out = PATCH_SIZE * PATCH_SIZE * 5   # 1 cell score + 4 one-way dir logits
    spawn_out = PATCH_SIZE * PATCH_SIZE * 4  # 4 facing directions per cell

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
        # Small RL policy-head init so initial distributions aren't saturated.
        "action_head": linear(keys[8], d, N_ACTIONS, scale=0.05),
        "wall_head": linear(keys[9], d, wall_out, scale=0.05),
        "spawn_head": linear(keys[10], d, spawn_out, scale=0.05),
    }


def _layer_norm(x: jax.Array, eps: float = 1e-5) -> jax.Array:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + eps)


def build_active_team_obs(state: EnvState):
    """Build spatial obs (30, 30, 17), entity features (4, 10), and context (1, 9)."""
    is_setup = state.phase != PHASE_PLAY
    is_place_vip = state.phase == PHASE_PLACE_VIP
    is_spawn = state.phase == PHASE_SPAWN_DEF

    start = state.active_team * N_ATTACKERS
    ally_pos = jax.lax.dynamic_slice(state.pos, (start, 0), (N_ATTACKERS, 2))
    ally_facing = jax.lax.dynamic_slice(state.facing, (start,), (N_ATTACKERS,))
    ally_alive = jax.lax.dynamic_slice(state.alive, (start,), (N_ATTACKERS,))
    ally_stun = jax.lax.dynamic_slice(state.stun, (start,), (N_ATTACKERS,))
    ally_cd = jax.lax.dynamic_slice(state.fire_cd, (start,), (N_ATTACKERS,))
    ally_vip = jax.lax.dynamic_slice(_IS_VIP_ALL, (start,), (N_ATTACKERS,))
    ally_vis = jax.lax.dynamic_slice(
        state.vis, (start, 0, 0), (N_ATTACKERS, GRID_SIZE, GRID_SIZE)
    )

    enemy_start = (1 - state.active_team) * N_ATTACKERS
    enemy_pos = jax.lax.dynamic_slice(state.pos, (enemy_start, 0), (N_ATTACKERS, 2))
    enemy_facing = jax.lax.dynamic_slice(state.facing, (enemy_start,), (N_ATTACKERS,))
    enemy_alive = jax.lax.dynamic_slice(state.alive, (enemy_start,), (N_ATTACKERS,))

    team_vis = jnp.any(ally_vis, axis=0)  # (H, W) bool
    obs_mask = jnp.where(is_setup, jnp.ones_like(team_vis), team_vis)
    # Permanent terrain memory: Defense always knows its own walls; Attack knows
    # all cells ever seen by any attacker (cumulative shared fog-of-war).
    terrain_known = jnp.where(
        is_setup | (state.active_team == TEAM_DEFEND),
        jnp.ones_like(team_vis),
        state.atk_explored,
    )

    vis_opaque = terrain_known & (state.grid == TILE_OPAQUE)
    vis_glass2 = terrain_known & (state.grid == TILE_GLASS_2WAY)
    vis_ow_n = terrain_known & (state.grid == TILE_ONEWAY_N)
    vis_ow_e = terrain_known & (state.grid == TILE_ONEWAY_E)
    vis_ow_s = terrain_known & (state.grid == TILE_ONEWAY_S)
    vis_ow_w = terrain_known & (state.grid == TILE_ONEWAY_W)

    ally_map = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32)
    ally_map = ally_map.at[ally_pos[:, 0], ally_pos[:, 1]].max(
        ally_alive.astype(jnp.float32)
    )

    # Fixed-size decaying last-seen heatmaps (1.0 = live sighting, <1.0 = recent ping)
    enemy_map = jnp.where(
        is_setup,
        jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32),
        jnp.where(
            state.active_team == TEAM_DEFEND,
            state.def_enemy_heat,
            state.atk_enemy_heat,
        ),
    )

    # Visible VIP channel: Defense always sees exact living VIP; Attack gets decaying VIP heatmap
    vip_y, vip_x = state.pos[VIP_INDEX, 0], state.pos[VIP_INDEX, 1]
    def_vip_map = jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32).at[
        vip_y, vip_x
    ].set(state.alive[VIP_INDEX].astype(jnp.float32))
    vip_map = jnp.where(
        state.active_team == TEAM_DEFEND,
        def_vip_map,
        jnp.where(is_setup, jnp.zeros_like(def_vip_map), state.atk_vip_heat),
    )

    # Live-only visible enemy facing (4 channels: N/E/S/W); not persisted in heatmap
    enemy_live_vis = (
        enemy_alive & team_vis[enemy_pos[:, 0], enemy_pos[:, 1]] & (~is_setup)
    )
    enemy_face_oh = (
        jax.nn.one_hot(enemy_facing, 4, dtype=jnp.float32)
        * enemy_live_vis.astype(jnp.float32)[:, None]
    )
    enemy_face_map = jnp.zeros((GRID_SIZE, GRID_SIZE, 4), dtype=jnp.float32)
    enemy_face_map = enemy_face_map.at[enemy_pos[:, 0], enemy_pos[:, 1], :].max(
        enemy_face_oh
    )

    reach_ch = jnp.where(
        is_place_vip,
        valid_vip_spawn_mask(state).astype(jnp.float32),
        jnp.where(
            is_spawn,
            state.reachable.astype(jnp.float32),
            jnp.zeros((GRID_SIZE, GRID_SIZE), dtype=jnp.float32),
        ),
    )

    spatial = jnp.stack(
        [
            obs_mask.astype(jnp.float32),
            terrain_known.astype(jnp.float32),
            vis_opaque.astype(jnp.float32),
            vis_glass2.astype(jnp.float32),
            vis_ow_n.astype(jnp.float32),
            vis_ow_e.astype(jnp.float32),
            vis_ow_s.astype(jnp.float32),
            vis_ow_w.astype(jnp.float32),
            ally_map,
            enemy_map,
            vip_map,
            _ATK_SPAWN_F32,
            reach_ch,
            enemy_face_map[:, :, 0],
            enemy_face_map[:, :, 1],
            enemy_face_map[:, :, 2],
            enemy_face_map[:, :, 3],
        ],
        axis=-1,
    )

    facing_oh = jax.nn.one_hot(ally_facing, 4, dtype=jnp.float32)
    coords = ally_pos.astype(jnp.float32) / float(GRID_SIZE)
    entities = jnp.concatenate(
        [
            coords,
            facing_oh,
            ally_alive.astype(jnp.float32)[:, None],
            ally_vip[:, None],
            (ally_stun > 0).astype(jnp.float32)[:, None],
            (ally_cd.astype(jnp.float32) / _MAX_FIRE_CD)[:, None],
        ],
        axis=-1,
    )  # (4, 10)

    phase_oh = jax.nn.one_hot(state.phase, 4, dtype=jnp.float32)
    budget_frac = state.budget.astype(jnp.float32) / _BUDGET_NORM
    def_frac = jnp.array(
        [state.def_placed.astype(jnp.float32) / float(N_DEFENDERS)], dtype=jnp.float32
    )
    time_frac = jnp.array(
        [state.play_turn.astype(jnp.float32) / jnp.maximum(1.0, state.max_turns.astype(jnp.float32))],
        dtype=jnp.float32,
    )
    context = jnp.concatenate([phase_oh, budget_frac, def_frac, time_frac])[None, :]  # (1, 9)
    return spatial, entities, context


def _forward_backbone(params: dict, state: EnvState):
    """Run shared Conv-stem + Transformer block; return (spatial_tokens, entity_tokens)."""
    spatial, entities, context = build_active_team_obs(state)

    gh = GRID_SIZE // PATCH_SIZE
    patches = spatial.reshape(gh, PATCH_SIZE, gh, PATCH_SIZE, OBS_CHANNELS)
    patches = jnp.transpose(patches, (0, 2, 1, 3, 4)).reshape(NUM_PATCHES, -1)

    p = params["patch_proj"]
    spatial_tokens = patches @ p["w"] + p["b"] + params["pos_embed"]

    ep = params["entity_proj"]
    entity_tokens = entities @ ep["w"] + ep["b"]

    cp = params["context_proj"]
    context_token = context @ cp["w"] + cp["b"]

    x = jnp.concatenate([spatial_tokens, entity_tokens, context_token], axis=0)  # (41, D)

    # Pre-LN Multi-Head Self-Attention
    h = _layer_norm(x)
    qkv_p = params["qkv"]
    qkv = h @ qkv_p["w"] + qkv_p["b"]
    n_tok = x.shape[0]
    head_dim = EMBED_DIM // NUM_HEADS
    qkv = qkv.reshape(n_tok, 3, NUM_HEADS, head_dim)
    q = jnp.transpose(qkv[:, 0], (1, 0, 2))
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


def _unpatchify(spat_out: jax.Array, head_params: dict, out_channels: int) -> jax.Array:
    gh = GRID_SIZE // PATCH_SIZE
    raw = spat_out @ head_params["w"] + head_params["b"]
    raw = raw.reshape(gh, gh, PATCH_SIZE, PATCH_SIZE, out_channels)
    return jnp.transpose(raw, (0, 2, 1, 3, 4)).reshape(
        GRID_SIZE, GRID_SIZE, out_channels
    )


def policy_logits(params: dict, state: EnvState) -> jax.Array:
    """Compute (N_ATTACKERS, N_ACTIONS) play-phase logits for the active team."""
    _, ent_out = _forward_backbone(params, state)
    ah = params["action_head"]
    return ent_out @ ah["w"] + ah["b"]


def sample_actions(
    params: dict, state: EnvState, key: jax.Array
) -> jax.Array:
    """Sample full (N_AGENTS,) action vector for PHASE_WALLS, PHASE_SPAWN_DEF, or PHASE_PLAY."""
    k_play, k_wall, k_dir, k_spawn = jax.random.split(key, 4)
    spat_out, ent_out = _forward_backbone(params, state)
    zeros = jnp.zeros((N_AGENTS,), dtype=jnp.int32)

    # --- 1. PHASE_PLAY actions ---
    ah = params["action_head"]
    active_logits = ent_out @ ah["w"] + ah["b"]  # (4, 9)
    start = state.active_team * N_ATTACKERS
    ally_cd = jax.lax.dynamic_slice(state.fire_cd, (start,), (N_ATTACKERS,))
    ally_vip = jax.lax.dynamic_slice(_IS_VIP_ALL, (start,), (N_ATTACKERS,)) > 0.5
    cannot_fire = (ally_cd > 0) | ally_vip
    active_logits = active_logits.at[:, ACTION_FIRE].set(
        jnp.where(cannot_fire, -1e9, active_logits[:, ACTION_FIRE])
    )
    play_keys = jax.random.split(k_play, N_ATTACKERS)
    active_actions = jax.vmap(jax.random.categorical)(play_keys, active_logits).astype(
        jnp.int32
    )
    play_actions = jax.lax.dynamic_update_slice(zeros, active_actions, (start,))

    # --- 2. PHASE_WALLS actions (Gumbel-Top-K distinct cells) ---
    wall_raw = _unpatchify(spat_out, params["wall_head"], 5)  # (H, W, 5)
    cell_logits = wall_raw[:, :, 0]  # (H, W)
    dir_logits = wall_raw[:, :, 1:]  # (H, W, 4)

    wall_mask = valid_wall_cell_mask(state)
    u = jax.random.uniform(k_wall, (GRID_SIZE, GRID_SIZE), minval=1e-6, maxval=1.0 - 1e-6)
    gumbel = -jnp.log(-jnp.log(u))
    noisy_scores = jnp.where(wall_mask, cell_logits + gumbel, -1e9)
    _, top_cells = jax.lax.top_k(noisy_scores.reshape(-1), WALLS_PER_SETUP_TURN)

    # Sample 1-way orientation per chosen cell (only used when active bucket == 2)
    flat_dir_logits = dir_logits.reshape(-1, 4)[top_cells]  # (K, 4)
    dir_keys = jax.random.split(k_dir, WALLS_PER_SETUP_TURN)
    chosen_dirs = jax.vmap(jax.random.categorical)(dir_keys, flat_dir_logits).astype(
        jnp.int32
    )

    bucket = active_wall_bucket(state.budget)
    variants = jnp.where(
        bucket == 0,
        jnp.zeros((WALLS_PER_SETUP_TURN,), dtype=jnp.int32),
        jnp.where(
            bucket == 1,
            jnp.ones((WALLS_PER_SETUP_TURN,), dtype=jnp.int32),
            2 + chosen_dirs,
        ),
    )
    wall_indices = top_cells.astype(jnp.int32) * N_WALL_TYPES + variants
    wall_actions = zeros.at[:WALLS_PER_SETUP_TURN].set(wall_indices)

    # --- 3. PHASE_PLACE_VIP & PHASE_SPAWN_DEF action ---
    spawn_raw = _unpatchify(spat_out, params["spawn_head"], 4)  # (H, W, 4)
    is_place_vip = state.phase == PHASE_PLACE_VIP
    spawn_mask = jnp.where(
        is_place_vip, valid_vip_spawn_mask(state), valid_defender_spawn_mask(state)
    )
    spawn_logits = jnp.where(spawn_mask[:, :, None], spawn_raw, -1e9)
    spawn_idx = jax.random.categorical(k_spawn, spawn_logits.reshape(-1)).astype(
        jnp.int32
    )
    spawn_actions = zeros.at[0].set(spawn_idx)

    return jnp.where(
        state.phase == PHASE_WALLS,
        wall_actions,
        jnp.where(
            is_place_vip | (state.phase == PHASE_SPAWN_DEF), spawn_actions, play_actions
        ),
    )
