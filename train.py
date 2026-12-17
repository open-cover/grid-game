"""High-throughput pure-JAX 3-Network Ataraxos self-play trainer for the 30x30 VIP game.

Three completely independent pure-spatial U-Net + 2D-RoPE Transformer networks:
- `params["atk"]`   (`atk_play`):  Trained strictly on Attack play trajectories.
- `params["def"]`   (`def_play`):  Trained strictly on Defense play trajectories.
- `params["setup"]` (`def_setup`): Dedicated Defense setup network (1-wall-per-step 8-adjacent
  wall strokes + guard spawns). Each built map is reused `setup_reuse` (default 4) times with
  fresh random attacker spawns/facings, giving `def_setup` a 4x lower-variance win-rate target
  while amortizing the 1-wall-per-step setup cost.

Example (RTX 4090):
    .venv/bin/python train.py --run runs/exp1 --size base --num-envs 2048 --setup-reuse 4 --rollout-steps 128 --minibatch 4096

Example (laptop CPU smoke test):
    .venv/bin/python train.py --run runs/smoke --size tiny --num-envs 8 --setup-reuse 2 --rollout-steps 32 --minibatch 64 --iters 2
"""

import argparse
import dataclasses
from dataclasses import dataclass
import json
import math
import os
import pickle
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp

from config import (
    DEFAULT_MAX_TURNS,
    GRID_SIZE,
    MAX_AGENTS,
    MAX_ATTACKERS,
    MAX_DEFENDERS,
    PHASE_PLAY,
    PHASE_WALLS,
    SETUP_REUSE,
    SPAWN_SIZE,
    TEAM_ATTACK,
    TEAM_DEFEND,
    TOTAL_SETUP_TURNS,
    VIP_INDEX,
    WINNER_ATTACK,
    WINNER_DEFEND,
)
from env import (
    EnvState,
    clone_setup_for_playout,
    reset as env_reset,
    step as env_step,
    step_setup as env_step_setup,
)
from policy import (
    NET_SIZES,
    N_PLAY_HEAD_LOGITS,
    AtkObs,
    DefObs,
    NetConfig,
    SetupObs,
    count_params,
    eval_atk_play_single,
    eval_def_play_single,
    eval_setup_single,
    extract_atk_obs,
    extract_def_obs,
    extract_setup_obs,
    forward_atk,
    forward_def,
    forward_setup,
    init_policy_params,
    sample_atk_play,
    sample_def_play,
    sample_setup,
)


@dataclass
class TrainConfig:
    run: str = "runs/default"
    size: str = "base"            # tiny | small | base | large
    bf16: str = "auto"            # auto | true | false
    seed: int = 0

    # Vectorized rollout & batching
    num_envs: int = 2048          # Total parallel play envs B (must be divisible by setup_reuse)
    setup_reuse: int = SETUP_REUSE  # Independent playouts per built setup map (M = B // setup_reuse)
    rollout_steps: int = 128      # Play steps per iter
    minibatch: int = 4096
    setup_minibatch: int = 0      # 0 = auto (min(minibatch, k_setup))
    max_turns: int = DEFAULT_MAX_TURNS
    min_attackers: int = MAX_ATTACKERS
    min_defenders: int = MAX_DEFENDERS

    # Ataraxos PPO + KL + Magnet hyperparameters
    clip_range: float = 0.2
    td_lambda: float = 0.8
    gae_lambda: float = 0.5
    setup_td_lambda: float = 0.95
    setup_gae_lambda: float = 0.95
    policy_coef: float = 1.0
    vf_coef: float = 1.0
    kl_coef: float = 0.1
    magnet: str = "hierarchical"  # hierarchical | low_fire | uniform

    # Power-law schedules: clip(coef / (step + 1)^decay, floor, ceil)
    temperature_coef: float = 0.05
    temperature_decay: float = 0.3
    temperature_ceil: float = 0.1
    temperature_floor: float = 0.005
    lr_coef: float = 0.5
    lr_decay: float = 1.1
    lr_ceil: float = 3e-4
    lr_floor: float = 5e-6
    schedule_decisions: float = 5e6

    # Optimizer, filtering, EMA
    weight_decay: float = 0.0
    max_grad_norm: float = 0.267
    adv_filt_rate: float = 0.75
    adv_filt_thresh: float = 0.01
    ema_decay: float = 0.995

    # Non-discrete terminal survival/speed bonus (0 = binary win/loss)
    timer_bonus: float = 0.0

    # Annealed auxiliary shaping rewards (strictly applied to each team's own play trajectory)
    aux_explore_coef: float = 0.0
    aux_kill_coef: float = 0.0
    aux_death_coef: float = 0.0
    aux_spawn_coef: float = 0.0
    aux_def_spot_coef: float = 0.0
    aux_tabs_inv_coef: float = 0.0
    aux_tabs_ent_coef: float = 0.0
    aux_half_decisions: float = 1.5e9

    # Loop & checkpointing
    iters: int = 10000
    games_per_iter: int = 0
    log_every: int = 1
    save_every: int = 50
    resume: str = ""


class AdamState(NamedTuple):
    m: dict
    v: dict
    step: jax.Array


class TrainState(NamedTuple):
    params: dict        # {"atk": ..., "def": ..., "setup": ...}
    ema_params: dict    # {"atk": ..., "def": ..., "setup": ...}
    opt_state: dict     # {"atk": AdamState, "def": AdamState, "setup": AdamState}
    rng_key: jax.Array
    it: jax.Array


class SetupRolloutBatch(NamedTuple):
    obs: SetupObs           # (T_setup, M, ...)
    actions: jax.Array      # (T_setup, M, MAX_AGENTS) int32
    val_prob: jax.Array     # (T_setup, M) float32
    active_mask: jax.Array  # (T_setup, M) bool
    forfeit: jax.Array      # (M,) bool
    map_def_target: jax.Array  # (M,) float32 mean Defense win prob over setup_reuse playouts


class PlayRolloutBatch(NamedTuple):
    atk_obs: AtkObs              # (T_play, B, ...)
    def_obs: DefObs              # (T_play, B, ...)
    actions: jax.Array           # (T_play, B, MAX_AGENTS) int32
    ref_play_atk: jax.Array      # (T_play, B, MAX_ATTACKERS, 13) float16
    ref_play_def: jax.Array      # (T_play, B, MAX_DEFENDERS, 13) float16
    val_prob_atk: jax.Array      # (T_play, B) float32
    val_prob_def: jax.Array      # (T_play, B) float32
    done: jax.Array              # (T_play, B) bool
    winner: jax.Array            # (T_play, B) int8
    has_dec_atk: jax.Array       # (T_play, B) bool
    has_dec_def: jax.Array       # (T_play, B) bool
    final_play_turn: jax.Array   # (T_play, B) int16
    atk_exp_delta: jax.Array     # (T_play, B) float32
    atk_kill_delta: jax.Array    # (T_play, B) float32
    def_kill_delta: jax.Array    # (T_play, B) float32
    atk_out_frac: jax.Array      # (T_play, B) float32
    def_spot_frac: jax.Array     # (T_play, B) float32
    atk_tabs_inv: jax.Array      # (T_play, B) float32
    atk_tabs_ent: jax.Array      # (T_play, B) float32
    def_tabs_inv: jax.Array      # (T_play, B) float32
    def_tabs_ent: jax.Array      # (T_play, B) float32


def resolve_net_config(cfg: TrainConfig) -> NetConfig:
    base = NET_SIZES[cfg.size]
    if cfg.bf16 == "auto":
        use_bf16 = base.use_bf16 and (jax.default_backend() == "gpu")
    else:
        use_bf16 = cfg.bf16.lower() in ("1", "true", "yes")
    return dataclasses.replace(base, use_bf16=use_bf16)


def power_schedule(coef: float, step: jax.Array, decay: float, ceil: float, floor: float) -> jax.Array:
    val = coef / jnp.power(step + 1.0, decay)
    return jnp.clip(val, floor, ceil)


def _init_single_adam(net_params: dict) -> AdamState:
    return AdamState(
        m=jax.tree.map(jnp.zeros_like, net_params),
        v=jax.tree.map(jnp.zeros_like, net_params),
        step=jnp.int32(0),
    )


def init_adam(params: dict) -> dict:
    """Initialize independent AdamW states for Attack, Defense play, and Defense setup networks."""
    return {k: _init_single_adam(params[k]) for k in ("atk", "def", "setup")}


def adamw_step(
    params: dict,
    grads: dict,
    opt_state: AdamState,
    lr: jax.Array,
    max_grad_norm: float,
    weight_decay: float,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
):
    """Global-norm clipped AdamW update in pure JAX (fp32 master weights)."""
    sq_norm = sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree.leaves(grads))
    grad_norm = jnp.sqrt(sq_norm + 1e-12)
    clip_scale = jnp.minimum(1.0, max_grad_norm / jnp.maximum(grad_norm, 1e-6))
    grads = jax.tree.map(lambda g: g * clip_scale, grads)

    step = opt_state.step + 1
    m = jax.tree.map(lambda m_i, g: b1 * m_i + (1.0 - b1) * g, opt_state.m, grads)
    v = jax.tree.map(lambda v_i, g: b2 * v_i + (1.0 - b2) * (g * g), opt_state.v, grads)
    bc1 = 1.0 - jnp.power(b1, step.astype(jnp.float32))
    bc2 = 1.0 - jnp.power(b2, step.astype(jnp.float32))

    def upd(p, m_i, v_i):
        m_hat = m_i / bc1
        v_hat = v_i / bc2
        step_upd = m_hat / (jnp.sqrt(v_hat) + eps)
        if weight_decay > 0.0 and p.ndim >= 2:
            return p - lr * (step_upd + weight_decay * p)
        return p - lr * step_upd

    new_params = jax.tree.map(upd, params, m, v)
    return new_params, AdamState(m=m, v=v, step=step), grad_norm


def compute_team_gae_and_returns(
    val_prob: jax.Array,
    last_val_prob: jax.Array,
    is_mine_seq: jax.Array,
    done_seq: jax.Array,
    term_p_seq: jax.Array,
    own_aux_r_seq: jax.Array,
    opp_aux_r_seq: jax.Array,
    td_lambda: float,
    gae_lambda: float,
):
    """Strictly same-team TD(td_lambda) win-prob targets and GAE(gae_lambda) advantages."""
    b = last_val_prob.shape[0]
    init_carry = (
        last_val_prob,
        jnp.zeros((b,), dtype=jnp.bool_),
        jnp.zeros((b,), dtype=jnp.float32),
        jnp.zeros((b,), dtype=jnp.float32),
        jnp.zeros((b,), dtype=jnp.float32),
    )

    def body(carry, step_data):
        next_target_p, next_is_term, acc_p, acc_adv, pending_aux = carry
        val_p, is_mine, done, term_p, own_aux_r, opp_aux_r = step_data

        eff_next_p = jnp.where(done, term_p, next_target_p)
        eff_cont = jnp.where(done | next_is_term, 0.0, 1.0)
        eff_acc_p = jnp.where(done, 0.0, acc_p)
        eff_acc_adv = jnp.where(done, 0.0, acc_adv)
        eff_pending = jnp.where(done, 0.0, pending_aux)

        delta_p = eff_next_p - val_p
        new_acc_p_mine = delta_p + td_lambda * eff_cont * eff_acc_p
        ret_p = jnp.clip(val_p + new_acc_p_mine, 0.0, 1.0)

        delta_v = 2.0 * delta_p + own_aux_r + eff_pending
        new_acc_adv_mine = delta_v + gae_lambda * eff_cont * eff_acc_adv

        new_carry = (
            jnp.where(is_mine, val_p, eff_next_p),
            jnp.where(is_mine, jnp.bool_(False), done | next_is_term),
            jnp.where(is_mine, new_acc_p_mine, eff_acc_p),
            jnp.where(is_mine, new_acc_adv_mine, eff_acc_adv),
            jnp.where(is_mine, 0.0, eff_pending + opp_aux_r),
        )
        return new_carry, (
            jnp.where(is_mine, ret_p, 0.0),
            jnp.where(is_mine, new_acc_adv_mine, 0.0),
        )

    _, (ret_p, adv) = jax.lax.scan(
        body,
        init_carry,
        (val_prob, is_mine_seq, done_seq, term_p_seq, own_aux_r_seq, opp_aux_r_seq),
        reverse=True,
    )
    return ret_p, adv


def compute_setup_gae_and_returns(
    val_prob: jax.Array,
    active_mask: jax.Array,
    map_def_target: jax.Array,
    td_lambda: float,
    gae_lambda: float,
):
    """Episodic TD(lambda) & GAE(lambda) along each map's setup steps toward mean playout target."""
    m = map_def_target.shape[0]
    init_carry = (
        map_def_target,
        jnp.ones((m,), dtype=jnp.bool_),  # terminal after last active step
        jnp.zeros((m,), dtype=jnp.float32),
        jnp.zeros((m,), dtype=jnp.float32),
    )

    def body(carry, step_data):
        next_p, next_is_term, acc_p, acc_adv = carry
        val_p, active = step_data

        cont = jnp.where(next_is_term, 0.0, 1.0)
        delta_p = next_p - val_p
        new_acc_p = delta_p + td_lambda * cont * acc_p
        ret_p = jnp.clip(val_p + new_acc_p, 0.0, 1.0)

        delta_v = 2.0 * delta_p
        new_acc_adv = delta_v + gae_lambda * cont * acc_adv

        new_carry = (
            jnp.where(active, val_p, next_p),
            jnp.where(active, jnp.bool_(False), next_is_term),
            jnp.where(active, new_acc_p, acc_p),
            jnp.where(active, new_acc_adv, acc_adv),
        )
        return new_carry, (
            jnp.where(active, ret_p, 0.0),
            jnp.where(active, new_acc_adv, 0.0),
        )

    _, (ret_p, adv) = jax.lax.scan(
        body, init_carry, (val_prob, active_mask), reverse=True
    )
    return ret_p, adv


def _terminal_scores(
    winner: jax.Array,
    final_play_turn: jax.Array,
    max_turns: int,
    timer_bonus: float,
):
    """Return (atk_term_p, def_term_p) in [0, 1] with atk_term_p + def_term_p == 1."""
    if timer_bonus > 0.0:
        inv_max_t = 1.0 / float(max(1, max_turns))
        surv_frac = jnp.clip(final_play_turn.astype(jnp.float32) * inv_max_t, 0.0, 1.0)
        is_atk_win = winner == WINNER_ATTACK
        atk_term = jnp.where(is_atk_win, 1.0 - timer_bonus * surv_frac, 0.0)
    else:
        atk_term = (winner == WINNER_ATTACK).astype(jnp.float32)
    return atk_term, 1.0 - atk_term


def make_train_fns(cfg: TrainConfig, net_cfg: NetConfig):
    """Build JIT-compiled 2-stage rollout, 3-net learner, and fused full-iteration functions."""
    B = cfg.num_envs
    R = max(1, cfg.setup_reuse)
    if B % R != 0:
        raise ValueError(f"num_envs ({B}) must be divisible by setup_reuse ({R})")
    M = B // R
    T_setup = TOTAL_SETUP_TURNS
    T_play = cfg.rollout_steps
    N_setup = M * T_setup
    N_play = B * T_play
    N_total = N_setup + N_play

    # Play learner minibatching (split kept budget evenly between atk and def)
    raw_k_play = max(cfg.minibatch, int(round(N_play * (1.0 - cfg.adv_filt_rate))))
    k_play_team = max(cfg.minibatch, ((raw_k_play // 2) // cfg.minibatch) * cfg.minibatch)
    k_play_team = min(k_play_team, (N_play // cfg.minibatch) * cfg.minibatch)
    num_mb_play = k_play_team // cfg.minibatch
    if num_mb_play < 1:
        raise ValueError(f"minibatch ({cfg.minibatch}) must be <= num_envs * rollout_steps ({N_play})")

    # Setup learner minibatching
    mb_setup = cfg.setup_minibatch if cfg.setup_minibatch > 0 else min(cfg.minibatch, N_setup)
    raw_k_setup = max(mb_setup, int(round(N_setup * (1.0 - cfg.adv_filt_rate))))
    k_setup = max(mb_setup, (raw_k_setup // mb_setup) * mb_setup)
    k_setup = min(k_setup, (N_setup // mb_setup) * mb_setup)
    num_mb_setup = k_setup // mb_setup
    if num_mb_setup < 1:
        raise ValueError(f"setup_minibatch ({mb_setup}) must be <= M * TOTAL_SETUP_TURNS ({N_setup})")

    K_total = 2 * k_play_team + k_setup
    def_is_vip_row = jnp.arange(MAX_DEFENDERS)[None, :] == (VIP_INDEX - MAX_ATTACKERS)

    def rollout_fn(params: dict, key: jax.Array):
        atk_p = params["atk"]
        def_p = params["def"]
        setup_p = params["setup"]

        key, k_rst, k_na, k_nd, k_set, k_clone, k_play = jax.random.split(key, 7)

        # --- Stage A: Reset M fresh random-VIP boards & run dedicated def_setup net ---
        if cfg.min_attackers == MAX_ATTACKERS and cfg.min_defenders == MAX_DEFENDERS:
            init_setup_st = jax.vmap(env_reset, in_axes=(0, None))(
                jax.random.split(k_rst, M), cfg.max_turns
            )
        else:
            init_na = jax.random.randint(
                k_na, (M,), cfg.min_attackers, MAX_ATTACKERS + 1, dtype=jnp.int32
            )
            init_nd = jax.random.randint(
                k_nd, (M,), cfg.min_defenders, MAX_DEFENDERS + 1, dtype=jnp.int32
            )
            init_setup_st = jax.vmap(env_reset, in_axes=(0, None, None, 0, 0))(
                jax.random.split(k_rst, M), cfg.max_turns, None, init_na, init_nd
            )

        def setup_step_fn(carry, _):
            st, k = carry
            k, k_act = jax.random.split(k, 2)
            active = (~st.done) & (st.phase != PHASE_PLAY)
            obs_t = jax.vmap(extract_setup_obs)(st)
            wall_raw, ng_logit, spawn_raw, val_logit = forward_setup(setup_p, obs_t, net_cfg)
            acts, _ = jax.vmap(sample_setup)(
                wall_raw, ng_logit, spawn_raw, obs_t, jax.random.split(k_act, M)
            )
            nxt = jax.vmap(env_step_setup)(st, acts)
            step_rec = (obs_t, acts, jax.nn.sigmoid(val_logit), active)
            return (nxt, k), step_rec

        (post_setup_st, _), (set_obs, set_acts, set_vp, set_active) = jax.lax.scan(
            setup_step_fn, (init_setup_st, k_set), None, length=T_setup
        )
        setup_forfeit = post_setup_st.done  # (M,) bool

        # --- Stage B: Broadcast M setups -> B = M * R play envs with fresh attacker spawns ---
        base_play_st = jax.tree.map(lambda a: jnp.repeat(a, R, axis=0), post_setup_st)
        init_play_st = jax.vmap(clone_setup_for_playout)(
            base_play_st, jax.random.split(k_clone, B)
        )

        def play_step_fn(carry, _):
            st, first_done, first_def_term, k = carry
            k, k_atk, k_def, k_rst_p = jax.random.split(k, 4)

            prev_done = st.done
            atk_obs_t = jax.vmap(extract_atk_obs)(st)
            def_obs_t = jax.vmap(extract_def_obs)(st)

            is_atk = (~prev_done) & (st.active_team == TEAM_ATTACK)
            is_def = (~prev_done) & (st.active_team == TEAM_DEFEND)
            any_atk = jnp.any(is_atk)
            any_def = jnp.any(is_def)

            def _run_atk(args):
                ob, k_a = args
                pl, vl = forward_atk(atk_p, ob, net_cfg)
                acts, hdec = jax.vmap(sample_atk_play)(pl, ob, jax.random.split(k_a, B))
                return pl, vl, acts, hdec

            def _skip_atk(_):
                return (
                    jnp.zeros((B, MAX_ATTACKERS, N_PLAY_HEAD_LOGITS), dtype=jnp.float32),
                    jnp.zeros((B,), dtype=jnp.float32),
                    jnp.zeros((B, MAX_AGENTS), dtype=jnp.int32),
                    jnp.zeros((B,), dtype=jnp.bool_),
                )

            def _run_def(args):
                ob, k_d = args
                pl, vl = forward_def(def_p, ob, net_cfg)
                acts, hdec = jax.vmap(sample_def_play)(pl, ob, jax.random.split(k_d, B))
                return pl, vl, acts, hdec

            def _skip_def(_):
                return (
                    jnp.zeros((B, MAX_DEFENDERS, N_PLAY_HEAD_LOGITS), dtype=jnp.float32),
                    jnp.zeros((B,), dtype=jnp.float32),
                    jnp.zeros((B, MAX_AGENTS), dtype=jnp.int32),
                    jnp.zeros((B,), dtype=jnp.bool_),
                )

            atk_pl, atk_vl, atk_acts, atk_hdec = jax.lax.cond(
                any_atk, _run_atk, _skip_atk, (atk_obs_t, k_atk)
            )
            def_pl, def_vl, def_acts, def_hdec = jax.lax.cond(
                any_def, _run_def, _skip_def, (def_obs_t, k_def)
            )

            actions = jnp.where(is_atk[:, None], atk_acts, def_acts)
            has_dec_atk = is_atk & atk_hdec
            has_dec_def = is_def & def_hdec

            # Auxiliary shaping trackers
            prev_atk_exp = jnp.sum(st.atk_explored, axis=(-2, -1)).astype(jnp.float32)
            prev_atk_alive = jnp.sum(st.alive[:, :MAX_ATTACKERS], axis=-1).astype(jnp.float32)
            prev_def_alive = jnp.sum(st.alive[:, MAX_ATTACKERS:], axis=-1).astype(jnp.float32)

            nxt = jax.vmap(env_step)(st, actions)
            just_done = (~prev_done) & nxt.done
            winner = jnp.where(just_done, nxt.winner, jnp.int32(-1))
            final_pt = jnp.where(just_done, nxt.play_turn, jnp.int32(0))

            new_atk_exp = jnp.sum(nxt.atk_explored, axis=(-2, -1)).astype(jnp.float32)
            new_atk_alive = jnp.sum(nxt.alive[:, :MAX_ATTACKERS], axis=-1).astype(jnp.float32)
            new_def_alive = jnp.sum(nxt.alive[:, MAX_ATTACKERS:], axis=-1).astype(jnp.float32)

            active_play = ~prev_done
            atk_exp_delta = jnp.where(
                active_play & is_atk,
                jnp.maximum(0.0, new_atk_exp - prev_atk_exp) / float(GRID_SIZE * GRID_SIZE),
                0.0,
            )
            atk_kill_delta = jnp.where(
                active_play, jnp.maximum(0.0, prev_def_alive - new_def_alive), 0.0
            )
            def_kill_delta = jnp.where(
                active_play, jnp.maximum(0.0, prev_atk_alive - new_atk_alive), 0.0
            )

            atk_pos_n = nxt.pos[:, :MAX_ATTACKERS, :]
            atk_out_box = (atk_pos_n[:, :, 0] >= SPAWN_SIZE) | (atk_pos_n[:, :, 1] >= SPAWN_SIZE)
            atk_out_frac = jnp.where(
                active_play & is_atk,
                jnp.sum(nxt.alive[:, :MAX_ATTACKERS] & atk_out_box, axis=-1).astype(jnp.float32)
                / jnp.maximum(1.0, new_atk_alive),
                0.0,
            )
            def_heat_any = jnp.any(nxt.def_enemy_heat > 0.0, axis=(2, 3, 4))
            def_spot_frac = jnp.where(
                active_play & is_def,
                jnp.sum(nxt.alive[:, :MAX_ATTACKERS] & def_heat_any, axis=-1).astype(jnp.float32)
                / jnp.maximum(1.0, new_atk_alive),
                0.0,
            )

            # Per-enemy belief tracking ("tabs") scores in [0, 1]
            # Dead (count=0) and spotted (count=1) both map to ent=0 -> score=1.0.
            _log_max_cells = math.log(float(GRID_SIZE * GRID_SIZE))

            def _tabs_scores(possible: jax.Array, n_enemies: jax.Array, mask: jax.Array):
                k = possible.shape[1]
                counts = jnp.sum(possible, axis=(-2, -1)).astype(jnp.float32)
                ent = jnp.log(jnp.maximum(counts, 1.0))
                slot_valid = (jnp.arange(k, dtype=jnp.int32)[None, :] < n_enemies[:, None]).astype(
                    jnp.float32
                )
                denom = jnp.maximum(n_enemies.astype(jnp.float32), 1.0)
                inv_s = jnp.sum((1.0 / (1.0 + ent)) * slot_valid, axis=-1) / denom
                ent_s = (
                    jnp.sum(jnp.maximum(0.0, 1.0 - ent / _log_max_cells) * slot_valid, axis=-1)
                    / denom
                )
                return jnp.where(mask, inv_s, 0.0), jnp.where(mask, ent_s, 0.0)

            atk_tabs_inv, atk_tabs_ent = _tabs_scores(
                nxt.atk_def_possible, nxt.n_defenders, active_play & is_atk
            )
            def_tabs_inv, def_tabs_ent = _tabs_scores(
                nxt.def_atk_possible, nxt.n_attackers, active_play & is_def
            )

            # Record first playout outcome per slot for setup target
            _, def_term_step = _terminal_scores(winner, final_pt, cfg.max_turns, cfg.timer_bonus)
            newly_recorded = (~first_done) & just_done
            next_first_done = first_done | just_done
            next_first_def_term = jnp.where(newly_recorded, def_term_step, first_def_term)

            # Auto-reset completed playouts back onto their same built map (skip when none finished)
            def _do_reclone(args):
                n_st, k_r = args
                recloned = jax.vmap(clone_setup_for_playout)(
                    base_play_st, jax.random.split(k_r, B)
                )
                return jax.tree.map(
                    lambda r_a, n_a: jnp.where(
                        just_done.reshape((B,) + (1,) * (r_a.ndim - 1)), r_a, n_a
                    ),
                    recloned,
                    n_st,
                )

            carry_st = jax.lax.cond(
                jnp.any(just_done), _do_reclone, lambda args: args[0], (nxt, k_rst_p)
            )

            step_rec = PlayRolloutBatch(
                atk_obs=atk_obs_t,
                def_obs=def_obs_t,
                actions=actions,
                ref_play_atk=atk_pl.astype(jnp.float16),
                ref_play_def=def_pl.astype(jnp.float16),
                val_prob_atk=jax.nn.sigmoid(atk_vl),
                val_prob_def=jax.nn.sigmoid(def_vl),
                done=just_done,
                winner=winner.astype(jnp.int8),
                has_dec_atk=has_dec_atk,
                has_dec_def=has_dec_def,
                final_play_turn=final_pt.astype(jnp.int16),
                atk_exp_delta=atk_exp_delta,
                atk_kill_delta=atk_kill_delta,
                def_kill_delta=def_kill_delta,
                atk_out_frac=atk_out_frac,
                def_spot_frac=def_spot_frac,
                atk_tabs_inv=atk_tabs_inv,
                atk_tabs_ent=atk_tabs_ent,
                def_tabs_inv=def_tabs_inv,
                def_tabs_ent=def_tabs_ent,
            )
            return (carry_st, next_first_done, next_first_def_term, k), step_rec

        init_carry = (
            init_play_st,
            jnp.zeros((B,), dtype=jnp.bool_),
            jnp.zeros((B,), dtype=jnp.float32),
            k_play,
        )
        (final_play_st, first_done, first_def_term, _), play_traj = jax.lax.scan(
            play_step_fn, init_carry, None, length=T_play
        )

        # Bootstrap values at end of play chunk
        last_atk_obs = jax.vmap(extract_atk_obs)(final_play_st)
        last_def_obs = jax.vmap(extract_def_obs)(final_play_st)
        _, last_atk_vl = forward_atk(atk_p, last_atk_obs, net_cfg)
        _, last_def_vl = forward_def(def_p, last_def_obs, net_cfg)
        last_vp_atk = jax.nn.sigmoid(last_atk_vl)
        last_vp_def = jax.nn.sigmoid(last_def_vl)

        # Average R playout outcomes per map for def_setup target (0.0 for sealed forfeits)
        slot_def_score = jnp.where(first_done, first_def_term, last_vp_def)
        mean_map_def = jnp.mean(slot_def_score.reshape(M, R), axis=1)
        map_def_target = jnp.where(setup_forfeit, 0.0, mean_map_def)

        setup_traj = SetupRolloutBatch(
            obs=set_obs,
            actions=set_acts,
            val_prob=set_vp,
            active_mask=set_active,
            forfeit=setup_forfeit,
            map_def_target=map_def_target,
        )
        return setup_traj, play_traj, last_vp_atk, last_vp_def, key

    def learn_fn(
        params: dict,
        ema_params: dict,
        opt_state: dict,
        setup_traj: SetupRolloutBatch,
        play_traj: PlayRolloutBatch,
        last_vp_atk: jax.Array,
        last_vp_def: jax.Array,
        sched_step: jax.Array,
        key: jax.Array,
        aux_explore_weight: jax.Array = jnp.float32(0.0),
        aux_kill_weight: jax.Array = jnp.float32(0.0),
        aux_death_weight: jax.Array = jnp.float32(0.0),
        aux_spawn_weight: jax.Array = jnp.float32(0.0),
        aux_def_spot_weight: jax.Array = jnp.float32(0.0),
        aux_tabs_inv_weight: jax.Array = jnp.float32(0.0),
        aux_tabs_ent_weight: jax.Array = jnp.float32(0.0),
    ):
        atk_term_p, def_term_p = _terminal_scores(
            play_traj.winner, play_traj.final_play_turn, cfg.max_turns, cfg.timer_bonus
        )
        atk_own_aux = (
            aux_explore_weight * play_traj.atk_exp_delta
            + aux_kill_weight * play_traj.atk_kill_delta
            + aux_spawn_weight * play_traj.atk_out_frac
            + aux_tabs_inv_weight * play_traj.atk_tabs_inv
            + aux_tabs_ent_weight * play_traj.atk_tabs_ent
        )
        atk_opp_aux = -aux_death_weight * play_traj.def_kill_delta
        def_own_aux = (
            aux_kill_weight * play_traj.def_kill_delta
            + aux_def_spot_weight * play_traj.def_spot_frac
            + aux_tabs_inv_weight * play_traj.def_tabs_inv
            + aux_tabs_ent_weight * play_traj.def_tabs_ent
        )
        def_opp_aux = -aux_death_weight * play_traj.atk_kill_delta

        ret_p_atk, adv_atk = compute_team_gae_and_returns(
            play_traj.val_prob_atk,
            last_vp_atk,
            play_traj.has_dec_atk,
            play_traj.done,
            atk_term_p,
            atk_own_aux,
            atk_opp_aux,
            cfg.td_lambda,
            cfg.gae_lambda,
        )
        ret_p_def, adv_def = compute_team_gae_and_returns(
            play_traj.val_prob_def,
            last_vp_def,
            play_traj.has_dec_def,
            play_traj.done,
            def_term_p,
            def_own_aux,
            def_opp_aux,
            cfg.td_lambda,
            cfg.gae_lambda,
        )
        ret_p_setup, adv_setup = compute_setup_gae_and_returns(
            setup_traj.val_prob,
            setup_traj.active_mask,
            setup_traj.map_def_target,
            cfg.setup_td_lambda,
            cfg.setup_gae_lambda,
        )

        def _explained_var(ret_p, val_p, mask):
            mf = mask.astype(jnp.float32)
            cnt = jnp.maximum(jnp.sum(mf), 1.0)
            y_mean = jnp.sum(ret_p * mf) / cnt
            y_var = jnp.sum(((ret_p - y_mean) ** 2) * mf) / cnt
            res_var = jnp.sum(((ret_p - val_p) ** 2) * mf) / cnt
            return 1.0 - res_var / jnp.maximum(y_var, 1e-6)

        ev_atk = _explained_var(ret_p_atk, play_traj.val_prob_atk, play_traj.has_dec_atk)
        ev_def = _explained_var(ret_p_def, play_traj.val_prob_def, play_traj.has_dec_def)
        ev_setup = _explained_var(ret_p_setup, setup_traj.val_prob, setup_traj.active_mask)

        def _filter_and_pack(obs_seq, act_seq, ref_seq, ret_seq, adv_seq, valid_seq, k_keep, mb_sz, n_mb, k_shuf):
            n_flat = ret_seq.size
            ret_f = ret_seq.reshape(n_flat)
            adv_f = adv_seq.reshape(n_flat)
            valid_f = valid_seq.reshape(n_flat)

            abs_adv = jnp.where(valid_f, jnp.abs(adv_f), -1.0)
            top_vals, top_idx = jax.lax.top_k(abs_adv, k_keep)
            thresh = jnp.maximum(top_vals[-1], cfg.adv_filt_thresh)
            keep_mask = valid_f[top_idx] & (top_vals >= cfg.adv_filt_thresh)

            perm = jax.random.permutation(k_shuf, k_keep)
            shuf_idx = top_idx[perm]
            shuf_mask = keep_mask[perm].astype(jnp.float32)

            def _gather_mb(a):
                flat = a.reshape((n_flat,) + a.shape[2:])
                return flat[shuf_idx].reshape((n_mb, mb_sz) + a.shape[2:])

            obs_mb = jax.tree.map(_gather_mb, obs_seq)
            act_mb = _gather_mb(act_seq)
            ref_mb = None if ref_seq is None else _gather_mb(ref_seq)
            ret_mb = ret_f[shuf_idx].reshape(n_mb, mb_sz)
            adv_mb = adv_f[shuf_idx].reshape(n_mb, mb_sz)
            mask_mb = shuf_mask.reshape(n_mb, mb_sz)
            return obs_mb, act_mb, ref_mb, ret_mb, adv_mb, mask_mb, thresh, jnp.sum(shuf_mask)

        k_a, k_d, k_s, key_out = jax.random.split(key, 4)
        mb_atk_obs, mb_atk_act, mb_atk_ref, mb_atk_ret, mb_atk_adv, mb_atk_mask, thr_atk, kept_atk = _filter_and_pack(
            play_traj.atk_obs, play_traj.actions, play_traj.ref_play_atk,
            ret_p_atk, adv_atk, play_traj.has_dec_atk,
            k_play_team, cfg.minibatch, num_mb_play, k_a,
        )
        mb_def_obs, mb_def_act, mb_def_ref, mb_def_ret, mb_def_adv, mb_def_mask, thr_def, kept_def = _filter_and_pack(
            play_traj.def_obs, play_traj.actions, play_traj.ref_play_def,
            ret_p_def, adv_def, play_traj.has_dec_def,
            k_play_team, cfg.minibatch, num_mb_play, k_d,
        )
        mb_set_obs, mb_set_act, _, mb_set_ret, mb_set_adv, mb_set_mask, thr_set, kept_set = _filter_and_pack(
            setup_traj.obs, setup_traj.actions, None,
            ret_p_setup, adv_setup, setup_traj.active_mask,
            k_setup, mb_setup, num_mb_setup, k_s,
        )

        lr = power_schedule(cfg.lr_coef, sched_step, cfg.lr_decay, cfg.lr_ceil, cfg.lr_floor)
        temperature = power_schedule(
            cfg.temperature_coef,
            sched_step,
            cfg.temperature_decay,
            cfg.temperature_ceil,
            cfg.temperature_floor,
        )

        def _finalize_loss(r_p, adv_b, m_b, val_logit, logp, old_lp, kl_d, kl_m, ent):
            m_sum = jnp.maximum(jnp.sum(m_b), 1.0)
            ratio = jnp.exp(jnp.clip(logp - old_lp, -20.0, 20.0))
            clipped = jnp.clip(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
            pg = -jnp.minimum(ratio * adv_b, clipped * adv_b)
            bce = jax.nn.softplus(val_logit) - r_p * val_logit

            pol_loss = jnp.sum(pg * m_b) / m_sum
            vf_loss = jnp.sum(bce * m_b) / m_sum
            kl_data_mean = jnp.sum(kl_d * m_b) / m_sum
            kl_mag_mean = jnp.sum(kl_m * m_b) / m_sum
            ent_mean = jnp.sum(ent * m_b) / m_sum
            clip_frac = jnp.sum((jnp.abs(ratio - 1.0) > cfg.clip_range).astype(jnp.float32) * m_b) / m_sum
            ratio_mean = jnp.sum(ratio * m_b) / m_sum
            ratio_max = jnp.max(jnp.where(m_b > 0.0, ratio, 0.0))

            loss = (
                cfg.policy_coef * pol_loss
                + cfg.vf_coef * vf_loss
                + cfg.kl_coef * kl_data_mean
                + temperature * kl_mag_mean
            )
            aux = {
                "loss": loss,
                "policy_loss": pol_loss,
                "value_loss": vf_loss,
                "kl_data": kl_data_mean,
                "kl_magnet": kl_mag_mean,
                "entropy": ent_mean,
                "clip_frac": clip_frac,
                "ratio_mean": ratio_mean,
                "ratio_max": ratio_max,
            }
            return loss, aux

        # --- 1. Attack play learner ---
        def atk_mb_step(carry, batch):
            p, opt = carry
            o, a, ref_f16, r_p, adv_b, m_b = batch
            ref_play = ref_f16.astype(jnp.float32)

            def loss_fn(cp):
                play_l, val_logit = forward_atk(cp, o, net_cfg)
                logp, old_lp, kl_d, kl_m, ent = jax.vmap(
                    eval_atk_play_single, in_axes=(0, 0, 0, 0, None)
                )(play_l, ref_play, o, a, cfg.magnet)
                return _finalize_loss(r_p, adv_b, m_b, val_logit, logp, old_lp, kl_d, kl_m, ent)

            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            new_p, new_opt, g_norm = adamw_step(p, grads, opt, lr, cfg.max_grad_norm, cfg.weight_decay)
            aux["grad_norm"] = g_norm
            return (new_p, new_opt), aux

        (new_atk_p, new_atk_opt), atk_mb_m = jax.lax.scan(
            atk_mb_step,
            (params["atk"], opt_state["atk"]),
            (mb_atk_obs, mb_atk_act, mb_atk_ref, mb_atk_ret, mb_atk_adv, mb_atk_mask),
        )

        # --- 2. Defense play learner ---
        def def_mb_step(carry, batch):
            p, opt = carry
            o, a, ref_f16, r_p, adv_b, m_b = batch
            ref_play = ref_f16.astype(jnp.float32)

            def loss_fn(cp):
                play_l, val_logit = forward_def(cp, o, net_cfg)
                logp, old_lp, kl_d, kl_m, ent = jax.vmap(
                    eval_def_play_single, in_axes=(0, 0, 0, 0, None)
                )(play_l, ref_play, o, a, cfg.magnet)
                return _finalize_loss(r_p, adv_b, m_b, val_logit, logp, old_lp, kl_d, kl_m, ent)

            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            new_p, new_opt, g_norm = adamw_step(p, grads, opt, lr, cfg.max_grad_norm, cfg.weight_decay)
            aux["grad_norm"] = g_norm
            return (new_p, new_opt), aux

        (new_def_p, new_def_opt), def_mb_m = jax.lax.scan(
            def_mb_step,
            (params["def"], opt_state["def"]),
            (mb_def_obs, mb_def_act, mb_def_ref, mb_def_ret, mb_def_adv, mb_def_mask),
        )

        # --- 3. Defense setup learner ---
        setup_data_p = params["setup"]

        def setup_mb_step(carry, batch):
            p, opt = carry
            o, a, r_p, adv_b, m_b = batch
            ref_wr, ref_ng, ref_sr, _ = jax.lax.stop_gradient(forward_setup(setup_data_p, o, net_cfg))

            def loss_fn(cp):
                wr, ng, sr, val_logit = forward_setup(cp, o, net_cfg)
                logp, old_lp, kl_d, kl_m, ent = jax.vmap(eval_setup_single)(
                    wr, ng, sr, ref_wr, ref_ng, ref_sr, o, a
                )
                return _finalize_loss(r_p, adv_b, m_b, val_logit, logp, old_lp, kl_d, kl_m, ent)

            (_, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
            new_p, new_opt, g_norm = adamw_step(p, grads, opt, lr, cfg.max_grad_norm, cfg.weight_decay)
            aux["grad_norm"] = g_norm
            return (new_p, new_opt), aux

        (new_set_p, new_set_opt), set_mb_m = jax.lax.scan(
            setup_mb_step,
            (params["setup"], opt_state["setup"]),
            (mb_set_obs, mb_set_act, mb_set_ret, mb_set_adv, mb_set_mask),
        )

        new_params = {"atk": new_atk_p, "def": new_def_p, "setup": new_set_p}
        new_opt = {"atk": new_atk_opt, "def": new_def_opt, "setup": new_set_opt}
        new_ema = jax.tree.map(
            lambda e, p: cfg.ema_decay * e + (1.0 - cfg.ema_decay) * p,
            ema_params,
            new_params,
        )

        # Episode stats (play episodes + setup forfeits)
        done_f = play_traj.done.astype(jnp.float32)
        n_play_ep = jnp.sum(done_f)
        n_forf_maps = jnp.sum(setup_traj.forfeit.astype(jnp.float32))
        n_ep = n_play_ep + n_forf_maps * float(R)
        ep_denom = jnp.maximum(n_ep, 1.0)
        play_ep_denom = jnp.maximum(n_play_ep, 1.0)

        vip_kills = jnp.sum((play_traj.done & (play_traj.winner == WINNER_ATTACK)).astype(jnp.float32))
        def_wins = jnp.sum((play_traj.done & (play_traj.winner == WINNER_DEFEND)).astype(jnp.float32))
        forfeits = n_forf_maps * float(R)
        atk_wins = vip_kills + forfeits
        timeouts = jnp.sum(
            (
                play_traj.done
                & (play_traj.winner == WINNER_DEFEND)
                & (play_traj.final_play_turn >= cfg.max_turns)
            ).astype(jnp.float32)
        )
        atk_elims = jnp.maximum(0.0, def_wins - timeouts)
        mean_play_turns = jnp.sum(play_traj.final_play_turn.astype(jnp.float32) * done_f) / play_ep_denom
        mean_explored_frac = jnp.sum(play_traj.atk_exp_delta) / play_ep_denom
        mean_kills = jnp.sum(play_traj.atk_kill_delta + play_traj.def_kill_delta) / play_ep_denom
        atk_dec_denom = jnp.maximum(jnp.sum(play_traj.has_dec_atk.astype(jnp.float32)), 1.0)
        def_dec_denom = jnp.maximum(jnp.sum(play_traj.has_dec_def.astype(jnp.float32)), 1.0)
        mean_atk_out = jnp.sum(play_traj.atk_out_frac) / atk_dec_denom
        mean_def_spot = jnp.sum(play_traj.def_spot_frac) / def_dec_denom
        mean_atk_tabs_inv = jnp.sum(play_traj.atk_tabs_inv) / atk_dec_denom
        mean_atk_tabs_ent = jnp.sum(play_traj.atk_tabs_ent) / atk_dec_denom
        mean_def_tabs_inv = jnp.sum(play_traj.def_tabs_inv) / def_dec_denom
        mean_def_tabs_ent = jnp.sum(play_traj.def_tabs_ent) / def_dec_denom

        atk_m = {k: (jnp.max(v) if k == "ratio_max" else jnp.mean(v)) for k, v in atk_mb_m.items()}
        def_m = {k: (jnp.max(v) if k == "ratio_max" else jnp.mean(v)) for k, v in def_mb_m.items()}
        set_m = {k: (jnp.max(v) if k == "ratio_max" else jnp.mean(v)) for k, v in set_mb_m.items()}

        metrics = {
            "loss": (atk_m["loss"] + def_m["loss"] + set_m["loss"]) / 3.0,
            "policy_loss": (atk_m["policy_loss"] + def_m["policy_loss"] + set_m["policy_loss"]) / 3.0,
            "value_loss": (atk_m["value_loss"] + def_m["value_loss"] + set_m["value_loss"]) / 3.0,
            "kl_data": (atk_m["kl_data"] + def_m["kl_data"] + set_m["kl_data"]) / 3.0,
            "kl_magnet": (atk_m["kl_magnet"] + def_m["kl_magnet"] + set_m["kl_magnet"]) / 3.0,
            "entropy": (atk_m["entropy"] + def_m["entropy"] + set_m["entropy"]) / 3.0,
            "clip_frac": (atk_m["clip_frac"] + def_m["clip_frac"] + set_m["clip_frac"]) / 3.0,
            "ratio_mean": (atk_m["ratio_mean"] + def_m["ratio_mean"] + set_m["ratio_mean"]) / 3.0,
            "ratio_max": jnp.maximum(jnp.maximum(atk_m["ratio_max"], def_m["ratio_max"]), set_m["ratio_max"]),
            "grad_norm": (atk_m["grad_norm"] + def_m["grad_norm"] + set_m["grad_norm"]) / 3.0,
            "value_ev": (ev_atk + ev_def + ev_setup) / 3.0,
            # Per-network diagnostics
            "loss_atk": atk_m["loss"],
            "loss_def": def_m["loss"],
            "loss_setup": set_m["loss"],
            "v_loss_atk": atk_m["value_loss"],
            "v_loss_def": def_m["value_loss"],
            "v_loss_setup": set_m["value_loss"],
            "ent_atk": atk_m["entropy"],
            "ent_def": def_m["entropy"],
            "ent_setup": set_m["entropy"],
            "ev_atk": ev_atk,
            "ev_def": ev_def,
            "ev_setup": ev_setup,
            "grad_norm_atk": atk_m["grad_norm"],
            "grad_norm_def": def_m["grad_norm"],
            "grad_norm_setup": set_m["grad_norm"],
            # Schedules & episode stats
            "lr": lr,
            "temperature": temperature,
            "aux_explore": aux_explore_weight,
            "aux_kill": aux_kill_weight,
            "aux_death": aux_death_weight,
            "aux_spawn": aux_spawn_weight,
            "aux_def_spot": aux_def_spot_weight,
            "aux_tabs_inv": aux_tabs_inv_weight,
            "aux_tabs_ent": aux_tabs_ent_weight,
            "adv_threshold": (thr_atk + thr_def + thr_set) / 3.0,
            "kept_count": kept_atk + kept_def + kept_set,
            "kept_frac": (kept_atk + kept_def + kept_set) / float(N_total),
            "episodes": n_ep,
            "atk_win_rate": atk_wins / ep_denom,
            "def_win_rate": def_wins / ep_denom,
            "vip_kill_rate": vip_kills / ep_denom,
            "forfeit_rate": n_forf_maps / float(M),
            "timeout_rate": timeouts / ep_denom,
            "atk_elim_rate": atk_elims / ep_denom,
            "mean_play_turns": mean_play_turns,
            "explored_frac": mean_explored_frac,
            "kills_per_game": mean_kills,
            "atk_out_frac": mean_atk_out,
            "def_spot_frac": mean_def_spot,
            "atk_tabs_inv": mean_atk_tabs_inv,
            "atk_tabs_ent": mean_atk_tabs_ent,
            "def_tabs_inv": mean_def_tabs_inv,
            "def_tabs_ent": mean_def_tabs_ent,
        }
        return new_params, new_ema, new_opt, metrics, key_out

    @jax.jit(donate_argnums=(0,))
    def train_step(
        state: TrainState,
        sched_step: jax.Array,
        aux_explore_weight: jax.Array = jnp.float32(0.0),
        aux_kill_weight: jax.Array = jnp.float32(0.0),
        aux_death_weight: jax.Array = jnp.float32(0.0),
        aux_spawn_weight: jax.Array = jnp.float32(0.0),
        aux_def_spot_weight: jax.Array = jnp.float32(0.0),
        aux_tabs_inv_weight: jax.Array = jnp.float32(0.0),
        aux_tabs_ent_weight: jax.Array = jnp.float32(0.0),
    ):
        setup_traj, play_traj, last_vp_atk, last_vp_def, key = rollout_fn(
            state.params, state.rng_key
        )
        new_params, new_ema, new_opt, metrics, key = learn_fn(
            state.params,
            state.ema_params,
            state.opt_state,
            setup_traj,
            play_traj,
            last_vp_atk,
            last_vp_def,
            sched_step,
            key,
            aux_explore_weight,
            aux_kill_weight,
            aux_death_weight,
            aux_spawn_weight,
            aux_def_spot_weight,
            aux_tabs_inv_weight,
            aux_tabs_ent_weight,
        )
        new_state = TrainState(
            params=new_params,
            ema_params=new_ema,
            opt_state=new_opt,
            rng_key=key,
            it=state.it + 1,
        )
        return new_state, metrics

    return (
        train_step,
        jax.jit(rollout_fn),
        jax.jit(learn_fn),
        {
            "N": N_total,
            "N_play": N_play,
            "N_setup": N_setup,
            "M": M,
            "K": K_total,
            "K_play_team": k_play_team,
            "K_setup": k_setup,
            "num_mb_play": num_mb_play,
            "num_mb_setup": num_mb_setup,
            "mb_setup": mb_setup,
        },
    )


def save_checkpoint(
    path: str, state: TrainState, decisions: int, cfg: TrainConfig, net_cfg: NetConfig
):
    opt_host = jax.device_get(state.opt_state)
    payload = {
        "params": jax.device_get(state.params),
        "ema_params": jax.device_get(state.ema_params),
        "opt_state": {
            t: {"m": opt_host[t].m, "v": opt_host[t].v, "step": int(opt_host[t].step)}
            for t in ("atk", "def", "setup")
        },
        "it": int(jax.device_get(state.it)),
        "decisions": int(decisions),
        "config": dataclasses.asdict(cfg),
        "net_config": dataclasses.asdict(net_cfg),
        "tri_net": True,
    }
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_checkpoint(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_args(argv=None) -> TrainConfig:
    ap = argparse.ArgumentParser(description="Pure-JAX 3-Network Ataraxos Trainer for 30x30 VIP Grid")
    for f in dataclasses.fields(TrainConfig):
        flag = "--" + f.name.replace("_", "-")
        if isinstance(f.default, bool):
            ap.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    args = ap.parse_args(argv)
    return TrainConfig(**vars(args))


def main(argv=None):
    cfg = parse_args(argv)
    net_cfg = resolve_net_config(cfg)
    os.makedirs(cfg.run, exist_ok=True)

    with open(os.path.join(cfg.run, "config.json"), "w") as f:
        json.dump(
            {**dataclasses.asdict(cfg), "net_config": dataclasses.asdict(net_cfg), "tri_net": True},
            f,
            indent=2,
        )

    key = jax.random.PRNGKey(cfg.seed)
    k_pol, k_run = jax.random.split(key, 2)

    params = init_policy_params(k_pol, net_cfg)
    ema_params = jax.tree.map(jnp.copy, params)
    opt_state = init_adam(params)
    start_it = 0
    start_decisions = 0

    if cfg.resume:
        ck = load_checkpoint(cfg.resume)
        params = jax.device_put(ck["params"])
        ema_params = jax.device_put(ck["ema_params"])
        os_d = ck["opt_state"]
        opt_state = {
            t: AdamState(
                m=jax.device_put(os_d[t]["m"]),
                v=jax.device_put(os_d[t]["v"]),
                step=jnp.int32(os_d[t]["step"]),
            )
            for t in ("atk", "def", "setup")
        }
        start_it = int(ck["it"])
        start_decisions = int(ck["decisions"])
        print(f"Resumed from {cfg.resume} at iter {start_it} ({start_decisions:,} decisions)")

    state = TrainState(
        params=params,
        ema_params=ema_params,
        opt_state=opt_state,
        rng_key=k_run,
        it=jnp.int32(start_it),
    )
    total_decisions = start_decisions

    train_step, _, _, info = make_train_fns(cfg, net_cfg)
    n_atk = count_params(params["atk"])
    n_def = count_params(params["def"])
    n_set = count_params(params["setup"])
    print(
        f"Devices: {jax.devices()} | 3-Net Pure-Spatial U-Net+RoPE: {cfg.size} "
        f"(atk={n_atk / 1e6:.2f}M, def={n_def / 1e6:.2f}M, setup={n_set / 1e6:.2f}M, bf16={net_cfg.use_bf16}) | "
        f"M={info['M']} setups x {cfg.setup_reuse} reuse = {cfg.num_envs} play envs | "
        f"N={info['N']:,} (play={info['N_play']:,} setup={info['N_setup']:,}) -> K={info['K']:,}"
    )

    def _sched_step(it_val: int, dec_val: int) -> jax.Array:
        s = (dec_val / cfg.schedule_decisions) if cfg.schedule_decisions > 0 else float(it_val)
        return jnp.float32(s)

    def _aux_weights(dec_val: int):
        frac = 1.0 if cfg.aux_half_decisions <= 0.0 else 1.0 / (1.0 + dec_val / cfg.aux_half_decisions)
        return (
            jnp.float32(cfg.aux_explore_coef * frac),
            jnp.float32(cfg.aux_kill_coef * frac),
            jnp.float32(cfg.aux_death_coef * frac),
            jnp.float32(cfg.aux_spawn_coef * frac),
            jnp.float32(cfg.aux_def_spot_coef * frac),
            jnp.float32(cfg.aux_tabs_inv_coef * frac),
            jnp.float32(cfg.aux_tabs_ent_coef * frac),
        )

    ema_step_fn = jax.jit(
        lambda e, p: jax.tree.map(
            lambda ei, pi: cfg.ema_decay * ei + (1.0 - cfg.ema_decay) * pi, e, p
        )
    )
    outer_ema = jax.tree.map(jnp.copy, ema_params)

    def _run_outer_iter(cur_state: TrainState, cur_ema: dict, it_val: int, dec_val: int):
        t0 = time.perf_counter()
        target_games = max(0, cfg.games_per_iter)
        chunks = 0
        ep_total = 0.0
        dec_added = 0
        acc_m: dict[str, float] = {}
        ep_weighted_keys = (
            "atk_win_rate",
            "def_win_rate",
            "vip_kill_rate",
            "timeout_rate",
            "atk_elim_rate",
            "mean_play_turns",
            "explored_frac",
            "kills_per_game",
        )
        max_keys = ("ratio_max",)
        sum_keys = ("episodes", "kept_count")

        while True:
            cur_dec = dec_val + dec_added
            aw_exp, aw_kill, aw_death, aw_spwn, aw_spot, aw_tinv, aw_tent = _aux_weights(cur_dec)
            cur_state, metrics = train_step(
                cur_state,
                _sched_step(it_val, cur_dec),
                aw_exp,
                aw_kill,
                aw_death,
                aw_spwn,
                aw_spot,
                aw_tinv,
                aw_tent,
            )
            m = {k: float(v) for k, v in jax.device_get(metrics).items()}
            chunks += 1
            dec_added += info["N"]
            ep_c = m["episodes"]
            ep_total += ep_c
            if chunks == 1:
                acc_m = dict(m)
                for k in ep_weighted_keys:
                    acc_m[k] = m[k] * ep_c
            else:
                for k, v in m.items():
                    if k in sum_keys:
                        acc_m[k] += v
                    elif k in max_keys:
                        acc_m[k] = max(acc_m[k], v)
                    elif k in ep_weighted_keys:
                        acc_m[k] += v * ep_c
                    else:
                        acc_m[k] += v
            if target_games == 0 or ep_total >= target_games:
                break

        dt = time.perf_counter() - t0
        for k in list(acc_m.keys()):
            if k in sum_keys or k in max_keys:
                continue
            elif k in ep_weighted_keys:
                acc_m[k] = acc_m[k] / max(ep_total, 1.0)
            else:
                acc_m[k] = acc_m[k] / float(chunks)
        acc_m["chunks"] = float(chunks)
        cur_ema = ema_step_fn(cur_ema, cur_state.params) if target_games > 0 else cur_state.ema_params
        return cur_state, cur_ema, dec_added, dt, acc_m

    log_path = os.path.join(cfg.run, "log.jsonl")

    def log_row(it_num: int, total_dec: int, dec_delta: int, dt: float, m: dict):
        row = {
            "it": it_num,
            "decisions": total_dec,
            "iter_s": round(dt, 4),
            "env_steps_per_s": round(dec_delta / max(dt, 1e-9), 1),
            "kept_per_s": round(m["kept_count"] / max(dt, 1e-9), 1),
            **{k: round(v, 6) for k, v in m.items()},
        }
        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        if it_num % cfg.log_every == 0:
            print(
                f"it={it_num:5d} | {row['env_steps_per_s']:8,.0f} sps ({dt:.2f}s) | "
                f"loss=({m['loss_atk']:.3f}/{m['loss_def']:.3f}/{m['loss_setup']:.3f}) | "
                f"ev=({m['ev_atk']:.2f}/{m['ev_def']:.2f}/{m['ev_setup']:.2f}) "
                f"kl={m['kl_data']:.4f} ent=({m['ent_atk']:.2f}/{m['ent_def']:.2f}/{m['ent_setup']:.2f}) | "
                f"ep={int(m['episodes']):5d} atk={m['atk_win_rate']:.2f} "
                f"(vip={m['vip_kill_rate']:.2f} forf={m['forfeit_rate']:.2f}) "
                f"to={m['timeout_rate']:.2f} elim={m['atk_elim_rate']:.2f} "
                f"turns={m['mean_play_turns']:.1f} | "
                f"g=({m['grad_norm_atk']:.2f}/{m['grad_norm_def']:.2f}/{m['grad_norm_setup']:.2f})",
                flush=True,
            )

    it_num = start_it
    for i in range(cfg.iters):
        state, outer_ema, dec_delta, dt, metrics_host = _run_outer_iter(
            state, outer_ema, it_num, total_decisions
        )
        it_num += 1
        total_decisions += dec_delta
        if i == 0:
            print(
                f"Compiled + outer iter 1 in {dt:.2f}s "
                f"({int(metrics_host['chunks'])} chunks, {int(metrics_host['episodes']):,} games)",
                flush=True,
            )
        log_row(it_num, total_decisions, dec_delta, dt, metrics_host)

        if cfg.save_every > 0 and it_num % cfg.save_every == 0:
            ckpt_path = os.path.join(cfg.run, f"ckpt{it_num}.pkl")
            save_checkpoint(ckpt_path, state._replace(ema_params=outer_ema), total_decisions, cfg, net_cfg)

    save_checkpoint(
        os.path.join(cfg.run, f"ckpt{it_num}.pkl"), state._replace(ema_params=outer_ema), total_decisions, cfg, net_cfg
    )
    print(f"Done. Final checkpoint saved at iter {it_num}.")


if __name__ == "__main__":
    main()
