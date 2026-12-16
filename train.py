"""High-throughput pure-JAX Ataraxos dual-network self-play trainer for the 30x30 VIP game.

Completely separate Attack and Defense networks, observations, trajectories, and GAE:
- Attack net (`params["atk"]`) trains ONLY on Attack's `AtkObs` trajectory, bootstrapping
  strictly against Attack's own next value estimate (`V_atk(t) -> V_atk(t_next_atk)`).
- Defense net (`params["def"]`) trains ONLY on Defense's `DefObs` trajectory, bootstrapping
  strictly against Defense's own next value estimate (`V_def(t) -> V_def(t_next_def)`).
- Zero cross-team value bootstrapping, zero cross-team sign flips, zero aux-reward bleed.
- Independent AdamW optimizers, top-k advantage filtering, and per-phase setup reservations.

Example (RTX 4090):
    .venv/bin/python train.py --run runs/exp8 --size small --num-envs 1024 --rollout-steps 128 --minibatch 4096

Example (laptop CPU smoke test):
    .venv/bin/python train.py --run runs/smoke --size tiny --num-envs 8 --rollout-steps 32 --minibatch 64 --iters 3
"""

import argparse
import dataclasses
from dataclasses import dataclass
import json
import os
import pickle
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp

from config import (
    ACTION_FIRE,
    DEFAULT_MAX_TURNS,
    GRID_SIZE,
    MAX_ATTACKERS,
    MAX_DEFENDERS,
    N_AGENTS,
    N_ATTACKERS,
    PHASE_PLACE_VIP,
    PHASE_PLAY,
    PHASE_SPAWN_DEF,
    PHASE_WALLS,
    SPAWN_SIZE,
    TEAM_ATTACK,
    TEAM_DEFEND,
    VIP_INDEX,
    WINNER_ATTACK,
    WINNER_DEFEND,
)
from env import EnvState, auto_reset_step, reset as env_reset
from policy import (
    NET_SIZES,
    AtkObs,
    DefObs,
    NetConfig,
    count_params,
    eval_atk_action_single,
    eval_atk_play_single,
    eval_def_action_single,
    eval_def_play_single,
    extract_atk_obs,
    extract_def_obs,
    forward_atk_backbone,
    forward_def_backbone,
    init_policy_params,
    readout_guard_spawn,
    readout_play_value,
    readout_value,
    readout_vip_place,
    readout_wall,
    sample_atk_full,
    sample_atk_play_only,
    sample_def_full,
    sample_def_play_only,
)


@dataclass
class TrainConfig:
    run: str = "runs/default"
    size: str = "base"            # tiny | small | base | large
    bf16: str = "auto"            # auto | true | false
    seed: int = 0

    # Vectorized rollout & batching
    num_envs: int = 2048
    rollout_steps: int = 128      # 2048 * 128 = 262,144 env steps/iter -> 32,768 atk + 32,768 def kept
    minibatch: int = 4096
    max_turns: int = DEFAULT_MAX_TURNS
    min_attackers: int = MAX_ATTACKERS  # per-episode min attackers (<= MAX_ATTACKERS)
    min_defenders: int = MAX_DEFENDERS  # per-episode min defenders (<= MAX_DEFENDERS)

    # Ataraxos PPO + KL + Magnet hyperparameters
    clip_range: float = 0.2
    td_lambda: float = 0.8
    gae_lambda: float = 0.5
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
    per_phase_filter: bool = True

    # Annealed auxiliary shaping rewards (strictly applied to each team's own trajectory)
    aux_explore_coef: float = 0.0   # Attack-only: newly explored grid fraction
    aux_kill_coef: float = 0.0      # Acting team only: enemies killed on its turn
    aux_death_coef: float = 0.0     # Dying team only: penalty per friendly unit killed on opponent's reply
    aux_miss_coef: float = 0.0      # Acting team only: penalty per missed shot
    aux_spawn_coef: float = 0.0     # Attack-only: fraction of living Attackers outside spawn
    aux_def_spot_coef: float = 0.0  # Defense-only: fraction of living Attackers tracked on def_enemy_heat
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
    params: dict        # {"atk": ..., "def": ...}
    ema_params: dict    # {"atk": ..., "def": ...}
    opt_state: dict     # {"atk": AdamState, "def": AdamState}
    env_states: EnvState
    rng_key: jax.Array
    it: jax.Array


class RolloutBatch(NamedTuple):
    atk_obs: AtkObs              # (T, B, ...)
    def_obs: DefObs              # (T, B, ...)
    actions: jax.Array           # (T, B, N_AGENTS) int32
    ref_play_atk: jax.Array      # (T, B, 4, N_ACTIONS) float16
    ref_play_def: jax.Array      # (T, B, 4, N_ACTIONS) float16
    val_prob_atk: jax.Array      # (T, B) float32
    val_prob_def: jax.Array      # (T, B) float32
    active_team: jax.Array       # (T, B) int8
    phase: jax.Array             # (T, B) int8
    done: jax.Array              # (T, B) bool
    winner: jax.Array            # (T, B) int8
    has_dec_atk: jax.Array       # (T, B) bool
    has_dec_def: jax.Array       # (T, B) bool
    final_play_turn: jax.Array   # (T, B) int16
    sealed_forfeit: jax.Array    # (T, B) bool
    atk_exp_delta: jax.Array     # (T, B) float32
    atk_kill_delta: jax.Array    # (T, B) float32
    def_kill_delta: jax.Array    # (T, B) float32
    atk_miss_delta: jax.Array    # (T, B) float32
    def_miss_delta: jax.Array    # (T, B) float32
    atk_out_frac: jax.Array      # (T, B) float32
    def_spot_frac: jax.Array     # (T, B) float32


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


def _init_single_adam(team_params: dict) -> AdamState:
    return AdamState(
        m=jax.tree.map(jnp.zeros_like, team_params),
        v=jax.tree.map(jnp.zeros_like, team_params),
        step=jnp.int32(0),
    )


def init_adam(params: dict) -> dict:
    """Initialize independent AdamW states for Attack and Defense networks."""
    return {
        "atk": _init_single_adam(params["atk"]),
        "def": _init_single_adam(params["def"]),
    }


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
    """Strictly same-team TD(td_lambda) win-prob targets and GAE(gae_lambda) advantages.

    Skips opponent turns cleanly without cross-team value bootstrapping or sign flips:
    - Each decision of `target_team` bootstraps directly from `target_team`'s OWN next
      value estimate `V_team(t_next_mine)`, OR from `term_p` if either team terminated
      the episode before `target_team` acted again.
    - `opp_aux_r_seq` (e.g. death penalty when an opponent kills our unit on their reply)
      is accumulated across intervening opponent turns and attributed directly to
      `target_team`'s preceding decision.
    - At chunk end, bootstraps from `last_val_prob = V_team(obs_team(final_st))`.
    """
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

        # If step t ended the episode (by either team), any decision at or before t sees term_p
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


def _terminal_scores(
    winner: jax.Array,
    final_play_turn: jax.Array,
    sealed_forfeit: jax.Array,
    max_turns: int,
    timer_bonus: float,
):
    """Return (atk_term_p, def_term_p) in [0, 1] with atk_term_p + def_term_p == 1."""
    if timer_bonus > 0.0:
        inv_max_t = 1.0 / float(max(1, max_turns))
        surv_frac = jnp.clip(final_play_turn.astype(jnp.float32) * inv_max_t, 0.0, 1.0)
        is_vip_kill = (winner == WINNER_ATTACK) & (~sealed_forfeit)
        atk_term = jnp.where(
            is_vip_kill,
            1.0 - timer_bonus * surv_frac,
            (winner == WINNER_ATTACK).astype(jnp.float32),
        )
    else:
        atk_term = (winner == WINNER_ATTACK).astype(jnp.float32)
    return atk_term, 1.0 - atk_term


def make_train_fns(cfg: TrainConfig, net_cfg: NetConfig):
    """Build JIT-compiled rollout, learner, and fused full-iteration functions."""
    B = cfg.num_envs
    T = cfg.rollout_steps
    N = B * T
    raw_k = max(cfg.minibatch, int(round(N * (1.0 - cfg.adv_filt_rate))))
    # Split total kept budget evenly between Attack and Defense learners
    k_team = max(cfg.minibatch, ((raw_k // 2) // cfg.minibatch) * cfg.minibatch)
    k_team = min(k_team, (N // cfg.minibatch) * cfg.minibatch)
    num_mb_team = k_team // cfg.minibatch
    if num_mb_team < 1:
        raise ValueError(f"minibatch ({cfg.minibatch}) must be <= num_envs * rollout_steps ({N})")
    K_total = 2 * k_team

    def rollout_fn(params: dict, env_states: EnvState, key: jax.Array):
        atk_p = params["atk"]
        def_p = params["def"]

        def step_fn(carry, _):
            st, k = carry
            k, k_atk, k_def, k_rst = jax.random.split(k, 4)

            atk_obs_t = jax.vmap(extract_atk_obs)(st)
            def_obs_t = jax.vmap(extract_def_obs)(st)

            is_atk = st.active_team == TEAM_ATTACK
            is_def = ~is_atk
            any_atk = jnp.any(is_atk)
            any_def = jnp.any(is_def)

            def _run_atk_step(args):
                ob, k_a = args
                sp, ent, val = forward_atk_backbone(atk_p, ob, net_cfg)
                pl, vl = readout_play_value(atk_p, ent, val, net_cfg)
                a_keys = jax.random.split(k_a, B)
                has_setup = jnp.any(is_atk & (ob.phase == PHASE_PLACE_VIP))
                acts, hdec = jax.lax.cond(
                    has_setup,
                    lambda x: jax.vmap(sample_atk_full)(
                        x[1], readout_vip_place(atk_p, x[0], net_cfg), x[2], x[3]
                    ),
                    lambda x: jax.vmap(sample_atk_play_only)(x[1], x[2], x[3]),
                    (sp, pl, ob, a_keys),
                )
                return pl, vl, acts, hdec

            def _skip_atk_step(_):
                return (
                    jnp.zeros((B, N_ATTACKERS, 13), dtype=jnp.float32),
                    jnp.zeros((B,), dtype=jnp.float32),
                    jnp.zeros((B, N_AGENTS), dtype=jnp.int32),
                    jnp.zeros((B,), dtype=jnp.bool_),
                )

            def _run_def_step(args):
                ob, k_d = args
                sp, ent, val = forward_def_backbone(def_p, ob, net_cfg)
                pl, vl = readout_play_value(def_p, ent, val, net_cfg)
                d_keys = jax.random.split(k_d, B)
                has_setup = jnp.any(
                    is_def & ((ob.phase == PHASE_WALLS) | (ob.phase == PHASE_SPAWN_DEF))
                )
                acts, hdec = jax.lax.cond(
                    has_setup,
                    lambda x: jax.vmap(sample_def_full)(
                        x[1],
                        readout_wall(def_p, x[0], net_cfg),
                        readout_guard_spawn(def_p, x[0], net_cfg),
                        x[2],
                        x[3],
                    ),
                    lambda x: jax.vmap(sample_def_play_only)(x[1], x[2], x[3]),
                    (sp, pl, ob, d_keys),
                )
                return pl, vl, acts, hdec

            def _skip_def_step(_):
                return (
                    jnp.zeros((B, N_ATTACKERS, 13), dtype=jnp.float32),
                    jnp.zeros((B,), dtype=jnp.float32),
                    jnp.zeros((B, N_AGENTS), dtype=jnp.int32),
                    jnp.zeros((B,), dtype=jnp.bool_),
                )

            atk_play_l, atk_val_logit, atk_actions, atk_has_dec = jax.lax.cond(
                any_atk, _run_atk_step, _skip_atk_step, (atk_obs_t, k_atk)
            )
            def_play_l, def_val_logit, def_actions, def_has_dec = jax.lax.cond(
                any_def, _run_def_step, _skip_def_step, (def_obs_t, k_def)
            )

            actions = jnp.where(is_atk[:, None], atk_actions, def_actions)
            has_dec_atk = is_atk & atk_has_dec
            has_dec_def = is_def & def_has_dec

            # Count shots fired by active team on PHASE_PLAY
            in_play = st.phase == PHASE_PLAY
            atk_fired = (
                (in_play & is_atk)[:, None]
                & atk_obs_t.ally_alive
                & (atk_obs_t.ally_stun == 0)
                & (atk_obs_t.ally_cd == 0)
                & (actions[:, :N_ATTACKERS] == ACTION_FIRE)
            )
            def_is_vip = jnp.arange(N_ATTACKERS)[None, :] == (VIP_INDEX - N_ATTACKERS)
            def_fired = (
                (in_play & is_def)[:, None]
                & def_obs_t.ally_alive
                & (def_obs_t.ally_stun == 0)
                & (def_obs_t.ally_cd == 0)
                & (~def_is_vip)
                & (actions[:, N_ATTACKERS:] == ACTION_FIRE)
            )
            n_shots_atk = jnp.sum(atk_fired, axis=-1).astype(jnp.float32)
            n_shots_def = jnp.sum(def_fired, axis=-1).astype(jnp.float32)

            prev_exp = jnp.sum(st.atk_explored, axis=(-2, -1)).astype(jnp.float32)
            prev_atk_alive = jnp.sum(st.alive[:, :N_ATTACKERS], axis=-1).astype(jnp.float32)
            prev_def_alive = jnp.sum(st.alive[:, N_ATTACKERS:], axis=-1).astype(jnp.float32)

            rst_keys = jax.random.split(k_rst, B)
            nxt_st, done, winner, final_pt, forfeit = jax.vmap(
                auto_reset_step, in_axes=(0, 0, 0, None, None, None, None, None, None)
            )(
                st,
                actions,
                rst_keys,
                cfg.max_turns,
                None,
                cfg.min_attackers,
                MAX_ATTACKERS,
                cfg.min_defenders,
                MAX_DEFENDERS,
            )

            new_exp = jnp.sum(nxt_st.atk_explored, axis=(-2, -1)).astype(jnp.float32)
            new_atk_alive = jnp.sum(nxt_st.alive[:, :N_ATTACKERS], axis=-1).astype(jnp.float32)
            new_def_alive = jnp.sum(nxt_st.alive[:, N_ATTACKERS:], axis=-1).astype(jnp.float32)

            is_play_live = (~done) & in_play
            is_atk_play = is_play_live & is_atk
            is_def_play = is_play_live & is_def

            atk_exp_delta = jnp.where(
                is_atk_play,
                jnp.maximum(0.0, new_exp - prev_exp) / float(GRID_SIZE * GRID_SIZE),
                0.0,
            )
            atk_kill_delta = jnp.where(
                is_atk_play, jnp.maximum(0.0, prev_def_alive - new_def_alive), 0.0
            )
            def_kill_delta = jnp.where(
                is_def_play, jnp.maximum(0.0, prev_atk_alive - new_atk_alive), 0.0
            )
            atk_term_kill = (done & in_play & is_atk & (winner == WINNER_ATTACK)).astype(jnp.float32)
            def_term_kill = (done & in_play & is_def & (winner == WINNER_DEFEND)).astype(jnp.float32)
            atk_miss_delta = jnp.where(
                in_play & is_atk,
                jnp.maximum(0.0, n_shots_atk - jnp.maximum(atk_kill_delta, atk_term_kill)),
                0.0,
            )
            def_miss_delta = jnp.where(
                in_play & is_def,
                jnp.maximum(0.0, n_shots_def - jnp.maximum(def_kill_delta, def_term_kill)),
                0.0,
            )

            atk_pos_nxt = nxt_st.pos[:, :N_ATTACKERS, :]
            atk_alive_nxt = nxt_st.alive[:, :N_ATTACKERS]
            atk_outside = (atk_pos_nxt[:, :, 0] >= SPAWN_SIZE) | (atk_pos_nxt[:, :, 1] >= SPAWN_SIZE)
            n_atk_out = jnp.sum(atk_alive_nxt & atk_outside, axis=-1).astype(jnp.float32)
            atk_out_frac = jnp.where(
                is_atk_play, n_atk_out / jnp.maximum(new_atk_alive, 1.0), 0.0
            )
            # Fraction of living Attackers accurately tracked on their own channel of Defense's enemy heatmap
            batch_idx = jnp.arange(B)[:, None]
            atk_idx = jnp.arange(MAX_ATTACKERS)[None, :]
            atk_heat_at_pos = jnp.max(
                nxt_st.def_enemy_heat[
                    batch_idx, atk_idx, :, atk_pos_nxt[:, :, 0], atk_pos_nxt[:, :, 1]
                ],
                axis=-1,
            )
            def_spot_sum = jnp.sum(atk_alive_nxt.astype(jnp.float32) * atk_heat_at_pos, axis=-1)
            def_spot_frac = jnp.where(
                is_def_play, def_spot_sum / jnp.maximum(new_atk_alive, 1.0), 0.0
            )

            trans = RolloutBatch(
                atk_obs=atk_obs_t,
                def_obs=def_obs_t,
                actions=actions,
                ref_play_atk=atk_play_l.astype(jnp.float16),
                ref_play_def=def_play_l.astype(jnp.float16),
                val_prob_atk=jax.nn.sigmoid(atk_val_logit),
                val_prob_def=jax.nn.sigmoid(def_val_logit),
                active_team=st.active_team.astype(jnp.int8),
                phase=st.phase.astype(jnp.int8),
                done=done,
                winner=winner.astype(jnp.int8),
                has_dec_atk=has_dec_atk,
                has_dec_def=has_dec_def,
                final_play_turn=final_pt.astype(jnp.int16),
                sealed_forfeit=forfeit,
                atk_exp_delta=atk_exp_delta,
                atk_kill_delta=atk_kill_delta,
                def_kill_delta=def_kill_delta,
                atk_miss_delta=atk_miss_delta,
                def_miss_delta=def_miss_delta,
                atk_out_frac=atk_out_frac,
                def_spot_frac=def_spot_frac,
            )
            return (nxt_st, k), trans

        (final_st, key_out), traj = jax.lax.scan(step_fn, (env_states, key), None, length=T)

        # Separate information-hygienic bootstrap values for each team at chunk end
        last_atk_obs = jax.vmap(extract_atk_obs)(final_st)
        _, _, last_atk_v = forward_atk_backbone(atk_p, last_atk_obs, net_cfg)
        last_vp_atk = jax.nn.sigmoid(readout_value(atk_p, last_atk_v, net_cfg))

        last_def_obs = jax.vmap(extract_def_obs)(final_st)
        _, _, last_def_v = forward_def_backbone(def_p, last_def_obs, net_cfg)
        last_vp_def = jax.nn.sigmoid(readout_value(def_p, last_def_v, net_cfg))

        return final_st, traj, last_vp_atk, last_vp_def, key_out

    def _filter_and_pack(
        obs_tree,
        actions: jax.Array,
        ref_play: jax.Array,
        ret_p: jax.Array,
        adv: jax.Array,
        phase: jax.Array,
        has_dec: jax.Array,
        key: jax.Array,
        max_setup_keep: int,
    ):
        """Top-k advantage filter + phase-grouped minibatch packing for one team."""
        ret_flat = ret_p.reshape(N)
        adv_flat = adv.reshape(N)
        has_dec_flat = has_dec.reshape(N)
        phase_flat = phase.reshape(N)
        abs_adv = jnp.abs(adv_flat)

        if cfg.per_phase_filter and num_mb_team >= 2 and max_setup_keep > 0:
            k_setup = min(max_setup_keep, k_team - cfg.minibatch)
            k_play = k_team - k_setup
            is_play_f = phase_flat == PHASE_PLAY
            play_score = jnp.where(has_dec_flat & is_play_f, abs_adv, -1.0)
            setup_score = jnp.where(has_dec_flat & (~is_play_f), abs_adv, -1.0)
            play_vals, play_idx = jax.lax.top_k(play_score, k_play)
            setup_vals, setup_idx = jax.lax.top_k(setup_score, k_setup)
            top_idx = jnp.concatenate([play_idx, setup_idx], axis=0)
            adv_threshold = jnp.maximum(jnp.min(play_vals), cfg.adv_filt_thresh)
            play_keep = (play_vals >= cfg.adv_filt_thresh) & has_dec_flat[play_idx] & is_play_f[play_idx]
            setup_keep = (setup_vals >= 0.0) & has_dec_flat[setup_idx] & (~is_play_f[setup_idx])
            keep_mask = jnp.concatenate([play_keep, setup_keep], axis=0).astype(jnp.float32)
        else:
            score = jnp.where(has_dec_flat, abs_adv, -1.0)
            top_vals, top_idx = jax.lax.top_k(score, k_team)
            adv_threshold = jnp.maximum(jnp.min(top_vals), cfg.adv_filt_thresh)
            keep_mask = ((top_vals >= cfg.adv_filt_thresh) & has_dec_flat[top_idx]).astype(jnp.float32)

        kept_obs = jax.tree.map(lambda a: a.reshape((N,) + a.shape[2:])[top_idx], obs_tree)
        kept_actions = actions.reshape(N, N_AGENTS)[top_idx]
        kept_ref_play = ref_play.reshape((N,) + ref_play.shape[2:])[top_idx]
        kept_ret_p = ret_flat[top_idx]
        kept_adv = adv_flat[top_idx]
        kept_phase = phase_flat[top_idx]

        k_shuf, k_mb = jax.random.split(key, 2)
        perm0 = jax.random.permutation(k_shuf, k_team)
        shuf_phase = kept_phase[perm0]
        phase_bucket = jnp.where(
            shuf_phase == PHASE_PLAY,
            jnp.int8(0),
            jnp.where(shuf_phase == PHASE_WALLS, jnp.int8(1), jnp.int8(2)),
        )
        perm = perm0[jnp.argsort(phase_bucket, stable=True)]
        mb_perm = jax.random.permutation(k_mb, num_mb_team)

        def _pack_mb(arr):
            return arr[perm].reshape((num_mb_team, cfg.minibatch) + arr.shape[1:])[mb_perm]

        return (
            jax.tree.map(_pack_mb, kept_obs),
            _pack_mb(kept_actions),
            _pack_mb(kept_ref_play),
            _pack_mb(kept_ret_p),
            _pack_mb(kept_adv),
            _pack_mb(keep_mask),
            _pack_mb(kept_phase),
            adv_threshold,
            jnp.sum(keep_mask),
        )

    def _masked_ev(ret_p: jax.Array, val_p: jax.Array, mask_b: jax.Array) -> jax.Array:
        m = mask_b.reshape(N).astype(jnp.float32)
        r = ret_p.reshape(N)
        v = val_p.reshape(N)
        denom = jnp.maximum(jnp.sum(m), 1.0)
        r_mean = jnp.sum(m * r) / denom
        var_r = jnp.sum(m * (r - r_mean) ** 2) / denom
        err = r - v
        err_mean = jnp.sum(m * err) / denom
        var_err = jnp.sum(m * (err - err_mean) ** 2) / denom
        return jnp.where(var_r > 1e-8, 1.0 - var_err / var_r, 0.0)

    def _make_finalize_loss(r_p, adv_b, m_b, ph_b, temperature):
        def _finalize(val_logit, logp, old_lp, kl_d, kl_m, ent):
            ratio = jnp.exp(jnp.clip(logp - old_lp, -20.0, 20.0))
            clipped = jnp.clip(ratio, 1.0 - cfg.clip_range, 1.0 + cfg.clip_range)
            pol_loss_i = -jnp.minimum(adv_b * ratio, adv_b * clipped)
            val_loss_i = jax.nn.softplus(val_logit) - r_p * val_logit

            denom = jnp.maximum(jnp.sum(m_b), 1.0)
            pol_loss = jnp.sum(m_b * pol_loss_i) / denom
            val_loss = jnp.sum(m_b * val_loss_i) / denom
            kl_data_m = jnp.sum(m_b * kl_d) / denom
            kl_mag_m = jnp.sum(m_b * kl_m) / denom
            ent_m = jnp.sum(m_b * ent) / denom

            total = (
                cfg.policy_coef * pol_loss
                + cfg.vf_coef * val_loss
                + cfg.kl_coef * kl_data_m
                + temperature * kl_mag_m
            )
            clip_frac = jnp.sum(
                m_b * (jnp.abs(ratio - 1.0) > cfg.clip_range).astype(jnp.float32)
            ) / denom
            aux = {
                "loss": total,
                "policy_loss": pol_loss,
                "value_loss": val_loss,
                "kl_data": kl_data_m,
                "kl_magnet": kl_mag_m,
                "entropy": ent_m,
                "clip_frac": clip_frac,
                "ratio_mean": jnp.sum(m_b * ratio) / denom,
                "ratio_max": jnp.max(jnp.where(m_b > 0.5, ratio, 0.0)),
            }
            return total, aux

        return _finalize

    def learn_fn(
        params: dict,
        ema_params: dict,
        opt_state: dict,
        traj: RolloutBatch,
        last_vp_atk: jax.Array,
        last_vp_def: jax.Array,
        sched_step: jax.Array,
        key: jax.Array,
        aux_explore_weight: jax.Array = jnp.float32(0.0),
        aux_kill_weight: jax.Array = jnp.float32(0.0),
        aux_death_weight: jax.Array = jnp.float32(0.0),
        aux_miss_weight: jax.Array = jnp.float32(0.0),
        aux_spawn_weight: jax.Array = jnp.float32(0.0),
        aux_def_spot_weight: jax.Array = jnp.float32(0.0),
    ):
        atk_term_p, def_term_p = _terminal_scores(
            traj.winner, traj.final_play_turn, traj.sealed_forfeit, cfg.max_turns, cfg.timer_bonus
        )

        # Strictly team-local auxiliary rewards (zero cross-team bleed)
        inv_team_turns = 2.0 / float(max(1, cfg.max_turns))
        atk_own_aux_r = (
            aux_explore_weight * traj.atk_exp_delta
            + aux_kill_weight * traj.atk_kill_delta
            - aux_miss_weight * traj.atk_miss_delta
            + aux_spawn_weight * traj.atk_out_frac * inv_team_turns
        )
        atk_opp_aux_r = -aux_death_weight * traj.def_kill_delta

        def_own_aux_r = (
            aux_kill_weight * traj.def_kill_delta
            - aux_miss_weight * traj.def_miss_delta
            + aux_def_spot_weight * traj.def_spot_frac * inv_team_turns
        )
        def_opp_aux_r = -aux_death_weight * traj.atk_kill_delta

        is_atk_seq = traj.active_team == TEAM_ATTACK
        is_def_seq = traj.active_team == TEAM_DEFEND

        # Strictly same-team GAE & TD(lambda) returns
        ret_p_atk, adv_atk = compute_team_gae_and_returns(
            traj.val_prob_atk,
            last_vp_atk,
            is_atk_seq,
            traj.done,
            atk_term_p,
            atk_own_aux_r,
            atk_opp_aux_r,
            cfg.td_lambda,
            cfg.gae_lambda,
        )
        ret_p_def, adv_def = compute_team_gae_and_returns(
            traj.val_prob_def,
            last_vp_def,
            is_def_seq,
            traj.done,
            def_term_p,
            def_own_aux_r,
            def_opp_aux_r,
            cfg.td_lambda,
            cfg.gae_lambda,
        )

        ev_atk = _masked_ev(ret_p_atk, traj.val_prob_atk, traj.has_dec_atk)
        ev_def = _masked_ev(ret_p_def, traj.val_prob_def, traj.has_dec_def)

        k_atk_p, k_def_p, key_out = jax.random.split(key, 3)

        # Attack only has 1 setup turn per game (PHASE_PLACE_VIP), so reserve at most minibatch//4
        # (avoiding 80%+ padded zeros), while Defense has 48 setup turns/game (full minibatch).
        atk_setup_cap = max(1, cfg.minibatch // 4)
        def_setup_cap = cfg.minibatch

        (
            mb_atk_obs,
            mb_atk_act,
            mb_atk_ref,
            mb_atk_ret,
            mb_atk_adv,
            mb_atk_mask,
            mb_atk_ph,
            adv_thresh_atk,
            kept_atk,
        ) = _filter_and_pack(
            traj.atk_obs,
            traj.actions,
            traj.ref_play_atk,
            ret_p_atk,
            adv_atk,
            traj.phase,
            traj.has_dec_atk,
            k_atk_p,
            atk_setup_cap,
        )
        (
            mb_def_obs,
            mb_def_act,
            mb_def_ref,
            mb_def_ret,
            mb_def_adv,
            mb_def_mask,
            mb_def_ph,
            adv_thresh_def,
            kept_def,
        ) = _filter_and_pack(
            traj.def_obs,
            traj.actions,
            traj.ref_play_def,
            ret_p_def,
            adv_def,
            traj.phase,
            traj.has_dec_def,
            k_def_p,
            def_setup_cap,
        )

        lr = power_schedule(cfg.lr_coef, sched_step, cfg.lr_decay, cfg.lr_ceil, cfg.lr_floor)
        temperature = power_schedule(
            cfg.temperature_coef,
            sched_step,
            cfg.temperature_decay,
            cfg.temperature_ceil,
            cfg.temperature_floor,
        )

        # --- 1. Independent Attack learner ---
        atk_data_p = params["atk"]

        def atk_mb_step(carry, batch):
            p, opt = carry
            o, a, ref_pl_f16, r_p, adv_b, m_b, ph_b = batch
            ref_play_cached = ref_pl_f16.astype(jnp.float32)
            finalize = _make_finalize_loss(r_p, adv_b, m_b, ph_b, temperature)

            def _grad_play_only(cur_p):
                def loss_fn(cp):
                    _, ent_out, val_out = forward_atk_backbone(cp, o, net_cfg)
                    play_l, val_logit = readout_play_value(cp, ent_out, val_out, net_cfg)
                    logp, old_lp, kl_d, kl_m, ent = jax.vmap(
                        eval_atk_play_single, in_axes=(0, 0, 0, 0, None)
                    )(play_l, ref_play_cached, o, a, cfg.magnet)
                    return finalize(val_logit, logp, old_lp, kl_d, kl_m, ent)

                return jax.value_and_grad(loss_fn, has_aux=True)(cur_p)

            def _grad_setup(cur_p):
                ref_spat, _, _ = jax.lax.stop_gradient(forward_atk_backbone(atk_data_p, o, net_cfg))
                ref_vip = jax.lax.stop_gradient(readout_vip_place(atk_data_p, ref_spat, net_cfg))

                def loss_fn(cp):
                    spat_out, ent_out, val_out = forward_atk_backbone(cp, o, net_cfg)
                    play_l, val_logit = readout_play_value(cp, ent_out, val_out, net_cfg)
                    vip_r = readout_vip_place(cp, spat_out, net_cfg)
                    logp, old_lp, kl_d, kl_m, ent = jax.vmap(
                        eval_atk_action_single, in_axes=(0, 0, 0, 0, 0, 0, None)
                    )(play_l, vip_r, ref_play_cached, ref_vip, o, a, cfg.magnet)
                    return finalize(val_logit, logp, old_lp, kl_d, kl_m, ent)

                return jax.value_and_grad(loss_fn, has_aux=True)(cur_p)

            has_setup = jnp.any(ph_b == PHASE_PLACE_VIP)
            (_, aux), grads = jax.lax.cond(has_setup, _grad_setup, _grad_play_only, p)
            new_p, new_opt, g_norm = adamw_step(
                p, grads, opt, lr, cfg.max_grad_norm, cfg.weight_decay
            )
            aux["grad_norm"] = g_norm
            return (new_p, new_opt), aux

        (new_atk_p, new_atk_opt), atk_mb_m = jax.lax.scan(
            atk_mb_step,
            (params["atk"], opt_state["atk"]),
            (mb_atk_obs, mb_atk_act, mb_atk_ref, mb_atk_ret, mb_atk_adv, mb_atk_mask, mb_atk_ph),
        )

        # --- 2. Independent Defense learner ---
        def_data_p = params["def"]

        def def_mb_step(carry, batch):
            p, opt = carry
            o, a, ref_pl_f16, r_p, adv_b, m_b, ph_b = batch
            ref_play_cached = ref_pl_f16.astype(jnp.float32)
            finalize = _make_finalize_loss(r_p, adv_b, m_b, ph_b, temperature)

            def _grad_play_only(cur_p):
                def loss_fn(cp):
                    _, ent_out, val_out = forward_def_backbone(cp, o, net_cfg)
                    play_l, val_logit = readout_play_value(cp, ent_out, val_out, net_cfg)
                    logp, old_lp, kl_d, kl_m, ent = jax.vmap(
                        eval_def_play_single, in_axes=(0, 0, 0, 0, None)
                    )(play_l, ref_play_cached, o, a, cfg.magnet)
                    return finalize(val_logit, logp, old_lp, kl_d, kl_m, ent)

                return jax.value_and_grad(loss_fn, has_aux=True)(cur_p)

            def _grad_setup(cur_p):
                ref_spat, _, _ = jax.lax.stop_gradient(forward_def_backbone(def_data_p, o, net_cfg))
                ref_wall = jax.lax.stop_gradient(readout_wall(def_data_p, ref_spat, net_cfg))
                ref_spwn = jax.lax.stop_gradient(readout_guard_spawn(def_data_p, ref_spat, net_cfg))

                def loss_fn(cp):
                    spat_out, ent_out, val_out = forward_def_backbone(cp, o, net_cfg)
                    play_l, val_logit = readout_play_value(cp, ent_out, val_out, net_cfg)
                    wall_r = readout_wall(cp, spat_out, net_cfg)
                    spwn_r = readout_guard_spawn(cp, spat_out, net_cfg)
                    logp, old_lp, kl_d, kl_m, ent = jax.vmap(
                        eval_def_action_single, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None)
                    )(play_l, wall_r, spwn_r, ref_play_cached, ref_wall, ref_spwn, o, a, cfg.magnet)
                    return finalize(val_logit, logp, old_lp, kl_d, kl_m, ent)

                return jax.value_and_grad(loss_fn, has_aux=True)(cur_p)

            has_setup = jnp.any(ph_b != PHASE_PLAY)
            (_, aux), grads = jax.lax.cond(has_setup, _grad_setup, _grad_play_only, p)
            new_p, new_opt, g_norm = adamw_step(
                p, grads, opt, lr, cfg.max_grad_norm, cfg.weight_decay
            )
            aux["grad_norm"] = g_norm
            return (new_p, new_opt), aux

        (new_def_p, new_def_opt), def_mb_m = jax.lax.scan(
            def_mb_step,
            (params["def"], opt_state["def"]),
            (mb_def_obs, mb_def_act, mb_def_ref, mb_def_ret, mb_def_adv, mb_def_mask, mb_def_ph),
        )

        new_params = {"atk": new_atk_p, "def": new_def_p}
        new_opt = {"atk": new_atk_opt, "def": new_def_opt}
        new_ema = jax.tree.map(
            lambda e, p: cfg.ema_decay * e + (1.0 - cfg.ema_decay) * p,
            ema_params,
            new_params,
        )

        # Rollout episode stats
        done_f = traj.done.astype(jnp.float32)
        n_ep = jnp.sum(done_f)
        ep_denom = jnp.maximum(n_ep, 1.0)
        is_atk_win = traj.winner == WINNER_ATTACK
        is_def_win = traj.winner == WINNER_DEFEND
        is_forfeit = traj.sealed_forfeit
        is_vip_kill = is_atk_win & (~is_forfeit)
        is_timeout = is_def_win & (traj.final_play_turn >= cfg.max_turns)
        is_atk_elim = is_def_win & (traj.final_play_turn < cfg.max_turns)

        atk_wins = jnp.sum(done_f * is_atk_win.astype(jnp.float32))
        def_wins = jnp.sum(done_f * is_def_win.astype(jnp.float32))
        forfeits = jnp.sum(done_f * is_forfeit.astype(jnp.float32))
        vip_kills = jnp.sum(done_f * is_vip_kill.astype(jnp.float32))
        timeouts = jnp.sum(done_f * is_timeout.astype(jnp.float32))
        atk_elims = jnp.sum(done_f * is_atk_elim.astype(jnp.float32))
        mean_play_turns = jnp.sum(done_f * traj.final_play_turn.astype(jnp.float32)) / ep_denom
        mean_explored_frac = jnp.sum(traj.atk_exp_delta) / ep_denom
        mean_kills = jnp.sum(traj.atk_kill_delta + traj.def_kill_delta) / ep_denom
        mean_misses = jnp.sum(traj.atk_miss_delta + traj.def_miss_delta) / ep_denom
        atk_play_mask = ((~traj.done) & (traj.phase == PHASE_PLAY) & is_atk_seq).astype(jnp.float32)
        def_play_mask = ((~traj.done) & (traj.phase == PHASE_PLAY) & is_def_seq).astype(jnp.float32)
        mean_atk_out = jnp.sum(traj.atk_out_frac) / jnp.maximum(jnp.sum(atk_play_mask), 1.0)
        mean_def_spot = jnp.sum(traj.def_spot_frac) / jnp.maximum(jnp.sum(def_play_mask), 1.0)

        atk_m = {k: (jnp.max(v) if k == "ratio_max" else jnp.mean(v)) for k, v in atk_mb_m.items()}
        def_m = {k: (jnp.max(v) if k == "ratio_max" else jnp.mean(v)) for k, v in def_mb_m.items()}

        metrics = {
            "loss": 0.5 * (atk_m["loss"] + def_m["loss"]),
            "policy_loss": 0.5 * (atk_m["policy_loss"] + def_m["policy_loss"]),
            "value_loss": 0.5 * (atk_m["value_loss"] + def_m["value_loss"]),
            "kl_data": 0.5 * (atk_m["kl_data"] + def_m["kl_data"]),
            "kl_magnet": 0.5 * (atk_m["kl_magnet"] + def_m["kl_magnet"]),
            "entropy": 0.5 * (atk_m["entropy"] + def_m["entropy"]),
            "clip_frac": 0.5 * (atk_m["clip_frac"] + def_m["clip_frac"]),
            "ratio_mean": 0.5 * (atk_m["ratio_mean"] + def_m["ratio_mean"]),
            "ratio_max": jnp.maximum(atk_m["ratio_max"], def_m["ratio_max"]),
            "grad_norm": 0.5 * (atk_m["grad_norm"] + def_m["grad_norm"]),
            "value_ev": 0.5 * (ev_atk + ev_def),
            # Per-team diagnostics
            "loss_atk": atk_m["loss"],
            "loss_def": def_m["loss"],
            "v_loss_atk": atk_m["value_loss"],
            "v_loss_def": def_m["value_loss"],
            "ent_atk": atk_m["entropy"],
            "ent_def": def_m["entropy"],
            "ev_atk": ev_atk,
            "ev_def": ev_def,
            "grad_norm_atk": atk_m["grad_norm"],
            "grad_norm_def": def_m["grad_norm"],
            # Schedules & episode stats
            "lr": lr,
            "temperature": temperature,
            "aux_explore": aux_explore_weight,
            "aux_kill": aux_kill_weight,
            "aux_death": aux_death_weight,
            "aux_miss": aux_miss_weight,
            "aux_spawn": aux_spawn_weight,
            "aux_def_spot": aux_def_spot_weight,
            "adv_threshold": 0.5 * (adv_thresh_atk + adv_thresh_def),
            "kept_count": kept_atk + kept_def,
            "kept_frac": (kept_atk + kept_def) / float(N),
            "episodes": n_ep,
            "atk_win_rate": atk_wins / ep_denom,
            "def_win_rate": def_wins / ep_denom,
            "vip_kill_rate": vip_kills / ep_denom,
            "forfeit_rate": forfeits / ep_denom,
            "timeout_rate": timeouts / ep_denom,
            "atk_elim_rate": atk_elims / ep_denom,
            "mean_play_turns": mean_play_turns,
            "explored_frac": mean_explored_frac,
            "kills_per_game": mean_kills,
            "misses_per_game": mean_misses,
            "atk_out_frac": mean_atk_out,
            "def_spot_frac": mean_def_spot,
        }
        return new_params, new_ema, new_opt, metrics, key_out

    @jax.jit(donate_argnums=(0,))
    def train_step(
        state: TrainState,
        sched_step: jax.Array,
        aux_explore_weight: jax.Array = jnp.float32(0.0),
        aux_kill_weight: jax.Array = jnp.float32(0.0),
        aux_death_weight: jax.Array = jnp.float32(0.0),
        aux_miss_weight: jax.Array = jnp.float32(0.0),
        aux_spawn_weight: jax.Array = jnp.float32(0.0),
        aux_def_spot_weight: jax.Array = jnp.float32(0.0),
    ):
        final_st, traj, last_vp_atk, last_vp_def, key = rollout_fn(
            state.params, state.env_states, state.rng_key
        )
        new_params, new_ema, new_opt, metrics, key = learn_fn(
            state.params,
            state.ema_params,
            state.opt_state,
            traj,
            last_vp_atk,
            last_vp_def,
            sched_step,
            key,
            aux_explore_weight,
            aux_kill_weight,
            aux_death_weight,
            aux_miss_weight,
            aux_spawn_weight,
            aux_def_spot_weight,
        )
        new_state = TrainState(
            params=new_params,
            ema_params=new_ema,
            opt_state=new_opt,
            env_states=final_st,
            rng_key=key,
            it=state.it + 1,
        )
        return new_state, metrics

    return (
        train_step,
        jax.jit(rollout_fn),
        jax.jit(learn_fn),
        {"N": N, "K": K_total, "K_team": k_team, "num_mb": 2 * num_mb_team, "num_mb_team": num_mb_team},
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
            for t in ("atk", "def")
        },
        "it": int(jax.device_get(state.it)),
        "decisions": int(decisions),
        "config": dataclasses.asdict(cfg),
        "net_config": dataclasses.asdict(net_cfg),
        "dual_net": True,
    }
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_checkpoint(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_args(argv=None) -> TrainConfig:
    ap = argparse.ArgumentParser(description="Pure-JAX Dual-Network Ataraxos Trainer for 30x30 VIP Grid")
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
            {**dataclasses.asdict(cfg), "net_config": dataclasses.asdict(net_cfg), "dual_net": True},
            f,
            indent=2,
        )

    key = jax.random.PRNGKey(cfg.seed)
    k_pol, k_env, k_run = jax.random.split(key, 3)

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
            for t in ("atk", "def")
        }
        start_it = int(ck["it"])
        start_decisions = int(ck["decisions"])
        print(f"Resumed from {cfg.resume} at iter {start_it} ({start_decisions:,} decisions)")

    k_env_rst, k_na, k_nd = jax.random.split(k_env, 3)
    if cfg.min_attackers == MAX_ATTACKERS and cfg.min_defenders == MAX_DEFENDERS:
        reset_vmap = jax.jit(jax.vmap(env_reset, in_axes=(0, None)))
        env_states = reset_vmap(jax.random.split(k_env_rst, cfg.num_envs), cfg.max_turns)
    else:
        init_na = jax.random.randint(
            k_na, (cfg.num_envs,), cfg.min_attackers, MAX_ATTACKERS + 1, dtype=jnp.int32
        )
        init_nd = jax.random.randint(
            k_nd, (cfg.num_envs,), cfg.min_defenders, MAX_DEFENDERS + 1, dtype=jnp.int32
        )
        reset_vmap = jax.jit(jax.vmap(env_reset, in_axes=(0, None, None, 0, 0)))
        env_states = reset_vmap(
            jax.random.split(k_env_rst, cfg.num_envs), cfg.max_turns, None, init_na, init_nd
        )

    state = TrainState(
        params=params,
        ema_params=ema_params,
        opt_state=opt_state,
        env_states=env_states,
        rng_key=k_run,
        it=jnp.int32(start_it),
    )
    total_decisions = start_decisions

    train_step, _, _, info = make_train_fns(cfg, net_cfg)
    n_atk = count_params(params["atk"])
    n_def = count_params(params["def"])
    print(
        f"Devices: {jax.devices()} | Dual-Net: {cfg.size} "
        f"(atk={n_atk / 1e6:.2f}M, def={n_def / 1e6:.2f}M, bf16={net_cfg.use_bf16}) | "
        f"N={info['N']:,} -> K={info['K']:,} (2 x {info['num_mb_team']} x {cfg.minibatch})"
    )

    def _sched_step(it_val: int, dec_val: int) -> jax.Array:
        s = (dec_val / cfg.schedule_decisions) if cfg.schedule_decisions > 0 else float(it_val)
        return jnp.float32(s)

    def _aux_weights(dec_val: int):
        if cfg.aux_half_decisions <= 0.0:
            frac = 1.0
        else:
            frac = 1.0 / (1.0 + dec_val / cfg.aux_half_decisions)
        return (
            jnp.float32(cfg.aux_explore_coef * frac),
            jnp.float32(cfg.aux_kill_coef * frac),
            jnp.float32(cfg.aux_death_coef * frac),
            jnp.float32(cfg.aux_miss_coef * frac),
            jnp.float32(cfg.aux_spawn_coef * frac),
            jnp.float32(cfg.aux_def_spot_coef * frac),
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
            "forfeit_rate",
            "timeout_rate",
            "atk_elim_rate",
            "mean_play_turns",
            "explored_frac",
            "kills_per_game",
            "misses_per_game",
        )
        max_keys = ("ratio_max",)
        sum_keys = ("episodes", "kept_count")

        while True:
            cur_dec = dec_val + dec_added
            aw_exp, aw_kill, aw_death, aw_miss, aw_spwn, aw_spot = _aux_weights(cur_dec)
            cur_state, metrics = train_step(
                cur_state, _sched_step(it_val, cur_dec), aw_exp, aw_kill, aw_death, aw_miss, aw_spwn, aw_spot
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
        if target_games > 0:
            cur_ema = ema_step_fn(cur_ema, cur_state.params)
        else:
            cur_ema = cur_state.ema_params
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
                f"loss={m['loss']:.4f} (atk={m['loss_atk']:.4f} def={m['loss_def']:.4f}) | "
                f"ev=({m['ev_atk']:.3f}/{m['ev_def']:.3f}) kl={m['kl_data']:.4f} ent={m['entropy']:.3f} | "
                f"ep={int(m['episodes']):5d} "
                f"atk={m['atk_win_rate']:.2f} (vip={m['vip_kill_rate']:.2f} forf={m['forfeit_rate']:.2f}) "
                f"to={m['timeout_rate']:.2f} elim={m['atk_elim_rate']:.2f} "
                f"exp={m['explored_frac']:.2f} out={m['atk_out_frac']:.2f} spot={m['def_spot_frac']:.2f} kpg={m['kills_per_game']:.2f} mpg={m['misses_per_game']:.1f} turns={m['mean_play_turns']:.1f} | "
                f"kept={m['kept_frac']:.2f} g=({m['grad_norm_atk']:.3f}/{m['grad_norm_def']:.3f})",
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
