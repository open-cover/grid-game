"""High-throughput pure-JAX Ataraxos self-play training harness for the 30x30 VIP grid game.

Ataraxos recipe (arXiv 2511.07312):
- Near-on-policy clipped PPO (1 epoch per iteration)
- Reverse KL to data-collection policy: kl_coef * KL(pi_theta || pi_data)
- Annealed reverse KL to magnet policy: alpha_t * KL(pi_theta || rho)
- Terminal-only win/loss rewards, alternating-team TD(td_lambda) & GAE(gae_lambda)
- Static-shape top-k advantage filtering (4x less learner forward/backward compute)
- Global grad-norm clipping, power-law LR & temperature schedules, EMA weights

100% on-device JIT-compiled iteration (rollout -> GAE -> top-k gather -> minibatch SGD -> EMA)
with buffer donation and ~7.2 KB compact observations for maximum RTX 4090 throughput.

Example (RTX 4090):
    .venv/bin/python train.py --run runs/exp1 --size base --num-envs 2048 --rollout-steps 128 --minibatch 4096

Example (laptop CPU smoke test):
    .venv/bin/python train.py --run runs/smoke --size tiny --num-envs 8 --rollout-steps 32 --minibatch 64 --iters 3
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
import numpy as np

from config import (
    ACTION_FIRE,
    DEFAULT_MAX_TURNS,
    GRID_SIZE,
    N_AGENTS,
    N_ATTACKERS,
    PHASE_PLACE_VIP,
    PHASE_PLAY,
    PHASE_SPAWN_DEF,
    PHASE_WALLS,
    SPAWN_SIZE,
    TEAM_ATTACK,
    VIP_INDEX,
    WINNER_ATTACK,
    WINNER_DEFEND,
)
from env import EnvState, auto_reset_step, reset as env_reset
from policy import (
    NET_SIZES,
    CompactObs,
    NetConfig,
    count_params,
    eval_action_single,
    eval_play_single,
    eval_wall_single,
    extract_compact_obs,
    forward_backbone,
    init_policy_params,
    readout_play_value,
    readout_spawn,
    readout_value,
    readout_wall,
    sample_from_logits,
    sample_play_only,
)


@dataclass
class TrainConfig:
    run: str = "runs/default"
    size: str = "base"            # tiny | small | base | large
    bf16: str = "auto"            # auto | true | false
    seed: int = 0

    # Vectorized rollout & batching (tuned for RTX 4090 24GB)
    num_envs: int = 2048
    rollout_steps: int = 128      # 2048 * 128 = 262,144 env steps/iter -> 65,536 kept @ 0.75 filter
    minibatch: int = 4096         # kept decisions per gradient step (16 grad steps/iter)
    max_turns: int = DEFAULT_MAX_TURNS

    # Ataraxos PPO + KL + Magnet hyperparameters
    clip_range: float = 0.2
    td_lambda: float = 0.8
    gae_lambda: float = 0.5
    policy_coef: float = 1.0
    vf_coef: float = 1.0
    kl_coef: float = 0.1
    magnet: str = "hierarchical"  # hierarchical | uniform

    # Power-law schedules: clip(coef / (step + 1)^decay, floor, ceil)
    temperature_coef: float = 0.05
    temperature_decay: float = 0.3
    temperature_ceil: float = 0.1
    temperature_floor: float = 0.005
    lr_coef: float = 0.5
    lr_decay: float = 1.1
    lr_ceil: float = 3e-4
    lr_floor: float = 5e-6
    schedule_decisions: float = 5e6  # decisions per schedule step (0 = count iterations)

    # Optimizer, filtering, EMA
    weight_decay: float = 0.0
    max_grad_norm: float = 0.267
    adv_filt_rate: float = 0.75
    adv_filt_thresh: float = 0.01
    ema_decay: float = 0.995

    # Non-discrete terminal survival/speed bonus (0 = binary win/loss; e.g. 0.30 ->
    # VIP kill pays Attack 0.70 + 0.30*(1 - t/T), Defense 0.30*(t/T); Defense win pays 1.0)
    timer_bonus: float = 0.0
    per_phase_filter: bool = True  # reserve dedicated setup minibatch(es) in top-k filtering

    # Annealed auxiliary shaping rewards (0 = off; smooth hyperbolic decay 1/(1 + dec/half_dec) -> 0, never hits 0)
    aux_explore_coef: float = 0.0
    aux_kill_coef: float = 0.0    # reward per enemy killed during PHASE_PLAY (both teams, zero-sum)
    aux_miss_coef: float = 0.0    # penalty per missed shot during PHASE_PLAY (both teams, annealed)
    aux_spawn_coef: float = 0.0   # reward for all living Attackers being outside [0:SPAWN_SIZE, 0:SPAWN_SIZE]
    aux_half_decisions: float = 1.5e9  # half-life in plies (~550 iters @ 8192 games/iter; 0.16x at 3000 iters)

    # Loop & checkpointing
    iters: int = 10000
    games_per_iter: int = 0       # if > 0, each outer iter runs inner chunks until >= this many games finish (e.g. 16384)
    log_every: int = 1
    save_every: int = 50
    resume: str = ""


class AdamState(NamedTuple):
    m: dict
    v: dict
    step: jax.Array


class TrainState(NamedTuple):
    params: dict
    ema_params: dict
    opt_state: AdamState
    env_states: EnvState
    rng_key: jax.Array
    it: jax.Array


class RolloutBatch(NamedTuple):
    obs: CompactObs            # (T, B, ...)
    actions: jax.Array         # (T, B, N_AGENTS) int32
    ref_play_logits: jax.Array # (T, B, 4, 9) float16 (cached pi_data play logits)
    val_prob: jax.Array        # (T, B) float32
    active_team: jax.Array     # (T, B) int8
    phase: jax.Array           # (T, B) int8
    done: jax.Array            # (T, B) bool
    winner: jax.Array          # (T, B) int8
    has_decision: jax.Array    # (T, B) bool
    final_play_turn: jax.Array # (T, B) int16
    sealed_forfeit: jax.Array  # (T, B) bool
    atk_exp_delta: jax.Array   # (T, B) float32 fraction of grid newly explored by Attack
    kill_delta: jax.Array      # (T, B) float32 enemies killed by active team on this play turn
    miss_delta: jax.Array      # (T, B) float32 missed shots by active team on this play turn
    atk_out_frac: jax.Array    # (T, B) float32 fraction of living Attackers outside spawn on Attack play turn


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


def init_adam(params: dict) -> AdamState:
    return AdamState(
        m=jax.tree.map(jnp.zeros_like, params),
        v=jax.tree.map(jnp.zeros_like, params),
        step=jnp.int32(0),
    )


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


def compute_gae_and_returns(
    traj: RolloutBatch,
    last_val_prob: jax.Array,
    last_team: jax.Array,
    td_lambda: float,
    gae_lambda: float,
    max_turns: int = DEFAULT_MAX_TURNS,
    timer_bonus: float = 0.0,
    aux_explore_weight: jax.Array = jnp.float32(0.0),
    aux_kill_weight: jax.Array = jnp.float32(0.0),
    aux_miss_weight: jax.Array = jnp.float32(0.0),
    aux_spawn_weight: jax.Array = jnp.float32(0.0),
):
    """Alternating-team TD(td_lambda) win-prob targets and GAE(gae_lambda) advantages.

    Handles both same-team consecutive turns (PHASE_WALLS, PHASE_SPAWN_DEF) and
    alternating-team turns (PHASE_PLAY, phase transitions) via exact zero-sum sign flip.
    Supports optional non-discrete survival/speed terminal score (timer_bonus in [0, 0.5))
    and annealed dense shaping (explore, kill, missed-shot penalty, leave-spawn) on advantages.
    """
    b = last_val_prob.shape[0]
    inv_max_t = 1.0 / float(max(1, max_turns))
    inv_atk_turns = 2.0 * inv_max_t  # Attack gets max_turns/2 play turns per episode
    init_carry = (
        last_val_prob,
        last_team,
        jnp.zeros((b,), dtype=jnp.float32),
        jnp.zeros((b,), dtype=jnp.float32),
    )

    def body(carry, step_data):
        next_vp, next_team, acc_p, acc_adv = carry
        val_p, team, done, winner, final_pt, forfeit, exp_delta, k_delta, m_delta, out_f = step_data

        same_team = next_team == team
        sign = jnp.where(same_team, 1.0, -1.0)
        boot_p = jnp.where(same_team, next_vp, 1.0 - next_vp)

        # Zero-sum terminal score in [0, 1]:
        # - Defense win (timeout or atk elim): Def=1.0, Atk=0.0
        # - Wall forfeit: Atk=1.0, Def=0.0
        # - VIP kill at play_turn: Atk = (1 - bonus) + bonus*(1 - t/T), Def = bonus*(t/T)
        if timer_bonus > 0.0:
            surv_frac = jnp.clip(final_pt.astype(jnp.float32) * inv_max_t, 0.0, 1.0)
            is_vip_kill = (winner == WINNER_ATTACK) & (~forfeit)
            atk_term = jnp.where(
                is_vip_kill,
                1.0 - timer_bonus * surv_frac,
                (winner == WINNER_ATTACK).astype(jnp.float32),
            )
            term_p = jnp.where(team == TEAM_ATTACK, atk_term, 1.0 - atk_term)
        else:
            term_p = (winner == team).astype(jnp.float32)
        target_next_p = jnp.where(done, term_p, boot_p)

        delta_p = target_next_p - val_p
        cont = (~done).astype(jnp.float32) * sign
        new_acc_p = delta_p + td_lambda * cont * acc_p
        ret_p = jnp.clip(val_p + new_acc_p, 0.0, 1.0)

        # V = 2*p - 1 in [-1, 1], so delta_v = 2*delta_p (matches Ataraxos 0.01 filter scale)
        # aux_spawn_weight * out_f * inv_atk_turns sums to at most aux_spawn_weight over a full game
        delta_v = (
            2.0 * delta_p
            + aux_explore_weight * exp_delta
            + aux_kill_weight * k_delta
            - aux_miss_weight * m_delta
            + aux_spawn_weight * out_f * inv_atk_turns
        )
        new_acc_adv = delta_v + gae_lambda * cont * acc_adv
        return (val_p, team, new_acc_p, new_acc_adv), (ret_p, new_acc_adv)

    _, (ret_p, adv) = jax.lax.scan(
        body,
        init_carry,
        (
            traj.val_prob,
            traj.active_team,
            traj.done,
            traj.winner,
            traj.final_play_turn,
            traj.sealed_forfeit,
            traj.atk_exp_delta,
            traj.kill_delta,
            traj.miss_delta,
            traj.atk_out_frac,
        ),
        reverse=True,
    )
    return ret_p, adv


def make_train_fns(cfg: TrainConfig, net_cfg: NetConfig):
    """Build JIT-compiled rollout, learner, and fused full-iteration functions."""
    B = cfg.num_envs
    T = cfg.rollout_steps
    N = B * T
    raw_k = max(cfg.minibatch, int(round(N * (1.0 - cfg.adv_filt_rate))))
    K = max(cfg.minibatch, (raw_k // cfg.minibatch) * cfg.minibatch)
    K = min(K, (N // cfg.minibatch) * cfg.minibatch)
    num_mb = K // cfg.minibatch
    if num_mb < 1:
        raise ValueError(f"minibatch ({cfg.minibatch}) must be <= num_envs * rollout_steps ({N})")

    def rollout_fn(params: dict, env_states: EnvState, key: jax.Array):
        def step_fn(carry, _):
            st, k = carry
            k, k_act, k_rst = jax.random.split(k, 3)
            obs_t = jax.vmap(extract_compact_obs)(st)
            spat_out, ent_out, val_out = forward_backbone(params, obs_t, net_cfg)
            play_l, val_logit = readout_play_value(params, ent_out, val_out, net_cfg)
            act_keys = jax.random.split(k_act, B)

            has_setup = jnp.any(obs_t.phase != PHASE_PLAY)

            def _sample_play(args):
                _, pl, ob, keys = args
                return jax.vmap(sample_play_only)(pl, ob, keys)

            def _sample_full(args):
                sp_o, pl, ob, keys = args
                wall_r = readout_wall(params, sp_o, net_cfg)
                spawn_r = readout_spawn(params, sp_o, net_cfg)
                return jax.vmap(sample_from_logits)(pl, wall_r, spawn_r, ob, keys)

            actions, has_dec = jax.lax.cond(
                has_setup, _sample_full, _sample_play, (spat_out, play_l, obs_t, act_keys)
            )
            # Count shots fired by active team on PHASE_PLAY (excluding VIP, stunned, dead, or on cooldown)
            active_acts = jnp.where(
                obs_t.active_team[:, None] == TEAM_ATTACK,
                actions[:, :N_ATTACKERS],
                actions[:, N_ATTACKERS:],
            )
            ally_is_vip = (obs_t.active_team[:, None] != TEAM_ATTACK) & (
                jnp.arange(N_ATTACKERS)[None, :] == (VIP_INDEX - N_ATTACKERS)
            )
            did_fire = (
                (obs_t.phase[:, None] == PHASE_PLAY)
                & obs_t.ally_alive
                & (obs_t.ally_stun == 0)
                & (obs_t.ally_cd == 0)
                & (~ally_is_vip)
                & (active_acts == ACTION_FIRE)
            )
            n_shots = jnp.sum(did_fire, axis=-1).astype(jnp.float32)

            prev_exp = jnp.sum(st.atk_explored, axis=(-2, -1)).astype(jnp.float32)
            prev_atk_alive = jnp.sum(st.alive[:, :N_ATTACKERS], axis=-1).astype(jnp.float32)
            prev_def_alive = jnp.sum(st.alive[:, N_ATTACKERS:], axis=-1).astype(jnp.float32)
            rst_keys = jax.random.split(k_rst, B)
            nxt_st, done, winner, final_pt, forfeit = jax.vmap(
                auto_reset_step, in_axes=(0, 0, 0, None)
            )(st, actions, rst_keys, cfg.max_turns)
            new_exp = jnp.sum(nxt_st.atk_explored, axis=(-2, -1)).astype(jnp.float32)
            new_atk_alive = jnp.sum(nxt_st.alive[:, :N_ATTACKERS], axis=-1).astype(jnp.float32)
            new_def_alive = jnp.sum(nxt_st.alive[:, N_ATTACKERS:], axis=-1).astype(jnp.float32)
            is_play_live = (~done) & (obs_t.phase == PHASE_PLAY)
            is_atk_play = is_play_live & (obs_t.active_team == TEAM_ATTACK)
            exp_delta = jnp.where(
                is_atk_play,
                jnp.maximum(0.0, new_exp - prev_exp) / float(GRID_SIZE * GRID_SIZE),
                0.0,
            )
            kill_delta = jnp.where(
                is_play_live,
                jnp.where(
                    obs_t.active_team == TEAM_ATTACK,
                    jnp.maximum(0.0, prev_def_alive - new_def_alive),
                    jnp.maximum(0.0, prev_atk_alive - new_atk_alive),
                ),
                0.0,
            )
            # If the turn ended the game via combat win by active team, at least 1 enemy died
            term_kill = (
                done
                & (obs_t.phase == PHASE_PLAY)
                & (winner == obs_t.active_team)
            ).astype(jnp.float32)
            miss_delta = jnp.where(
                obs_t.phase == PHASE_PLAY,
                jnp.maximum(0.0, n_shots - jnp.maximum(kill_delta, term_kill)),
                0.0,
            )
            # Fraction of living Attackers outside attacker spawn [0:SPAWN_SIZE, 0:SPAWN_SIZE]
            atk_pos_nxt = nxt_st.pos[:, :N_ATTACKERS, :]
            atk_alive_nxt = nxt_st.alive[:, :N_ATTACKERS]
            atk_outside = (atk_pos_nxt[:, :, 0] >= SPAWN_SIZE) | (atk_pos_nxt[:, :, 1] >= SPAWN_SIZE)
            n_atk_out = jnp.sum(atk_alive_nxt & atk_outside, axis=-1).astype(jnp.float32)
            atk_out_frac = jnp.where(
                is_atk_play,
                n_atk_out / jnp.maximum(new_atk_alive, 1.0),
                0.0,
            )

            trans = RolloutBatch(
                obs=obs_t,
                actions=actions,
                ref_play_logits=play_l.astype(jnp.float16),
                val_prob=jax.nn.sigmoid(val_logit),
                active_team=obs_t.active_team,
                phase=obs_t.phase,
                done=done,
                winner=winner.astype(jnp.int8),
                has_decision=has_dec,
                final_play_turn=final_pt.astype(jnp.int16),
                sealed_forfeit=forfeit,
                atk_exp_delta=exp_delta,
                kill_delta=kill_delta,
                miss_delta=miss_delta,
                atk_out_frac=atk_out_frac,
            )
            return (nxt_st, k), trans

        (final_st, key_out), traj = jax.lax.scan(step_fn, (env_states, key), None, length=T)
        last_obs = jax.vmap(extract_compact_obs)(final_st)
        _, _, last_val_out = forward_backbone(params, last_obs, net_cfg)
        last_val_logit = readout_value(params, last_val_out, net_cfg)
        last_val_prob = jax.nn.sigmoid(last_val_logit)
        return final_st, traj, last_val_prob, last_obs.active_team, key_out

    def learn_fn(
        params: dict,
        ema_params: dict,
        opt_state: AdamState,
        traj: RolloutBatch,
        last_val_prob: jax.Array,
        last_team: jax.Array,
        sched_step: jax.Array,
        key: jax.Array,
        aux_explore_weight: jax.Array = jnp.float32(0.0),
        aux_kill_weight: jax.Array = jnp.float32(0.0),
        aux_miss_weight: jax.Array = jnp.float32(0.0),
        aux_spawn_weight: jax.Array = jnp.float32(0.0),
    ):
        params_data = params  # frozen snapshot of data-collection policy
        ret_p, adv = compute_gae_and_returns(
            traj,
            last_val_prob,
            last_team,
            cfg.td_lambda,
            cfg.gae_lambda,
            cfg.max_turns,
            cfg.timer_bonus,
            aux_explore_weight,
            aux_kill_weight,
            aux_miss_weight,
            aux_spawn_weight,
        )

        # Explained variance of value head before update
        ret_flat = ret_p.reshape(N)
        vp_flat = traj.val_prob.reshape(N)
        var_ret = jnp.var(ret_flat)
        value_ev = jnp.where(var_ret > 1e-8, 1.0 - jnp.var(ret_flat - vp_flat) / var_ret, 0.0)

        # Static-shape top-k advantage filtering (Ataraxos).
        # Per-phase filtering reserves 1 dedicated minibatch for setup phases (PLACE_VIP/WALLS/SPAWN)
        # so dense PHASE_PLAY advantages cannot starve wall_head / spawn_head of gradient updates.
        adv_flat = adv.reshape(N)
        has_dec_flat = traj.has_decision.reshape(N)
        phase_flat = traj.phase.reshape(N)
        abs_adv = jnp.abs(adv_flat)

        if cfg.per_phase_filter and num_mb >= 2:
            k_setup = cfg.minibatch
            k_play = K - k_setup
            is_play_f = phase_flat == PHASE_PLAY
            play_score = jnp.where(has_dec_flat & is_play_f, abs_adv, -1.0)
            setup_score = jnp.where(has_dec_flat & (~is_play_f), abs_adv, -1.0)
            play_vals, play_idx = jax.lax.top_k(play_score, k_play)
            setup_vals, setup_idx = jax.lax.top_k(setup_score, k_setup)
            top_idx = jnp.concatenate([play_idx, setup_idx], axis=0)
            adv_threshold = jnp.maximum(jnp.min(play_vals), cfg.adv_filt_thresh)
            play_keep = (play_vals >= cfg.adv_filt_thresh) & has_dec_flat[play_idx] & is_play_f[play_idx]
            # Keep setup transitions whenever valid (even small |adv| far from game end)
            setup_keep = (setup_vals >= 0.0) & has_dec_flat[setup_idx] & (~is_play_f[setup_idx])
            keep_mask = jnp.concatenate([play_keep, setup_keep], axis=0).astype(jnp.float32)
        else:
            score = jnp.where(has_dec_flat, abs_adv, -1.0)
            top_vals, top_idx = jax.lax.top_k(score, K)
            adv_threshold = jnp.maximum(jnp.min(top_vals), cfg.adv_filt_thresh)
            keep_mask = ((top_vals >= cfg.adv_filt_thresh) & has_dec_flat[top_idx]).astype(jnp.float32)

        # Gather ONLY the K kept transitions -> 4x less learner compute
        kept_obs = jax.tree.map(lambda a: a.reshape((N,) + a.shape[2:])[top_idx], traj.obs)
        kept_actions = traj.actions.reshape(N, N_AGENTS)[top_idx]
        kept_ref_play = traj.ref_play_logits.reshape((N,) + traj.ref_play_logits.shape[2:])[top_idx]
        kept_ret_p = ret_flat[top_idx]
        kept_adv = adv_flat[top_idx]
        kept_phase = traj.phase.reshape(N)[top_idx]

        # Shuffle within each phase bucket (PLAY -> WALLS -> SPAWN), then shuffle minibatch order.
        # This lets ~75-85% of minibatches run the PLAY-only fast path (no wall/spawn heads,
        # no Plackett-Luce / 3600-way softmax, no params_data forward pass).
        k_shuf, k_mb, key_out = jax.random.split(key, 3)
        perm0 = jax.random.permutation(k_shuf, K)
        shuf_phase = kept_phase[perm0]
        phase_bucket = jnp.where(
            shuf_phase == PHASE_PLAY,
            jnp.int8(0),
            jnp.where(shuf_phase == PHASE_WALLS, jnp.int8(1), jnp.int8(2)),
        )
        perm = perm0[jnp.argsort(phase_bucket, stable=True)]
        mb_perm = jax.random.permutation(k_mb, num_mb)

        def _pack_mb(arr):
            return arr[perm].reshape((num_mb, cfg.minibatch) + arr.shape[1:])[mb_perm]

        mb_obs = jax.tree.map(_pack_mb, kept_obs)
        mb_actions = _pack_mb(kept_actions)
        mb_ref_play = _pack_mb(kept_ref_play)
        mb_ret_p = _pack_mb(kept_ret_p)
        mb_adv = _pack_mb(kept_adv)
        mb_mask = _pack_mb(keep_mask)
        mb_phase = _pack_mb(kept_phase)

        # Schedules
        lr = power_schedule(cfg.lr_coef, sched_step, cfg.lr_decay, cfg.lr_ceil, cfg.lr_floor)
        temperature = power_schedule(
            cfg.temperature_coef,
            sched_step,
            cfg.temperature_decay,
            cfg.temperature_ceil,
            cfg.temperature_floor,
        )

        def mb_step(carry, batch):
            p, opt = carry
            o, a, ref_pl_f16, r_p, adv_b, m_b, ph_b = batch
            ref_play_cached = ref_pl_f16.astype(jnp.float32)

            def _finalize_loss(val_logit, logp, old_lp, kl_d, kl_m, ent):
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

                m_play = m_b * (ph_b == PHASE_PLAY).astype(jnp.float32)
                m_wall = m_b * (ph_b == PHASE_WALLS).astype(jnp.float32)
                m_spwn = m_b * ((ph_b == PHASE_PLACE_VIP) | (ph_b == PHASE_SPAWN_DEF)).astype(jnp.float32)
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
                    "ent_play": jnp.sum(m_play * ent) / jnp.maximum(jnp.sum(m_play), 1.0),
                    "ent_walls": jnp.sum(m_wall * ent) / jnp.maximum(jnp.sum(m_wall), 1.0),
                    "ent_spawn": jnp.sum(m_spwn * ent) / jnp.maximum(jnp.sum(m_spwn), 1.0),
                    "clip_frac": clip_frac,
                    "ratio_mean": jnp.sum(m_b * ratio) / denom,
                    "ratio_max": jnp.max(jnp.where(m_b > 0.5, ratio, 0.0)),
                }
                return total, aux

            def _grad_play_only(cur_params):
                def loss_fn(cur_p):
                    _, ent_out, val_out = forward_backbone(cur_p, o, net_cfg)
                    play_l, val_logit = readout_play_value(cur_p, ent_out, val_out, net_cfg)
                    logp, old_lp, kl_d, kl_m, ent = jax.vmap(
                        eval_play_single, in_axes=(0, 0, 0, 0, None)
                    )(play_l, ref_play_cached, o, a, cfg.magnet)
                    return _finalize_loss(val_logit, logp, old_lp, kl_d, kl_m, ent)

                return jax.value_and_grad(loss_fn, has_aux=True)(cur_params)

            def _grad_setup(cur_params):
                ref_spat, _, _ = jax.lax.stop_gradient(forward_backbone(params_data, o, net_cfg))
                ref_wall = jax.lax.stop_gradient(readout_wall(params_data, ref_spat, net_cfg))
                ref_spawn = jax.lax.stop_gradient(readout_spawn(params_data, ref_spat, net_cfg))

                def loss_fn(cur_p):
                    spat_out, ent_out, val_out = forward_backbone(cur_p, o, net_cfg)
                    play_l, val_logit = readout_play_value(cur_p, ent_out, val_out, net_cfg)
                    wall_r = readout_wall(cur_p, spat_out, net_cfg)
                    spawn_r = readout_spawn(cur_p, spat_out, net_cfg)
                    logp, old_lp, kl_d, kl_m, ent = jax.vmap(
                        eval_action_single,
                        in_axes=(0, 0, 0, 0, 0, 0, 0, 0, None),
                    )(play_l, wall_r, spawn_r, ref_play_cached, ref_wall, ref_spawn, o, a, cfg.magnet)
                    return _finalize_loss(val_logit, logp, old_lp, kl_d, kl_m, ent)

                return jax.value_and_grad(loss_fn, has_aux=True)(cur_params)

            has_setup = jnp.any(ph_b != PHASE_PLAY)
            (_, aux), grads = jax.lax.cond(has_setup, _grad_setup, _grad_play_only, p)
            new_p, new_opt, g_norm = adamw_step(
                p, grads, opt, lr, cfg.max_grad_norm, cfg.weight_decay
            )
            aux["grad_norm"] = g_norm
            aux["grad_clipped"] = (g_norm > cfg.max_grad_norm).astype(jnp.float32)
            return (new_p, new_opt), aux

        (new_params, new_opt), mb_metrics = jax.lax.scan(
            mb_step,
            (params, opt_state),
            (mb_obs, mb_actions, mb_ref_play, mb_ret_p, mb_adv, mb_mask, mb_phase),
        )

        # EMA update
        new_ema = jax.tree.map(
            lambda e, p: cfg.ema_decay * e + (1.0 - cfg.ema_decay) * p,
            ema_params,
            new_params,
        )

        # Rollout episode stats (4 mutually exclusive endings: vip_kill, forfeit, timeout, atk_elim)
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
        mean_kills = jnp.sum(traj.kill_delta) / ep_denom
        mean_misses = jnp.sum(traj.miss_delta) / ep_denom
        atk_play_mask = ((~traj.done) & (traj.phase == PHASE_PLAY) & (traj.active_team == TEAM_ATTACK)).astype(jnp.float32)
        mean_atk_out = jnp.sum(traj.atk_out_frac) / jnp.maximum(jnp.sum(atk_play_mask), 1.0)

        metrics = {
            k: (jnp.max(v) if k == "ratio_max" else jnp.mean(v))
            for k, v in mb_metrics.items()
        }
        metrics.update(
            {
                "lr": lr,
                "temperature": temperature,
                "aux_explore": aux_explore_weight,
                "aux_kill": aux_kill_weight,
                "aux_miss": aux_miss_weight,
                "aux_spawn": aux_spawn_weight,
                "adv_threshold": adv_threshold,
                "kept_count": jnp.sum(keep_mask),
                "kept_frac": jnp.sum(keep_mask) / float(N),
                "value_ev": value_ev,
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
            }
        )
        return new_params, new_ema, new_opt, metrics, key_out

    @jax.jit(donate_argnums=(0,))
    def train_step(
        state: TrainState,
        sched_step: jax.Array,
        aux_explore_weight: jax.Array = jnp.float32(0.0),
        aux_kill_weight: jax.Array = jnp.float32(0.0),
        aux_miss_weight: jax.Array = jnp.float32(0.0),
        aux_spawn_weight: jax.Array = jnp.float32(0.0),
    ):
        final_st, traj, last_vp, last_team, key = rollout_fn(
            state.params, state.env_states, state.rng_key
        )
        new_params, new_ema, new_opt, metrics, key = learn_fn(
            state.params,
            state.ema_params,
            state.opt_state,
            traj,
            last_vp,
            last_team,
            sched_step,
            key,
            aux_explore_weight,
            aux_kill_weight,
            aux_miss_weight,
            aux_spawn_weight,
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
        {"N": N, "K": K, "num_mb": num_mb},
    )


def save_checkpoint(
    path: str, state: TrainState, decisions: int, cfg: TrainConfig, net_cfg: NetConfig
):
    opt_host = jax.device_get(state.opt_state)
    payload = {
        "params": jax.device_get(state.params),
        "ema_params": jax.device_get(state.ema_params),
        "opt_state": {"m": opt_host.m, "v": opt_host.v, "step": int(opt_host.step)},
        "it": int(jax.device_get(state.it)),
        "decisions": int(decisions),
        "config": dataclasses.asdict(cfg),
        "net_config": dataclasses.asdict(net_cfg),
    }
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_checkpoint(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_args(argv=None) -> TrainConfig:
    ap = argparse.ArgumentParser(description="Pure-JAX Ataraxos Trainer for 30x30 VIP Grid")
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
            {**dataclasses.asdict(cfg), "net_config": dataclasses.asdict(net_cfg)},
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
        opt_state = AdamState(
            m=jax.device_put(os_d["m"]),
            v=jax.device_put(os_d["v"]),
            step=jnp.int32(os_d["step"]),
        )
        start_it = int(ck["it"])
        start_decisions = int(ck["decisions"])
        print(f"Resumed from {cfg.resume} at iter {start_it} ({start_decisions:,} decisions)")

    reset_vmap = jax.jit(jax.vmap(env_reset, in_axes=(0, None)))
    env_states = reset_vmap(jax.random.split(k_env, cfg.num_envs), cfg.max_turns)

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
    n_params = count_params(params)
    print(
        f"Devices: {jax.devices()} | Net: {cfg.size} ({n_params / 1e6:.2f}M params, "
        f"bf16={net_cfg.use_bf16}) | N={info['N']:,} -> K={info['K']:,} "
        f"({info['num_mb']} x {cfg.minibatch})"
    )

    def _sched_step(it_val: int, dec_val: int) -> jax.Array:
        s = (dec_val / cfg.schedule_decisions) if cfg.schedule_decisions > 0 else float(it_val)
        return jnp.float32(s)

    def _aux_weights(dec_val: int):
        if cfg.aux_half_decisions <= 0.0:
            frac = 1.0
        else:
            # Smooth asymptotic decay 1 / (1 + dec / half_dec): never hits 0, active for thousands of iters
            frac = 1.0 / (1.0 + dec_val / cfg.aux_half_decisions)
        return (
            jnp.float32(cfg.aux_explore_coef * frac),
            jnp.float32(cfg.aux_kill_coef * frac),
            jnp.float32(cfg.aux_miss_coef * frac),
            jnp.float32(cfg.aux_spawn_coef * frac),
        )

    ema_step_fn = jax.jit(
        lambda e, p: jax.tree.map(
            lambda ei, pi: cfg.ema_decay * ei + (1.0 - cfg.ema_decay) * pi, e, p
        )
    )
    outer_ema = jax.tree.map(jnp.copy, ema_params)

    def _run_outer_iter(cur_state: TrainState, cur_ema: dict, it_val: int, dec_val: int):
        """Run 1 inner chunk (games_per_iter==0) or accumulate chunks until >= games_per_iter completed games."""
        t0 = time.perf_counter()
        target_games = max(0, cfg.games_per_iter)
        chunks = 0
        ep_total = 0.0
        dec_added = 0
        # Accumulate chunk metrics weighted by chunk count (or episodes for episode stats)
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
            aw_exp, aw_kill, aw_miss, aw_spwn = _aux_weights(cur_dec)
            cur_state, metrics = train_step(
                cur_state, _sched_step(it_val, cur_dec), aw_exp, aw_kill, aw_miss, aw_spwn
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
                f"loss={m['loss']:.4f} (pi={m['policy_loss']:.4f} v={m['value_loss']:.4f}) | "
                f"kl={m['kl_data']:.4f} ent={m['entropy']:.3f} clip={m['clip_frac']:.3f} | "
                f"ev={m['value_ev']:.3f} | ep={int(m['episodes']):5d} "
                f"atk={m['atk_win_rate']:.2f} (vip={m['vip_kill_rate']:.2f} forf={m['forfeit_rate']:.2f}) "
                f"to={m['timeout_rate']:.2f} elim={m['atk_elim_rate']:.2f} "
                f"exp={m['explored_frac']:.2f} out={m['atk_out_frac']:.2f} kpg={m['kills_per_game']:.2f} mpg={m['misses_per_game']:.1f} turns={m['mean_play_turns']:.1f} | "
                f"kept={m['kept_frac']:.2f} g={m['grad_norm']:.3f}",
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
            print(f"Compiled + outer iter 1 in {dt:.2f}s ({int(metrics_host['chunks'])} chunks, {int(metrics_host['episodes']):,} games)", flush=True)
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
