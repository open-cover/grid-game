# Rewards & Auxiliary Shaping Specification

All reward terms and auxiliary shaping live in `train.py` (strictly applied to each team's own play trajectory; the Defense setup network trains purely on playout win probabilities).

## 1. Terminal Rewards

Computed in `_terminal_scores(winner, final_play_turn, max_turns, timer_bonus)`:

- **Win / Loss**: `1.0` for winning team, `0.0` for losing team (mapped into `[-1, +1]` value-delta space via `2 * delta_p` inside `compute_team_gae_and_returns`).
- **`timer_bonus`** (`TrainConfig.timer_bonus`, default `0.0`, non-annealed): Optional survival/speed shaping added to the terminal score.
- **Setup network (`def_setup`)**: Trained on `map_def_target` — the mean Defense terminal score across `setup_reuse` playouts (`0.0` for sealed-map forfeits). Receives no play-phase aux rewards.

---

## 2. Annealed Play-Phase Auxiliary Rewards

All `aux_*_coef` flags default to `0.0` and decay hyperbolically over decisions:

```text
weight(decisions) = coef / (1.0 + decisions / aux_half_decisions)   # if aux_half_decisions > 0 else coef
```

| Config Flag (`TrainConfig`) | Applies To | Step Signal | Formula / Semantics |
| --- | --- | --- | --- |
| `aux_explore_coef` | Attack (`own`) | `atk_exp_delta` | `max(0, new_explored - prev_explored) / (GRID_SIZE * GRID_SIZE)` on Attack's active turns. |
| `aux_kill_coef` | Both (`own`) | `atk_kill_delta` / `def_kill_delta` | Number of enemies killed on that step (`max(0, prev_opp_alive - new_opp_alive)`). |
| `aux_death_coef` | Both (`opp`) | `-def_kill_delta` / `-atk_kill_delta` | Negative penalty for losing an ally on the opponent's turn (accumulated into `pending_aux` until the team's next decision). |
| `aux_spawn_coef` | Attack (`own`) | `atk_out_frac` | Fraction of living attackers outside the `6x6` attacker spawn box (`(y >= 6) | (x >= 6)`) on Attack's turns. |
| `aux_def_spot_coef` | Defense (`own`) | `def_spot_frac` | Fraction of living attackers with `def_enemy_heat > 0` on Defense's turns (decays with `HEATMAP_DECAY = 0.85`). |
| `aux_tabs_inv_coef` | Both (`own`) | `atk_tabs_inv` / `def_tabs_inv` | Mean over starting enemies of `1 / (1 + ln(max(M_i, 1)))`, where `M_i` is the count of `True` cells in that enemy's `*_possible` mask. |
| `aux_tabs_ent_coef` | Both (`own`) | `atk_tabs_ent` / `def_tabs_ent` | Mean over starting enemies of `max(0, 1 - ln(max(M_i, 1)) / ln(900))`. |

### Notes on Enemy-Tracking ("Tabs") Rewards
- **Spotted & dead handling**: In `env.py`, a spotted enemy has `M_i = 1` and a dead enemy has `M_i = 0`. Clamping `max(M_i, 1)` maps both to `ln(1) = 0`, giving `1.0` so killing an enemy never reduces the tracking score.
- **Variable team sizes**: Unused pre-killed slots (`idx >= n_enemies`) are masked out and the sum is divided by starting `n_enemies` (`n_defenders` for Attack, `n_attackers` for Defense).
- **Curve comparison**:
  - `aux_tabs_inv_coef` (`1 / (1 + ln M)`): sharp bonus for tight locks / active sightlines (`M=1 -> 1.0`, `M=5 -> 0.38`, `M=25 -> 0.24`, `M=900 -> 0.13`).
  - `aux_tabs_ent_coef` (`1 - ln M / ln 900`): smoother credit for sweeping and shrinking large belief regions (`M=1 -> 1.0`, `M=5 -> 0.76`, `M=25 -> 0.53`, `M=900 -> 0.0`).
- **Stalling caveat**: Because dead enemies contribute `1.0` every turn, keep `aux_tabs_*_coef` small and annealed so teams aren't incentivized to stall instead of finishing the game.
