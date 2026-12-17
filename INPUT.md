# Spatial / Conv Input Specification

Exact specification of the spatial grid tensors produced by `build_atk_tensors` and `build_def_tensors` in `policy.py` (fed into the spatial stem).

## Constants & Layout

- **Grid size**: `GRID_SIZE = 30` (`H = W = 30`)
- **Team slot caps**: `MAX_ATTACKERS = 4`, `MAX_DEFENDERS = 4` (Defender slot `0` is always the VIP; slots `1..3` are Guards)
- **Layout**: Channels-last `(H, W, C)` per env (`(B, 30, 30, C)` batched), `float32` (cast to `bfloat16` inside `_run_transformer` when `NetConfig.use_bf16=True`)
- **Facing index `d`**: `0 = N (dy=-1, dx=0)`, `1 = E (dy=0, dx=+1)`, `2 = S (dy=+1, dx=0)`, `3 = W (dy=0, dx=-1)`
- **Zones**:
  - `atk_spawn`: `(y < 6) & (x < 6)` (`SPAWN_SIZE = 6`)
  - Inner attacker spawn (initial attacker positions): `(1 <= y < 5) & (1 <= x < 5)`
  - `vip_place_mask`: `~((y < 14) & (x < 14))` (`SPAWN_SIZE + VIP_SPAWN_MIN_DIST = 6 + 8 = 14`)
- **Decay rates**: `HEATMAP_DECAY = 0.85`, `VIS_RECENCY_DECAY = 0.95`
- **Quantization**: `vis_recency` and `enemy_heat` are stored as `uint8` (`round(x * 255)`) in `AtkObs`/`DefObs` and unpacked back to `[0.0, 1.0]` `float32` via `* (1/255)`.

---

## Attack Spatial Tensor

- **Shape**: `(30, 30, 55)` (`ATK_OBS_CHANNELS = 11 + 5 * MAX_ATTACKERS + 6 * MAX_DEFENDERS`)
- **Active phases for Attack**: `PHASE_PLACE_VIP (0)` and `PHASE_PLAY (3)`

| Channels | Count | Name | Values | Semantics |
| --- | --- | --- | --- | --- |
| `0` | 1 | `obs_mask` | `{0, 1}` | `1` everywhere in `PHASE_PLACE_VIP`; union of living attackers' current vision cones in `PHASE_PLAY`. |
| `1` | 1 | `explored` | `{0, 1}` | `1` everywhere in `PHASE_PLACE_VIP`; cumulative `state.atk_explored` in `PHASE_PLAY`. |
| `2` | 1 | `vis_recency` | `[0, 1]` | `0` outside `PHASE_PLAY`. In `PHASE_PLAY`: `1.0` where currently visible to Attack, decays by `0.95` per step when unseen. |
| `3` | 1 | `vis_opaque` | `{0, 1}` | `known_grid == TILE_OPAQUE (1)` (`known_grid` is `grid` masked by `atk_explored`, `0` where unexplored). |
| `4` | 1 | `vis_glass2` | `{0, 1}` | `known_grid == TILE_GLASS_2WAY (2)`. |
| `5` | 1 | `vis_ow_n` | `{0, 1}` | `known_grid == TILE_ONEWAY_N (3)` (see-through looking N). |
| `6` | 1 | `vis_ow_e` | `{0, 1}` | `known_grid == TILE_ONEWAY_E (4)` (see-through looking E). |
| `7` | 1 | `vis_ow_s` | `{0, 1}` | `known_grid == TILE_ONEWAY_S (5)` (see-through looking S). |
| `8` | 1 | `vis_ow_w` | `{0, 1}` | `known_grid == TILE_ONEWAY_W (6)` (see-through looking W). |
| `9` | 1 | `atk_spawn` | `{0, 1}` | Static mask `(y < 6) & (x < 6)`. |
| `10` | 1 | `vip_place_mask` | `{0, 1}` | `~((y < 14) & (x < 14))` in `PHASE_PLACE_VIP`; all `0` in `PHASE_PLAY`. |
| `11..26` | 16 | `ally_live` | `{0, 1}` | `(MAX_ATTACKERS, 4)` flattened as `11 + i*4 + d`. One-hot `1` at `(y, x)` for living attacker `i` facing `d`; all `0` if not alive. |
| `27..30` | 4 | `ally_dead` | `{0, 1}` | Channel `27 + i` for attacker `i`. One-hot `1` at `(0, 0)` if pre-killed (`i >= n_attackers`), or at death cell `(y, x)` if killed in play; all `0` if alive. Active in all phases. |
| `31..46` | 16 | `enemy_heat` | `[0, 1]` | `(MAX_DEFENDERS, 4)` flattened as `31 + j*4 + d` (`j=0` is VIP, `1..3` Guards). All `0` outside `PHASE_PLAY`. In `PHASE_PLAY`: `1.0` at `(facing, y, x)` when visible; decays by `0.85`/step when unseen and zeroed on visible cells; all `0` when dead. VIP (`j=0`) is seeded at `1.0` at its placed `(facing, y, x)` on entering `PHASE_PLAY`. |
| `47..50` | 4 | `enemy_possible` | `{0, 1}` | Channel `47 + j` for defender `j` (`j=0` VIP). All `0` outside `PHASE_PLAY`. In `PHASE_PLAY`: sound belief mask, dilated by 1 legal move on Defense's turn through `~(atk_explored & (grid != 0))`, snapped to 1-hot when visible, cleared on visible cells when unseen, all `0` when dead. On entering `PHASE_PLAY`: VIP starts 1-hot at placed cell; living guards start `1` outside `atk_spawn` (then updated against initial Attack vision). |
| `51..54` | 4 | `enemy_dead` | `{0, 1}` | Channel `51 + j` for defender `j` (`j=0` VIP). One-hot `1` at `(0, 0)` if pre-killed (`j >= n_defenders`), or at death cell `(y, x)` if killed in play; all `0` if alive or unplaced-live. Active in all phases. |

---

## Defense Spatial Tensor

- **Shape**: `(30, 30, 54)` (`DEF_OBS_CHANNELS = 10 + 5 * MAX_DEFENDERS + 6 * MAX_ATTACKERS`)
- **Active phases for Defense**: `PHASE_WALLS (1)`, `PHASE_SPAWN_DEF (2)`, and `PHASE_PLAY (3)`

| Channels | Count | Name | Values | Semantics |
| --- | --- | --- | --- | --- |
| `0` | 1 | `obs_mask` | `{0, 1}` | `1` everywhere during setup (`phase != PHASE_PLAY`); union of living defenders' current vision cones in `PHASE_PLAY`. |
| `1` | 1 | `vis_recency` | `[0, 1]` | `0` outside `PHASE_PLAY`. In `PHASE_PLAY`: `1.0` where currently visible to Defense, decays by `0.95` per step when unseen. |
| `2` | 1 | `w_opaque` | `{0, 1}` | Full `grid == TILE_OPAQUE (1)` (always visible to Defense). |
| `3` | 1 | `w_glass2` | `{0, 1}` | Full `grid == TILE_GLASS_2WAY (2)`. |
| `4` | 1 | `w_ow_n` | `{0, 1}` | Full `grid == TILE_ONEWAY_N (3)`. |
| `5` | 1 | `w_ow_e` | `{0, 1}` | Full `grid == TILE_ONEWAY_E (4)`. |
| `6` | 1 | `w_ow_s` | `{0, 1}` | Full `grid == TILE_ONEWAY_S (5)`. |
| `7` | 1 | `w_ow_w` | `{0, 1}` | Full `grid == TILE_ONEWAY_W (6)`. |
| `8` | 1 | `atk_spawn` | `{0, 1}` | Static mask `(y < 6) & (x < 6)`. |
| `9` | 1 | `reachable` | `{0, 1}` | Flood-fill reachability mask from `atk_spawn` during `PHASE_SPAWN_DEF`; all `0` in `PHASE_WALLS` and `PHASE_PLAY`. |
| `10..25` | 16 | `ally_live` | `{0, 1}` | `(MAX_DEFENDERS, 4)` flattened as `10 + j*4 + d` (`j=0` VIP, `1..3` Guards). One-hot `1` at `(y, x)` for living/placed defender `j` facing `d`; all `0` if unplaced or dead. |
| `26..29` | 4 | `ally_dead` | `{0, 1}` | Channel `26 + j` for defender `j` (`j=0` VIP). One-hot `1` at `(0, 0)` if pre-killed (`j >= n_defenders`), or at death cell `(y, x)` if killed in play; all `0` for living or unplaced-live defenders (`j < n_defenders`). Active in all phases (`PHASE_WALLS`, `PHASE_SPAWN_DEF`, `PHASE_PLAY`). |
| `30..45` | 16 | `enemy_heat` | `[0, 1]` | `(MAX_ATTACKERS, 4)` flattened as `30 + i*4 + d`. All `0` outside `PHASE_PLAY`. In `PHASE_PLAY`: `1.0` at `(facing, y, x)` when visible; decays by `0.85`/step when unseen and zeroed on visible cells; all `0` when dead. |
| `46..49` | 4 | `enemy_possible` | `{0, 1}` | Channel `46 + i` for attacker `i`. All `0` outside `PHASE_PLAY`. In `PHASE_PLAY`: sound belief mask initialized to inner attacker spawn `(1 <= y < 5) & (1 <= x < 5)` for living attackers (`i < n_attackers`), dilated by 1 legal move on Attack's turn through `grid == 0`, snapped to 1-hot when visible, cleared on visible cells when unseen, all `0` when dead. |
| `50..53` | 4 | `enemy_dead` | `{0, 1}` | Channel `50 + i` for attacker `i`. One-hot `1` at `(0, 0)` if pre-killed (`i >= n_attackers`), or at death cell `(y, x)` if killed in play; all `0` if alive. Active in all phases (`PHASE_WALLS`, `PHASE_SPAWN_DEF`, `PHASE_PLAY`). |

---

## Current Spatial Stem Reshape (`_run_transformer`)

For reference, `policy.py` currently consumes the spatial tensor via non-overlapping `PATCH_SIZE = 5` patches:

- Attack: `(B, 30, 30, 55)` -> `(B, 6, 5, 6, 5, 55)` -> `(B, 36, 1375)` -> linear `patch_proj`
- Defense: `(B, 30, 30, 54)` -> `(B, 6, 5, 6, 5, 54)` -> `(B, 36, 1350)` -> linear `patch_proj`
