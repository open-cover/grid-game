# Grid Game Replay Format Specification (`GGRP` v1.0)

A compact, versioned, little-endian binary replay format (`.ggr`, optionally gzip-compressed as `.ggr.gz`) for the asymmetric Attack/Defense VIP grid game.

## Design Goals

- **Hybrid (actions + resolved deltas):** Records every agent's chosen action *and* the resolved state changes each turn. Viewers and analytics tools can play back any historical replay accurately without running or matching the game's rules engine.
- **Forward-compatible across config changes:** Supports variable team sizes (`n_attackers`, `n_defenders`), variable board dimensions (`height × width`), variable wall budgets, 8-way step/turn expansion, and 8 reserved special actions without breaking the file format.
- **Tiny on disk:** A full 300-turn 4v4 match on a 30×30 grid is **~6 KB uncompressed** (~2 KB gzipped), ~50–100× smaller than storing full state/visibility snapshots.
- **Fast header indexing:** Outcome, team counts, board size, and turn counts live at fixed offsets in the 64-byte header so datasets can be scanned without parsing replay bodies.
- **Simple to parse:** Natural alignment throughout; straightforward in Python (`struct`) and browser JS (`DataView`).

---

## Core Invariants

1. **Endianness:** All multi-byte integers are **little-endian**.
2. **Agent Indexing:**
   - `n_agents = n_attackers + n_defenders` (max 255).
   - `0 .. n_attackers - 1` are **Attackers** (`team = 0`).
   - `n_attackers .. n_agents - 1` are **Defenders** (`team = 1`).
   - **VIP Guarantee:** Defense's first player (`agent_id = n_attackers`, Defender #0) is **always the VIP**.
3. **Turn Structure:**
   - Setup runs first (VIP placement → wall construction → guard spawns), followed by the play phase.
   - **Attack always moves first** on `play_turn = 0`. Teams strictly alternate thereafter:
     ```
     active_team = play_turn & 1   // 0 = Attack, 1 = Defense
     ```
   - Within a play turn, all living, unstunned agents on `active_team` act **simultaneously**.
4. **Coordinate Width (`coord`):**
   - If `max(height, width) <= 256`, each coordinate (`y`, `x`) is encoded as **`uint8`** (`coord_bytes = 1`).
   - Otherwise, each coordinate is encoded as **`uint16`** (`coord_bytes = 2`).
   - Coordinates are `(y, x)` with `y = 0` at the top (North) and `x = 0` at the left (West).

---

## Stable Enumerations

### Directions (`dir: uint8`)

Cardinal-first 8-way compass. Matches the current 4-way engine (`0..3`) with zero remapping while reserving `4..7` for diagonals:

| Value | Name | `(dy, dx)` | Status |
|------:|------|------------|--------|
| `0` | `N` | `(-1,  0)` | Active |
| `1` | `E` | `( 0, +1)` | Active |
| `2` | `S` | `(+1,  0)` | Active |
| `3` | `W` | `( 0, -1)` | Active |
| `4` | `NE` | `(-1, +1)` | Reserved (diagonal) |
| `5` | `SE` | `(+1, +1)` | Reserved (diagonal) |
| `6` | `SW` | `(+1, -1)` | Reserved (diagonal) |
| `7` | `NW` | `(-1, -1)` | Reserved (diagonal) |

### Play-Phase Actions (`action: uint8`)

A single `uint8` per active-team agent reserves 8 step directions, 8 turn directions, shoot, and 8 special actions (26 of 256 codes used):

| Code | Action | Notes |
|-----:|--------|-------|
| `0` | `NOOP` | Wait / pass / dead / stunned agent |
| `1..8` | `STEP_0 .. STEP_7` | Step in compass direction `code - 1` (current env uses `1..4`: N/E/S/W; `5..8` for diagonals) |
| `9..16` | `TURN_0 .. TURN_7` | Rotate to face compass direction `code - 9` (current env uses `9..12`: N/E/S/W; `13..16` reserved) |
| `17` | `SHOOT` | Fire along current facing |
| `18..25` | `SPECIAL_0 .. SPECIAL_7` | 8 reserved special actions (currently unused) |
| `26..255` | *(reserved)* | Future expansion |

> **Mapping from current `env.py` (`0..8`):**
> - Engine `0..3` (move N/E/S/W) → Replay `1..4` (`STEP_0..3`)
> - Engine `4..7` (rotate N/E/S/W) → Replay `9..12` (`TURN_0..3`)
> - Engine `8` (fire) → Replay `17` (`SHOOT`)
> - Dead or stunned active-team agents → Replay `0` (`NOOP`)

### Tile / Wall Types (`tile_type: uint8`)

Fixed to empty + the three wall types (with 4 orientations for 1-way glass):

| Value | Name | Semantics |
|------:|------|-----------|
| `0` | `EMPTY` | Passable, transparent |
| `1` | `OPAQUE` | Blocks movement and vision |
| `2` | `GLASS_2WAY` | Blocks movement, transparent both ways |
| `3` | `ONEWAY_N` | Blocks movement, see-through when looking North (`dy < 0`) |
| `4` | `ONEWAY_E` | Blocks movement, see-through when looking East (`dx > 0`) |
| `5` | `ONEWAY_S` | Blocks movement, see-through when looking South (`dy > 0`) |
| `6` | `ONEWAY_W` | Blocks movement, see-through when looking West (`dx < 0`) |

### Winner (`winner: uint8`) & Termination Reason (`termination_reason: uint8`)

| `winner` | Meaning | | `termination_reason` | Meaning |
|---------:|---------|-|---------------------:|---------|
| `0` | `NONE` (incomplete / draw) | | `0` | `INCOMPLETE` |
| `1` | `ATTACK` | | `1` | `VIP_ELIMINATED` |
| `2` | `DEFEND` | | `2` | `ALL_ATTACKERS_ELIMINATED` |
| | | | `3` | `TIMEOUT` (`max_turns` reached) |
| | | | `4` | `SEALED_FORFEIT` (illegal wall setup) |
| | | | `5` | `OTHER` |

---

## Binary File Layout

A `.ggr` file consists of five contiguous sections:

```
+--------------------------------------------------+
| 1. Fixed Header                       (64 bytes) |
+--------------------------------------------------+
| 2. Optional JSON Metadata  (meta_json_len bytes) |
+--------------------------------------------------+
| 3. Initial Attacker Spawns   (n_attackers * 3/5B)|
+--------------------------------------------------+
| 4. Setup Stream          (n_setup_steps records) |
+--------------------------------------------------+
| 5. Play Stream            (n_play_turns records) |
+--------------------------------------------------+
```

### Section 1: Fixed Header (64 bytes)

Python struct format: `<4sBBH HH BB HHHH H HHH BB H BB H BB III 12s`

| Offset | Size | Type | Field | Description |
|-------:|-----:|------|-------|-------------|
| `0` | 4 | `char[4]` | `magic` | ASCII `"GGRP"` (`0x47 0x47 0x52 0x50`) |
| `4` | 1 | `uint8` | `version_major` | `1` (breaking changes bump major) |
| `5` | 1 | `uint8` | `version_minor` | `0` (backward-compatible additions bump minor) |
| `6` | 2 | `uint16` | `flags` | Bitfield (`bit 0`: reserved/initial-grid; `bit 1`: `1` = hybrid deltas present) |
| `8` | 2 | `uint16` | `height` | Board height `H` (rows) |
| `10` | 2 | `uint16` | `width` | Board width `W` (cols) |
| `12` | 1 | `uint8` | `n_attackers` | Number of Attackers (`>= 1`) |
| `13` | 1 | `uint8` | `n_defenders` | Number of Defenders (`>= 1`; index `n_attackers` is VIP) |
| `14` | 2 | `uint16` | `atk_spawn_y0` | Attacker spawn box top (inclusive) |
| `16` | 2 | `uint16` | `atk_spawn_x0` | Attacker spawn box left (inclusive) |
| `18` | 2 | `uint16` | `atk_spawn_y1` | Attacker spawn box bottom (exclusive) |
| `20` | 2 | `uint16` | `atk_spawn_x1` | Attacker spawn box right (exclusive) |
| `22` | 2 | `uint16` | `vip_spawn_min_dist` | Chebyshev buffer from attacker spawn for VIP placement |
| `24` | 2 | `uint16` | `budget_opaque` | Initial opaque wall budget |
| `26` | 2 | `uint16` | `budget_glass_2way` | Initial 2-way glass wall budget |
| `28` | 2 | `uint16` | `budget_oneway` | Initial 1-way glass wall budget |
| `30` | 1 | `uint8` | `walls_per_setup_turn` | Nominal walls placed per setup turn |
| `31` | 1 | `uint8` | `fire_range` | Nominal weapon range in cells |
| `32` | 2 | `uint16` | `max_turns` | Gameplay turn limit |
| `34` | 1 | `uint8` | `vision_radius` | Vision ray radius in cells (for client-side LOS) |
| `35` | 1 | `uint8` | `num_rays` | DDA ray count (for client-side LOS) |
| `36` | 2 | `uint16` | `fov_half_angle_deg_x10` | FOV half-angle in tenths of a degree (e.g. `180` = `18.0°`) |
| `38` | 1 | `uint8` | `winner` | Winner code (`0..2`) |
| `39` | 1 | `uint8` | `termination_reason` | Termination reason code (`0..5`) |
| `40` | 4 | `uint32` | `n_setup_steps` | Number of records in Section 4 |
| `44` | 4 | `uint32` | `n_play_turns` | Number of records in Section 5 |
| `48` | 4 | `uint32` | `meta_json_len` | Byte length of Section 2 (`0` if omitted) |
| `52` | 12 | `uint8[12]` | `reserved` | Zero-filled; reserved for future minor versions |

### Section 2: Optional JSON Metadata (`meta_json_len` bytes)

UTF-8 JSON object (no null terminator) for non-structural metadata that shouldn't require schema changes:
```json
{
  "seed": 42,
  "atk_policy": "ckpt_iter_50000_ema",
  "def_policy": "ckpt_iter_50000_ema",
  "rules_version": "0.1",
  "created_at": "2026-12-15T16:00:00Z"
}
```
Parsers that don't need metadata can simply skip `meta_json_len` bytes.

### Section 3: Initial Attacker Spawns

Repeated `n_attackers` times (for `agent_id = 0 .. n_attackers - 1`), all starting `alive = true`, `stun = 0`, `fire_cd = 0`:

| Field | Type | Description |
|-------|------|-------------|
| `y` | `coord` | Starting row |
| `x` | `coord` | Starting col |
| `facing` | `uint8` | Starting direction (`dir` enum) |

Defenders (`n_attackers .. n_agents - 1`) start `alive = false` until placed during Section 4.

### Section 4: Setup Stream (`n_setup_steps` records)

Each setup step corresponds to one setup turn (allowing viewers to scrub through VIP placement, wall building, and guard placement). Each record begins with `step_type: uint8`:

| `step_type` | Name | Payload | Effect |
|------------:|------|---------|--------|
| `0x01` | `SETUP_PLACE_VIP` | `y: coord`, `x: coord`, `facing: uint8` | Places agent `n_attackers` (VIP), sets `alive = true` |
| `0x02` | `SETUP_WALL_BATCH` | `count: uint8`, then `count` × `(y: coord, x: coord, tile_type: uint8)` | Sets `grid[y, x] = tile_type` and decrements matching wall budget |
| `0x03` | `SETUP_SPAWN_DEF` | `agent_id: uint8`, `y: coord`, `x: coord`, `facing: uint8` | Places defender `agent_id`, sets `alive = true` |
| `0x04` | `SETUP_NOOP` | *(empty)* | Explicit empty setup turn |

If Defense forfeits during wall setup, `n_play_turns = 0`, `winner = 1 (ATTACK)`, and `termination_reason = 4 (SEALED_FORFEIT)`.

### Section 5: Play Stream (`n_play_turns` records)

For each `play_turn = 0 .. n_play_turns - 1`:
- `active_team = play_turn & 1` (`0 = Attack`, `1 = Defense`)
- `active_count = n_attackers` if `active_team == 0` else `n_defenders`

Each turn record has the layout:

| Field | Type | Description |
|-------|------|-------------|
| `actions` | `uint8[active_count]` | Action code (`action` enum) for each agent on `active_team`, in agent-index order |
| `n_deltas` | `uint16` | Number of resolved delta records for this turn |
| `deltas` | `Delta[n_deltas]` | Tagged state changes / visual events that occurred on this turn |

#### Delta Records (`op: uint8` + payload)

Deltas are applied in order to transition from turn `t` to turn `t + 1`. Because they encode *outcomes*, the viewer never needs to re-simulate movement collision, melee, line-of-fire, stun, or future special rules.

| `op` | Name | Payload | Description |
|-----:|------|---------|-------------|
| `0x01` | `DELTA_MOVE` | `agent_id: u8`, `y: coord`, `x: coord` | Agent's new position |
| `0x02` | `DELTA_FACE` | `agent_id: u8`, `facing: u8` | Agent's new facing (`dir` enum) |
| `0x03` | `DELTA_ALIVE` | `agent_id: u8`, `alive: u8` | `0 = eliminated`, `1 = alive` (supports future revive) |
| `0x04` | `DELTA_STUN` | `agent_id: u8`, `stun: u8` | New remaining stun turns |
| `0x05` | `DELTA_FIRE_CD` | `agent_id: u8`, `fire_cd: u8` | New remaining fire cooldown turns |
| `0x06` | `DELTA_TILE` | `y: coord`, `x: coord`, `tile_type: u8` | Board tile mutated during play (e.g. destructible walls / specials) |
| `0x07` | `DELTA_SHOT` | `shooter_id: u8`, `end_y: coord`, `end_x: coord`, `hit_agent_id: u8` | Visual/event record of a fired ray (`hit_agent_id = 0xFF` on miss) |
| `0x08` | `DELTA_SPECIAL` | `agent_id: u8`, `special_id: u8`, `target_y: coord`, `target_x: coord`, `aux: u8` | Visual/event record for `SPECIAL_0..7` |
| `0x80..0xFF` | `EXT_*` | `len: u8`, `data: u8[len]` | Length-prefixed extension deltas; v1.0 readers skip `len` bytes safely |

---

## Derived State (Vision, Fog-of-War & Heatmaps)

To keep replays compact, per-turn visibility bitmasks (`N_AGENTS × H × W`) and heatmaps are **not** stored in the file (storing them would add ~270 KB per 300-turn game). Instead:

- **Visibility (`vis`):** Deterministically computed on the fly from `(grid, pos, facing, alive)` using the header's `vision_radius`, `fov_half_angle_deg_x10`, and `num_rays` with the 4-connected supercover DDA algorithm (`vision.py`).
- **Explored map (`atk_explored`):** Cumulative union of Attack's visibility across play turns.
- **Gunfire / last-seen heatmaps:** Optionally reconstructed from `vis` + `DELTA_SHOT` events.

---

## Size Estimate (30×30, 4v4, 300 Play Turns)

| Section | Calculation | Size |
|---------|-------------|-----:|
| Fixed Header | `64 B` | 64 B |
| JSON Metadata | Typical seed + checkpoint tags | ~120 B |
| Attacker Spawns | `4 × 3 B` | 12 B |
| Setup Stream | 1 VIP (`4 B`) + 57 wall batches (`57 × 14 B`) + 3 guards (`3 × 5 B`) | 817 B |
| Play Stream | 300 turns × (`4 B` actions + `2 B` count + ~4 deltas × `3 B`) | ~5,400 B |
| **Total (raw)** | | **~6.4 KB** |
| **Total (gzipped)** | | **~2.0 KB** |
