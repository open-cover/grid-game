# DESIGN & PLAN — Asymmetric Attack/Defense Grid Game (Pure-JAX RL)

## Goal
Build a fast, pure-JAX asymmetric grid environment where competent agents emerge that are **compelling to spectate ("ant farm")** and exhibit genuine tactics (flanking, room clearing, ambush) and strategy (architecture, concealment, misdirection). Writing rules is cheap; RL training runs are expensive—so core mechanics and degenerate-strategy risks need to be understood before committing to long runs.

---

## Current Mechanics (Implemented)

### Board & Teams
- **Grid:** `30x30` (`config.py`). Attackers spawn in `[1:SPAWN_SIZE-1, 1:SPAWN_SIZE-1]` (`SPAWN_SIZE = 6`).
- **Teams:** `4v4` (`N_ATTACKERS = 4`, `N_DEFENDERS = 4`). Defender #0 (`VIP_INDEX = 4`) is the **visible, unarmed VIP**; the other 3 defenders are armed **Guards**.
- **Win conditions:**
  - **Attack wins** by eliminating the VIP (or if Defense forfeits during wall setup by sealing off the VIP or leaving fewer than `N_DEFENDERS - 1` reachable guard cells).
  - **Defense wins** if the VIP survives `max_turns` (`DEFAULT_MAX_TURNS = 300`, i.e., 150 turns per side) or all Attackers are eliminated.

### Episode Phases (4 Phases)
0. **`PHASE_PLACE_VIP` (Attack, 1 turn):** Attack chooses the VIP's starting cell and facing outside the attacker spawn + `VIP_SPAWN_MIN_DIST` (`8` Chebyshev cells) buffer zone, ensuring room for walls between spawn and the VIP. Attack retains an initial `1.0` ping on `atk_vip_heat` at the VIP's starting cell when play begins.
1. **`PHASE_WALLS` (Defense):** Defense places fixed per-type wall budgets in batches of `WALLS_PER_SETUP_TURN` (`4`): `180` opaque → `24` 2-way glass → `24` 1-way glass (4 orientations). Walls cannot be placed in attacker spawn or on the VIP's cell. Once budgets reach 0, a 4-neighbor flood-fill (`FLOOD_FILL_STEPS = 250`) checks reachability from attacker spawn; sealing off the VIP or leaving too few guard cells forfeits immediately.
2. **`PHASE_SPAWN_DEF` (Defense, `N_DEFENDERS - 1` turns):** Defense places its remaining 3 guards (cell + facing) on distinct reachable empty cells outside attacker spawn.
3. **`PHASE_PLAY` (Alternating team turns: Attack → Defense → ...):** Every living, unstunned agent on the active team acts simultaneously:
   - `0..3`: Move N/E/S/W (keeps current facing).
   - `4..7`: Rotate to face N/E/S/W.
   - `8`: Fire along facing ray (range `FIRE_RANGE = 3`, blocked by any wall/glass, and optionally by living teammates via `ALLIES_BLOCK_FIRE = False`, never dealing friendly fire).

### Combat & Information
- **Directional lethality:** Firing kills the VIP from any angle, and kills non-VIP enemies **only when they are not facing the shooter**. Head-on shots do nothing.
- **Asymmetric fire costs:** Attackers have `ATK_FIRE_STUN = 0`, `ATK_FIRE_COOLDOWN = 1`. Defense Guards have `DEF_FIRE_STUN = 1`, `DEF_FIRE_COOLDOWN = 2` (anti-camp / tradeable). Firing stamps a `1.0` gunfire ping onto the opposing team's enemy heatmap.
- **Breach / melee:** Attackers can step onto a living Defender's cell to kill them regardless of orientation (Defenders are blocked by living enemies).
- **Vision (2D Grid DDA):** Branchless precomputed 4-connected DDA rays (`vision.py`, `VISION_RADIUS = 10`, `FOV_HALF_ANGLE_DEG = 18.0` → 36° cone, `NUM_RAYS = 29`) with exact-corner supercover so rays cannot leak diagonally across touching opaque walls.
- **Observations (`policy.py`):** Shared team vision + permanent `atk_explored` terrain memory + decaying last-seen heatmaps (`HEATMAP_DECAY = 0.85`, cleared on live sight) + **4 live-only spatial channels for visible enemy facing (N/E/S/W)** (`OBS_CHANNELS = 17`).

### Policy Architecture
- Lightweight pure-JAX `5x5` patchify stem (`36` spatial tokens) + `4` active-team entity tokens (`10` features each, including fractional `fire_cd`) + `1` context token (`9` features: 4-phase one-hot, budget fracs, spawn progress, time frac) → Pre-LN Multi-Head Self-Attention + MLP → 3 readout heads (`action_head`, `wall_head`, `spawn_head`).

---

## Caveats & Watch-Outs (Degenerate / Uncompelling Strategies)

These are known failure modes and emergent exploits to watch for once RL training begins. They are split between **tunable parameters** (adjustable without retraining or with minor tweaks) and **structural design questions** (changes that alter rules/observations and require retraining).

### Tunable Parameters / Easy Levers
1. **Unwinnable snake-maze stall:** With `228` walls and `DEFAULT_MAX_TURNS = 300` (only `150` attacker moves), Defense can build a legal, reachable 200+ step boustrophedon corridor (`< FLOOD_FILL_STEPS = 250`) and win by timeout with zero combat. *Fix:* reduce wall budget and/or increase `max_turns`.
2. **Spawn-choke / spawn-camping:** Defense can wall right up to `[0:6, 0:6]` and park guards immediately outside a single 1-wide exit, leaving 90% of the map unused. *Fix:* enforce a minimum distance from attacker spawn for guard spawns (and optionally a small wall buffer).
3. **Forced 2-way glass dumping:** Because Defense must place all `24` two-way glass tiles, RL may dump unwanted glass in dead corners or behind opaque walls where it won't leak sightlines to Attack. *Fix:* tune budgets or allow early setup termination.
4. **Setup batch size vs. throughput:** `WALLS_PER_SETUP_TURN = 4` was chosen for setup speed; switching to `1` wall per turn is cleaner architecturally but multiplies setup policy forward passes by 4×.
5. **Single-file corridor stutter:** Same-team movement checks pre-move occupancy (`hits_existing`), so teammates cannot step into a cell an ally just vacated (halving squad speed in 1-wide corridors) and adjacent allies cannot swap. Removing same-team collision fixes this cleanly, but requires deciding how stacked units interact with combat (single-target vs. cleave) and viewer readability.

### Structural Design Questions
6. **"Zombie breach" (melee vs. gun balance + crab-walking):** Because head-on gunfire does nothing, Attacker melee insta-kills from any angle silently with no cooldown/stun, and movement preserves facing (full-speed strafing/backpedaling), Attackers can face a Guard to become gunshot-immune and march straight into them. *Possible remedies:* head-on stun/knockback instead of no-op, restricting/removing angle-free melee, or penalizing off-facing movement.
7. **"Benny Hill" VIP kiting loop:** The VIP moves at the same speed as Attackers with full map knowledge and shared vision through glass, allowing Defense to build loops and kite indefinitely. Could still produce interesting emergent chases—worth observing in RL before constraining VIP mobility.
8. **Alternating turns & tight FOV artifacts:** I-go-you-go turns allow unreactable corner-step melee kills (versus simultaneous resolution), and a 36° cone with zero 1-cell peripheral awareness makes units blind to adjacent enemies.
9. **Offense placing the VIP (`PHASE_PLACE_VIP`):** Solves Defense parking the VIP in the far corner to burn time, and creates an interesting dynamic where Defense must wall off the direct route and potentially escort/evacuate the VIP into the outfield. Watch for the inverse degenerate case: Attack always placing the VIP right on the `VIP_SPAWN_MIN_DIST` boundary so every match collapses into the same mid-near band.
10. **Asymmetric team sizes:** Currently `policy.py` assumes `N_ATTACKERS == N_DEFENDERS` in entity slicing; supporting asymmetric teams (e.g., 5v3) cleanly without JAX recompilation requires padding entity tokens to static `MAX_TEAM_SIZE`.

---

## Related Work & Inspiration
- **Video games:** *Rainbow Six Siege* (prep phase, one-way mirrors, time pressure), *Frozen Synapse* (small-squad lethal LOS & facing), *Door Kickers* (CQB breaching & FOV), *Counter-Strike / Valorant* (site fakes, gunfire pings), *Invisible, Inc.* (grid stealth, cones, rising pressure).
- **Board / tabletop:** *Space Hulk* (corridors, facing, asymmetric timer), *Stratego* (bluffing / hidden flag), *Scotland Yard* (periodic reveals ≈ gunfire pings).
- **RL / AI:** *OpenAI Hide-and-Seek* (prep-phase fort building & emergent counters), *JaxMARL* (pure-JAX multi-agent envs), *AlphaStar* (league / snapshot pool to prevent self-play cycling), *DeepNash* (imperfect-information bluffing).
