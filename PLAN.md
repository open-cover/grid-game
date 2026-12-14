# PLAN — Asymmetric Attack/Defense Grid Game for Pure-GPU (JAX) RL

## Goal
Quickly create an environment where competent agents emerge that are compelling to watch ("ant farm"), and where the strategy is actually interesting. Writing the rules and training harness is cheap, but the training run is not, so the design needs to be right before training.

## Loose description (from the user)
- An asymmetric 1v1 (team vs team), imperfect-information, 2D grid (cell) game.
- Each team has a handful of actors ("dudes"). **Every actor on both sides acts every env step, simultaneously.**
- **Attack/defense asymmetry:**
  - Attack benefits from and makes use of **tactics** (combat, flanking).
  - Defense is more **strategic**: information (concealment, bluffing) and planning.
- **Defense's core gameplay:** placing artifacts on their side of the map, in particular **walls**. Some block vision both ways, and some are **one-way** (you can see through from one side only).
- **Time limit:** forces attack to be aggressive, and rewards defense for wasting time with deception.
- **Movement:** each step a dude either moves to an adjacent cell **or** turns. Dudes have an **orientation** that determines what is visible around them and what is hidden.
- Dudes are **more vulnerable from directions they can't see.**
- **Combat (tentative):** a dude can spend its step shooting a short ray (a few cells long) in the direction it's facing. If the ray hits an enemy who is **not looking at the shooter**, that enemy dies. Facing the attacker defends against the attack.
- **Open question:** should shooting be committal? Options: you can't move afterward, and/or it makes a "sound" that reveals your direction or exact location, possibly from far away.
- The user has more mechanics in mind that build on this core, but wants to settle the core and other aspects first.

## Design suggestions raised so far (not yet decided)
1. **Hidden objective:** defense secretly picks 1 real site out of K candidates (say 3). Attack wins by holding or touching it. Defense wins on timeout or by killing all attackers. This makes bluffing and decoys meaningful.
2. **Setup phase:** defenders place walls from a budget (opaque, one-way, decoys) while attackers are frozen or blind. Built into the same env with a phase flag and a "place in front" action.
3. **Simultaneous resolution order:** turns, then moves, then shots, judged on facing after the turn.
4. **Head-on rule:** frontal hit = stun/knockback (preferred), or nothing, or both die on the same-step trade.
5. **Shooting cost:** sound reveals the shooter's cell for 1–2 steps, plus a cooldown. Optional footstep noise, with standing still silent.
6. **Vision:** a 90° or 180° cone, radius about 5–7, plus rear awareness of radius 1. Precomputed ray lookup tables. One-way walls stored as per-direction opacity bits.
7. **Asymmetry levers:** more attackers than defenders (for example 5v3), no respawn.
8. **RL:**
   - Memory is required: GRU, or "last seen" maps in the observation.
   - Shared team vision with a shared-weight policy per side.
   - Two separate networks, with a pool of past opponent snapshots.
   - Win/loss reward. Don't shape on distance to the objective.
   - First run around 24×24, 3–5 agents per side, episodes of 150–250 steps.

### Open questions
- Hidden objective with decoys: yes or no?
- Frontal hit outcome: stun, nothing, or trade?
- Vision shared per team, or per dude?

---

## Related work to research / steal from

### Video games
- **Rainbow Six Siege.** Closest overall match. Prep phase, reinforcing walls, choosing among several sites, drone scouting, attackers lose on time, destructible walls. Look up: soft vs hard walls, one-way mirrors (Mira's Black Mirror), the drone phase as a pure information phase.
- **Counter-Strike / Valorant.** Two bomb sites force defenders to split and guess, fake pushes. Valorant: smokes, one-way smokes, recon reveals. Gunfire on the minimap ≈ shooting makes sound.
- **Monaco / Invisible, Inc.** Grid stealth, vision cones, guards blind behind them. Invisible, Inc.: turn-based, cones, hidden info, a rising alarm level as time pressure.
- **Commandos / Desperados / Shadow Tactics.** View cones drawn on the ground, attacks from behind, noise radii. A template for rendering.
- **Door Kickers.** Top-down breaching with facing and FOV. Units facing away lose. A planning phase followed by execution.
- **Teleglitch / Nuclear Throne / Hotline Miami.** Fog and LOS as the core feel. One-hit kills, enemies drawn by noise.
- **Frozen Synapse.** Closest *mechanically*. Simultaneous-turn 1v1, a handful of units, lethal LOS combat, facing/aim matters. Look up "prime" mode and the light/dark variants.
- **Spy Party.** Asymmetric 1v1 built entirely on bluffing. Good for deception design.
- **Dead by Daylight / Evolve / Natural Selection.** How designers balanced asymmetric sides.
- **Roguelikes with stealth (Cogmind, DCSS).** Grid shadowcasting, noise propagation. Look up "shadowcasting FOV."

### Board / tabletop games
- **Stratego.** Hidden identities and bluffing over where the key piece is. The hidden objective = "flag."
- **Kriegspiel / Dark Chess.** Imperfect-information chess where you see only what your pieces see.
- **Fury of Dracula / Scotland Yard / Letters from Whitechapel.** Hidden movement, hunting, partial reveals. Scotland Yard's periodic reveals ≈ gunfire sound.
- **Battleship.** The degenerate case: hidden placement, then search.
- **Space Hulk.** Facing matters, corridors, "blips" (unknown contacts that may be decoys), asymmetric, timer. Very close.

### Real-world doctrine
- **Defense in depth, kill zones, fatal funnels** (CQB / room clearing). Arranging terrain so attackers expose their backs and sides.
- **Military deception:** dummy tanks, Operation Fortitude, Maskirovka. ≈ decoy sites.
- **Castle design:** murder holes and arrow slits = one-way vision and fire.

### RL / AI research
- **OpenAI Hide-and-Seek (2019).** Hiders built forts from movable walls in a prep phase, and seekers learned counters (box surfing). Emergent autocurricula.
- **DeepMind Capture the Flag (Quake III, "For the Win").** Population-based training, team play, partial observability.
- **AlphaStar league training.** Handling self-play cycling with exploiters and a league of past snapshots.
- **Neural MMO.** A many-agent grid world. Reference for rendering and scale.
- **SMAC / SMACv2, JaxMARL.** MARL benchmarks. JaxMARL is the reference for pure-JAX multi-agent envs and training loops.
- **Craftax / Jumanji / Pgx.** JAX env libraries. Pgx has imperfect-information games. Craftax shows a rich, fast grid env.
- **Hanabi / poker (Libratus, ReBeL) / DeepNash (Stratego).** Imperfect-information game theory. DeepNash is especially relevant to bluffing.
- **Emergent tool use / autocurricula papers.** Why asymmetric self-play produces a sequence of strategies worth watching.

### Top 5 to start with
1. Rainbow Six Siege
2. Frozen Synapse
3. Space Hulk
4. OpenAI Hide-and-Seek
5. JaxMARL
