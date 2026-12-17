"""Lightweight HTTP server with in-memory turn history for the JAX grid dashboard.

- No external web framework required (uses stdlib ThreadingHTTPServer).
- History stores bit-packed visibility and compact uint8 grids to stay RAM friendly.
- Regressive turns (t <= latest) are served directly from history without polling the net.
"""

import argparse
import base64
import glob
import json
import os
import pickle
import re
import subprocess
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import jax
import numpy as np

from config import (
    GRID_SIZE,
    SPAWN_SIZE,
    VIP_SPAWN_MIN_DIST,
    MAX_ATTACKERS,
    MAX_DEFENDERS,
    N_ATTACKERS,
    N_DEFENDERS,
    N_AGENTS,
    VIP_INDEX,
    N_WALL_TYPES,
    PHASE_PLACE_VIP,
    PHASE_WALLS,
    PHASE_SPAWN_DEF,
    PHASE_PLAY,
    WALLS_PER_SETUP_TURN,
    WALL_BUDGET,
    WALL_SETUP_TURNS,
    TOTAL_SETUP_TURNS,
    DEFAULT_MAX_TURNS,
    DEF_PLACES_VIP,
    DEF_BLOCKER_TURNS,
    DEF_BLOCKER_MAX_TURNS,
)
from env import (
    reset as env_reset,
    step as env_step,
    is_blocker_mask,
    active_wall_bucket,
    valid_vip_spawn_mask,
    valid_wall_cell_mask,
    valid_wall_adj_mask,
    valid_defender_spawn_mask,
)
from policy import NET_SIZES, NetConfig, init_policy_params, sample_actions

VIEWER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "viewer", "index.html"
)
MAX_JUMP_STEPS = 2000


@partial(jax.jit, static_argnames=("def_places_vip",))
def _jit_reset(
    key, max_turns, wall_budget, n_attackers, n_defenders, def_places_vip=DEF_PLACES_VIP
):
    return env_reset(
        key,
        max_turns=max_turns,
        wall_budget=wall_budget,
        n_attackers=n_attackers,
        n_defenders=n_defenders,
        def_places_vip=def_places_vip,
    )


@jax.jit
def _jit_step_manual(state, actions):
    return env_step(state, actions)


def _make_jit_step_policy(net_cfg: NetConfig):
    @jax.jit
    def _jit_step_policy(state, params, key):
        actions = sample_actions(params, state, key, cfg=net_cfg)
        next_state = env_step(state, actions)
        return next_state, actions

    return _jit_step_policy


def _pack_bits(arr) -> str:
    b = np.asarray(jax.device_get(arr), dtype=np.bool_)
    packed = np.packbits(b.reshape(-1), bitorder="little")
    return base64.b64encode(packed.tobytes()).decode("ascii")


def _pack_u8_unit(arr) -> str:
    f = np.asarray(jax.device_get(arr), dtype=np.float32)
    u8 = np.rint(np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8)
    return base64.b64encode(u8.tobytes()).decode("ascii")


def _pack_frame(
    state, last_actions=None, prev_phase=None, prev_def_placed=None
) -> dict:
    pos = np.asarray(jax.device_get(state.pos), dtype=np.int32).tolist()
    facing = np.asarray(jax.device_get(state.facing), dtype=np.int32).tolist()
    alive = np.asarray(jax.device_get(state.alive), dtype=np.bool_).tolist()
    dead = np.asarray(jax.device_get(state.dead), dtype=np.bool_).tolist()
    blocker = np.asarray(
        jax.device_get(is_blocker_mask(state)), dtype=np.bool_
    ).tolist()
    rot_cd = np.asarray(jax.device_get(state.rot_cd), dtype=np.int32).tolist()
    move_cd = np.asarray(jax.device_get(state.move_cd), dtype=np.int32).tolist()
    stationary_turns = np.asarray(
        jax.device_get(state.stationary_turns), dtype=np.int32
    ).tolist()
    budget = np.asarray(jax.device_get(state.budget), dtype=np.int32).tolist()
    grid_u8 = np.asarray(jax.device_get(state.grid), dtype=np.uint8)
    grid_b64 = base64.b64encode(grid_u8.tobytes()).decode("ascii")
    vis_b64 = _pack_bits(state.vis)
    atk_explored_b64 = _pack_bits(state.atk_explored)
    reachable_b64 = _pack_bits(state.reachable)
    wall_group_b64 = _pack_bits(state.wall_group)
    atk_def_possible_b64 = _pack_bits(state.atk_def_possible)
    def_atk_possible_b64 = _pack_bits(state.def_atk_possible)
    atk_vip_possible_b64 = _pack_bits(state.atk_def_possible[0])
    atk_vis_recency_b64 = _pack_u8_unit(state.atk_vis_recency)
    def_vis_recency_b64 = _pack_u8_unit(state.def_vis_recency)
    atk_eh = np.asarray(jax.device_get(state.atk_enemy_heat), dtype=np.float32)
    def_eh = np.asarray(jax.device_get(state.def_enemy_heat), dtype=np.float32)
    atk_enemy_heat_b64 = _pack_u8_unit(
        np.max(atk_eh[1:], axis=(0, 1))
        if atk_eh.shape[0] > 1
        else np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
    )
    atk_vip_heat_b64 = _pack_u8_unit(np.max(atk_eh[0], axis=0))
    def_enemy_heat_b64 = _pack_u8_unit(np.max(def_eh, axis=(0, 1)))

    last_placed = None
    last_spawned = None
    last_actions_list = None
    if last_actions is not None:
        acts_np = np.asarray(last_actions, dtype=np.int32)
        if prev_phase == PHASE_WALLS:
            placed = []
            for idx in acts_np[:WALLS_PER_SETUP_TURN].tolist():
                variant = idx % N_WALL_TYPES
                cell = idx // N_WALL_TYPES
                placed.append([cell // GRID_SIZE, cell % GRID_SIZE, variant + 1])
            last_placed = placed
        elif prev_phase in (PHASE_PLACE_VIP, PHASE_SPAWN_DEF):
            idx = int(acts_np[0])
            f = idx % 4
            cell = idx // 4
            last_spawned = [
                cell // GRID_SIZE,
                cell % GRID_SIZE,
                f,
                prev_phase == PHASE_PLACE_VIP,
            ]
        else:
            last_actions_list = acts_np.tolist()

    return {
        "turn": int(state.turn),
        "play_turn": int(state.play_turn),
        "phase": int(state.phase),
        "budget": budget,
        "def_placed": int(state.def_placed),
        "active_team": int(state.active_team),
        "winner": int(state.winner),
        "done": bool(state.done),
        "pos": pos,
        "facing": facing,
        "alive": alive,
        "dead": dead,
        "blocker": blocker,
        "rot_cd": rot_cd,
        "move_cd": move_cd,
        "stationary_turns": stationary_turns,
        "n_attackers": int(state.n_attackers),
        "n_defenders": int(state.n_defenders),
        "last_actions": last_actions_list,
        "last_placed": last_placed,
        "last_spawned": last_spawned,
        "grid_b64": grid_b64,
        "vis_b64": vis_b64,
        "atk_explored_b64": atk_explored_b64,
        "reachable_b64": reachable_b64,
        "wall_group_b64": wall_group_b64,
        "atk_def_possible_b64": atk_def_possible_b64,
        "def_atk_possible_b64": def_atk_possible_b64,
        "atk_vip_possible_b64": atk_vip_possible_b64,
        "atk_vis_recency_b64": atk_vis_recency_b64,
        "def_vis_recency_b64": def_vis_recency_b64,
        "atk_enemy_heat_b64": atk_enemy_heat_b64,
        "atk_vip_heat_b64": atk_vip_heat_b64,
        "def_enemy_heat_b64": def_enemy_heat_b64,
    }


def _latest_checkpoint(watch_dir: str) -> str:
    if not watch_dir or not os.path.isdir(watch_dir):
        return ""
    paths = glob.glob(os.path.join(watch_dir, "ckpt*.pkl"))
    if not paths:
        return ""

    def _ckpt_num(p: str) -> int:
        m = re.search(r"ckpt(\d+)\.pkl$", os.path.basename(p))
        return int(m.group(1)) if m else -1

    return max(paths, key=lambda p: (_ckpt_num(p), os.path.getmtime(p)))


class GameSession:
    def __init__(
        self,
        seed: int = 0,
        max_turns: int = DEFAULT_MAX_TURNS,
        checkpoint: str = "",
        watch_dir: str = "",
        weights: str = "ema",
    ):
        self.lock = threading.Lock()
        self.seed = seed
        self.max_turns = max(1, int(max_turns))
        self.checkpoint = checkpoint
        self.watch_dir = watch_dir
        self.weights = weights
        self.loaded_path = ""
        self.loaded_mtime = 0.0
        self.loaded_iter = None
        self.loaded_params = None
        self.net_cfg = NET_SIZES["tiny"]
        self._jit_step_policy = None
        init_ckpt = checkpoint or _latest_checkpoint(watch_dir)
        if init_ckpt:
            self._load_ckpt(init_ckpt)
        else:
            self._jit_step_policy = _make_jit_step_policy(self.net_cfg)
        self.params = None
        self.state = None
        self.rng_key = None
        self.wall_budget = list(WALL_BUDGET)
        self.n_attackers = N_ATTACKERS
        self.n_defenders = N_DEFENDERS
        self.def_places_vip = bool(DEF_PLACES_VIP)
        self.wall_setup_turns = WALL_SETUP_TURNS
        self.setup_turns = TOTAL_SETUP_TURNS
        self.history: list[dict] = []
        self.setup_states: dict[int, tuple] = {}
        self.reset(seed, self.max_turns)

    def _load_ckpt(self, path: str) -> bool:
        try:
            mtime = os.path.getmtime(path)
            if path == self.loaded_path and mtime == self.loaded_mtime:
                return False
            with open(path, "rb") as f:
                ck = pickle.load(f)
        except Exception as exc:
            print(f"Warning: could not load {path}: {exc}", flush=True)
            return False
        nc = dict(ck["net_config"])
        nc["use_bf16"] = nc.get("use_bf16", False) and (jax.default_backend() == "gpu")
        new_cfg = NetConfig(**nc)
        key_name = (
            "ema_params" if (self.weights == "ema" and "ema_params" in ck) else "params"
        )
        self.loaded_params = jax.device_put(ck[key_name])
        self.loaded_path = path
        self.loaded_mtime = mtime
        self.loaded_iter = ck.get("it", None)
        if self._jit_step_policy is None or new_cfg != self.net_cfg:
            self.net_cfg = new_cfg
            self._jit_step_policy = _make_jit_step_policy(self.net_cfg)
        print(
            f"Loaded checkpoint {path} ({key_name}, iter={self.loaded_iter}, "
            f"embed_dim={self.net_cfg.embed_dim}, layers={self.net_cfg.num_layers})",
            flush=True,
        )
        return True

    def _maybe_reload_latest(self):
        if self.watch_dir:
            latest = _latest_checkpoint(self.watch_dir)
            if latest:
                self._load_ckpt(latest)

    def reset(
        self,
        seed: int,
        max_turns: int | None = None,
        wall_budget: list[int] | tuple[int, int, int] | None = None,
        n_attackers: int | None = None,
        n_defenders: int | None = None,
        def_places_vip: bool | None = None,
    ) -> dict:
        with self.lock:
            self._maybe_reload_latest()
            self.seed = int(seed)
            if max_turns is not None:
                self.max_turns = max(1, int(max_turns))
            if n_attackers is not None:
                self.n_attackers = max(1, min(MAX_ATTACKERS, int(n_attackers)))
            if n_defenders is not None:
                self.n_defenders = max(1, min(MAX_DEFENDERS, int(n_defenders)))
            if def_places_vip is not None:
                self.def_places_vip = bool(def_places_vip)
            max_total_walls = max(
                0, GRID_SIZE * GRID_SIZE - SPAWN_SIZE * SPAWN_SIZE - self.n_defenders
            )
            if wall_budget is not None and len(wall_budget) == 3:
                remaining = max_total_walls
                clamped = []
                for v in wall_budget:
                    c = max(0, min(int(v), remaining))
                    clamped.append(c)
                    remaining -= c
                self.wall_budget = clamped
            else:
                remaining = max_total_walls
                clamped = []
                for v in self.wall_budget:
                    c = max(0, min(int(v), remaining))
                    clamped.append(c)
                    remaining -= c
                self.wall_budget = clamped
            self.max_total_walls = max_total_walls
            self.wall_setup_turns = (
                sum(self.wall_budget) + WALLS_PER_SETUP_TURN - 1
            ) // WALLS_PER_SETUP_TURN
            self.setup_turns = (
                (1 if self.def_places_vip else 0)
                + self.wall_setup_turns
                + (self.n_defenders - 1)
            )
            key = jax.random.PRNGKey(self.seed)
            k_env, k_pol, k_run = jax.random.split(key, 3)
            self.params = (
                self.loaded_params
                if self.loaded_params is not None
                else init_policy_params(k_pol, self.net_cfg)
            )
            self.state = _jit_reset(
                k_env,
                self.max_turns,
                np.asarray(self.wall_budget, dtype=np.int32),
                np.int32(self.n_attackers),
                np.int32(self.n_defenders),
                def_places_vip=self.def_places_vip,
            )
            self.rng_key = k_run
            frame0 = _pack_frame(self.state, last_actions=None)
            self.history = [frame0]
            self.setup_states = {}
            if int(self.state.phase) != PHASE_PLAY and not bool(self.state.done):
                self.setup_states[0] = (self.state, self.rng_key)
            return self._meta_payload(frame0, from_history=False)

    def get_meta(self) -> dict:
        with self.lock:
            frame = self.history[-1]
            return self._meta_payload(frame, from_history=True)

    def _meta_payload(self, frame: dict, from_history: bool) -> dict:
        return {
            "seed": self.seed,
            "grid_size": GRID_SIZE,
            "spawn_size": SPAWN_SIZE,
            "vip_spawn_min_dist": VIP_SPAWN_MIN_DIST,
            "n_attackers": N_ATTACKERS,
            "n_defenders": N_DEFENDERS,
            "ep_attackers": self.n_attackers,
            "ep_defenders": self.n_defenders,
            "n_agents": N_AGENTS,
            "vip_index": VIP_INDEX,
            "wall_setup_turns": self.wall_setup_turns,
            "setup_turns": self.setup_turns,
            "def_places_vip": self.def_places_vip,
            "blocker_turns": DEF_BLOCKER_TURNS,
            "blocker_max_turns": DEF_BLOCKER_MAX_TURNS,
            "initial_budget": list(self.wall_budget),
            "max_total_walls": self.max_total_walls,
            "max_turns": self.max_turns,
            "max_turn": len(self.history) - 1,
            "checkpoint": (
                os.path.basename(self.loaded_path) if self.loaded_path else ""
            ),
            "checkpoint_iter": self.loaded_iter,
            "from_history": from_history,
            "frame": frame,
        }

    def get_turn(self, target_turn: int) -> dict:
        with self.lock:
            total_limit = self.setup_turns + self.max_turns
            target_turn = max(0, min(int(target_turn), total_limit))
            latest = len(self.history) - 1
            if target_turn <= latest:
                return {
                    "max_turn": latest,
                    "max_turns": self.max_turns,
                    "from_history": True,
                    "frame": self.history[target_turn],
                }

            steps_needed = min(target_turn - latest, MAX_JUMP_STEPS)
            for _ in range(steps_needed):
                if bool(self.state.done):
                    break
                prev_phase = int(self.state.phase)
                prev_def_placed = int(self.state.def_placed)
                self.rng_key, k_step = jax.random.split(self.rng_key)
                self.state, acts = self._jit_step_policy(
                    self.state, self.params, k_step
                )
                frame = _pack_frame(
                    self.state,
                    last_actions=jax.device_get(acts),
                    prev_phase=prev_phase,
                    prev_def_placed=prev_def_placed,
                )
                self.history.append(frame)
                if int(self.state.phase) != PHASE_PLAY and not bool(self.state.done):
                    self.setup_states[len(self.history) - 1] = (
                        self.state,
                        self.rng_key,
                    )

            new_latest = len(self.history) - 1
            return {
                "max_turn": new_latest,
                "max_turns": self.max_turns,
                "from_history": False,
                "frame": self.history[new_latest],
            }

    def get_turns_batch(self, start: int, count: int = 32) -> dict:
        with self.lock:
            total_limit = self.setup_turns + self.max_turns
            start = max(0, min(int(start), total_limit))
            count = max(1, min(int(count), 64))
            target = min(start + count - 1, total_limit)
            latest = len(self.history) - 1
            if target > latest:
                steps_needed = min(target - latest, MAX_JUMP_STEPS)
                for _ in range(steps_needed):
                    if bool(self.state.done):
                        break
                    prev_phase = int(self.state.phase)
                    prev_def_placed = int(self.state.def_placed)
                    self.rng_key, k_step = jax.random.split(self.rng_key)
                    self.state, acts = self._jit_step_policy(
                        self.state, self.params, k_step
                    )
                    frame = _pack_frame(
                        self.state,
                        last_actions=jax.device_get(acts),
                        prev_phase=prev_phase,
                        prev_def_placed=prev_def_placed,
                    )
                    self.history.append(frame)
                    if int(self.state.phase) != PHASE_PLAY and not bool(
                        self.state.done
                    ):
                        self.setup_states[len(self.history) - 1] = (
                            self.state,
                            self.rng_key,
                        )
            new_latest = len(self.history) - 1
            end = min(start + count, new_latest + 1)
            return {
                "max_turn": new_latest,
                "max_turns": self.max_turns,
                "start": start,
                "frames": self.history[start:end],
            }

    def manual_setup_step(
        self, turn: int, y: int, x: int, facing: int = 0
    ) -> tuple[dict, int]:
        with self.lock:
            turn = int(turn)
            y = int(y)
            x = int(x)
            facing = int(facing) % 4
            if not (0 <= y < GRID_SIZE and 0 <= x < GRID_SIZE):
                return {"error": f"Coordinates ({y}, {x}) out of bounds"}, 400
            if turn not in self.setup_states:
                return {"error": f"Turn {turn} is not available for manual setup"}, 400

            state_t, rng_t = self.setup_states[turn]
            phase = int(state_t.phase)
            if bool(state_t.done) or phase == PHASE_PLAY:
                return {
                    "error": "Manual actions are only supported during the setup phase"
                }, 400

            actions = np.zeros(N_AGENTS, dtype=np.int32)
            cell_idx = y * GRID_SIZE + x

            if phase == PHASE_PLACE_VIP:
                mask = np.asarray(
                    jax.device_get(valid_vip_spawn_mask(state_t)), dtype=np.bool_
                )
                if not mask[y, x]:
                    return {"error": f"Illegal VIP placement at ({y}, {x})"}, 400
                actions[0] = cell_idx * 4 + facing
            elif phase == PHASE_WALLS:
                budget_np = np.asarray(jax.device_get(state_t.budget), dtype=np.int32)
                if int(np.sum(budget_np)) <= 0:
                    return {"error": "No wall budget remaining"}, 400
                valid_all = np.asarray(
                    jax.device_get(valid_wall_cell_mask(state_t)), dtype=np.bool_
                )
                if not valid_all[y, x]:
                    return {"error": f"Illegal wall placement at ({y}, {x})"}, 400
                bucket = int(jax.device_get(active_wall_bucket(state_t.budget)))
                if bucket == 0:
                    variant = 0
                elif bucket == 1:
                    variant = 1
                else:
                    variant = 2 + facing
                tile_type = variant + 1

                # Continue active wall stroke if 8-adjacent (and matching 1-way dir), else start new stroke
                wall_group_np = np.asarray(
                    jax.device_get(state_t.wall_group), dtype=np.bool_
                )
                adj_mask = np.asarray(
                    jax.device_get(valid_wall_adj_mask(state_t)), dtype=np.bool_
                )
                can_continue = bool(np.any(wall_group_np) and adj_mask[y, x])
                if can_continue and bucket == 2:
                    grid_np = np.asarray(jax.device_get(state_t.grid), dtype=np.int32)
                    group_tile = int(np.max(np.where(wall_group_np, grid_np, 3)))
                    if tile_type != group_tile:
                        can_continue = False
                new_group_flag = 0 if can_continue else 1
                actions[0] = cell_idx * N_WALL_TYPES + variant
                actions[1] = new_group_flag
            elif phase == PHASE_SPAWN_DEF:
                mask = np.asarray(
                    jax.device_get(valid_defender_spawn_mask(state_t)), dtype=np.bool_
                )
                if not mask[y, x]:
                    return {"error": f"Illegal defender spawn at ({y}, {x})"}, 400
                actions[0] = cell_idx * 4 + facing
            else:
                return {"error": f"Unsupported phase {phase}"}, 400

            prev_phase = phase
            prev_def_placed = int(state_t.def_placed)
            next_state = _jit_step_manual(
                state_t, jax.numpy.asarray(actions, dtype=jax.numpy.int32)
            )

            # Branch history from turn -> turn + 1
            self.history = self.history[: turn + 1]
            for k in list(self.setup_states.keys()):
                if k > turn:
                    del self.setup_states[k]

            frame = _pack_frame(
                next_state,
                last_actions=actions,
                prev_phase=prev_phase,
                prev_def_placed=prev_def_placed,
            )
            self.history.append(frame)
            self.state = next_state
            self.rng_key = rng_t
            new_latest = len(self.history) - 1
            if int(next_state.phase) != PHASE_PLAY and not bool(next_state.done):
                self.setup_states[new_latest] = (next_state, self.rng_key)

            return {
                "max_turn": new_latest,
                "max_turns": self.max_turns,
                "from_history": False,
                "truncated": True,
                "frame": frame,
            }, 200


def make_handler(session: GameSession):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _send_json(self, data: dict, status: int = 200):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                with open(VIEWER_PATH, "rb") as f:
                    html = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/api/state":
                self._send_json(session.get_meta())
                return

            if parsed.path == "/api/turn":
                qs = parse_qs(parsed.query)
                try:
                    t = int(qs.get("t", ["0"])[0])
                except ValueError:
                    self._send_json({"error": "invalid turn"}, status=400)
                    return
                self._send_json(session.get_turn(t))
                return

            if parsed.path == "/api/turns":
                qs = parse_qs(parsed.query)
                try:
                    start = int(qs.get("start", ["0"])[0])
                    count = int(qs.get("count", ["32"])[0])
                except ValueError:
                    self._send_json({"error": "invalid params"}, status=400)
                    return
                self._send_json(session.get_turns_batch(start, count))
                return

            self.send_error(404)

        def do_POST(self):
            parsed = urlparse(self.path)
            if parsed.path == "/api/reset":
                qs = parse_qs(parsed.query)
                if "seed" in qs:
                    try:
                        seed = int(qs["seed"][0])
                    except ValueError:
                        seed = int(time.time() * 1000) % (2**31 - 1)
                else:
                    seed = int(time.time() * 1000) % (2**31 - 1)
                max_turns = None
                if "max_turns" in qs:
                    try:
                        max_turns = max(1, int(qs["max_turns"][0]))
                    except ValueError:
                        max_turns = None
                n_attackers = None
                if "n_attackers" in qs:
                    try:
                        n_attackers = int(qs["n_attackers"][0])
                    except ValueError:
                        n_attackers = None
                n_defenders = None
                if "n_defenders" in qs:
                    try:
                        n_defenders = int(qs["n_defenders"][0])
                    except ValueError:
                        n_defenders = None
                wall_budget = None
                if any(
                    k in qs for k in ("budget_opaque", "budget_glass", "budget_oneway")
                ):
                    wb = list(session.wall_budget)
                    for idx, key in enumerate(
                        ("budget_opaque", "budget_glass", "budget_oneway")
                    ):
                        if key in qs:
                            try:
                                wb[idx] = max(0, int(qs[key][0]))
                            except ValueError:
                                pass
                    wall_budget = wb
                def_places_vip = None
                if "def_places_vip" in qs:
                    val = qs["def_places_vip"][0].strip().lower()
                    if val in ("1", "true", "yes", "def"):
                        def_places_vip = True
                    elif val in ("0", "false", "no", "random", "rand"):
                        def_places_vip = False
                self._send_json(
                    session.reset(
                        seed,
                        max_turns=max_turns,
                        wall_budget=wall_budget,
                        n_attackers=n_attackers,
                        n_defenders=n_defenders,
                        def_places_vip=def_places_vip,
                    )
                )
                return

            if parsed.path == "/api/manual_setup":
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 64 * 1024:
                    self._send_json({"error": "invalid payload size"}, status=400)
                    return
                try:
                    payload = json.loads(self.rfile.read(length).decode("utf-8"))
                    turn = int(payload["turn"])
                    y = int(payload["y"])
                    x = int(payload["x"])
                    facing = int(payload.get("facing", 0))
                except (ValueError, KeyError, TypeError) as exc:
                    self._send_json({"error": f"invalid request: {exc}"}, status=400)
                    return
                data, status = session.manual_setup_step(turn, y, x, facing=facing)
                self._send_json(data, status=status)
                return

            if parsed.path == "/api/export_gif":
                qs = parse_qs(parsed.query)
                try:
                    fps = max(1, min(60, int(qs.get("fps", ["15"])[0])))
                except ValueError:
                    fps = 15
                try:
                    width = max(150, min(750, int(qs.get("width", ["600"])[0])))
                except ValueError:
                    width = 600
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 200 * 1024 * 1024:
                    self._send_json({"error": "invalid payload size"}, status=400)
                    return
                png_stream = self.rfile.read(length)
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "png",
                    "-framerate",
                    str(fps),
                    "-i",
                    "-",
                    "-vf",
                    f"scale={width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
                    "-f",
                    "gif",
                    "-",
                ]
                try:
                    proc = subprocess.run(
                        cmd, input=png_stream, capture_output=True, timeout=120
                    )
                except Exception as exc:
                    self._send_json({"error": str(exc)}, status=500)
                    return
                if proc.returncode != 0 or not proc.stdout:
                    err = proc.stderr.decode("utf-8", errors="replace")
                    self._send_json({"error": f"ffmpeg failed: {err}"}, status=500)
                    return
                gif_bytes = proc.stdout
                self.send_response(200)
                self.send_header("Content-Type", "image/gif")
                self.send_header("Content-Length", str(len(gif_bytes)))
                self.send_header(
                    "Content-Disposition",
                    f'attachment; filename="grid_seed{session.seed}.gif"',
                )
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(gif_bytes)
                return

            self.send_error(404)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="JAX Grid Ant-Farm Dashboard Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--checkpoint", default="", help="Path to trained ckpt*.pkl")
    parser.add_argument(
        "--watch-dir",
        default="",
        help="Run dir to auto-reload latest ckpt*.pkl on reset",
    )
    parser.add_argument("--weights", default="ema", choices=["ema", "params"])
    args = parser.parse_args()

    print(f"Warming up JAX JIT (devices: {jax.devices()})...", flush=True)
    t0 = time.perf_counter()
    session = GameSession(
        seed=args.seed,
        max_turns=args.max_turns,
        checkpoint=args.checkpoint,
        watch_dir=args.watch_dir,
        weights=args.weights,
    )
    session.get_turn(1)
    session.reset(args.seed, max_turns=args.max_turns)
    print(f"JAX ready in {time.perf_counter() - t0:.2f}s.")

    server = ThreadingHTTPServer((args.host, args.port), make_handler(session))
    print(f"Dashboard running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
