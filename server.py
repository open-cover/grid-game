"""Lightweight HTTP server with in-memory turn history for the JAX grid dashboard.

- No external web framework required (uses stdlib ThreadingHTTPServer).
- History stores bit-packed visibility and compact uint8 grids to stay RAM friendly.
- Regressive turns (t <= latest) are served directly from history without polling the net.
"""

import argparse
import base64
import json
import os
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import jax
import numpy as np

from config import (
    GRID_SIZE,
    SPAWN_SIZE,
    VIP_SPAWN_MIN_DIST,
    N_ATTACKERS,
    N_DEFENDERS,
    N_AGENTS,
    VIP_INDEX,
    FIRE_RANGE,
    N_WALL_TYPES,
    PHASE_PLACE_VIP,
    PHASE_WALLS,
    PHASE_SPAWN_DEF,
    WALLS_PER_SETUP_TURN,
    WALL_BUDGET,
    WALL_SETUP_TURNS,
    TOTAL_SETUP_TURNS,
    DEFAULT_MAX_TURNS,
)
from env import reset as env_reset, step as env_step
from policy import init_policy_params, sample_actions

VIEWER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer", "index.html")
MAX_JUMP_STEPS = 2000


@jax.jit
def _jit_reset(key, max_turns):
    return env_reset(key, max_turns=max_turns)


@jax.jit
def _jit_step_policy(state, params, key):
    actions = sample_actions(params, state, key)
    next_state = env_step(state, actions)
    return next_state, actions


def _pack_frame(state, last_actions=None, prev_phase=None, prev_def_placed=None) -> dict:
    pos = np.asarray(jax.device_get(state.pos), dtype=np.int32).tolist()
    facing = np.asarray(jax.device_get(state.facing), dtype=np.int32).tolist()
    alive = np.asarray(jax.device_get(state.alive), dtype=np.bool_).tolist()
    stun = np.asarray(jax.device_get(state.stun), dtype=np.int32).tolist()
    budget = np.asarray(jax.device_get(state.budget), dtype=np.int32).tolist()
    grid_u8 = np.asarray(jax.device_get(state.grid), dtype=np.uint8)
    grid_b64 = base64.b64encode(grid_u8.tobytes()).decode("ascii")
    vis_bool = np.asarray(jax.device_get(state.vis), dtype=np.bool_)
    vis_packed = np.packbits(vis_bool.reshape(-1), bitorder="little")
    vis_b64 = base64.b64encode(vis_packed.tobytes()).decode("ascii")
    exp_bool = np.asarray(jax.device_get(state.atk_explored), dtype=np.bool_)
    exp_packed = np.packbits(exp_bool.reshape(-1), bitorder="little")
    atk_explored_b64 = base64.b64encode(exp_packed.tobytes()).decode("ascii")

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
        "stun": stun,
        "last_actions": last_actions_list,
        "last_placed": last_placed,
        "last_spawned": last_spawned,
        "grid_b64": grid_b64,
        "vis_b64": vis_b64,
        "atk_explored_b64": atk_explored_b64,
    }


class GameSession:
    def __init__(self, seed: int = 0, max_turns: int = DEFAULT_MAX_TURNS):
        self.lock = threading.Lock()
        self.seed = seed
        self.max_turns = max(1, int(max_turns))
        self.params = None
        self.state = None
        self.rng_key = None
        self.setup_turns = TOTAL_SETUP_TURNS
        self.history: list[dict] = []
        self.reset(seed, self.max_turns)

    def reset(self, seed: int, max_turns: int | None = None) -> dict:
        with self.lock:
            self.seed = int(seed)
            if max_turns is not None:
                self.max_turns = max(1, int(max_turns))
            key = jax.random.PRNGKey(self.seed)
            k_env, k_pol, k_run = jax.random.split(key, 3)
            self.params = init_policy_params(k_pol)
            self.state = _jit_reset(k_env, self.max_turns)
            self.rng_key = k_run
            frame0 = _pack_frame(self.state, last_actions=None)
            self.history = [frame0]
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
            "n_agents": N_AGENTS,
            "vip_index": VIP_INDEX,
            "fire_range": FIRE_RANGE,
            "wall_setup_turns": WALL_SETUP_TURNS,
            "setup_turns": self.setup_turns,
            "initial_budget": list(WALL_BUDGET),
            "max_turns": self.max_turns,
            "max_turn": len(self.history) - 1,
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
                self.state, acts = _jit_step_policy(self.state, self.params, k_step)
                frame = _pack_frame(
                    self.state,
                    last_actions=jax.device_get(acts),
                    prev_phase=prev_phase,
                    prev_def_placed=prev_def_placed,
                )
                self.history.append(frame)

            new_latest = len(self.history) - 1
            return {
                "max_turn": new_latest,
                "max_turns": self.max_turns,
                "from_history": False,
                "frame": self.history[new_latest],
            }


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
                self._send_json(session.reset(seed, max_turns=max_turns))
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
    args = parser.parse_args()

    print(f"Warming up JAX JIT (devices: {jax.devices()})...")
    t0 = time.perf_counter()
    session = GameSession(seed=args.seed, max_turns=args.max_turns)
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
