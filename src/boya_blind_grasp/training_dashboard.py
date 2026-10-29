"""Small file-backed training dashboard; the HTTP process never imports CUDA.

The only write API queues a bounded video request. It cannot launch training,
change hyperparameters or load checkpoints. Serve one explicitly selected run.
"""

import argparse
import json
import math
import mimetypes
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temporary.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def process_alive(pid):
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text().rsplit(")", 1)[1].split()[0] not in (
            "Z", "X"
        )
    except (OSError, ValueError, TypeError, IndexError):
        return False


def finite(value):
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def curve_points(records):
    """Use episode-count deltas: an update without completed episodes has no rate."""
    points, previous = [], {"episodes": 0, "successful_episodes": 0, "transitions": 0}
    for row in records:
        episodes = row.get("episodes", 0) - previous.get("episodes", 0)
        successes = row.get("successful_episodes", 0) - previous.get("successful_episodes", 0)
        seconds = row.get("iteration_seconds", 0)
        point = {key: finite(row.get(key)) for key in (
            "iterations", "transitions", "wall_seconds", "rollout_reward_mean", "policy_loss",
            "value_loss", "entropy", "approx_kl", "gradient_norm", "episodes",
            "episode_return_mean", "episode_return_std", "episode_return_min",
            "episode_return_max", "completed_episode_return_count",
        )}
        point.update(
            success_rate=successes / episodes if episodes > 0 else None,
            completed_episodes=episodes,
            cumulative_success_rate=(row.get("successful_episodes", 0) / row["episodes"]
                                     if row.get("episodes", 0) > 0 else None),
            transitions_per_second=(
                (row.get("transitions", 0) - previous.get("transitions", 0)) / seconds
                if seconds > 0 else None
            ),
        )
        for group in ("boundary_diagnostics_mean", "boundary_diagnostics_max",
                      "contact_depth_max_mm", "substep_diagnostics_max",
                      "episode_reward_components_mean", "rollout_reward_components_mean"):
            point[group] = {key: finite(value) for key, value in row.get(group, {}).items()}
        points.append(point)
        previous = row
    return points


class Dashboard:
    def __init__(self, run):
        self.run = Path(run).resolve()
        self.lock = threading.Lock()
        self.cached_at, self.cached = 0, None

    def collect(self):
        status = read_json(self.run / "status.json", {})
        protocol = read_json(self.run / "protocol.json", {})
        configuration = read_json(self.run / "configuration.json", {})
        monitor = read_json(self.run / "monitor/state.json", {})
        rows, invalid = [], 0
        try:
            # A writer may be in the middle of the final line; never invent a point for it.
            lines = (self.run / "metrics.jsonl").read_text().splitlines(keepends=True)
        except OSError:
            lines = []
        for line in lines:
            if not line.endswith("\n"):
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("iterations"), int):
                    raise ValueError("Invalid metric row")
                rows.append(row)
            except ValueError:
                invalid += 1
        points = curve_points(rows)
        latest = rows[-1] if rows else {}
        progress = {key: latest.get(key, 0) for key in (
            "iterations", "transitions", "episodes", "successful_episodes",
            "failed_episodes", "fallen_episodes", "unreachable_episodes",
        )}
        status_progress = status.get("progress") or {}
        if status_progress.get("iterations", -1) >= progress["iterations"]:
            progress.update(status_progress)
        clips = []
        for path in sorted((self.run / "monitor/clips").glob("*/clip.json"), reverse=True):
            clip = read_json(path, {})
            if not clip:
                continue
            clip["id"] = path.parent.name
            for name, filename in (("video_url", "video.mp4"), ("poster_url", "preview.jpg")):
                if (path.parent / filename).is_file():
                    clip[name] = f"/media/{path.parent.name}/{filename}"
            clips.append(clip)
        alive = process_alive(status.get("pid"))
        finished = status.get("stage") in ("finished", "failed")
        active = alive and not finished
        pending = len(list((self.run / "monitor/requests").glob("*.json")))
        busy = any(c.get("status") == "recording" for c in clips)
        now = time.time()
        try:
            heartbeat_age = max(0., now - (self.run / "status.json").stat().st_mtime)
        except OSError:
            heartbeat_age = None
        outcomes = read_json(self.run / "per_variant_training_outcomes.json", [])
        return {
            "run": self.run.name, "run_path": str(self.run), "updated_unix_s": now,
            "status": status, "process_alive": alive, "active": active,
            "heartbeat_age_seconds": heartbeat_age, "protocol": protocol,
            "configuration": configuration, "progress": progress, "latest": latest,
            "series": points, "invalid_metric_rows": invalid, "monitor": monitor,
            "clips": clips, "outcomes": outcomes, "pending_requests": pending,
            "can_record": active and bool(monitor.get("enabled")) and not pending and not busy,
            "renderer_alive": process_alive(monitor.get("worker_pid")),
            "failure": read_json(self.run / "failure.json"),
            "evaluation": read_json(self.run / "evaluation.json"),
        }

    def payload(self):
        with self.lock:
            if self.cached is None or time.monotonic() - self.cached_at >= 2:
                self.cached = self.collect()
                self.cached_at = time.monotonic()
            return self.cached

    def request_video(self):
        with self.lock:
            state = self.collect()
            if not state["can_record"]:
                raise ValueError("训练未运行、未启用录像，或已有录制请求正在处理。")
            request = {"id": uuid.uuid4().hex, "requested_unix_s": time.time(), "reason": "manual"}
            atomic_json(self.run / "monitor/requests" / f"{request['id']}.json", request)
            self.cached_at = 0
            return request


def make_handler(dashboard, html):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, body, kind="application/json; charset=utf-8", code=200, headers=None):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def media(self, path):
            parts = unquote(path).split("/")
            if (len(parts) != 4 or not re.fullmatch(r"[a-zA-Z0-9_-]+", parts[2])
                    or parts[3] not in ("video.mp4", "preview.jpg", "motion.npz")):
                self.send_error(404)
                return
            root = (dashboard.run / "monitor/clips").resolve()
            file = (root / parts[2] / parts[3]).resolve()
            if not file.is_relative_to(root) or not file.is_file():
                self.send_error(404)
                return
            size = file.stat().st_size
            start, end, code = 0, size - 1, 200
            header = self.headers.get("Range")
            if header:
                match = re.fullmatch(r"bytes=(\d*)-(\d*)", header)
                if not match or not any(match.groups()):
                    self.reply(b"", code=416, headers={"Content-Range": f"bytes */{size}"})
                    return
                first, last = match.groups()
                start = int(first) if first else max(0, size - int(last))
                end = min(size - 1, int(last)) if first and last else size - 1
                if start > end or start >= size:
                    self.reply(b"", code=416, headers={"Content-Range": f"bytes */{size}"})
                    return
                code = 206
            self.send_response(code)
            content_type = mimetypes.guess_type(file)[0] or "application/octet-stream"
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("X-Content-Type-Options", "nosniff")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            with file.open("rb") as source:
                source.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    data = source.read(min(262144, remaining))
                    if not data:
                        break
                    self.wfile.write(data)
                    remaining -= len(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self.reply(html.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/status":
                self.reply(dashboard.payload())
            elif path == "/healthz":
                self.reply(b"OK\n", "text/plain")
            elif path.startswith("/media/"):
                self.media(path)
            else:
                self.send_error(404)

        def do_POST(self):
            if urlsplit(self.path).path != "/api/record":
                self.send_error(404)
                return
            # No cross-site or command-bearing writes. Works through a local port forward.
            origin = self.headers.get("Origin")
            if origin and urlsplit(origin).netloc != self.headers.get("Host"):
                self.send_error(403)
                return
            if self.headers.get("X-Boya-Request") != "record-video":
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length > 1024 or length < 0:
                    raise ValueError("Invalid request size")
                self.rfile.read(length)
                self.reply(dashboard.request_video(), code=202)
            except ValueError as error:
                self.reply({"error": str(error)}, code=409)

        def log_message(self, fmt, *args):
            if str(args[1]) not in ("200", "206"):
                super().log_message(fmt, *args)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    html = Path(__file__).resolve().parents[2] / "assets/dashboard/training.html"
    args.run.mkdir(parents=True, exist_ok=True)
    dashboard = Dashboard(args.run)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(dashboard, html))
    atomic_json(args.run / "monitor/dashboard.json", {
        "pid": os.getpid(), "host": args.host, "port": args.port,
        "run": str(args.run.resolve()), "started_unix_s": time.time(),
    })
    print(f"Boya training dashboard: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
