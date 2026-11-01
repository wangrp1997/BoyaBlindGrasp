"""Student-specific views over the bounded, file-only training dashboard."""

import argparse
import json
import os
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

from .robot import repository_root
from .student_distillation import durable_json
from .training_dashboard import Dashboard, make_handler


class StudentDashboard(Dashboard):
    def collect(self):
        state = super().collect()
        rows = []
        try:
            for line in (self.run / "metrics.jsonl").read_text().splitlines():
                try:
                    row = json.loads(line)
                    if isinstance(row.get("iterations"), int):
                        rows.append(row)
                except (ValueError, AttributeError):
                    pass
        except OSError:
            pass
        by_iteration = {row["iterations"]: row for row in rows}
        for point in state["series"]:
            row = by_iteration.get(point["iterations"], {})
            for key in ("full_action_mse", "finger_target_mse", "score_mse",
                        "fingertip_force_abs_max_n", "teacher_score_mean", "student_score_mean"):
                point[key] = row.get(key)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    dashboard = StudentDashboard(args.run)
    html = repository_root() / "assets/dashboard/student.html"
    server = ThreadingHTTPServer((args.host, args.port), make_handler(dashboard, html))
    durable_json(args.run / "monitor/dashboard.json", {
        "pid": os.getpid(), "port": args.port, "host": args.host,
        "run": str(args.run.resolve()), "started_unix_s": time.time(),
    })
    print(f"Student dashboard http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
