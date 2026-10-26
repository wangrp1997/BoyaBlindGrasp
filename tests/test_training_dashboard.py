import json
import os
import threading
from http.server import ThreadingHTTPServer
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from boya_blind_grasp.training_dashboard import Dashboard, atomic_json, curve_points, make_handler


def test_episode_rates_do_not_turn_missing_episodes_into_failures():
    rows = [
        dict(iterations=1, transitions=100, episodes=0, successful_episodes=0, iteration_seconds=2),
        dict(iterations=2, transitions=200, episodes=10, successful_episodes=2,
             iteration_seconds=4),
        dict(iterations=3, transitions=300, episodes=10, successful_episodes=2,
             iteration_seconds=5),
        dict(iterations=4, transitions=400, episodes=20, successful_episodes=7,
             iteration_seconds=10),
    ]
    points = curve_points(rows)
    assert [row["success_rate"] for row in points] == [None, .2, None, .5]
    assert points[-1]["cumulative_success_rate"] == .35
    assert [row["transitions_per_second"] for row in points] == [50, 25, 20, 10]


def test_dashboard_handles_partial_jsonl_and_retains_real_zero(tmp_path):
    atomic_json(tmp_path / "status.json", {"stage": "finished", "pid": os.getpid()})
    (tmp_path / "metrics.jsonl").write_text(
        json.dumps(dict(iterations=1, transitions=100, episodes=2, successful_episodes=0,
                        iteration_seconds=1, rollout_reward_mean=0.,
                        failed_episodes=2, fallen_episodes=1, unreachable_episodes=1))
        + '\n{"iterations": 2'
    )
    state = Dashboard(tmp_path).collect()
    assert len(state["series"]) == 1
    assert state["series"][0]["success_rate"] == 0.
    assert state["series"][0]["rollout_reward_mean"] == 0.
    assert not state["active"] and not state["can_record"]
    assert state["invalid_metric_rows"] == 0
    assert state["progress"]["fallen_episodes"] == 1
    assert state["progress"]["unreachable_episodes"] == 1


def test_dashboard_displays_failure_before_learner_exists(tmp_path):
    atomic_json(tmp_path / "status.json", {"stage": "failed", "progress": None})
    atomic_json(tmp_path / "failure.json", {"error": "Object bank could not initialize"})
    state = Dashboard(tmp_path).collect()
    assert state["failure"]["error"] == "Object bank could not initialize"
    assert state["progress"]["iterations"] == 0
    assert not state["can_record"]


def test_http_request_queue_media_ranges_and_run_file_isolation(tmp_path):
    atomic_json(tmp_path / "status.json", {"stage": "collecting", "pid": os.getpid()})
    atomic_json(tmp_path / "monitor/state.json", {"enabled": True})
    html = tmp_path / "index.html"
    html.write_text("<title>Monitor</title>")
    video = tmp_path / "monitor/clips/clip_1/video.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"0123456789")
    (tmp_path / "latest.pt").write_bytes(b"private checkpoint")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Dashboard(tmp_path), html))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"

    def request(path, **kwargs):
        return urlopen(Request(base + path, **kwargs), timeout=5)

    try:
        assert request("/").read() == html.read_bytes()
        assert json.loads(request("/api/status").read())["can_record"]
        response = request("/api/record", method="POST", headers={
            "X-Boya-Request": "record-video", "Origin": base,
        })
        assert response.status == 202
        assert len(list((tmp_path / "monitor/requests").glob("*.json"))) == 1
        with pytest.raises(HTTPError) as conflict:
            request("/api/record", method="POST", headers={"X-Boya-Request": "record-video"})
        assert conflict.value.code == 409
        with pytest.raises(HTTPError) as forbidden:
            request("/api/record", method="POST", headers={
                "X-Boya-Request": "record-video", "Origin": "http://another-host",
            })
        assert forbidden.value.code == 403
        response = request("/media/clip_1/video.mp4", headers={"Range": "bytes=2-5"})
        assert response.status == 206 and response.read() == b"2345"
        assert response.headers["Content-Range"] == "bytes 2-5/10"
        assert request("/media/clip_1/video.mp4", headers={"Range": "bytes=-3"}).read() == b"789"
        for path in ("/latest.pt", "/media/../latest.pt", "/media/%2e%2e/latest.pt"):
            with pytest.raises(HTTPError) as missing:
                request(path)
            assert missing.value.code == 404
        with pytest.raises(HTTPError) as invalid_range:
            request("/media/clip_1/video.mp4", headers={"Range": "bytes=99-100"})
        assert invalid_range.value.code == 416
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
