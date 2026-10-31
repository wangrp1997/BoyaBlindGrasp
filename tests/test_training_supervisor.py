import importlib.util
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    'supervise_teachers', Path(__file__).parents[1] / 'scripts/supervise_teachers.py')
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


def test_recovery_only_recognizes_cuda_allocation_errors():
    assert supervisor.allocation_failure("Failed to allocate 3258974208 bytes on device 'cuda:0'")
    assert supervisor.allocation_failure('CUDA out of memory. Tried to allocate 620 MiB')
    assert not supervisor.allocation_failure('Contact capacity exceeded')
    assert not supervisor.allocation_failure('Finger drive formal acceptance required')
    assert not supervisor.allocation_failure('Object did not settle within 5 seconds')


def test_gpu_admission_preserves_headroom_and_uses_preference_when_possible():
    gpus = [dict(index=0, free_mib=7 * 1024), dict(index=1, free_mib=46 * 1024)]
    assert supervisor.select_gpu(gpus, preferred=0, minimum_free_gib=34)['index'] == 1
    assert supervisor.select_gpu(gpus, preferred=0, minimum_free_gib=50) is None
    gpus[0]['free_mib'] = 40 * 1024
    assert supervisor.select_gpu(gpus, preferred=0, minimum_free_gib=34)['index'] == 0


def test_normal_user_stop_is_not_automatically_undone(tmp_path, monkeypatch):
    import json

    (tmp_path / 'status.json').write_text(json.dumps(
        dict(stage='finished', progress=dict(iterations=17))))
    cfg = dict(jobs=[dict(name='teacher', state='running', pid=-1, run=str(tmp_path))])
    monkeypatch.setattr(supervisor, 'alive', lambda _: False)
    supervisor.tick(cfg, [])
    assert cfg['jobs'][0]['state'] == 'stopped'


def test_oom_recovery_waits_for_backoff_and_enough_memory(tmp_path, monkeypatch):
    import json

    (tmp_path / 'status.json').write_text(json.dumps(dict(stage='failed')))
    (tmp_path / 'failure.json').write_text(json.dumps(
        dict(error="Failed to allocate 3 GiB on device 'cuda:0'")))
    job = dict(name='teacher', state='running', attempts=1, pid=-1, run=str(tmp_path),
               checkpoint_run=str(tmp_path), preferred_gpu=0)
    cfg = dict(jobs=[job], maximum_attempts=32, minimum_free_gib=34)
    clock = [100.]
    calls = []
    monkeypatch.setattr(supervisor, 'alive', lambda _: False)
    monkeypatch.setattr(supervisor.time, 'time', lambda: clock[0])
    monkeypatch.setattr(supervisor, 'launch', lambda *args: calls.append(args))
    gpu = dict(index=0, free_mib=50 * 1024)
    supervisor.tick(cfg, [gpu])
    assert job['state'] == 'waiting_for_gpu' and not calls
    clock[0] = 159.
    supervisor.tick(cfg, [gpu])
    assert not calls
    clock[0] = 161.
    supervisor.tick(cfg, [dict(index=0, free_mib=33 * 1024)])
    assert not calls
    supervisor.tick(cfg, [gpu])
    assert len(calls) == 1 and calls[0][0]['checkpoint_run'] == str(tmp_path)


def test_oom_recovery_respects_total_attempt_budget(tmp_path, monkeypatch):
    import json

    (tmp_path / 'failure.json').write_text(json.dumps(dict(error='CUDA out of memory')))
    job = dict(name='teacher', state='running', attempts=32, pid=-1, run=str(tmp_path))
    cfg = dict(jobs=[job], maximum_attempts=32)
    monkeypatch.setattr(supervisor, 'alive', lambda _: False)
    supervisor.tick(cfg, [dict(index=0, free_mib=90 * 1024)])
    assert job['state'] == 'error'


@pytest.mark.parametrize('error', [
    subprocess.TimeoutExpired(['nvidia-smi'], 15),
    subprocess.CalledProcessError(1, ['nvidia-smi']),
    OSError('temporary GPU query failure'),
    ValueError('invalid transient query response'),
])
def test_transient_gpu_query_failure_preserves_jobs_and_skips_admission(monkeypatch, error):
    job = dict(name='teacher', state='running', pid=42)
    cfg = dict(jobs=[job], gpu_snapshot=[dict(index=1, free_mib=90000)])
    calls = []

    def unavailable():
        raise error

    monkeypatch.setattr(supervisor, 'gpu_rows', unavailable)
    monkeypatch.setattr(supervisor, 'tick', lambda *args: calls.append(args))
    supervisor.poll(cfg)
    assert not calls  # Never launch from stale telemetry.
    assert job == dict(name='teacher', state='running', pid=42)
    assert cfg['gpu_query_status'] == 'unavailable'
    assert cfg['gpu_query_failures_total'] == 1
    supervisor.poll(cfg)
    assert cfg['gpu_query_failures_total'] == 2


def test_recovered_query_limits_admission_to_explicit_gpu_and_keeps_full_snapshot(monkeypatch):
    rows = [dict(index=0, free_mib=50000), dict(index=1, free_mib=90000)]
    cfg = dict(jobs=[], allowed_gpu_indices=[0], gpu_query_status='unavailable',
               gpu_query_failures_total=3)
    calls = []
    monkeypatch.setattr(supervisor, 'gpu_rows', lambda: rows)
    monkeypatch.setattr(supervisor, 'tick', lambda cfg, selected: calls.append(selected))
    supervisor.poll(cfg)
    assert calls == [[rows[0]]]
    assert cfg['gpu_snapshot'] == rows
    assert cfg['gpu_query_status'] == 'ok'
    assert cfg['gpu_query_failures_total'] == 3


def test_query_resilience_does_not_hide_source_or_training_errors(monkeypatch):
    monkeypatch.setattr(supervisor, 'gpu_rows', lambda: [])

    def source_changed(*args):
        raise RuntimeError('Supervised source changed')

    monkeypatch.setattr(supervisor, 'tick', source_changed)
    with pytest.raises(RuntimeError, match='Supervised source changed'):
        supervisor.poll(dict(jobs=[]))
