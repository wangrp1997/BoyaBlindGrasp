import importlib.util
from pathlib import Path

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
