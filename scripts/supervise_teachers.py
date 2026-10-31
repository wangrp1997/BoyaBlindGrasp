"""Bounded teacher recovery after CUDA allocation failure, with GPU admission.

Only manages explicitly supplied BoyaBlindGrasp runs, dashboards and checkpoints.
A normal finish/user stop or an unrelated error is never automatically restarted.
"""
import argparse
import datetime
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path


def now():
    return datetime.datetime.now().astimezone().isoformat()


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def write(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def alive(pid):
    try:
        state = Path(f'/proc/{int(pid)}/stat').read_text().rsplit(')', 1)[1].split()[0]
        return state not in ('Z', 'X')
    except (OSError, ValueError, TypeError):
        return False


def allocation_failure(error):
    s = str(error).lower()
    return ('cuda' in s and ('failed to allocate' in s or 'out of memory' in s))


def select_gpu(rows, preferred, minimum_free_gib):
    eligible = [r for r in rows if r['free_mib'] >= minimum_free_gib * 1024]
    eligible.sort(key=lambda r: (r['index'] == preferred, r['free_mib']), reverse=True)
    return eligible[0] if eligible else None


def gpu_rows():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
                             '--format=csv,noheader,nounits'], capture_output=True,
                            text=True, check=True, timeout=15)
    return [dict(index=int(a), uuid=b, free_mib=int(c), utilization=int(d))
            for a, b, c, d in (line.split(', ') for line in result.stdout.strip().splitlines())]


def stop_dashboard(pid, root, port):
    if not alive(pid):
        return
    cmdline = Path(f'/proc/{pid}/cmdline').read_bytes()
    if (str(root).encode() not in cmdline or b'boya_blind_grasp.training_dashboard' not in cmdline
            or str(port).encode() not in cmdline):
        raise RuntimeError('Dashboard PID no longer matches the explicitly managed process')
    os.kill(pid, signal.SIGTERM)


def launch(job, cfg, gpu):
    root, workspace = Path(cfg['root']), Path(cfg['workspace'])
    previous = Path(job['checkpoint_run'])
    checkpoint = previous / 'latest.pt'
    if not checkpoint.is_file():
        raise RuntimeError(f'No complete checkpoint available: {checkpoint}')
    # Verify immutable runtime files before every retry, not just the Git HEAD.
    for rel, expected in cfg['expected_source_hashes'].items():
        if hashlib.sha256((workspace / rel).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Supervised source changed: {rel}')
    attempt = job.get('attempts', 0)
    suffix = '' if attempt == 0 else f'_auto{attempt:02d}'
    run = root / 'runs' / (job['output_name'] + suffix)
    run.mkdir(exist_ok=False)
    files = list(cfg['expected_source_hashes'])
    for rel in files:
        target = run / 'run_source' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((workspace / rel).read_bytes())
    write(run / 'source_manifest.json', cfg['expected_source_hashes'])
    exe = str(root / '.venv/bin/python')
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=gpu['uuid'], BOYA_COLLISION_SCRATCH='1',
               PYTHONPATH=str(workspace / 'src'), OMP_NUM_THREADS='2',
               MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl')
    env['PATH'] = str(root / '.venv/bin') + os.pathsep + env.get('PATH', '')
    cmd = [exe, '-u', str(workspace / 'scripts/train_full_ycb.py'),
           '--config', str(workspace / job['config']), '--data-root', str(root / 'datasets'),
           '--prior', str(root / 'runs/prior_coverage_20261023/position_rank6.npz'),
           '--resume', str(checkpoint), '--output', str(run), '--worlds', '4096',
           '--iterations', '2000', '--max-hours', '0', '--prepared-reset-worlds', '4096',
           '--monitor-video', '--video-every-updates', '10', '--video-seconds', '10',
           '--video-keep', '8']
    with (run / 'stdout.log').open('ab', buffering=0) as log:
        process = subprocess.Popen(cmd, cwd=workspace, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    stop_dashboard(job.get('dashboard_pid'), root, job['port'])
    dashboard_cmd = [exe, '-u', '-m', 'boya_blind_grasp.training_dashboard', '--run', str(run),
                     '--host', '127.0.0.1', '--port', str(job['port'])]
    with (run / 'dashboard_stdout.log').open('ab', buffering=0) as log:
        dashboard = subprocess.Popen(dashboard_cmd, cwd=workspace, env=env,
                                     stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    launch_record = dict(started_local=now(), pid=process.pid, dashboard_pid=dashboard.pid,
                         port=job['port'], command=cmd, dashboard_command=dashboard_cmd,
                         physical_gpu=gpu['index'], gpu_uuid=gpu['uuid'],
                         gpu_admission_snapshot=gpu, minimum_free_gib=cfg['minimum_free_gib'],
                         checkpoint=str(checkpoint),
                         checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                         source_commit=cfg['source_commit'], workspace=str(workspace),
                         collision_scratch=True, physics_reward_and_ppo_unchanged=True,
                         exact_trajectory_continuation=False)
    write(run / 'launcher.json', launch_record)
    job.update(state='running', attempts=attempt + 1, pid=process.pid,
               dashboard_pid=dashboard.pid, run=str(run), launched_local=now(),
               gpu=gpu['index'], checkpoint_run=str(run))
    print(json.dumps({'event': 'launched', 'job': job['name'], **launch_record}), flush=True)


def tick(cfg, gpus):
    for job in cfg['jobs']:
        if job['state'] in ('complete', 'stopped', 'error'):
            continue
        if job['state'] == 'running':
            if alive(job.get('pid')):
                continue
            run = Path(job['run'])
            status = read(run / 'status.json', {})
            if status.get('stage') == 'finished':
                done = status.get('progress', {}).get('iterations', 0) >= 2000
                job.update(state='complete' if done else 'stopped', stopped_local=now())
                continue
            failure = read(run / 'failure.json', {})
            if not allocation_failure(failure.get('error')):
                job.update(state='error', error=failure.get('error', 'Unrecognized process exit'))
                continue
            if job['attempts'] >= cfg['maximum_attempts']:
                job.update(state='error', error='Bounded allocation recovery attempts exhausted')
                continue
            job.update(state='waiting_for_gpu', retry_after_unix=time.time() + 60,
                       previous_allocation_error=failure['error'])
        if time.time() < job.get('retry_after_unix', 0):
            continue
        # Admit one new CUDA process per sample. First let existing launches
        # allocate their complete workspace before considering another job.
        if any(other is not job and other.get('state') == 'running'
               and read(Path(other['run']) / 'status.json', {}).get('stage') not in
               ('teacher_ready', 'starting_full_scale_rollout', 'collecting',
                'settling_reset', 'updating_PPO', 'checkpoint_saved', 'finished', 'failed')
               for other in cfg['jobs']):
            continue
        gpu = select_gpu(gpus, job['preferred_gpu'], cfg['minimum_free_gib'])
        if gpu is None:
            job['state'] = 'waiting_for_gpu'
            continue
        launch(job, cfg, gpu)
        break


def poll(cfg):
    """Skip admission on unavailable GPU telemetry; keep existing jobs supervised."""
    try:
        rows = gpu_rows()
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError, ValueError) as error:
        cfg.update(
            updated_local=now(), gpu_query_status='unavailable',
            gpu_query_last_error=repr(error), gpu_query_last_error_local=now(),
            gpu_query_failures_total=cfg.get('gpu_query_failures_total', 0) + 1,
        )
        print(json.dumps({'event': 'gpu_query_unavailable',
                          'error': repr(error), 'local': now()}), flush=True)
        return
    allowed = cfg.get('allowed_gpu_indices')
    admitted = rows if allowed is None else [row for row in rows if row['index'] in allowed]
    tick(cfg, admitted)
    cfg.update(updated_local=now(), gpu_snapshot=rows, gpu_query_status='ok')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True)
    args = parser.parse_args()
    cfg = read(args.state)
    cfg['supervisor_pid'] = os.getpid()
    while True:
        try:
            poll(cfg)
        except Exception as error:
            cfg.update(supervisor_error=repr(error), error_local=now())
            write(args.state, cfg)
            raise
        write(args.state, cfg)
        if all(j['state'] in ('complete', 'stopped', 'error') for j in cfg['jobs']):
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
