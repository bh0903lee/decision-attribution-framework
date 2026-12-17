"""Run the jobs of one experiment configuration: one seed per job, jobs named job-NNN in seed order.

Usage: python scripts/run_jobs.py --config configs/NAME.json --out RUN_HOME [--code current|synthetic]
           [--jobs 0,1,5-9] [--workers N] [--tasks a,b] [--instances K]

Job i evaluates seeds[i] of the configuration and writes RUN_HOME/runs/main/<config hash>/job-NNN/attempt_01/{rows.json,
manifest.json}. Row order inside a job and the job order are those of the archived runs, which matters because the
bootstrap of the analyses depends on row order.
--code synthetic runs the module in legacy/ (required for the two synthetic-comparison configurations);
--code current (default) runs src/ and is required for every other configuration.
--tasks and --instances are smoke options: they restrict the tasks and the number of instances per seed (or per real-data
block), mark the manifest smoke=true, and the result is not a reproduction run.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import argparse
import hashlib
import importlib.metadata
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
CODE = {'current': ('src', 'acquisition_study'), 'synthetic': ('legacy', 'acquisition_study_synthetic')}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def parse_jobs(text, n):
    if text is None: return list(range(n))
    out = []
    for part in text.split(','):
        a, _, b = part.partition('-'); out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    if any(not 0 <= j < n for j in out) or len(set(out)) != len(out): raise SystemExit(f'--jobs must be distinct indices in 0..{n - 1}')
    return out


def job_config(config, i, tasks=None, instances=None):
    cfg = dict(config, seeds=[config['seeds'][i]], job_id=f'job-{i:03d}')  # validation_seeds, locked, real_block_base kept as given
    if tasks: cfg['tasks'] = tasks
    if instances:
        cfg['instances_per_seed'] = instances; cfg['real_instances_per_seed'] = instances
        if 'glv_instances_per_seed' in cfg: cfg['glv_instances_per_seed'] = min(instances, cfg['glv_instances_per_seed'])
    return cfg


def run_job(code, cfg, out, smoke):
    folder, package = CODE[code]
    sys.path.insert(0, str(PKG / folder))
    import importlib
    runner = importlib.import_module(package + ('.engine' if code == 'current' else '.design'))
    runtime = None
    if code == 'current':
        from acquisition_study import runtime
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    sources = {p.relative_to(PKG).as_posix(): sha(p) for p in sorted((PKG / folder / package).glob('*.py'))}
    versions = {}
    for name in ('numpy', 'scipy'):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    manifest = dict(status='RUNNING', smoke=smoke, code=code, config=cfg, config_hash=object_hash(cfg), source_hashes=sources,
                    environment=dict(python=platform.python_version(), platform=platform.platform(), versions=versions,
                                     threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')}),
                    started_utc=datetime.now(timezone.utc).isoformat())
    write = runtime.atomic_json if runtime else _atomic_json
    write(out / 'manifest.json', manifest); started = time.monotonic()
    try:
        rows = runner.run(cfg, out)
        if not rows: raise ValueError('Empty experiment output')
        write(out / 'rows.json', rows)
        manifest.update(status='PASS', rows=len(rows), finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
                        output_hashes={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != 'manifest.json'})
    except BaseException as error:
        manifest.update(status='FAIL', finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started,
                        error_type=type(error).__name__, error=str(error))
        write(out / 'manifest.json', manifest)
        raise
    write(out / 'manifest.json', manifest)
    return cfg['job_id'], manifest['status'], manifest['rows'], manifest['elapsed_seconds']


def _atomic_json(path, value):
    """Same serialization as acquisition_study.runtime.atomic_json (used for the legacy module)."""
    path = Path(path); tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with tmp.open('x') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--config', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--code', choices=sorted(CODE), default='current')
    ap.add_argument('--jobs', help='job indices, e.g. 0,1,5-9 (default: all)')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--tasks', help='smoke option: comma-separated task subset')
    ap.add_argument('--instances', type=int, help='smoke option: instances per seed (and per real-data block)')
    a = ap.parse_args()
    config = json.loads(Path(a.config).read_text())
    if config.get('experiment') != 'v5': raise SystemExit('Only the finite-grid configurations of this package are supported')
    synthetic = config.get('protocol_version') == 5
    if synthetic and a.code != 'synthetic': raise SystemExit('This synthetic-comparison configuration requires --code synthetic')
    if not synthetic and a.code != 'current': raise SystemExit('--code synthetic is reserved for the synthetic-comparison configurations')
    home = Path(a.out).resolve()
    if home == PKG or PKG in home.parents: raise SystemExit('Run outputs must be outside the package')
    tasks = a.tasks.split(',') if a.tasks else None
    smoke = bool(tasks or a.instances)
    if smoke: print('smoke options in use: not a reproduction run', flush=True)
    base = home / 'runs/main' / object_hash(config)[:12]
    jobs = parse_jobs(a.jobs, len(config['seeds']))
    work = [(a.code, job_config(config, i, tasks, a.instances), str(base / f'job-{i:03d}' / 'attempt_01'), smoke) for i in jobs]
    if a.workers <= 1:
        for w in work: print(*run_job(*w), flush=True)
        return
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for fut in as_completed([pool.submit(run_job, *w) for w in work]): print(*fut.result(), flush=True)


if __name__ == '__main__':
    main()
