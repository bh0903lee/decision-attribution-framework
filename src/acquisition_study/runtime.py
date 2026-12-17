"""Repository-local execution, provenance records and atomic artifacts."""
from __future__ import annotations
import argparse
import fcntl
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

REPO = Path(__file__).resolve().parents[2]

def now():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('x') as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

def repository_files(repo=REPO):
    # Generated outputs, raw data and the separately bound sub-studies are excluded; README, notices and docs are hashed.
    excluded = {'.git', '__pycache__', '.pytest_cache', 'build', 'dist', 'cohort', 'calendar_sensitivity', 'results'}
    return sorted(p for p in repo.rglob('*') if p.is_file()
                  and not any(x in excluded or x.endswith('.egg-info') for x in p.relative_to(repo).parts)
                  and p.name != 'source_manifest.json'
                  and not p.name.endswith(('.pyc', '.pyo'))
                  and not p.relative_to(repo).as_posix().startswith(('data/raw/', 'results/'))
                  and p.relative_to(repo).as_posix() not in ('data/processed/turbofan_instances.json', 'data/processed/grocery_instances.json', 'data/processed/m5_instances.json'))  # generated locally (DATA_NOTICE.md)

def source_hashes(repo=REPO):
    # Bind entry points, code, configurations, processed data and dependency locks, not generated outputs.
    return {p.relative_to(repo).as_posix(): sha(p) for p in repository_files(repo)}

def verify_repository(repo=REPO):
    record = json.loads((repo/'source_manifest.json').read_text())
    actual = source_hashes(repo)
    rows = record['files']
    recorded = {row['path']: row['sha256'] for row in rows}
    if len(recorded) != len(rows) or recorded != actual:
        raise ValueError('Repository integrity mismatch: missing, additional or changed files')
    return dict(status='PASS', files=len(actual))

def verify_outputs(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest.get('status') != 'PASS':
        raise ValueError('Run is not complete')
    if not {'rows.json','analysis.json'} <= set(manifest.get('output_hashes',{})):
        raise ValueError('Missing required output hashes')
    for name, expected in manifest['output_hashes'].items():
        path = (directory/name).resolve()
        if not path.is_relative_to(directory.resolve()) or sha(path) != expected:
            raise ValueError('Corrupt or unsafe output: ' + name)
    return manifest

def validate_config(config, repo=REPO):
    if config.get('stage') not in ('smoke','poc','main'):
        raise ValueError('Invalid stage')
    canonical = json.loads((repo/'configs'/f"{config['stage']}.json").read_text())
    if config['topic'] != canonical['topic'] or config['stage'] not in ('smoke', 'poc', 'main'):
        raise ValueError('Invalid topic/stage')
    seeds = config.get('seeds', [])
    if not seeds or len(seeds) != len(set(seeds)) or not set(seeds) <= set(canonical['seeds']):
        raise ValueError('Unknown, empty or duplicate stage seed')
    ignore = {'seeds', 'data', 'data_sha256', 'data_name', 'dataset_id', 'dataset_provenance', 'hypothesis_id', 'job_id'}
    for key in set(canonical) | set(config):
        if key in ignore:
            continue
        if config.get(key) != canonical.get(key):
            raise ValueError('Unreviewed config change: ' + key)
    if config.get('data'):
        if not config.get('data_sha256') or sha(config['data']) != config['data_sha256']:
            raise ValueError('Data checksum mismatch')

def environment():
    versions = {}
    for name in ('numpy', 'scipy', 'matplotlib'):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    return dict(python=sys.version, platform=platform.platform(),
                versions=versions, cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
                cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES', ''),
                threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')})

def _execute(config, out, *, repo=REPO):
    validate_config(config, repo)
    out = Path(out).resolve()
    if out.is_relative_to(repo.resolve()):
        raise ValueError('Run outputs must be outside the source repository')
    out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    manifest = dict(status='RUNNING', stage=config['stage'], topic=config['topic'], config=config,
                    config_hash=object_hash(config), source_hashes=source_hashes(repo), environment=environment(),
                    started_utc=now(), pid=os.getpid(), process_identity=process_identity(), input_sha256=config.get('data_sha256'),
                    main_executed=config['stage']=='main', command=sys.argv)
    atomic_json(out/'manifest.json', manifest)
    try:
        from . import engine
        from .analysis import analyze
        rows = engine.run(config, out)
        if not rows:
            raise ValueError('Empty experiment output')
        atomic_json(out/'rows.json', rows)
        atomic_json(out/'analysis.json', analyze(config['topic'], rows))
        if manifest['source_hashes'] != source_hashes(repo):
            raise ValueError('Source changed during execution; result invalidated')
        manifest.update(status='PASS', rows=len(rows), finished_utc=now(), elapsed_seconds=time.monotonic()-started,
                        output_hashes={p.relative_to(out).as_posix(): sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name!='manifest.json'})
        atomic_json(out/'manifest.json', manifest)
        return manifest
    except BaseException as error:
        manifest.update(status='FAIL', finished_utc=now(), elapsed_seconds=time.monotonic()-started,
                        error_type=type(error).__name__, error=str(error))
        atomic_json(out/'manifest.json', manifest)
        raise

def process_identity():
    try:
        stat=Path(f'/proc/{os.getpid()}/stat').read_text();fields=stat[stat.rfind(')')+2:].split()
        return Path('/proc/sys/kernel/random/boot_id').read_text().strip()+':'+fields[19]
    except OSError:return None


def execute(config, out, *, repo=REPO):
    if config.get('job_id'):
        parent=Path(out).resolve().parent;parent.mkdir(parents=True,exist_ok=True)
        with (parent/'.execution.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:raise RuntimeError('Job is held by another process')
            return _execute(config,out,repo=repo)
    return _execute(config,out,repo=repo)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['smoke','verify'], required=True)
    parser.add_argument('--config'); parser.add_argument('--out'); parser.add_argument('--data')
    args = parser.parse_args()
    if args.stage == 'verify':
        print(json.dumps(verify_repository())); return
    if not args.out:
        parser.error('--out required')
    config = json.loads(Path(args.config or REPO/'configs'/f'{args.stage}.json').read_text())
    if config['stage'] != args.stage:
        parser.error('Configuration stage does not match the requested stage')
    if args.data:
        config.update(data=str(Path(args.data).resolve()), data_sha256=sha(args.data), data_name='provided_input')
    result = execute(config, args.out)
    print(json.dumps(dict(status=result['status'],topic=result['topic'],stage=result['stage'],rows=result['rows'])))

if __name__ == '__main__':
    main()
