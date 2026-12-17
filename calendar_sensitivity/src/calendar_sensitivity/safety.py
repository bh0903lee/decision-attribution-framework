"""CPU-only execution, immutable input bindings, and external output isolation."""
import hashlib
import json
import os
import math
import resource
import signal
import tempfile
import time
from pathlib import Path
from .runtime import verify_bindings

REPOSITORY = Path(__file__).resolve().parents[3]  # package root
OUTPUT_ROOT = Path(os.environ.get('CALENDAR_OUTPUT_ROOT', tempfile.gettempdir())).resolve()
FOLLOWUP = Path(__file__).resolve().parents[2]
FROZEN = FOLLOWUP.parent / 'cohort'


def enforce_cpu():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = '1'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def checked_output(path, create=True):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError('Output must be an absolute path')
    resolved = path.resolve()
    if resolved == REPOSITORY or REPOSITORY in resolved.parents:
        raise ValueError('Output resolves inside the repository')
    if resolved == OUTPUT_ROOT or OUTPUT_ROOT not in resolved.parents:
        raise ValueError('Output must be a new subdirectory of the designated external root')
    if resolved.exists() and (not resolved.is_dir() or any(resolved.iterdir())):
        raise ValueError('Output directory is not empty')
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def load_config(path):
    config = json.loads(Path(path).read_text())
    verify_bindings(config, 'calendar')
    for relative, expected in config['bound_sha256'].items():
        if digest(REPOSITORY / relative) != expected:
            raise ValueError('Bound input changed: ' + relative)
    if config['resamples'] != 10000 or config['confidence_level'] != 0.9875:
        raise ValueError('calendar-sensitivity inference settings differ from the fixed configuration')
    return config


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


class ResourceBudget:
    """Cumulative checkpoints plus an OS CPU backstop for long numerical calls.

    Memory is checked at stage boundaries using peak RSS, not an address-space
    limit (NumPy's virtual mappings are not resident memory). Limits/signals are
    restored on exit so fixture tests do not alter their parent process budget.
    """
    def __init__(self, seconds, memory_mib, start):
        if not math.isfinite(seconds) or not 0 < seconds <= 7200:
            raise ValueError('CPU budget must be in (0, 7200] seconds')
        if not math.isfinite(memory_mib) or memory_mib <= 0:
            raise ValueError('Positive finite memory budget required')
        self.seconds, self.memory_mib, self.start = seconds, memory_mib, start
        self.old_limits = resource.getrlimit(resource.RLIMIT_CPU)
        self.old_handler = signal.getsignal(signal.SIGXCPU)
        used = resource.getrusage(resource.RUSAGE_SELF)
        cap = math.ceil(used.ru_utime + used.ru_stime + seconds) + 1
        for old in self.old_limits:
            if old != resource.RLIM_INFINITY:
                cap = min(cap, old)
        signal.signal(signal.SIGXCPU, self._expired)
        resource.setrlimit(resource.RLIMIT_CPU, (cap, self.old_limits[1]))

    @staticmethod
    def _expired(signum, frame):
        raise TimeoutError('CPU quota exhausted; incomplete execution')

    def check(self):
        if time.process_time() - self.start >= self.seconds:
            raise TimeoutError('CPU quota exhausted; partial rows retained and no summary produced')
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 > self.memory_mib:
            raise MemoryError('Peak resident memory exceeds configured budget')

    def close(self):
        resource.setrlimit(resource.RLIMIT_CPU, self.old_limits)
        signal.signal(signal.SIGXCPU, self.old_handler)
