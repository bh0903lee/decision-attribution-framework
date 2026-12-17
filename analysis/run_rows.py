"""Validated reading of per-instance rows from a run home.

A run home holds RUN_HOME/runs/main/<config hash>/<job>/attempt_NN/{rows.json,manifest.json} (scripts/run_jobs.py).
Only one configuration folder is accepted, and only the last attempt of every job is read. That attempt must have a
manifest with status PASS, must not be a smoke run, and its rows.json must match the SHA-256 recorded in the manifest.
Anything else stops the analysis with RunInputError instead of being aggregated. The analyses also call require_ok, so a
row that failed to evaluate stops the analysis instead of shrinking it.
"""
import hashlib
import json
import os
import re

ATTEMPT = re.compile(r'attempt_(\d+)$')


class RunInputError(ValueError):
    pass


def config_folder(home):
    """The single configuration folder below RUN_HOME/runs/main."""
    main = os.path.join(home, 'runs', 'main')
    if not os.path.isdir(main): raise RunInputError(f'{home}: no runs/main folder')
    folders = sorted(d for d in os.listdir(main) if os.path.isdir(os.path.join(main, d)))
    if len(folders) != 1: raise RunInputError(f'{home}: expected one configuration folder in runs/main, found {folders}')
    return os.path.join(main, folders[0])


def last_attempts(home):
    """{job: last attempt folder} in sorted job order (attempts compared by number); no manifest check."""
    root = config_folder(home); out = {}
    for job in sorted(os.listdir(root)):
        jd = os.path.join(root, job)
        if not os.path.isdir(jd): continue
        attempts = [(int(m.group(1)), a) for a in os.listdir(jd) if (m := ATTEMPT.match(a)) and os.path.isdir(os.path.join(jd, a))]
        if not attempts: raise RunInputError(f'{jd}: no attempt folder')
        out[job] = os.path.join(jd, max(attempts)[1])
    if not out: raise RunInputError(f'{root}: no jobs')
    return out


def read_rows(attempt):
    """Rows of one completed, non-smoke attempt whose rows.json matches the manifest hash."""
    mpath = os.path.join(attempt, 'manifest.json'); rpath = os.path.join(attempt, 'rows.json')
    if not os.path.isfile(mpath): raise RunInputError(f'{attempt}: missing manifest.json')
    with open(mpath) as stream: man = json.load(stream)
    if man.get('status') != 'PASS': raise RunInputError(f'{attempt}: status {man.get("status")!r}, not PASS')
    if man.get('smoke') is True or man.get('stage') == 'smoke': raise RunInputError(f'{attempt}: smoke run')
    expected = (man.get('output_hashes') or {}).get('rows.json')
    if not expected: raise RunInputError(f'{attempt}: manifest records no rows.json hash')
    if not os.path.isfile(rpath): raise RunInputError(f'{attempt}: missing rows.json')
    with open(rpath, 'rb') as stream: data = stream.read()
    if hashlib.sha256(data).hexdigest() != expected: raise RunInputError(f'{attempt}: rows.json does not match the manifest hash')
    return json.loads(data)


def require_ok(rows, keep=lambda r: True):
    """Stop if a row selected by keep did not evaluate (status other than OK); no result is written."""
    bad = [r for r in rows if keep(r) and r.get('status', 'OK') != 'OK']
    if bad: raise RunInputError(f'{len(bad)} non-OK row(s) in the analysed tasks, e.g. {bad[0].get("error", bad[0].get("status"))!r}')


def row_files(home):
    """Validated attempts as (job, rows) pairs in sorted job order."""
    for job, attempt in last_attempts(home).items(): yield job, read_rows(attempt)


def load(home):
    """All rows of the run home, job by job in sorted job order and in file order within a job."""
    rows = []
    for _, r in row_files(home): rows += r
    return rows
