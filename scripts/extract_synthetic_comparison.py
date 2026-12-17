"""Order-preserving extract of the synthetic-comparison test regrets (input of Table S16).

Usage: python scripts/extract_synthetic_comparison.py ROWS_HOME --out FILE.jsonl.gz

ROWS_HOME is a run home of configs/synthetic_comparison_test.json (per-job rows.json under runs/main/*/*/attempt_*/).
The last attempt of every job is read in sorted job order after the manifest checks of analysis/run_rows.py, and rows are kept in file order, because the bootstrap of
scripts/verify_reported_values.py depends on that order. Only status OK rows of the inventory and maintenance tasks are kept.
Line 1 is a header {"locked": ..., "jobs": N} with the development-scale values of each task; every further line is [task, condition, instance, {method: regret}].
"""
import argparse
import gzip
import io
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis'))
import run_rows  # noqa: E402

SOURCE = 'development split (300 instances)'


def collect(home):
    """Return (development-scale values, number of jobs, {(task, condition, instance): {method: regret}}) in file order."""
    by = defaultdict(dict); dev = {}; jobs = 0
    for _, rows in run_rows.row_files(home):
        jobs += 1
        for r in rows:
            if r.get('status') != 'OK' or r['task'] not in ('inventory', 'maintenance'): continue
            by[(r['task'], r['condition'], r['instance'])][r['method']] = r['regret']
            if r.get('locked') and r['task'] not in dev: dev[r['task']] = dict(r['locked'], locked_from=SOURCE)
    return dev, jobs, by


def write(path, dev, jobs, by):
    with open(path, 'xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=9, mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding='utf-8', newline='\n') as f:
        f.write(json.dumps({'locked': dev, 'jobs': jobs}) + '\n')
        for (t, c, i), m in by.items(): f.write(json.dumps([t, c, i, m]) + '\n')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('home', help='run home of the synthetic-comparison test configuration')
    ap.add_argument('--out', required=True, help='output .jsonl.gz (must not exist)')
    a = ap.parse_args()
    dev, jobs, by = collect(a.home)
    write(a.out, dev, jobs, by)
    print(len(by), 'instance records from', jobs, 'jobs ->', a.out, os.path.getsize(a.out), 'bytes')
