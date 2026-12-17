"""Evaluate the retail_curv condition of the component analysis on the full-class (common) outcome grid for all
4,489 primary retail windows. Imports the released code read-only. The rule: the outcome grid of every window is the one
the full class of the main comparison uses (the grid of the nominal reference); everything else is unchanged.

Usage: python analysis/curvature_common_grid_run.py --components RUN_HOME --out FILE.jsonl [--workers N] [--grid common|own] [--limit N] [--ids FILE]
--grid own re-evaluates with the condition's own (curvature-only) grid: code-identity check against the archived rows.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'src')); sys.path.insert(0, str(PKG / 'analysis'))
import run_rows  # noqa: E402
from acquisition_study import real, design  # noqa: E402

CONFIG = PKG / 'configs/component_analysis.json'


def one(inst, grid):
    t = time.time(); c = json.loads(CONFIG.read_text()); cc = next(x for x in c['conditions']['retail'] if x['name'] == 'retail_curv')
    p = real.retail_problem(c, cc, inst)
    if grid == 'common':
        full = dict(cc); full.pop('robust_sizes'); pf = real.retail_problem(c, full, inst)
        assert [b.name for b in pf['robust']] == [f'robust_k{k}_s{s}' for k in (0., .25, .5) for s in (None, 10)]
        p['outcome_mass'] = pf['outcome_mass']
    rows = design.evaluate_instance('retail', inst, p, cc)
    for r in rows: r['instance_id'] = p['instance_id']; r['grid'] = grid
    return dict(instance=int(inst), instance_id=p['instance_id'], elapsed_seconds=time.time() - t, rows=rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--components', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8); ap.add_argument('--grid', choices=['common', 'own'], default='common')
    ap.add_argument('--limit', type=int); ap.add_argument('--ids', help='file with instance_ids to evaluate (one per line)')
    a = ap.parse_args(); out = Path(a.out)
    if out.exists(): sys.exit(f'{out} exists')
    insts = {}
    for _, job_rows in run_rows.row_files(a.components):
        for r in job_rows:
            if r['task'] == 'retail' and r['condition'] == 'retail_curv' and r['method'] == 'evsi':
                assert r['instance_id'] not in insts; insts[r['instance_id']] = r['instance']
    assert len(insts) == 4489, len(insts)
    todo = sorted(insts)
    if a.ids: keep = set(Path(a.ids).read_text().split()); todo = [i for i in todo if i in keep]
    if a.limit: todo = todo[:a.limit]
    print(f'{len(todo)} windows, grid={a.grid}, workers={a.workers}', flush=True)
    t0 = time.time(); n = 0; fails = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool, open(out, 'w') as fh:
        futs = {pool.submit(one, insts[i], a.grid): i for i in todo}
        for f in as_completed(futs):
            try:
                r = f.result()
            except Exception as e:  # recorded, not swallowed: the analysis requires all windows
                fails.append(dict(instance_id=futs[f], error=repr(e))); print('FAIL', futs[f], repr(e), flush=True); continue
            fh.write(json.dumps(r) + '\n'); n += 1
            if n % 100 == 0 or n == len(todo): print(f'{n}/{len(todo)} {time.time() - t0:.0f}s', flush=True)
    print(json.dumps(dict(done=n, failed=len(fails), failures=fails, wall_seconds=time.time() - t0)), flush=True)
