"""Enlarged class deciding with no measurement on weekly sales and grocery (descriptive; Supplementary Material, Section B.2,
paragraph "The decision effect without measurement").

The class decides on the initial data alone with the model-averaged terminal rule (class_no_measurement_run.class_action with
no measurement), the analogue of Table S6 for gift retail (analysis/class_no_measurement_run.py). Validity checks against the
rows of the Poisson nominal condition (stw_ps1, grocery_ps1), counted per source (0 = every window passes): same window, same
no-measurement action of the nominal model, and the class action at the nominal and at the class measurement equal the
recorded actions of evsi_design_bma_act and bma_evsi.

Effects, in units of S = mean no-measurement loss of the Poisson nominal model of the source, with 95% product-cluster
bootstrap intervals (10,000 resamples, seed 20261123):
  class_none_minus_nominal_none = (class with no measurement - nominal model with no measurement) / S
  D_N = (evsi_design_bma_act - evsi) / S   (decision effect at the nominal measurement)

Usage: python analysis/class_none_sources.py --weekly DEP/dispersion_analysis --grocery RUN/grocery --out OUT/class_none_sources.json
           [--workers N]
DEP/dispersion_analysis holds the rows of configs/dispersion_analysis.json, RUN/grocery those of configs/grocery.json (Grocery
source in the README; the grocery windows must be in data/processed/).
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'src')); sys.path.insert(0, str(PKG / 'analysis'))
import run_rows  # noqa: E402
from acquisition_study import real, design as v5  # noqa: E402,F401  (importing real registers the demand tasks)
import class_no_measurement_run as CN  # noqa: E402

COND = dict(belief_kappa=0.0, cost=[4.0, 1.0], prior_scale=1.0, primary=False)
CFG = json.loads((PKG / 'configs' / 'crossed_arms.json').read_text())
SEED, B = 20261123, 10000
SOURCES = (('weekly_sales', 'weekly', 'stw', 'stw_ps1'), ('grocery', 'grocery', 'grocery', 'grocery_ps1'))


def one(task, inst, arch):
    p = v5.PROBLEMS[task](CFG, dict(COND, name='x'), inst); tl = p['truth_loss']
    prim = p['belief']; w0, _ = prim.posterior_d0(p['d0']); a_none = int(np.argmin(w0 @ prim.loss)); a_cn = CN.class_action(p, None)
    return dict(instance_id=p['instance_id'], class_none_loss=float(tl[a_cn]), check_id=p['instance_id'] == arch['instance_id'],
                check_none=a_none == arch['none_action'], check_nb=CN.class_action(p, arch['evsi_design_index']) == arch['evsi_design_bma_act_action'],
                check_bb=CN.class_action(p, arch['bma_evsi_design_index']) == arch['bma_evsi_action'])


def recorded(home, task, cond):
    by = {}
    for _, rows in run_rows.row_files(home):
        run_rows.require_ok(rows, lambda r: r.get('task') == task and r.get('condition') == cond)
        for r in rows:
            if r.get('task') == task and r.get('condition') == cond and r.get('status') == 'OK' and 'method' in r:
                by.setdefault(r['instance_id'], {})[r['method']] = r
    if not by: raise ValueError(f'{home}: no rows of {task}/{cond}')
    return {iid: dict(instance=m['none']['instance'], instance_id=iid, none_action=m['none']['action'], none_loss=m['none']['regret'],
                      evsi_design_index=m['evsi']['design_index'], bma_evsi_design_index=m['bma_evsi']['design_index'],
                      evsi_design_bma_act_action=m['evsi_design_bma_act']['action'], bma_evsi_action=m['bma_evsi']['action'],
                      dn=m['evsi_design_bma_act']['regret'] - m['evsi']['regret']) for iid, m in by.items()}


def boot(ids, d, S, seed=SEED):
    cl = np.array([i.split(':')[0] for i in ids]); u, inv = np.unique(cl, return_inverse=True)
    idx = np.random.default_rng(seed).integers(len(u), size=(B, len(u))); s = np.bincount(inv, weights=d / S); n = np.bincount(inv)
    m = s[idx].sum(1) / n[idx].sum(1); return dict(mean=float(d.mean() / S), interval95=[float(np.quantile(m, .025)), float(np.quantile(m, .975))])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--weekly', required=True, help='run home of configs/dispersion_analysis.json')
    ap.add_argument('--grocery', required=True, help='run home of configs/grocery.json')
    ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    res = {}
    for src, arg, task, cond in SOURCES:
        arch = recorded(getattr(a, arg), task, cond); ids = sorted(arch)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(one, [task] * len(ids), [arch[i]['instance'] for i in ids], [arch[i] for i in ids], chunksize=10))
        checks = {k: int(sum(not r[k] for r in rows)) for k in ('check_id', 'check_none', 'check_nb', 'check_bb')}
        cn = np.array([r['class_none_loss'] for r in rows]); none = np.array([arch[i]['none_loss'] for i in ids])
        S = none.mean()
        res[src] = dict(n=len(ids), S=float(S), failed_checks=checks, class_none_minus_nominal_none=boot(ids, cn - none, S),
                        D_N=boot(ids, np.array([arch[i]['dn'] for i in ids]), S))
        print(src, json.dumps(res[src]), flush=True)
    with open(a.out, 'w') as f: json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
