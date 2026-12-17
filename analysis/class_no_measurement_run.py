"""Enlarged class deciding with no measurement (enlarged class, BMA terminal rule, D0 only) per retail window, with code-validity
checks against the archived crossed-arm rows. Imports the released code read-only.

Usage: python analysis/class_no_measurement_run.py --crossed RUN_HOME_v7 --components RUN_HOME_v9 --out FILE.jsonl [--workers N]
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import argparse, json, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'src')); sys.path.insert(0, str(PKG / 'analysis'))
import run_rows  # noqa: E402
from acquisition_study import real, design  # noqa: E402

CONFIGS = {'retail_ps1': PKG / 'configs/crossed_arms.json', 'retail_nbnom': PKG / 'configs/component_analysis.json'}


def class_action(problem, j):
    """act_bma of design.evaluate_instance; j=None: no measurement (likelihood factor 1)."""
    posts_m, lev, losses = [], [], []
    for m in problem['robust']:
        w, e = m.posterior_d0(problem['d0'])
        if j is None:
            p, s = w, 1.0
        else:
            lik = m.density_at(j, problem['y'][j]); p = w * lik; s = p.sum(); p = p / s if s > 0 else w
        posts_m.append(p); lev.append(e + np.log(max(s, 1e-300))); losses.append(m.loss)
    lev = np.array(lev); return design.bma_action(posts_m, np.exp(lev - logsumexp(lev)), losses)


def one(cond_name, inst, arch):
    c = json.loads(CONFIGS[cond_name].read_text()); cc = next(x for x in c['conditions']['retail'] if x['name'] == cond_name)
    p = real.retail_problem(c, cc, inst); tl = p['truth_loss']; best = float(tl.min())
    prim = p['belief']; w0, _ = prim.posterior_d0(p['d0'])
    a_none = int(np.argmin(w0 @ prim.loss)); a_cn = class_action(p, None)
    je, jb = arch['evsi_design_index'], arch['bma_evsi_design_index']
    out = dict(condition=cond_name, instance=int(inst), instance_id=p['instance_id'],
               class_none_action=int(a_cn), class_none_loss=float(tl[a_cn] - best), none_action_recomputed=a_none,
               check_id=p['instance_id'] == arch['instance_id'], check_none=a_none == arch['none_action'],
               check_evsi_design_bma_act=class_action(p, je) == arch['evsi_design_bma_act_action'],
               check_bma_evsi=class_action(p, jb) == arch['bma_evsi_action'],
               members=[m.name for m in p['robust']])
    return out


def archived(home, cond):
    by = {}
    for _, rows in run_rows.row_files(home):
        for r in rows:
            if r.get('task') == 'retail' and r.get('condition') == cond and r.get('status') == 'OK' and 'method' in r:
                by.setdefault(r['instance_id'], {})[r['method']] = r
    out = {}
    for iid, m in by.items():
        out[iid] = dict(instance=m['none']['instance'], instance_id=iid, none_action=m['none']['action'],
                        evsi_design_index=m['evsi']['design_index'], bma_evsi_design_index=m['bma_evsi']['design_index'],
                        evsi_design_bma_act_action=m['evsi_design_bma_act']['action'], bma_evsi_action=m['bma_evsi']['action'])
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--crossed', required=True); ap.add_argument('--components', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=16); a = ap.parse_args()
    out = Path(a.out)
    if out.exists(): sys.exit(f'{out} exists')
    tasks = []
    for cond, home in (('retail_ps1', a.crossed), ('retail_nbnom', a.components)):
        arch = archived(home, cond); assert len(arch) == 4489, (cond, len(arch))
        tasks += [(cond, v['instance'], v) for _, v in sorted(arch.items())]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.workers) as pool, open(out, 'x') as fh:
        res = list(pool.map(one, *zip(*tasks), chunksize=20))
        for r in res: fh.write(json.dumps(r) + '\n')
    bad = {k: sum(not r[k] for r in res) for k in ('check_id', 'check_none', 'check_evsi_design_bma_act', 'check_bma_evsi')}
    print(json.dumps(dict(rows=len(res), failed_checks=bad, wall_seconds=time.time() - t0)), flush=True)
