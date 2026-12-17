"""Local numerical sensitivity of the curvature-only class (component analysis, condition retail_curv).

The 58 retail windows whose archived nominal-EVSI score equals the no-measurement belief risk (near-zero EVSI, so the
design choice is a numerical tie) are re-evaluated with the outcome grid of the full six-member class while the
curvature-only class still decides. The archived rows of the other windows are kept. Reported: H10 and D1 with
product-cluster bootstrap intervals (seed 20261014, 40 x 250 resamples, 98.75% level), the number of changed designs
and losses per arm, and the mean losses before and after.

Usage: python analysis/curvature_grid_sensitivity.py --crossed-arms RUN_HOME --components RUN_HOME --out OUT_DIR
           [--workers 4] [--limit N]
RUN_HOME are the per-instance row homes of configs/crossed_arms.json and configs/component_analysis.json (per-instance row archive).
OUT_DIR (must not exist) receives curvature_grid_sensitivity_rows.json and curvature_grid_sensitivity.json.
--limit N re-evaluates only the first N selected windows (smoke test; the summary is then not the reported one).
About 500 CPU-seconds for the 58 windows.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'src'))
sys.path.insert(0, str(PKG / 'analysis'))
import run_rows  # noqa: E402
from acquisition_study import real, design  # noqa: E402

CONFIG = PKG / 'configs/component_analysis.json'
METHODS = ['evsi', 'evsi_design_bma_act', 'bma_evsi', 'bma_design_evsi_act']
SELECTION_RULE = 'abs(no_assay_belief_risk - archived evsi score) < 1e-6 * no_assay_belief_risk in the component-analysis retail_curv rows'


def read_rows(home, condition):
    rows = {}
    for _, job_rows in run_rows.row_files(home):
        for r in job_rows:
            if r['task'] == 'retail' and r['condition'] == condition:
                key = (r['instance_id'], r['method'])
                assert key not in rows, key
                rows[key] = r
    return rows


def one(rec):
    t = time.time(); c = json.loads(CONFIG.read_text()); cc = next(x for x in c['conditions']['retail'] if x['name'] == 'retail_curv')
    full = dict(cc); full.pop('robust_sizes')
    p = real.retail_problem(c, cc, rec['instance']); pf = real.retail_problem(c, full, rec['instance']); p['outcome_mass'] = pf['outcome_mass']
    rows = design.evaluate_instance('retail', rec['instance'], p, cc)
    return {'instance_id': rec['instance_id'], 'instance': rec['instance'], 'elapsed_seconds': time.time() - t,
            'common_full_class_grid_rows': {r['method']: r for r in rows if r['method'] in METHODS},
            'matches_v7_design': next(r for r in rows if r['method'] == 'evsi')['design_index'] == rec['crossed_arm_design_index']}


def summarize(xa, comp, grid_rows, n_selected):
    ids = sorted(i for i, m in xa if m == 'evsi'); pos = {i: j for j, i in enumerate(ids)}; N = len(ids)
    S = float(np.mean([xa[i, 'none']['regret'] for i in ids]))
    old = {m: np.array([comp[i, m]['regret'] for i in ids]) for m in METHODS}; new = {m: v.copy() for m, v in old.items()}; details = {}
    for m in METHODS:
        changed = []
        for x in grid_rows:
            i = x['instance_id']; r = x['common_full_class_grid_rows'][m]; new[m][pos[i]] = r['regret']; before = comp[i, m]
            if any(r[k] != before[k] for k in ['design_index', 'regret']):
                changed.append({'instance_id': i, 'old_design_index': before['design_index'], 'new_design_index': r['design_index'], 'old_loss': before['regret'],
                                'new_loss': r['regret'], 'nominal_design_previously_stable': xa[i, 'evsi']['design_index'] == comp[i, 'evsi']['design_index']})
        details[m] = {'changed_designs': sum(x['old_design_index'] != x['new_design_index'] for x in changed), 'changed_losses': sum(x['old_loss'] != x['new_loss'] for x in changed),
                      'total_loss_delta': float((new[m] - old[m]).sum()), 'mean_change': float((new[m] - old[m]).mean()), 'normalized_change': float((new[m] - old[m]).mean() / S), 'changes': changed}
    ref = np.array([xa[i, 'evsi']['regret'] for i in ids]); clusters = sorted({i.rsplit(':', 1)[0] for i in ids})
    ind = np.array([clusters.index(i.rsplit(':', 1)[0]) for i in ids]); ns = np.bincount(ind)

    def boot(x):
        sums = np.bincount(ind, weights=x); rng = np.random.default_rng(20261014); vals = []
        for _ in range(40):
            k = rng.integers(0, len(clusters), size=(250, len(clusters))); vals.extend((sums[k].sum(1) / ns[k].sum(1) / S).tolist())
        return np.quantile(vals, [.00625, .99375]).tolist()

    def contrast(x):
        value = float(np.mean(x) / S); ci = boot(x); return {'effect': value, 'interval_98_75': ci, 'criterion': bool(value <= -.05 and ci[1] < 0)}
    return {'n_total': N, 'n_local_sensitivity': n_selected, 'S': S, 'all_58_nominal_designs_match_v7_after_full_grid': all(x['matches_v7_design'] for x in grid_rows),
            'methods': details, 'H10_archived_recomputed': contrast(old['bma_evsi'] - ref), 'H10_local_full_grid_sensitivity': contrast(new['bma_evsi'] - ref),
            'D1_archived': contrast(old['evsi_design_bma_act'] - old['evsi']), 'D1_local_full_grid_sensitivity': contrast(new['evsi_design_bma_act'] - new['evsi']),
            'D1_delta_S': float(np.mean((new['evsi_design_bma_act'] - new['evsi']) - (old['evsi_design_bma_act'] - old['evsi'])) / S),
            'mean_losses_archived': {m: float(x.mean()) for m, x in old.items()}, 'mean_losses_local_full_grid': {m: float(x.mean()) for m, x in new.items()},
            'limitations': ['This is a local numerical sensitivity; it does not replace the archived estimates.',
                            'Only 58 near-zero nominal-EVSI cases were recomputed; the remaining 4431 cases were not checked for class-policy grid sensitivity.',
                            'Reusing the full class grid reproduces a baseline numerical convention; it is not a theorem that this grid/tie choice is uniquely correct.',
                            'Intervals independently recomputed with 10000 product-cluster resamples, seed 20261014, fixed observed S; they need not exactly match archived intervals.']}


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--crossed-arms', dest='crossed_arms', required=True, help='RUN_HOME of the crossed-arm configuration')
    ap.add_argument('--components', dest='components', required=True, help='RUN_HOME of the component-analysis configuration')
    ap.add_argument('--out', required=True, help='output folder; must not exist')
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, help='smoke test: re-evaluate only the first N selected windows')
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    xa = read_rows(a.crossed_arms, 'retail_ps1'); comp = read_rows(a.components, 'retail_curv')
    ids = sorted(i for i, m in xa if m == 'evsi'); assert len(ids) == 4489
    assert set(ids) == {i for i, m in comp if m == 'evsi'}
    selected = [{'instance_id': i, 'instance': x['instance'], 'crossed_arm_design_index': xa[i, 'evsi']['design_index']} for (i, m), x in sorted(comp.items())
                if m == 'evsi' and abs(x['no_assay_belief_risk'] - x['score']) < 1e-6 * x['no_assay_belief_risk']]
    assert len(selected) == 58
    todo = selected[:a.limit] if a.limit else selected
    if a.limit: print('--limit: smoke test, not the reported sensitivity', flush=True)
    done = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for fut in as_completed([pool.submit(one, r) for r in todo]):
            r = fut.result(); done.append(r); print(r['instance_id'], round(r['elapsed_seconds'], 1), r['matches_v7_design'], len(done), flush=True)
    done.sort(key=lambda x: x['instance_id'])
    (out / 'curvature_grid_sensitivity_rows.json').write_text(json.dumps({'selection_rule': SELECTION_RULE, 'selection_size': len(selected),
        'selected_ids': [x['instance_id'] for x in selected], 'completed': len(done), 'rows': done}, indent=2))
    summary = summarize(xa, comp, done, len(done))
    (out / 'curvature_grid_sensitivity.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ('methods', 'limitations')}, indent=2))
