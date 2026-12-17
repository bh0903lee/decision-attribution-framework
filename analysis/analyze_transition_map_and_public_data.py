"""Transition map (Fig. 7, Table S17) and public-data comparison (Tables S3 and S4). Reads per-instance rows from RUN_HOME.

B (boundary map, synthetic): per (task, condition) cell, S_cell = mean 'none' regret; Delta_X = mean (X - evsi)/S_cell for
X in {bma_evsi, robust_evsi} with 95% instance-bootstrap intervals; kappa*(concentration) = smallest true kappa in the grid
whose Delta_bma upper limit < 0. Decomposition (criterion vs class): report Delta_bma - Delta_robust per cell.
R (real data): 4 primary contrasts per task on the primary condition, unit S = mean realised 'none' loss,
Bonferroni 98.75% cluster bootstrap (retail cluster = StockCode; turbofan cluster = engine). Effect threshold 5% of S.
--synthetic-only skips the real-data rows and writes no 'real' key (used for configs/transition_map.json, whose real-data
rows repeat one block per job and are not analysed; the real-data results come from configs/public_data.json).
"""
import argparse, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import run_rows

def load(home):
    """Rows of the last attempt of every job, validated against its manifest (run_rows.py)."""
    return run_rows.load(home)

def cluster_boot(values, clusters, level, rng, B=10000):
    values = np.asarray(values); clusters = np.asarray(clusters); ids = np.unique(clusters)
    sums = {c: (values[clusters == c].sum(), (clusters == c).sum()) for c in ids}
    S = np.array([sums[c][0] for c in ids]); N = np.array([sums[c][1] for c in ids])
    idx = rng.integers(len(ids), size=(B, len(ids))); means = S[idx].sum(1) / N[idx].sum(1); a = (1 - level) / 2
    return [float(np.quantile(means, a)), float(np.quantile(means, 1 - a))]

def analyse(rows, synthetic_only=False):
    run_rows.require_ok(rows, lambda r: not (synthetic_only and r.get('task') in ('retail', 'turbofan')))
    rng = np.random.default_rng(810810); out = dict(boundary=[], real=[])
    by = defaultdict(dict)
    seen = set()
    for r in rows:
        if r.get('status') == 'OK' and 'method' in r:
            if synthetic_only and r['task'] in ('retail', 'turbofan'): continue
            if r['task'] in ('retail', 'turbofan'):  # guard: each real-data instance must be evaluated exactly once
                key = (r['task'], r['condition'], r['instance_id'], r['method'])
                if key in seen: raise ValueError(f'duplicate real-data row {key}: the run evaluated the same instance more than once')
                seen.add(key)
            by[(r['task'], r['condition'], r['instance'])][r['method']] = r
    cells = defaultdict(list)
    for (task, cond, inst), m in by.items(): cells[(task, cond)].append(m)
    for (task, cond), ms in sorted(cells.items()):
        if task not in ('inventory', 'maintenance'): continue
        S = float(np.mean([m['none']['regret'] for m in ms])); e = dict(task=task, condition=cond, n=len(ms), S=S, decision_room=S > 1e-6)
        for X in ['bma_evsi', 'robust_evsi', 'full_eig', 'targeted_eig', 'none']:
            d = np.array([(m[X]['regret'] - m['evsi']['regret']) / max(S, 1e-9) for m in ms]); idx = rng.integers(len(d), size=(10000, len(d)))
            e[f'delta_{X}'] = dict(mean=float(d.mean()), ci95=[float(np.quantile(d[idx].mean(1), .025)), float(np.quantile(d[idx].mean(1), .975))])
        e['bma_minus_robust'] = e['delta_bma_evsi']['mean'] - e['delta_robust_evsi']['mean']
        out['boundary'].append(e)
    # kappa* per concentration axis
    stars = defaultdict(dict)
    for e in out['boundary']:
        tag = e['condition'].split('_')[-1]; k = float(e['condition'].split('_k')[1].split('_')[0])
        stars[(e['task'], tag)][k] = e['delta_bma_evsi']['ci95'][1] < 0
    out['kappa_star'] = [dict(task=t, concentration=tag, kappa_star=next((k for k in sorted(d) if d[k]), None), grid=sorted(d)) for (t, tag), d in sorted(stars.items())]
    for task in ('retail', 'turbofan'):
        prim = sorted({k[1] for k in cells if k[0] == task and any(m['none'].get('primary') for m in cells[k])})
        for cond in sorted({k[1] for k in cells if k[0] == task}):
            ms = cells[(task, cond)]
            # Unit S = mean realised 'none' LOSS. Retail hindsight loss is 0 so loss == regret; turbofan hindsight
            # minimum is 0 (survived) or .95 (failed by horizon), recovered from the instance record.
            if task == 'turbofan':
                import importlib.util, pathlib
                rec = {i['instance_id']: i for i in json.load(open(pathlib.Path(__file__).resolve().parents[1] / 'data/processed/turbofan_instances.json'))['instances']}
                hmin = {k: min(v['realised_loss'].values()) for k, v in rec.items()}
            else: hmin = {}
            S = float(np.mean([m['none']['regret'] + hmin.get(m['none']['instance_id'], 0.) for m in ms]))
            # Cluster = StockCode for retail (instance_id 'code:start'); the whole id for turbofan ('subset:unit' = one engine).
            clusters = [m['none']['instance_id'].split(':')[0] if task == 'retail' else m['none']['instance_id'] for m in ms]
            e = dict(task=task, condition=cond, primary=cond in prim, n=len(ms), clusters=len(set(clusters)), S=S, mean_regret={k: float(np.mean([m[k]['regret'] for m in ms])) for k in ms[0] if not k.startswith('fixed') and k not in ('true_model_bayes', 'full_eig_correct')})
            if task == 'retail':  # calendar clustering: report each 16-week window separately (6 time clusters cannot be bootstrapped)
                e['by_start_week'] = {}
                for sw in sorted({m['none']['instance_id'].split(':')[1] for m in ms}):
                    sub = [m for m in ms if m['none']['instance_id'].split(':')[1] == sw]
                    e['by_start_week'][sw] = dict(n=len(sub), **{f'{a}_minus_{b}': float(np.mean([(m[a]['regret'] - m[b]['regret']) / max(S, 1e-9) for m in sub])) for a, b in [('evsi', 'none'), ('evsi', 'targeted_eig'), ('bma_evsi', 'evsi'), ('robust_evsi', 'evsi')]})
            for a, b in [('evsi', 'none'), ('evsi', 'targeted_eig'), ('bma_evsi', 'evsi'), ('robust_evsi', 'evsi')]:
                d = [(m[a]['regret'] - m[b]['regret']) / max(S, 1e-9) for m in ms]; ci = cluster_boot(d, clusters, .9875, rng)
                e[f'{a}_minus_{b}'] = dict(mean=float(np.mean(d)), bonferroni_98_75=ci, positive=bool(np.mean(d) <= -.05 and ci[1] < 0))
            out['real'].append(e)
    if synthetic_only: out.pop('real')
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('home'); ap.add_argument('--out', required=True)
    ap.add_argument('--synthetic-only', action='store_true', help='skip the real-data rows (transition-map configuration)'); a = ap.parse_args()
    json.dump(analyse(load(a.home), a.synthetic_only), open(a.out, 'x'), indent=1)
