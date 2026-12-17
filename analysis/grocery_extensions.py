"""Grocery source: target model and order quantile, and the dispersion-grid class (descriptive; Supplementary Material, Section
B.4, paragraph "Target model and order quantile", and Section C.1).

target-quantile: analysis/analyze_target_quantile.source applied to grocery. Rows: the run home of configs/grocery.json
  (grocery_ps1, grocery_nb10) and of configs/grocery_target_quantile.json (grocery_nbtgt10: NB(10) observation and target;
  grocery_ptgt10: Poisson observation, NB(10) target; grocery_qgrid: Poisson nominal model ordering at quantiles 0.70..0.97).
  Output: grocery_target_quantile.json (contrasts C1-C4 at 98.75%, else 95%; units of the grocery S).
dispersion-grid: class system of the dispersion-grid class (nominal structure, Poisson and NB sizes 2, 5, 10, 20, 50;
  configs/grocery_dispersion_grid.json) minus the Poisson and minus the NB(10) nominal system, and the enlarged class minus
  it; 95% product-cluster bootstrap (10,000 resamples, seed 20261123), units of the grocery S. Check: the nominal arms of the
  dispersion-grid run equal those of grocery_ps1. Output: grocery_dispersion_grid.json.
Both need the locally built windows data/processed/grocery_instances.json (DATA_NOTICE.md).

Usage: python analysis/grocery_extensions.py target-quantile --grocery RUN/grocery --runs RUN/grocery_target_quantile --out OUT/grocery_target_quantile.json
       python analysis/grocery_extensions.py dispersion-grid --grocery RUN/grocery --runs RUN/grocery_dispersion_grid --out OUT/grocery_dispersion_grid.json
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(PKG, 'src'))
import run_rows  # noqa: E402
SEED, B = 20261123, 10000


def cell(home, task, cond):
    out = {}
    for r in run_rows.load(home):
        if r.get('task') == task and r.get('condition') == cond and 'method' in r:
            if r.get('status', 'OK') != 'OK': raise ValueError(r)
            out.setdefault(r['instance_id'], {})[r['method']] = r
    if not out: raise ValueError((home, task, cond))
    return out


def L(c, ids, m): return np.array([c[i][m]['regret'] for i in ids], float)


def eff(d, S, inv, N, idx):
    d = np.asarray(d, float) / S; s = np.bincount(inv, weights=d); m = s[idx].sum(1) / N[idx].sum(1)
    return dict(mean=float(d.mean()), interval95=[float(np.quantile(m, .025)), float(np.quantile(m, .975))])


def target_quantile(a):
    import analyze_target_quantile as TQ
    P, N = cell(a.grocery, 'grocery', 'grocery_ps1'), cell(a.grocery, 'grocery', 'grocery_nb10')
    ids = sorted(P); S = float(L(P, ids, 'none').mean())
    rows = run_rows.load(a.runs)
    by13 = {c: TQ.index_rows(rows, 'grocery', c) for c in ('grocery_nbtgt10', 'grocery_ptgt10', 'grocery_qgrid')}
    cl = np.array([i.split(':')[0] for i in ids])
    recs = {r['instance_id']: r for r in json.load(open(os.path.join(PKG, 'data', 'processed', 'grocery_instances.json')))['instances']}
    D = np.array([recs[i]['target'] for i in ids], float)
    return dict(grocery_target_quantile=TQ.source('grocery', by13, P, N, S, ids, cl, D, np.random.default_rng(TQ.SEED)))


def dispersion_grid(a):
    P, N = cell(a.grocery, 'grocery', 'grocery_ps1'), cell(a.grocery, 'grocery', 'grocery_nb10'); G = cell(a.runs, 'grocery', 'grocery_dispgrid')
    ids = sorted(P)
    if not sorted(G) == ids == sorted(N): raise SystemExit('the conditions cover different windows')
    mism = sum(int(G[i][m]['regret'] != P[i][m]['regret']) for i in ids for m in ('none', 'evsi'))
    if mism: raise SystemExit(f'{mism} nominal-arm rows of the dispersion-grid run differ from grocery_ps1')
    S = float(L(P, ids, 'none').mean())
    u, inv = np.unique(np.array([i.split(':')[0] for i in ids]), return_inverse=True); Nn = np.bincount(inv)
    idx = np.random.default_rng(SEED).integers(len(u), size=(B, len(u)))
    e = lambda d: eff(d, S, inv, Nn, idx)
    return dict(n=len(ids), S=S, check_nominal_arms_mismatch=mism,
                grid_class_minus_poisson=e(L(G, ids, 'bma_evsi') - L(P, ids, 'evsi')),
                grid_class_minus_nb10=e(L(G, ids, 'bma_evsi') - L(N, ids, 'evsi')),
                full_class_minus_grid_class=e(L(P, ids, 'bma_evsi') - L(G, ids, 'bma_evsi')))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('analysis', choices=('target-quantile', 'dispersion-grid'))
    ap.add_argument('--grocery', required=True, help='run home of configs/grocery.json'); ap.add_argument('--runs', required=True, help='run home of the configuration of the analysis')
    ap.add_argument('--out', required=True); a = ap.parse_args()
    res = target_quantile(a) if a.analysis == 'target-quantile' else dispersion_grid(a)
    json.dump(res, open(a.out, 'x'), indent=1)
