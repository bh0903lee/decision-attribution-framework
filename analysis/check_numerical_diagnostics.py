"""Check the outcome-grid diagnostics of Appendix A ("Outcome grids") against results/numerical_diagnostics.json.

Usage: python analysis/check_numerical_diagnostics.py [--full] [--workers N] [--results results/numerical_diagnostics.json]

The file holds three diagnostics, computed without any action choice, realised outcome or experiment re-run:
  (1) count tails: for every processed demand window, every count belief of the real-data analyses (prior scale 0.5/1/2,
      kappa 0/0.25/0.5, Poisson or negative-binomial observations, with and without the seasonal term) and every candidate
      week, the posterior-weighted predictive mass beyond the 20,000 outcome cap after the two initial counts,
      sum_g w_g P(Y_j > 20000 | g); stored per belief: the maximum over windows and designs, the window attaining it,
      and the number of windows whose maximum over designs exceeds 1e-10 and 1e-6;
  (2) risk-truncation bound at retail prior scale 2: B = max_j sum_g w_g P(Y_j > 20000 | g) max_a L(a, g) in loss units,
      an upper bound on the expected loss omitted by the cap (not the omitted loss itself); stored per class member: the
      maximum over windows, the window attaining it, the windows above 0.06 and 0.6 and the ids of the windows above 0.06;
  (3) Gaussian grid refinement: the 200 validation instances of the synthetic comparison (development configuration,
      maintenance condition m_k0.15_s0.1, seeds 60013-60020, 25 instances each); per instance the largest change in
      expected posterior risk over the nine designs when the outcome-grid spacing is refined from sigma_min/8 to /16 and
      from /16 to /32, and whether the EVSI choice at /8 and /32 agrees. The records are the archived validation rows.

Default (seconds): recompute (1) and (2) for the stored maximising windows and the windows above 0.06, the summary of (3)
from its records, and the values quoted in Appendix A. --full (about 25 CPU-minutes; --workers to parallelise) recomputes
(1) and (2) on every window, including all counts, and re-evaluates the 200 refinement instances with the legacy module.
Exit status 1 if any value differs.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(_k, '1')
import argparse
import hashlib
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import nbinom, poisson

PKG = Path(__file__).resolve().parents[1]
for sub in ('src', 'legacy'):
    if str(PKG / sub) not in sys.path: sys.path.insert(0, str(PKG / sub))
from acquisition_study import design  # noqa: E402

CAP = design.OUTCOME_CAP
TIMES = np.r_[design.D0_TIMES, design.INVENTORY_DESIGNS]
DATASETS = ('retail', 'retail_gt200', 'stw', 'retail_prelim', 'stw_prelim')
# (prior scale, seasonal term, kappa, size); size None = Poisson
BELIEFS = ([(sc, True, k, s) for sc in (.5, 1., 2.) for k in (0., .25, .5) for s in (None, 10)]
           + [(1., True, 0., s) for s in (2, 5, 20, 50)] + [(1., False, k, s) for k in (0., .25, .5) for s in (None, 10)])
NB2_DATASETS = ('retail', 'stw')  # NB(2) observations (nominal belief, dispersion-grid member, snapped estimate) are used only here
BOUND_BELIEFS = [(k, s) for k in (0., .25, .5) for s in (None, 10)]  # enlarged-class members at retail prior scale 2
RTOL = 1e-9


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def posterior(d0, scale, seasonal, kappa, size):
    """Grid, posterior weights after the two initial counts, and rates at the initial and candidate times."""
    g, p = design.inventory_grid(center=float(np.log(d0.mean() + 1.)), scale=scale)
    if not seasonal:
        keep = np.abs(g[:, 2]) < 1e-12; g, p = g[keep], p[keep] / p[keep].sum()
    lam = np.stack([design.inventory_rate(g, t, kappa) for t in TIMES], 1)
    lw = np.log(np.maximum(p, 1e-300)) + sum(design.count_logpmf(d0[i], lam[:, i], size) for i in range(2))
    return g, np.exp(lw - logsumexp(lw)), lam


def beyond_cap(lam, size):
    return poisson.sf(CAP, lam) if size is None else nbinom.sf(CAP, size, size / (size + lam))


def tail_masses(d0, beliefs=BELIEFS):
    out = []
    for sc, seasonal, k, s in beliefs:
        _, w, lam = posterior(d0, sc, seasonal, k, s)
        out.append(float((w @ beyond_cap(lam[:, 2:], s)).max()))
    return out


def risk_bounds(d0, beliefs=BOUND_BELIEFS):
    out = []
    for k, s in beliefs:
        g, w, lam = posterior(d0, 2., True, k, s)
        maxloss = design.newsvendor_loss(design.inventory_rate(g, 1., k), 4., 1.).max(1)
        out.append(float(((w * maxloss) @ beyond_cap(lam[:, 2:], s)).max()))
    return out


def load(ds):
    recs = json.loads((PKG / f'data/processed/{ds}_instances.json').read_text())['instances']
    return [r['instance_id'] for r in recs], [np.asarray(r['d0'], float) for r in recs]


def pmap(fn, items, workers):
    if workers <= 1: return [fn(x) for x in items]
    with ProcessPoolExecutor(workers) as ex: return list(ex.map(fn, items, chunksize=32))


def belief_key(b):
    sc, seasonal, k, s = b
    return dict(prior_scale=sc, seasonal_term=seasonal, kappa=k, size=s)


def summarise_tails(ids, M):
    M = np.asarray(M); out = []
    for i, b in enumerate(BELIEFS):
        col = M[:, i]; a = int(np.argmax(col))
        out.append(dict(belief_key(b), max_mass=float(col[a]), argmax_window=ids[a] if col[a] > 0 else None,
                        windows_above_1e_10=int((col > 1e-10).sum()), windows_above_1e_6=int((col > 1e-6).sum())))
    return out


def summarise_bounds(ids, M):
    M = np.asarray(M); out = []
    for i, (k, s) in enumerate(BOUND_BELIEFS):
        col = M[:, i]; a = int(np.argmax(col))
        out.append(dict(kappa=k, size=s, max_bound=float(col[a]), argmax_window=ids[a],
                        windows_above_0_06=int((col > .06).sum()), windows_above_0_6=int((col > .6).sum()),
                        window_ids_above_0_06=[ids[j] for j in np.flatnonzero(col > .06)]))
    return out


def refinement_records(workers):
    from acquisition_study_synthetic import design as legacy
    c = json.loads((PKG / 'configs/synthetic_comparison_development.json').read_text())
    cond = next(x for x in legacy.conditions(c, 'maintenance') if x['name'] == 'm_k0.15_s0.1')
    insts = [seed * 10000 + i for seed in c['validation_seeds'] for i in range(c.get('instances_per_seed', 50))]
    res = pmap(_refine, [(c, cond, i) for i in insts], workers)
    return [dict(instance=i, **r) for i, r in zip(insts, res)]


def _refine(args):
    from acquisition_study_synthetic import design as legacy
    return legacy.maintenance_refinement_check(*args)


def refinement_summary(recs):
    return dict(instances=len(recs), max_abs_risk_diff_8_16=max(r['max_abs_risk_diff_8_16'] for r in recs),
                max_abs_risk_diff_16_32=max(r['max_abs_risk_diff_16_32'] for r in recs),
                evsi_choice_changed=sum(not r['evsi_choice_agrees'] for r in recs))


def compute(workers):
    """Every diagnostic from the processed data and the package code (used by --full)."""
    tails, inputs = {}, {}
    for ds in DATASETS:
        ids, d0 = load(ds); inputs[f'data/processed/{ds}_instances.json'] = sha(PKG / f'data/processed/{ds}_instances.json')
        tails[ds] = dict(windows=len(ids), beliefs=summarise_tails(ids, pmap(tail_masses, d0, workers)))
    ids, d0 = load('retail')
    bounds = dict(dataset='retail', prior_scale=2., windows=len(ids), beliefs=summarise_bounds(ids, pmap(risk_bounds, d0, workers)))
    recs = refinement_records(workers)
    return dict(inputs=inputs, count_tails=tails, risk_truncation_bound=bounds,
                gaussian_refinement=dict(summary=refinement_summary(recs), records=recs))


def close(a, b):
    if a is None or b is None: return a == b
    return math.isclose(a, b, rel_tol=RTOL, abs_tol=0.)


def compare(stored, new, path, diffs):
    if isinstance(stored, dict) and isinstance(new, dict):
        for k in sorted(set(stored) | set(new)):
            if k not in stored or k not in new: diffs.append(f'{path}/{k}: present in only one'); continue
            compare(stored[k], new[k], f'{path}/{k}', diffs)
    elif isinstance(stored, list) and isinstance(new, list):
        if len(stored) != len(new): diffs.append(f'{path}: length {len(stored)} != {len(new)}'); return
        for i, (a, b) in enumerate(zip(stored, new)): compare(a, b, f'{path}[{i}]', diffs)
    elif isinstance(stored, float) or isinstance(new, float):
        if not close(stored, new): diffs.append(f'{path}: stored {stored!r}, recomputed {new!r}')
    elif stored != new:
        diffs.append(f'{path}: stored {stored!r}, recomputed {new!r}')


def quick(D, diffs):
    """Recompute the stored maximising windows and the windows above 0.06 only."""
    for ds, T in D['count_tails'].items():
        ids, d0 = load(ds); where = {w: i for i, w in enumerate(ids)}
        for b, e in zip(BELIEFS, T['beliefs']):
            if belief_key(b) != {k: e[k] for k in ('prior_scale', 'seasonal_term', 'kappa', 'size')}: diffs.append(f'{ds}: belief order'); continue
            if e['argmax_window'] is None:
                if e['max_mass'] != 0.: diffs.append(f'{ds} {b}: no maximising window for a positive mass')
                continue
            v = tail_masses(d0[where[e['argmax_window']]], [b])[0]
            if not close(v, e['max_mass']): diffs.append(f'{ds} {b}: max mass stored {e["max_mass"]!r}, recomputed {v!r}')
    B = D['risk_truncation_bound']; ids, d0 = load(B['dataset']); where = {w: i for i, w in enumerate(ids)}
    for b, e in zip(BOUND_BELIEFS, B['beliefs']):
        i = BOUND_BELIEFS.index(b)
        if (e['kappa'], e['size']) != b: diffs.append(f'bound {i}: belief order'); continue
        v = risk_bounds(d0[where[e['argmax_window']]], [b])[0]
        if not close(v, e['max_bound']): diffs.append(f'bound {i}: max stored {e["max_bound"]!r}, recomputed {v!r}')
        above = [w for w in e['window_ids_above_0_06'] if risk_bounds(d0[where[w]], [b])[0] > .06]
        if above != e['window_ids_above_0_06'] or len(above) != e['windows_above_0_06']: diffs.append(f'bound {i}: windows above 0.06')


def quoted(D, diffs):
    """The values quoted in Appendix A ("Outcome grids") and the manuscript's refinement sentence."""
    T = D['count_tails']
    def bel(ds, **k): return [e for e in T[ds]['beliefs'] if all(e[a] == v for a, v in k.items())]
    scale1 = [e for ds in DATASETS for e in bel(ds, prior_scale=1.) if e['size'] != 2]
    nb2 = [e for ds in NB2_DATASETS for e in bel(ds, prior_scale=1., size=2)]
    nominal2 = bel('retail', prior_scale=2., seasonal_term=True, kappa=0., size=None)[0]
    class2 = bel('retail', prior_scale=2., seasonal_term=True)
    nominal_bound = D['risk_truncation_bound']['beliefs'][0]
    eps1 = max(e['max_mass'] for e in scale1 + nb2)
    checks = {
        'prior scale 1: cap never reached (mass <= 1e-10), class members and Poisson/NB(5-50) nominal beliefs': max(e['max_mass'] for e in scale1) <= 1e-10,
        'prior scale 1: beliefs with NB(2) observations (retail and second source) mass < 2e-9': max(e['max_mass'] for e in nb2) < 2e-9,
        'retail prior scale 2: nominal mass 1.5e-3': f'{nominal2["max_mass"]:.1e}' == '1.5e-03',
        'retail prior scale 2: class-member mass 7.6e-3': f'{max(e["max_mass"] for e in class2):.1e}' == '7.6e-03',
        'retail prior scale 2: nominal bound above 0.06 in 2 of 4,489 windows':
            (nominal_bound['kappa'], nominal_bound['size'], nominal_bound['windows_above_0_06'], D['risk_truncation_bound']['windows']) == (0., None, 2, 4489),
        'full-EIG bound 2 eps log|Y| below 4e-8 nats at prior scale 1': 2 * eps1 * math.log(CAP + 1) < 4e-8,
        'Gaussian refinement: at most 1.7e-5 and no EVSI choice changed in 200 instances':
            (lambda s: s['instances'] == 200 and max(s['max_abs_risk_diff_8_16'], s['max_abs_risk_diff_16_32']) <= 1.7e-5
             and s['evsi_choice_changed'] == 0)(D['gaussian_refinement']['summary']),
    }
    for k, ok in checks.items():
        if not ok: diffs.append('quoted value: ' + k)
    return checks


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default=str(PKG / 'results/numerical_diagnostics.json'))
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    D = json.loads(Path(a.results).read_text()); diffs = []
    for p, h in D['inputs'].items():
        if sha(PKG / p) != h: diffs.append(f'input hash {p}')
    G = D['gaussian_refinement']; compare(G['summary'], refinement_summary(G['records']), 'gaussian_refinement/summary', diffs)
    if a.full:
        new = compute(a.workers)
        for k in ('inputs', 'count_tails', 'risk_truncation_bound', 'gaussian_refinement'): compare(D[k], new[k], k, diffs)
    else:
        quick(D, diffs)
    checks = quoted(D, diffs)
    for k, ok in checks.items(): print(('ok    ' if ok else 'FAIL  ') + k)
    for d in diffs[:50]: print('DIFF', d)
    print(('PASS' if not diffs else f'FAIL ({len(diffs)} differences)') + (' (full recomputation)' if a.full else ' (stored maximising and above-0.06 windows; --full recomputes every window)'))
    raise SystemExit(1 if diffs else 0)


if __name__ == '__main__':
    main()
