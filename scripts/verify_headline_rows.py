"""Recompute the headline real-data contrasts from the per-window extract and compare them with results/.

Usage: python scripts/verify_headline_rows.py [--rows results/headline_rows.json.gz] [--results results]

For every check the script takes the two arms' per-window realised losses in the row order of the analysis, divides the
paired difference by the mean no-measurement loss S of the same windows, and redoes the product-cluster bootstrap
(10,000 resamples). The random stream is that of the analysis: default_rng(seed) advanced by replaying the integers() calls
the analysis made before this interval (stored in the extract), so the intervals are reproduced exactly. The worst-decile
and decision-gain summaries of the crossed arms (Table S6) are recomputed as well. Exit status 1 if any value differs.
Needs numpy only; about one minute.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]


def cluster_boot(values, clusters, level, rng, B=10000):
    """Ratio-of-sums cluster bootstrap, as analysis/analyze_crossed_arms.py."""
    values = np.asarray(values); clusters = np.asarray(clusters); ids = np.unique(clusters)
    S = np.array([values[clusters == c].sum() for c in ids]); N = np.array([(clusters == c).sum() for c in ids])
    idx = rng.integers(len(ids), size=(B, len(ids))); means = S[idx].sum(1) / N[idx].sum(1); a = (1 - level) / 2
    return [float(np.quantile(means, a)), float(np.quantile(means, 1 - a))]


def at(obj, path):
    for k in path: obj = obj[k]
    return obj


def order(cohort, kind):
    n = cohort['n']
    if kind == 'crossed': return np.arange(n)
    if kind == 'public': return np.asarray(cohort['public_order'])
    ids = cohort['instance_id']; return np.asarray(sorted(range(n), key=ids.__getitem__))


def tail_summaries(col):
    """D1_distribution and tail_loss of the retail primary cell (crossed-arm row order; retail loss = regret)."""
    g = np.array(col['evsi']) - np.array(col['evsi_design_bma_act'])
    o = np.argsort(-g); top = max(1, int(np.ceil(.1 * len(g))))
    dist = dict(better=float(np.mean(g > 1e-12)), same=float(np.mean(np.abs(g) <= 1e-12)), worse=float(np.mean(g < -1e-12)),
                median_gain=float(np.median(g)), mean_gain=float(g.mean()),
                top10pct_share_of_total_gain=float(g[o[:top]].sum() / g.sum()) if abs(g.sum()) > 1e-12 else None)
    tail = {}
    for k in ('none', 'evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'bma_evsi'):
        loss = np.sort(np.array(col[k]))[::-1]
        tail[k] = dict(worst10pct_mean=float(loss[:top].mean()), q90=float(np.quantile(loss, .9)), q99=float(np.quantile(loss, .99)))
    return dict(D1_distribution=dist, tail_loss=tail)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rows', default=str(PKG / 'results/headline_rows.json.gz'))
    ap.add_argument('--results', default=str(PKG / 'results'))
    a = ap.parse_args()
    with gzip.open(a.rows, 'rt', encoding='utf-8') as stream: ex = json.load(stream)
    results = {}
    def shipped(f):
        if f not in results: results[f] = json.loads((Path(a.results) / f).read_text())
        return results[f]
    failures = 0
    def report(name, mine, ref):
        nonlocal failures
        ok = mine == ref; failures += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {name}: {mine}" + ('' if ok else f' (results: {ref})'))
    for seed, calls in ex['streams'].items():
        rng = np.random.default_rng(int(seed)); pos = 0
        replay = [(h, tuple(s) if isinstance(s, list) else s) for h, s, k in calls for _ in range(k)]
        for c in sorted((c for c in ex['checks'] if c['seed'] == int(seed)), key=lambda c: c['call']):
            for h, s in replay[pos:c['call']]: rng.integers(h, size=s)
            cohort = ex['cohorts'][c['cohort']]; o = order(cohort, c['order']); col = cohort['columns']
            ids = [cohort['instance_id'][i] for i in o]; clusters = [i.split(':')[0] for i in ids]
            x, y, none = (np.asarray(col[k], float)[o] for k in (c['a'], c['b'], 'none'))
            S = float(np.mean(none)); d = (x - y) / max(S, 1e-9)
            iv = cluster_boot(d, clusters, c['level'], rng); pos = c['call'] + 1
            e = at(shipped(c['result']), c['path']); ref_iv = e.get('interval', e.get('bonferroni_98_75'))
            name = f"{c['result']} {'/'.join(map(str, c['path']))} ({c['a']} - {c['b']})/S, {100 * c['level']:g}%"
            report(name, dict(mean=float(np.mean(d)), interval=iv), dict(mean=e['mean'], interval=ref_iv))
            print(f"     = {100 * np.mean(d):+.1f}% of S [{100 * iv[0]:+.1f}, {100 * iv[1]:+.1f}], S = {S:.2f}, {len(d)} windows, {len(set(clusters))} products")
    retail, stw = ex['cohorts']['retail'], ex['cohorts']['stw']
    report('crossed_arms.json real/0/S', float(np.mean(np.asarray(retail['columns']['none'], float))), shipped('crossed_arms.json')['real'][0]['S'])
    report('dispersion_analysis.json stw/S', float(np.mean(np.asarray(stw['columns']['none'], float))), shipped('dispersion_analysis.json')['stw']['S'])
    desc = ex['descriptive']; mine = tail_summaries(retail['columns']); ref = at(shipped(desc['result']), desc['path'])
    for k in desc['keys']: report(f"{desc['result']} {'/'.join(map(str, desc['path']))}/{k}", mine[k], ref[k])
    print('PASS' if not failures else f'FAIL: {failures} value(s) differ')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
