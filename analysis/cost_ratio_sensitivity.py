"""Cost-ratio sensitivity of the crossed comparison and of the NB(10) nominal model (descriptive; Table S22).

Reads per-instance rows from the RUN_HOME of configs/cost_ratio_sensitivity.json. That configuration evaluates, on the
main windows of gift retail (task 'retail') and weekly sales (task 'stw'), the Poisson nominal system with the enlarged
class and the NB(10) nominal system under underage:overage costs of 2:1, 4:1 and 9:1 (critical fractiles 2/3, 0.8, 0.9).
As in the main analyses, NB(10) is the observation likelihood of the nominal model and its target demand stays Poisson.
The cost enters the believed loss matrix and the realized loss of every arm; the windows, models, priors and the action
set (orders 0 to 200) are unchanged, and the output records how often each system orders the largest quantity.

Per source and cost ratio, in units of S = mean realized no-measurement loss of the Poisson nominal model at that ratio:
  total = (bma_evsi - evsi)/S                      class system minus nominal system
  D_N   = (evsi_design_bma_act - evsi)/S           decision effect at the nominal measurement
  G_C   = (bma_evsi - evsi_design_bma_act)/S       measurement effect when the class decides
  G_N   = (bma_design_evsi_act - evsi)/S           measurement effect when the nominal model decides
  D_C   = (bma_evsi - bma_design_evsi_act)/S       decision effect at the class measurement
  nb    = (evsi[NB(10) nominal] - evsi)/S          NB(10) nominal system minus Poisson nominal system
  class_minus_nb = (bma_evsi - evsi[NB(10) nominal])/S
  interaction = G_C - G_N;  nb_no_measurement = NB(10) minus Poisson nominal model without measurement
with 95% product-cluster bootstrap intervals (10,000 resamples, S held fixed), the paired shares of windows in which the
class system is better or worse than the nominal system, and the mean loss, worst-decile loss and mean order of each system.
With --reference results/ the 4:1 cells are compared with the stored values of the main analyses (crossed_arms.json,
component_analysis.json, dispersion_analysis.json); a difference in a mean, in S or in n stops the analysis (intervals are
not compared: they use other seeds and levels).
"""
import argparse, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import run_rows

RATIOS = {'c2': '2:1', 'c4': '4:1', 'c9': '9:1'}
SOURCES = {'retail': 'gift_retail', 'stw': 'weekly_sales'}
CROSS = {'total': ('bma_evsi', 'evsi'), 'D_N': ('evsi_design_bma_act', 'evsi'), 'G_C': ('bma_evsi', 'evsi_design_bma_act'),
         'G_N': ('bma_design_evsi_act', 'evsi'), 'D_C': ('bma_evsi', 'bma_design_evsi_act')}
ORDER_MAX = 200  # largest order of the action set; it does not change with the cost ratio
ARMS = ('none', 'evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'bma_evsi')


def cluster_boot(values, clusters, level, rng, B=10000):
    values = np.asarray(values, float); ids, inv = np.unique(clusters, return_inverse=True)
    S = np.bincount(inv, weights=values); N = np.bincount(inv)
    idx = rng.integers(len(ids), size=(B, len(ids))); means = S[idx].sum(1) / N[idx].sum(1); a = (1 - level) / 2
    return [float(np.quantile(means, a)), float(np.quantile(means, 1 - a))]


def worst_decile(x):
    x = np.sort(np.asarray(x, float))[::-1]; return float(x[:max(1, int(np.ceil(.1 * len(x))))].mean())


def index(rows):
    run_rows.require_ok(rows, lambda r: r.get('task') in SOURCES)
    by = defaultdict(dict); seen = set()
    for r in rows:
        if r.get('task') not in SOURCES or 'method' not in r: continue
        key = (r['task'], r['condition'], r['instance_id'], r['method'])
        if key in seen: raise ValueError(f'duplicate row {key}')
        seen.add(key); by[(r['task'], r['condition'])].setdefault(r['instance_id'], {})[r['method']] = (r['regret'], r['action'])
    return by


def analyse(rows):
    by = index(rows); rng = np.random.default_rng(161616); out = []
    for task, source in SOURCES.items():
        for tag, ratio in RATIOS.items():
            P, N = by[(task, f'{task}_{tag}_ps1')], by[(task, f'{task}_{tag}_nbnom')]
            ids = sorted(P)
            if sorted(N) != ids: raise ValueError(f'{task} {tag}: the two conditions cover different windows')
            clusters = np.array([i.split(':')[0] for i in ids])
            L = {k: np.array([P[i][k][0] for i in ids]) for k in ARMS}; nb = np.array([N[i]['evsi'][0] for i in ids]); nb_none = np.array([N[i]['none'][0] for i in ids])
            orders = dict({k: np.array([P[i][k][1] for i in ids]) for k in ARMS}, nb10_nominal=np.array([N[i]['evsi'][1] for i in ids]))
            S = float(L['none'].mean())
            def eff(d): return dict(mean=float(d.mean() / S), interval=cluster_boot(d / S, clusters, .95, rng), level=.95)
            e = dict(source=source, cost_ratio=ratio, critical_fractile={'c2': 2 / 3, 'c4': .8, 'c9': .9}[tag], n=len(ids), clusters=int(len(set(clusters))), S=S)
            for name, (a, b) in CROSS.items(): e[name] = eff(L[a] - L[b])
            e['interaction'] = eff((L['bma_evsi'] - L['evsi_design_bma_act']) - (L['bma_design_evsi_act'] - L['evsi']))
            e['nb'] = eff(nb - L['evsi']); e['class_minus_nb'] = eff(L['bma_evsi'] - nb)
            e['nb_no_measurement'] = eff(nb_none - L['none'])
            d = L['bma_evsi'] - L['evsi']
            e['class_vs_nominal'] = dict(better=float(np.mean(d < -1e-12)), same=float(np.mean(np.abs(d) <= 1e-12)), worse=float(np.mean(d > 1e-12)),
                                         median_difference=float(np.median(d)), mean_difference=float(d.mean()))
            systems = dict(L, nb10_nominal=nb)
            e['mean_loss'] = {k: float(v.mean()) for k, v in systems.items()}
            e['worst_decile_loss'] = {k: worst_decile(v) for k, v in systems.items()}
            e['mean_order'] = {k: float(v.mean()) for k, v in orders.items()}
            e['share_orders_at_largest_order'] = {k: float(np.mean(v >= ORDER_MAX)) for k, v in orders.items()}
            out.append(e)
    return dict(cells=out)


def compare(res, crossed, components, dispersion):
    """4:1 cells against the stored main analyses (same windows, same models)."""
    checks = []
    def cell(source): return next(c for c in res['cells'] if c['source'] == source and c['cost_ratio'] == '4:1')
    def add(source, quantity, here, stored): checks.append(dict(source=source, quantity=quantity, here=here, stored=stored, abs_diff=abs(here - stored)))
    g = cell('gift_retail'); ref = next(e for e in crossed['real'] if e['task'] == 'retail')
    for mine, theirs in (('total', 'total'), ('D_N', 'D1'), ('G_C', 'G1'), ('G_N', 'G2'), ('D_C', 'D2')): add('gift_retail', mine, g[mine]['mean'], ref[theirs]['mean'])
    add('gift_retail', 'S', g['S'], ref['S']); add('gift_retail', 'n', g['n'], ref['n'])
    add('gift_retail', 'nb', g['nb']['mean'], components['primary']['A1_dispersed_nominal']['mean'])
    add('gift_retail', 'class_minus_nb', g['class_minus_nb']['mean'], components['primary']['H9_A2_class_beyond_dispersed_nominal']['mean'])
    w = cell('weekly_sales'); ref = dispersion['stw']
    add('weekly_sales', 'S', w['S'], ref['S']); add('weekly_sales', 'n', w['n'], ref['n'])
    for arm in ARMS: add('weekly_sales', f'mean_loss_{arm}', w['mean_loss'][arm], ref['loss'][arm]['mean'])
    for mine, theirs in (('total', 'total'), ('D_N', 'D1'), ('G_C', 'G1'), ('G_N', 'G2'), ('D_C', 'D2')): add('weekly_sales', mine, w[mine]['mean'], ref['cross'][theirs]['mean'])
    add('weekly_sales', 'nb', w['nb']['mean'], ref['H16_A1_dispersed_nominal']['mean'])
    add('weekly_sales', 'class_minus_nb', w['class_minus_nb']['mean'], ref['H17_A2_class_beyond_dispersed_nominal']['mean'])
    return checks


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('home'); ap.add_argument('--out', required=True)
    ap.add_argument('--reference', help='results folder holding crossed_arms.json, component_analysis.json and dispersion_analysis.json, for the 4:1 consistency check')
    a = ap.parse_args()
    res = analyse(run_rows.load(a.home))
    if a.reference:
        ref = [json.load(open(f'{a.reference}/{name}.json')) for name in ('crossed_arms', 'component_analysis', 'dispersion_analysis')]
        res['checks_against_main_analysis'] = compare(res, *ref)
        bad = [c for c in res['checks_against_main_analysis'] if c['abs_diff'] > 1e-9]
        if bad: raise SystemExit(f'4:1 cells differ from the stored main analysis: {bad}; no output written')
    json.dump(res, open(a.out, 'x'), indent=1)
