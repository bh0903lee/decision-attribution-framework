"""Seasonal term and six initial weeks on the other demand sources (descriptive; Supplementary Material, Sections C.3 and C.4): (1) crossed comparison without the seasonal term on grocery and weekly sales
(as Table S8 / H12 for gift retail); (2) six initial weeks for every system on grocery (as Table S23 for gift retail and
weekly sales). Effects in units of S = mean no-measurement loss of the standard two-week Poisson nominal system of the
source; 95% product-cluster bootstrap (10,000 resamples, seed 20261120, S fixed).

Usage: python analysis/analyze_gap_checks.py --grocery RUN/grocery --dispersion DEP/dispersion_analysis --grocery-no-seasonal RUN/grocery_no_seasonal
           --weekly-no-seasonal RUN/weekly_no_seasonal --grocery-six RUN/grocery_six_initial_weeks --out OUT/gap_checks.json
(the grocery run homes need the grocery windows in data/processed, DATA_NOTICE.md)
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, 'analysis')); sys.path.insert(0, os.path.join(PKG, 'src'))
import run_rows  # noqa: E402
from acquisition_study import real  # noqa: E402


def cell(home, task, cond):
    out = {}
    for r in run_rows.load(home):
        if r.get('task') != task or r.get('condition') != cond or 'method' not in r: continue
        if r.get('status', 'OK') != 'OK': raise ValueError(r)
        out.setdefault(r['instance_id'], {})[r['method']] = r
    if not out: raise ValueError('no rows %s %s %s' % (home, task, cond))
    return out


class Boot:
    def __init__(self, ids, seed=20261120, B=10000):
        cl = np.array([i.split(':')[0] for i in ids]); u, self.inv = np.unique(cl, return_inverse=True)
        self.idx = np.random.default_rng(seed).integers(len(u), size=(B, len(u))); self.N = np.bincount(self.inv)
    def eff(self, d, S):
        d = np.asarray(d, float) / S; s = np.bincount(self.inv, weights=d); m = s[self.idx].sum(1) / self.N[self.idx].sum(1)
        return dict(mean=float(d.mean()), interval95=[float(np.quantile(m, .025)), float(np.quantile(m, .975))])


def L(c, ids, m, f='regret'): return np.array([c[i][m][f] for i in ids])


def crossed(c, ids, S, b):
    E = lambda a, z: b.eff(L(c, ids, a) - L(c, ids, z), S)
    out = dict(total=E('bma_evsi', 'evsi'), D_N=E('evsi_design_bma_act', 'evsi'), G_C=E('bma_evsi', 'evsi_design_bma_act'),
               G_N=E('bma_design_evsi_act', 'evsi'), D_C=E('bma_evsi', 'bma_design_evsi_act'))
    t = out['total']['mean']
    out['reading'] = ('Gain' if t < 0 else 'Harm') + (': decision model' if out['D_N']['mean'] / t >= .5 else ': measurement rule' if out['G_N']['mean'] / t >= .5 else ': both jointly')
    out['week_share'] = {m: (np.bincount(L(c, ids, m, 'design_index'), minlength=9) / len(ids)).round(4).tolist() for m in ('evsi', 'bma_evsi')}
    out['same_week'] = float(np.mean(L(c, ids, 'evsi', 'design_index') == L(c, ids, 'bma_evsi', 'design_index')))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ('grocery', 'dispersion', 'grocery-no-seasonal', 'weekly-no-seasonal', 'grocery-six', 'out'): ap.add_argument('--' + k, required=True)
    a = ap.parse_args(); GH = a.grocery
    res = {}
    # ---------------- (1) no seasonal term
    for src, task, home_std, std_cond, nb_cond, nos_home in (
            ('grocery', 'grocery', GH, ('grocery', 'grocery_ps1'), ('grocery', 'grocery_nb10'), a.grocery_no_seasonal),
            ('weekly_sales', 'stw', a.dispersion, ('stw', 'stw_ps1'), ('stw', 'stw_nb10'), a.weekly_no_seasonal)):
        std = cell(home_std, *std_cond); nbs = cell(home_std, *nb_cond)
        nos = cell(nos_home, task, task.replace('stw', 'stw') + '_nosin' if task == 'stw' else 'grocery_nosin')
        nosnb = cell(nos_home, task, ('stw' if task == 'stw' else 'grocery') + '_nosin_nbnom')
        ids = sorted(std)
        for c in (nbs, nos, nosnb):
            if sorted(c) != ids: raise ValueError(src + ': windows differ')
        S = L(std, ids, 'none').mean(); b = Boot(ids)
        levels = dict(poisson_with=L(std, ids, 'evsi').mean() / S, nb10_with=L(nbs, ids, 'evsi').mean() / S, class_with=L(std, ids, 'bma_evsi').mean() / S,
                      poisson_without=L(nos, ids, 'evsi').mean() / S, nb10_without=L(nosnb, ids, 'evsi').mean() / S, class_without=L(nos, ids, 'bma_evsi').mean() / S)
        res[src + '_no_seasonal'] = dict(n=len(ids), S=float(S), _levels=levels, with_seasonal=crossed(std, ids, S, b), without_seasonal=crossed(nos, ids, S, b),
                                         nb10_minus_poisson_without=b.eff(L(nosnb, ids, 'evsi') - L(nos, ids, 'evsi'), S),
                                         nb10_minus_poisson_with=b.eff(L(nbs, ids, 'evsi') - L(std, ids, 'evsi'), S),
                                         class_minus_nb10_without=b.eff(L(nos, ids, 'bma_evsi') - L(nosnb, ids, 'evsi'), S))
    # ---------------- (2) six initial weeks on grocery
    std = cell(GH, 'grocery', 'grocery_ps1'); ids = sorted(std); S = L(std, ids, 'none').mean(); b = Boot(ids)
    six = {s: cell(a.grocery_six, 'grocery', 'grocery_w6_' + ('ps1' if s is None else 'nb%d' % s)) for s in (None, 2, 5, 10, 20, 50)}
    two = {None: std, 10: cell(GH, 'grocery', 'grocery_nb10')}
    data = json.load(open(os.path.join(PKG, 'data', 'processed', 'grocery_instances.json'))); recs = {r['instance_id']: r for r in data['instances']}
    sizes = [real.estimated_size(data, recs[i], 'diff_window') for i in ids]
    rule6 = np.array([six[s][i]['evsi']['regret'] for s, i in zip(sizes, ids)])
    P6 = L(six[None], ids, 'evsi'); P2 = L(std, ids, 'evsi')
    fixed6 = {('poisson' if s is None else 'nb%d' % s): float(L(six[s], ids, 'evsi').mean() / S) for s in six}
    best = min(fixed6, key=fixed6.get); bestv = L(six[None if best == 'poisson' else int(best[2:])], ids, 'evsi')
    res['grocery_six_weeks'] = dict(n=len(ids), S=float(S), mean_over_S_six=fixed6, rule_six_mean_over_S=float(rule6.mean() / S),
                                    poisson_six_minus_two=b.eff(P6 - P2, S), rule_six_minus_poisson_six=b.eff(rule6 - P6, S),
                                    nb10_six_minus_poisson_six=b.eff(L(six[10], ids, 'evsi') - P6, S),
                                    nb10_six_minus_two=b.eff(L(six[10], ids, 'evsi') - L(two[10], ids, 'evsi'), S),
                                    best_fixed_six=best, rule_six_minus_best_fixed=b.eff(rule6 - bestv, S),
                                    class_six=crossed(six[None], ids, S, b), class_six_minus_nb10_six=b.eff(L(six[None], ids, 'bma_evsi') - L(six[10], ids, 'evsi'), S),
                                    nb_minus_poisson_six={'nb%d' % r: b.eff(L(six[r], ids, 'evsi') - P6, S) for r in (2, 5, 10, 20, 50)},
                                    mean_over_S_poisson_two=float(P2.mean() / S))
    # level of the nominal systems with and without the seasonal term (grocery)
    for k in ('grocery_no_seasonal', 'weekly_sales_no_seasonal'): res[k]['mean_over_S'] = {q: float(v) for q, v in res[k].pop('_levels').items()}
    json.dump(res, open(a.out, 'x'), indent=1)
    pct = lambda e: '%+.1f [%+.1f, %+.1f]' % (100 * e['mean'], 100 * e['interval95'][0], 100 * e['interval95'][1])
    for k in ('grocery_no_seasonal', 'weekly_sales_no_seasonal'):
        r = res[k]
        for tag in ('with_seasonal', 'without_seasonal'):
            c = r[tag]; print(k, tag, ' '.join('%s %s' % (q, pct(c[q])) for q in ('total', 'D_N', 'G_N', 'G_C', 'D_C')), c['reading'], 'same week %.2f' % c['same_week'],
                              'wk10/14 nominal %.2f/%.2f class %.2f/%.2f' % (c['week_share']['evsi'][4], c['week_share']['evsi'][8], c['week_share']['bma_evsi'][4], c['week_share']['bma_evsi'][8]))
        print(k, 'NB10-Poisson with', pct(r['nb10_minus_poisson_with']), 'without', pct(r['nb10_minus_poisson_without']), 'class-NB10 without', pct(r['class_minus_nb10_without']))
    g = res['grocery_six_weeks']
    print('grocery six weeks: P six-two', pct(g['poisson_six_minus_two']), 'rule-P six', pct(g['rule_six_minus_poisson_six']), 'NB10-P six', pct(g['nb10_six_minus_poisson_six']),
          'rule-best(%s)' % g['best_fixed_six'], pct(g['rule_six_minus_best_fixed']), 'class six', ' '.join('%s %s' % (q, pct(g['class_six'][q])) for q in ('total', 'D_N', 'G_N')), g['class_six']['reading'])


if __name__ == '__main__':
    main()
