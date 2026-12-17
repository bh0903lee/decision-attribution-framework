"""Crossed comparison under the NB(10) nominal model, comparator systems and variance-to-mean terciles on the three demand
sources (descriptive; from the per-instance rows, no new runs).

(a) crossed_under_nb10_own_S: the crossed comparison with the NB(10) nominal model in place of the Poisson nominal model
    (class system vs NB(10) nominal system; total, D_N, G_C, G_N, D_C, the point reading and the share of windows in which the
    two systems measure the same week), in units of the source's NB(10) no-measurement loss (S_nb10_none), as in Table S8;
    Supplementary Material, Section B.3 (gift retail: Table S8; weekly sales and grocery: the text after it).
(b) comparators: EIG, targeted-EIG and maximin systems minus the Poisson nominal system (Supplementary Material, Section B.1).
(c) terciles: windows split at the terciles of the pre-target variance-to-mean ratio I = var(q[0..14], ddof=1)/mean(q[0..14]);
    per tercile the NB(10) minus Poisson nominal system (A1) and the class minus Poisson nominal system, with the tercile's own
    no-measurement loss (own_S); Supplementary Material, Section B.4 ("Variance-to-mean ratio"). Gift retail check: A1 per
    tercile equals results/dispersion_analysis.json (check_terciles_vs_stored, absolute differences).
Units: S = mean no-measurement loss of the Poisson nominal model of each source unless stated; 95% and 98.75% product-cluster
bootstrap intervals (10,000 resamples, seed 20261123; one resample matrix per source, and one per tercile).

Usage: python analysis/fills_from_rows.py --crossed-arms DEP/crossed_arms --components DEP/component_analysis \
           --dispersion DEP/dispersion_analysis --grocery RUN/grocery --out OUT/fills_from_rows.json
The grocery windows must be in data/processed/ (Grocery source in the README).
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import run_rows  # noqa: E402

SEED, B = 20261123, 10000
# source -> (Poisson nominal cell, NB(10) nominal cell, processed windows); a cell is (run-home argument, task, condition)
SRC = {'gift_retail': (('crossed_arms', 'retail', 'retail_ps1'), ('components', 'retail', 'retail_nbnom'), 'retail_instances.json'),
       'weekly_sales': (('dispersion', 'stw', 'stw_ps1'), ('dispersion', 'stw', 'stw_nb10'), 'stw_instances.json'),
       'grocery': (('grocery', 'grocery', 'grocery_ps1'), ('grocery', 'grocery', 'grocery_nb10'), 'grocery_instances.json')}


class Boot:
    """Product-cluster bootstrap on one fixed resample matrix (ratio-of-sums mean, percentile intervals)."""
    def __init__(self, ids):
        cl = np.array([str(i).split(':')[0] for i in ids])
        u, self.inv = np.unique(cl, return_inverse=True); self.N = np.bincount(self.inv)
        self.idx = np.random.default_rng(SEED).integers(len(u), size=(B, len(u)))

    def eff(self, d, S):
        d = np.asarray(d, float) / S; s = np.bincount(self.inv, weights=d); m = s[self.idx].sum(1) / self.N[self.idx].sum(1)
        return dict(mean=float(d.mean()), interval95=[float(np.quantile(m, .025)), float(np.quantile(m, .975))],
                    interval98_75=[float(np.quantile(m, .00625)), float(np.quantile(m, .99375))])


def L(c, ids, m, f='regret'): return np.array([c[i][m][f] for i in ids], float)


def crossed(c, ids, S, b):
    E = lambda a, z: b.eff(L(c, ids, a) - L(c, ids, z), S)
    out = dict(total=E('bma_evsi', 'evsi'), D_N=E('evsi_design_bma_act', 'evsi'), G_C=E('bma_evsi', 'evsi_design_bma_act'),
               G_N=E('bma_design_evsi_act', 'evsi'), D_C=E('bma_evsi', 'bma_design_evsi_act'))
    t = out['total']['mean']
    out['reading'] = ('Gain' if t < 0 else 'Harm') + (': decision model' if out['D_N']['mean'] / t >= .5 else ': measurement rule' if out['G_N']['mean'] / t >= .5 else ': both jointly')
    out['same_week'] = float(np.mean(L(c, ids, 'evsi', 'design_index') == L(c, ids, 'bma_evsi', 'design_index')))
    return out


def cell(home, task, cond):
    out = {}
    for r in run_rows.load(home):
        if r.get('task') == task and r.get('condition') == cond and 'method' in r:
            if r.get('status', 'OK') != 'OK': raise ValueError(r)
            out.setdefault(r['instance_id'], {})[r['method']] = r
    if not out: raise ValueError((home, task, cond))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--crossed-arms', required=True, help='run home of configs/crossed_arms.json')
    ap.add_argument('--components', required=True, help='run home of configs/component_analysis.json')
    ap.add_argument('--dispersion', required=True, help='run home of configs/dispersion_analysis.json')
    ap.add_argument('--grocery', required=True, help='run home of configs/grocery.json')
    ap.add_argument('--out', required=True); a = ap.parse_args()
    homes = dict(crossed_arms=a.crossed_arms, components=a.components, dispersion=a.dispersion, grocery=a.grocery)
    res = {}
    for src, (pref, nref, fname) in SRC.items():
        P = cell(homes[pref[0]], *pref[1:]); N = cell(homes[nref[0]], *nref[1:]); ids = sorted(P)
        if sorted(N) != ids: raise ValueError(f'{src}: the two cells cover different windows')
        S = L(P, ids, 'none').mean(); b = Boot(ids)
        r = dict(n=len(ids), S=float(S))
        S_nb = L(N, ids, 'none').mean(); r['S_nb10_none'] = float(S_nb)
        r['crossed_under_nb10_own_S'] = crossed(N, ids, S_nb, b)
        r['comparators'] = {m: b.eff(L(P, ids, m) - L(P, ids, 'evsi'), S) for m in ('full_eig', 'targeted_eig', 'robust_evsi')}
        path = os.path.join(PKG, 'data', 'processed', fname)
        if not os.path.isfile(path): raise SystemExit(f'{path} is not included; build it as described in DATA_NOTICE.md')
        recs = {x['instance_id']: x for x in json.load(open(path))['instances']}
        I = np.array([np.var(recs[i]['weeks'][:15], ddof=1) / np.mean(recs[i]['weeks'][:15]) for i in ids])
        lo, hi = np.quantile(I, [1 / 3, 2 / 3]); g = np.where(I <= lo, 0, np.where(I <= hi, 1, 2))
        A1 = L(N, ids, 'evsi') - L(P, ids, 'evsi'); TOT = L(P, ids, 'bma_evsi') - L(P, ids, 'evsi')
        terc = []
        for k in range(3):
            sub = [i for i, gg in zip(ids, g) if gg == k]; bb = Boot(sub); m = g == k
            terc.append(dict(n=int(m.sum()), A1=bb.eff(A1[m], S), total=bb.eff(TOT[m], S), own_S=float(L(P, ids, 'none')[m].mean())))
        r['terciles'] = dict(cut_points=[float(lo), float(hi)], median_index=float(np.median(I)), terciles=terc)
        if src == 'gift_retail':
            ref = json.load(open(os.path.join(PKG, 'results', 'dispersion_analysis.json')))['retail']['mechanism_A1_size10']
            r['check_terciles_vs_stored'] = [abs(t['A1']['mean'] - s['mean']) for t, s in zip(terc, ref['terciles'])]
        res[src] = r
        f = lambda e: '%+.1f [%+.1f, %+.1f]' % (100 * e['mean'], 100 * e['interval95'][0], 100 * e['interval95'][1])
        c = r['crossed_under_nb10_own_S']
        print(src, 'NB(10) crossed:', ' '.join('%s %s' % (q, f(c[q])) for q in ('total', 'D_N', 'G_N', 'G_C', 'D_C')), 'same week %.2f' % c['same_week'])
    with open(a.out, 'w') as f: json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
