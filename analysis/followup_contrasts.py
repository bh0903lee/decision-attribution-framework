"""Descriptive follow-up contrasts (Section 8, 9.1 and Table S6): the enlarged class deciding with no measurement, EVSI minus
always measuring the latest week, and the interval of the decision-first share. Reads the run rows and the output of
class_no_measurement_run.py.

Usage: python analysis/followup_contrasts.py --crossed V7 --components V9 --dispersion V10 --public V6_2 --class-none JSONL --out JSON
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'analysis'))
import run_rows  # noqa: E402

B = 10000; LEVELS = (.95, .9875)


def rows_by(home, task, cond):
    by = {}
    for _, rows in run_rows.row_files(home):
        run_rows.require_ok(rows, lambda r: r.get('task') == task and r.get('condition') == cond)
        for r in rows:
            if r.get('task') != task or r.get('condition') != cond or 'method' not in r: continue
            k = (r['instance_id'], r['method'])
            if k in by: raise ValueError(f'duplicate {k}')
            by[k] = r
    return by


class Boot:
    """Common resample matrix of one source (first draw of the analysis seed), cluster sums per contrast."""
    def __init__(self, clusters, seed):
        self.clusters = np.asarray(clusters); self.ids = np.unique(self.clusters)
        self.pos = np.searchsorted(self.ids, self.clusters)
        self.idx = np.random.default_rng(seed).integers(len(self.ids), size=(B, len(self.ids)))
        self.N = np.bincount(self.pos, minlength=len(self.ids)).astype(float); self.Nb = self.N[self.idx].sum(1)

    def means(self, d):
        d = np.asarray(d, float)  # per-cluster sums computed exactly as analyze_crossed_arms.cluster_boot
        S = np.array([d[self.clusters == c].sum() for c in self.ids]); N = np.array([(self.clusters == c).sum() for c in self.ids])
        return S[self.idx].sum(1) / N[self.idx].sum(1)

    def summary(self, d, bm=None):
        bm = self.means(d) if bm is None else bm
        out = dict(mean=float(np.mean(d)))
        for lv in LEVELS:
            a = (1 - lv) / 2; out[f'interval{lv * 100:g}'] = [float(np.quantile(bm, a)), float(np.quantile(bm, 1 - a))]
        return out


def pct(x): return float(100 * x)


def main():
    ap = argparse.ArgumentParser()
    for k in ('crossed', 'components', 'dispersion', 'public', 'class_none', 'out'): ap.add_argument('--' + k.replace('_', '-'), required=True)
    a = ap.parse_args(); res = dict(B=B, levels=LEVELS)
    data = json.load(open(PKG / 'data/processed/retail_instances.json'))['instances']
    ids = [i['instance_id'] for i in data]; cl = [i['stock_code'] for i in data]
    assert len(ids) == 4489 and len(set(cl)) == 1842
    cn = {}
    for line in open(a.class_none):
        r = json.loads(line); cn[(r['condition'], r['instance_id'])] = r
    assert all(r[k] for r in cn.values() for k in ('check_id', 'check_none', 'check_evsi_design_bma_act', 'check_bma_evsi'))
    CNP = np.array([cn[('retail_ps1', i)]['class_none_loss'] for i in ids]); CNN = np.array([cn[('retail_nbnom', i)]['class_none_loss'] for i in ids])
    cnact = np.array([cn[('retail_ps1', i)]['class_none_action'] for i in ids])
    assert np.array_equal(CNP, CNN), 'class-none differs between nominal conditions'
    res['class_none_identical_across_nominal_conditions'] = True

    rv7 = rows_by(a.crossed, 'retail', 'retail_ps1'); rv9 = rows_by(a.components, 'retail', 'retail_nbnom')
    arms = ('none', 'evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'fixed_8')
    P = {m: np.array([rv7[(i, m)]['regret'] for i in ids]) for m in arms}
    NB = {m: np.array([rv9[(i, m)]['regret'] for i in ids]) for m in arms}
    S0 = float(P['none'].mean()); res['S0'] = S0
    bt = Boot(cl, 131313)

    # check: D1 98.75% interval reproduces results/crossed_arms.json exactly
    pub = next(e for e in json.load(open(PKG / 'results/crossed_arms.json'))['real'] if e['condition'] == 'retail_ps1')
    d1 = (P['evsi_design_bma_act'] - P['evsi']) / S0; tot = (P['bma_evsi'] - P['evsi']) / S0
    bm_d1 = bt.means(d1); bm_tot = bt.means(tot)
    a_ = (1 - .9875) / 2; iv = [float(np.quantile(bm_d1, a_)), float(np.quantile(bm_d1, 1 - a_))]
    res['check_D1_interval_reproduced'] = dict(recomputed=iv, published=pub['D1']['interval'], equal=iv == pub['D1']['interval'])
    assert iv == pub['D1']['interval'], (iv, pub['D1']['interval'])
    res['published_intervals_9875'] = {k: pub[k]['interval'] for k in ('D1', 'G1', 'G2', 'D2', 'total')}

    # ---------------- enlarged class deciding with no measurement (Table S6)
    def item1(L, CN, label):
        S = S0
        table = {'nominal': {'no_measurement': L['none'], 'evsi_measurement': L['evsi'], 'bma_evsi_measurement': L['bma_design_evsi_act']},
                 'class': {'no_measurement': CN, 'evsi_measurement': L['evsi_design_bma_act'], 'bma_evsi_measurement': L['bma_evsi']}}
        t = {r: {c: dict(mean_loss=float(v.mean()), pct_of_S0=pct(v.mean() / S)) for c, v in row.items()} for r, row in table.items()}
        dD0 = (CN - L['none']) / S; dD1 = (L['evsi_design_bma_act'] - L['evsi']) / S; dD2 = (L['bma_evsi'] - L['bma_design_evsi_act']) / S
        b0, b1, b2 = bt.means(dD0), bt.means(dD1), bt.means(dD2)
        c = dict(D0_class_none_minus_nominal_none=bt.summary(dD0, b0), D1=bt.summary(dD1, b1), D2=bt.summary(dD2, b2),
                 D0_minus_D1=bt.summary(dD0 - dD1, b0 - b1), D0_minus_D2=bt.summary(dD0 - dD2, b0 - b2),
                 evsi_minus_none_nominal=bt.summary((L['evsi'] - L['none']) / S),
                 evsi_design_minus_none_class=bt.summary((L['evsi_design_bma_act'] - CN) / S),
                 bma_evsi_minus_none_class=bt.summary((L['bma_evsi'] - CN) / S),
                 total=bt.summary((L['bma_evsi'] - L['evsi']) / S))
        g = L['none'] - CN
        dist = dict(class_none_lower=float(np.mean(g > 1e-12)), equal=float(np.mean(np.abs(g) <= 1e-12)), class_none_higher=float(np.mean(g < -1e-12)))
        k = int(np.ceil(.1 * len(g)))
        tail = {n: float(np.sort(v)[-k:].mean()) for n, v in (('nominal_none', L['none']), ('class_none', CN), ('evsi', L['evsi']), ('evsi_design_bma_act', L['evsi_design_bma_act']), ('bma_evsi', L['bma_evsi']))}
        return dict(label=label, S_used=S, table=t, contrasts=c, window_distribution=dist, worst_decile_mean_loss=tail)
    res['item1_poisson'] = item1(P, CNP, 'Poisson nominal, crossed_arms retail_ps1 (v7)')
    noneact = np.array([rv7[(i, 'none')]['action'] for i in ids]); res['item1_poisson']['share_same_action_class_none_vs_nominal_none'] = float(np.mean(noneact == cnact))
    res['item1_poisson']['mean_order'] = dict(nominal_none=float(noneact.mean()), class_none=float(cnact.mean()))
    res['item1_nb10'] = item1(NB, CNN, 'NB(10) nominal, component_analysis retail_nbnom (v9); units S0 of the Poisson none arm')
    res['item1_nb10']['S_nb10_none'] = float(NB['none'].mean())

    # ---------------- EVSI minus always measuring the latest week (Section 8)
    pv = rows_by(a.public, 'retail', 'retail_ps1')
    res['check_public_rows_equal'] = {m: bool(all(pv[(i, m)]['regret'] == rv7[(i, m)]['regret'] for i in ids)) for m in ('none', 'evsi', 'fixed_8')}
    assert all(res['check_public_rows_equal'].values())

    def item2(rows, ids_, bt_, S):
        e = np.array([rows[(i, 'evsi')]['regret'] for i in ids_]); f = np.array([rows[(i, 'fixed_8')]['regret'] for i in ids_])
        de = np.array([rows[(i, 'evsi')]['design_index'] for i in ids_])
        fm = {j: float(np.mean([rows[(i, f'fixed_{j}')]['regret'] for i in ids_]) / S) for j in range(9)}
        d = (e - f) / S
        return dict(n=len(ids_), clusters=int(len(set(bt_.clusters))), S=S, evsi_pct_S=pct(e.mean() / S), fixed8_pct_S=pct(f.mean() / S),
                    evsi_minus_fixed8=bt_.summary(d), share_same_measurement=float(np.mean(de == 8)),
                    share_equal_loss=float(np.mean(e == f)), share_evsi_lower=float(np.mean(e < f)), share_evsi_higher=float(np.mean(e > f)),
                    evsi_design_distribution={int(j): float(np.mean(de == j)) for j in np.unique(de)},
                    fixed_pct_S={j: pct(v) for j, v in fm.items()})
    res['item2_retail'] = item2(rv7, ids, bt, S0)
    sd = json.load(open(PKG / 'data/processed/stw_instances.json'))['instances']
    sids = [i['instance_id'] for i in sd]; scl = [i['stock_code'] for i in sd]
    rv10 = rows_by(a.dispersion, 'stw', 'stw_ps1'); Ss = float(np.mean([rv10[(i, 'none')]['regret'] for i in sids]))
    bts = Boot(scl, 101010)
    res['item2_second'] = item2(rv10, sids, bts, Ss)

    # ---------------- interval of the decision-first share (Section 9.1)
    with np.errstate(divide='ignore', invalid='ignore'):
        sh = bm_d1 / bm_tot
    share = float(d1.mean() / tot.mean())
    item3 = dict(share=share, D1_pct=pct(d1.mean()), total_pct=pct(tot.mean()),
                 resamples_total_nonnegative=int(np.sum(bm_tot >= 0)), share_resamples_above_half=float(np.mean(sh > .5)))
    for lv in LEVELS:
        q = (1 - lv) / 2; item3[f'interval{lv * 100:g}'] = [float(np.quantile(sh, q)), float(np.quantile(sh, 1 - q))]
    item3['half_inside_95'] = bool(item3['interval95'][0] <= .5 <= item3['interval95'][1])
    res['item3_decision_first_share'] = item3
    Path(a.out).write_text(json.dumps(res, indent=1) + '\n'); print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
