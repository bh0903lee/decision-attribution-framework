"""Component analysis and the excluded windows (Supplementary Material, Tables S7 and S8). Reads per-instance rows from RUN_HOME.

Source of the gain on retail ps1, 4,489 windows, effects in units of S0 = mean no-measurement loss of the crossed-arm baseline
(Poisson primary, full class). Baseline arms come from the crossed-arm RUN_HOME (same windows; not re-run here):
  evsi_P, bma_full, evsi_design_bma_act, bma_design_evsi_act.
  A1 = (evsi_NB - evsi_P)/S0          effect of giving the single nominal belief NB(10) dispersion
  A2 = (bma_full - evsi_NB)/S0        what the full class adds beyond a dispersed nominal belief            [H9]
  T_curv = (bma_curv - evsi_P)/S0     curvature-only class {kappa 0,.25,.5} x Poisson                        [H10]
  T_disp = (bma_disp - evsi_P)/S0     dispersion-only class {Poisson, NB(10)} x kappa 0                      [H11]
  D1_ns  = (evsi_design_bma_act - evsi)/S_ns in the family without the seasonal term                         [H12]
  share_disp = A1 / total, total = (bma_full - evsi_P)/S0 (ratio of means, cluster bootstrap)
Criterion for H9-H12: effect <= -0.05 and upper limit of the Bonferroni 98.75% StockCode cluster-bootstrap interval < 0.
Within every component-analysis condition the four crossed contrasts D1, G1, G2, D2 and the interaction are reported (descriptive, 95%).
Excluded windows: crossed-arm baseline rows (4,489) + the 50 windows with target > 200 (realised loss = regret + 4 max(D-200, 0)).
  H13: D1 <= -0.05 with 98.75% upper limit < 0 on the 4,539 windows; tail: relative change of the worst-10% mean loss between
  evsi and evsi_design_bma_act with a 95% cluster-bootstrap interval (CVaR recomputed per resample).
Consistency checks: primary-only arms of the class-ablation conditions and class-only arms of the NB-nominal
condition must reproduce the crossed-arm rows (count of windows that differ, max abs regret difference).
"""
import argparse, glob, json, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import analyze_crossed_arms as A7

CROSS = {'D1': ('evsi_design_bma_act', 'evsi'), 'G1': ('bma_evsi', 'evsi_design_bma_act'), 'G2': ('bma_design_evsi_act', 'evsi'),
         'D2': ('bma_evsi', 'bma_design_evsi_act'), 'total': ('bma_evsi', 'evsi')}
ARMS = ('none', 'evsi', 'targeted_eig', 'full_eig', 'robust_evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act')

def index(rows):
    by = defaultdict(dict); seen = set()
    for r in rows:
        if r.get('status') != 'OK' or 'method' not in r or r['task'] not in ('retail', 'retail_gt200'): continue
        key = (r['task'], r['condition'], r['instance_id'], r['method'])
        if key in seen: raise ValueError(f'duplicate row {key}')
        seen.add(key); by[(r['task'], r['condition'])].setdefault(r['instance_id'], {})[r['method']] = r
    return by

def failures(rows): return Counter(r.get('status') for r in rows if r.get('status') != 'OK')

def cvar(x, q=.1):
    x = np.sort(np.asarray(x, float))[::-1]; k = max(1, int(np.ceil(q * len(x)))); return float(x[:k].mean())

def boot_stat(fn, arrays, clusters, level, rng, B=4000):
    """Cluster bootstrap of an arbitrary statistic fn(*arrays) (resample StockCodes with replacement)."""
    ids, inv = np.unique(clusters, return_inverse=True); members = [np.flatnonzero(inv == i) for i in range(len(ids))]; out = []
    for _ in range(B):
        pick = np.concatenate([members[i] for i in rng.integers(len(ids), size=len(ids))]); out.append(fn(*[a[pick] for a in arrays]))
    a = (1 - level) / 2; return [float(np.quantile(out, a)), float(np.quantile(out, 1 - a))]

def contrast(d, clusters, level, rng, threshold=True):
    d = np.asarray(d, float); iv = A7.cluster_boot(d, clusters, level, rng); e = dict(mean=float(d.mean()), interval=iv, level=level)
    if threshold: e['criterion_met'] = bool(d.mean() <= -.05 and iv[1] < 0)
    return e

def cross_block(L, S, clusters, rng, level=.95):
    out = {k: contrast((L[a] - L[b]) / S, clusters, level, rng, threshold=False) for k, (a, b) in CROSS.items()}
    out['interaction_G1_minus_G2'] = contrast(((L['bma_evsi'] - L['evsi_design_bma_act']) - (L['bma_design_evsi_act'] - L['evsi'])) / S, clusters, level, rng, threshold=False)
    return out

def tail_block(L):
    return {a: dict(mean=float(L[a].mean()), cvar=cvar(L[a]), q90=float(np.quantile(L[a], .9)), median=float(np.median(L[a]))) for a in L}

def analyse(home, ref_home, seed=909090):
    rng = np.random.default_rng(seed); rows = A7.load(home); by = index(rows)
    ref = {m['none']['instance_id']: m for m in A7.index(A7.load(ref_home))[('retail', 'retail_ps1')]}
    ids = sorted(ref); clusters = np.array([i.split(':')[0] for i in ids]); n = len(ids)
    R = {a: np.array([ref[i][a]['regret'] for i in ids]) for a in ARMS}  # retail: regret = realised loss
    S0 = float(R['none'].mean()); out = dict(n=n, clusters=int(len(set(clusters))), S0=S0, failures=dict(failures(rows)), conditions={}, checks={})
    def cell(cond):
        c = by[('retail', cond)]
        if sorted(c) != ids: raise ValueError(f'{cond}: instance set differs from the reference ({len(c)} vs {n})')
        return {a: np.array([c[i][a]['regret'] for i in ids]) for a in ARMS}, c
    def designs(c, arm): return np.array([c[i][arm]['design_index'] for i in ids])
    for cond in ('retail_nbnom', 'retail_curv', 'retail_disp', 'retail_nosin', 'retail_nosin_nbnom'):
        L, c = cell(cond); S = float(L['none'].mean())
        e = dict(S_own=S, loss=tail_block(L), cross_own_scale=cross_block(L, S, clusters, rng),
                 design_agreement=float(np.mean(designs(c, 'evsi') == designs(c, 'bma_evsi'))),
                 design_choice={a: {str(k): int(v) for k, v in sorted(Counter(float(c[i][a]['design']) for i in ids).items())} for a in ('evsi', 'bma_evsi')},
                 evsi_minus_none_own=contrast((L['evsi'] - L['none']) / S, clusters, .95, rng, threshold=False))
        out['conditions'][cond] = e
    Lnb, _ = cell('retail_nbnom'); Lc, _ = cell('retail_curv'); Ld, _ = cell('retail_disp'); Lns, _ = cell('retail_nosin'); Lnn, _ = cell('retail_nosin_nbnom')
    total = (R['bma_evsi'] - R['evsi']) / S0; A1 = (Lnb['evsi'] - R['evsi']) / S0
    Sns = float(Lns['none'].mean())
    out['primary'] = dict(
        total_reference=contrast(total, clusters, .9875, rng),
        A1_dispersed_nominal=contrast(A1, clusters, .9875, rng),
        H9_A2_class_beyond_dispersed_nominal=contrast((R['bma_evsi'] - Lnb['evsi']) / S0, clusters, .9875, rng),
        H10_T_curvature_only_class=contrast((Lc['bma_evsi'] - R['evsi']) / S0, clusters, .9875, rng),
        H11_T_dispersion_only_class=contrast((Ld['bma_evsi'] - R['evsi']) / S0, clusters, .9875, rng),
        H12_D1_no_seasonal=contrast((Lns['evsi_design_bma_act'] - Lns['evsi']) / Sns, clusters, .9875, rng),
        share_dispersion=dict(point=float(A1.mean() / total.mean()), interval=boot_stat(lambda a, t: a.mean() / t.mean(), [A1, total], clusters, .95, rng), level=.95))
    out['secondary'] = dict(
        curv_minus_full=contrast((Lc['bma_evsi'] - R['bma_evsi']) / S0, clusters, .95, rng, threshold=False),
        disp_minus_full=contrast((Ld['bma_evsi'] - R['bma_evsi']) / S0, clusters, .95, rng, threshold=False),
        nosin_bma_minus_evsi=contrast((Lns['bma_evsi'] - Lns['evsi']) / Sns, clusters, .95, rng, threshold=False),
        nosin_A1=contrast((Lnn['evsi'] - Lns['evsi']) / Sns, clusters, .95, rng, threshold=False),
        nosin_A2=contrast((Lns['bma_evsi'] - Lnn['evsi']) / Sns, clusters, .95, rng, threshold=False),
        nosin_evsi_minus_seasonal_evsi=contrast((Lns['evsi'] - R['evsi']) / S0, clusters, .95, rng, threshold=False),
        cvar_reference={a: cvar(R[a]) for a in ARMS}, cvar_evsi_nb=cvar(Lnb['evsi']), median_reference={a: float(np.median(R[a])) for a in ('evsi', 'bma_evsi')}, median_evsi_nb=float(np.median(Lnb['evsi'])))
    # consistency checks against the crossed-arm rows
    def chk(L, arms): return {a: dict(windows_differing=int(np.sum(np.abs(L[a] - R[a]) > 1e-9)), max_abs_diff=float(np.max(np.abs(L[a] - R[a])))) for a in arms}
    out['checks'] = dict(curv_primary_arms=chk(Lc, ('none', 'evsi', 'targeted_eig', 'full_eig')), disp_primary_arms=chk(Ld, ('none', 'evsi', 'targeted_eig', 'full_eig')),
                         nbnom_class_arms=chk(Lnb, ('bma_evsi', 'robust_evsi')))
    # excluded high-demand windows
    g = by.get(('retail_gt200', 'retail_gt200_ps1'), {}); gids = sorted(g)
    if gids:
        hind = np.array([4. * max(g[i]['none']['target'] - 200, 0) for i in gids])
        G = {a: np.array([g[i][a]['regret'] for i in gids]) + hind for a in ARMS}
        ALL = {a: np.concatenate([R[a], G[a]]) for a in ARMS}; cl = np.concatenate([clusters, np.array([i.split(':')[0] for i in gids])]); S = float(ALL['none'].mean())
        rel = lambda a, b: cvar(b) / cvar(a) - 1.
        out['F3'] = dict(n_extra=len(gids), n_total=len(cl), S=S, targets=sorted(int(g[i]['none']['target']) for i in gids),
                         H13_D1=contrast((ALL['evsi_design_bma_act'] - ALL['evsi']) / S, cl, .9875, rng),
                         cross=cross_block(ALL, S, cl, rng, level=.9875), loss_all=tail_block(ALL), loss_extra_only=tail_block(G),
                         cvar_change_evsi_to_evsi_design_bma_act=dict(point=rel(ALL['evsi'], ALL['evsi_design_bma_act']), interval=boot_stat(rel, [ALL['evsi'], ALL['evsi_design_bma_act']], cl, .95, rng), level=.95),
                         cvar_change_without_extra=dict(point=rel(R['evsi'], R['evsi_design_bma_act']), interval=boot_stat(rel, [R['evsi'], R['evsi_design_bma_act']], clusters, .95, rng), level=.95),
                         extra_share_of_worst_decile=float(np.mean(np.argsort(-ALL['evsi'])[:int(np.ceil(.1 * len(cl)))] >= n)))
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('home'); ap.add_argument('--crossed-arms', dest='reference', required=True, help='RUN_HOME of the crossed-arm configuration'); ap.add_argument('--out', required=True)
    a = ap.parse_args(); res = analyse(a.home, a.reference); json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(dict(failures=res['failures'], primary=res['primary'], checks=res['checks'], F3={k: v for k, v in res.get('F3', {}).items() if k in ('n_total', 'S', 'H13_D1', 'cvar_change_evsi_to_evsi_design_bma_act', 'cvar_change_without_extra', 'extra_share_of_worst_decile')}), indent=1))
