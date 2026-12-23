"""From audit to deployment on M5 stores TX_1 and WI_1, and the recommendation on nested candidate menus (Section 7.3 and
Fig. 5 of the main text; Supplementary Material, Section D.7 and Tables S38, S39 and S43).

Same design, seeds, bootstrap and rule table as daf/audit_deploy.py, whose functions are used unchanged: the windows of a
source are ordered by start week; for each deployment start week the audit uses all windows of earlier start weeks and the
deployment the windows of that start week; deployment losses are pooled over start weeks, in % of the full-sample S of the
source and setting; 10,000 product-cluster resamples in which every audit choice is made again, with the intervals of the
rule table from daf_report at the point estimate and from the shared inner bootstrap (2,000 resamples) inside a resample.

Cells: M5 TX_1 and WI_1 at 4:1, 2:1 and 9:1; gift retail, grocery and M5 CA_1 at 4:1 (nested menus).
Menus of TX_1 and WI_1: at 4:1 the ten systems of the candidate menu (run homes m5_<store>, m5_<store>_dispersion,
m5_<store>_fixed_last_week); at 2:1 and 9:1 the seven systems evaluated at these ratios (run home m5_<store>_cost_ratio).

Policies: keep (N/N); total_loss (C/C if its audit loss is lower than that of N/N, else N/N); daf (recommended system of the
rule table on the full menu); same_menu (lowest audit loss over the full menu); oracle (best single menu system on the
pooled deployment windows, chosen with hindsight; not a policy).
Nested menus, each with daf_<m> = the recommended system of the rule table on that menu:
  A = N/N, C/C (the two complete systems)
  B = A + N/C, C/N (the crossed systems)
  C = B + NB(10) nominal, the structure variants (nominal without the trend or the periodic term), dispersion-only class,
      curvature-only class (component variants, where evaluated)
  D = C + last week x N, last week x NB(10), last week x C (reference measurement rule, where evaluated) = full menu
Checks (stop on failure): the recommendation equals daf_report.audit at every audit step; daf_D equals daf in every
resample; the shared arms of the fixed-last-week rows equal the reference rows.

Usage: python daf/audit_deploy_ext.py --runs RUNS [RUNS2 ...] --out OUT/audit_deploy_ext.json [--workers 9]
       [--trend-runs RUNS_T] [--periodic-runs RUNS_A] [--trend-runs-family-a RUNS_AT]   (structure variants; README)
(about 5 minutes with 9 single-thread workers).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit_deploy as A  # noqa: E402

D, R = A.D, A.R
TWO = ['N/N', 'C/C']
CROSS = ['N/C', 'C/N']
VAR = ['NB(10) nominal', 'nominal without the trend', 'nominal without the periodic term', 'dispersion-only class', 'curvature-only class']
REF = ['fixed last week x N', 'fixed last week x NB(10)', 'fixed last week x C']
MENUS = dict(A=TWO, B=TWO + CROSS, C=TWO + CROSS + VAR, D=TWO + CROSS + VAR + REF)
POL = ('keep', 'total_loss', 'daf', 'same_menu') + tuple(f'daf_{m}' for m in MENUS)
PAIRS = [('daf', 'total_loss'), ('daf', 'keep'), ('daf', 'same_menu'), ('daf', 'oracle')] + [(f'daf_{m}', 'total_loss') for m in MENUS]
CELLS = [('m5_TX_1', 'ref'), ('m5_TX_1', 'c2'), ('m5_TX_1', 'c9'), ('m5_WI_1', 'ref'), ('m5_WI_1', 'c2'), ('m5_WI_1', 'c9'),
         ('retail', 'ref'), ('grocery', 'ref'), ('m5', 'ref')]
NAMES = dict(R.NAMES, m5_TX_1='M5 TX_1', m5_WI_1='M5 WI_1')


def load_store(store, setting):
    """Systems of M5 store TX_1 or WI_1 for one setting (see the docstring)."""
    if setting == 'ref':
        d = R.load_m5_store(store); ids = list(d['ids'])
        got = R.home_conditions(f'm5_{store}_dispersion', [('m5', 'm5_disp'), ('m5', 'm5_curv')])
        for cond, name in (('m5_disp', 'dispersion-only class'), ('m5_curv', 'curvature-only class')):
            v = got[('m5', cond)]
            if sorted(v) != ids: raise SystemExit(f'{store}: {cond} covers {len(v)} of {len(ids)} windows')
            d['systems'][name] = R.arrays(v, ids)['bma_evsi']
        v = R.home_conditions(f'm5_{store}_fixed_last_week', [('m5', 'm5_ps1_fixed8')])[('m5', 'm5_ps1_fixed8')]
        if sorted(v) != ids: raise SystemExit(f'{store}: m5_ps1_fixed8 covers {len(v)} of {len(ids)} windows')
        a = R.arrays(v, ids)
        for m, s in (('evsi', 'N/N'), ('bma_evsi', 'C/C'), ('evsi_design_bma_act', 'N/C'), ('bma_design_evsi_act', 'C/N'), ('fixed_8', 'fixed last week x N')):
            if not np.array_equal(a[m], d['systems'][s]): raise SystemExit(f'{store}: fixed-last-week rows differ from the reference rows ({m})')
        if not np.array_equal(a['none'], d['none']): raise SystemExit(f'{store}: fixed-last-week rows differ from the reference rows (none)')
        d['systems']['fixed last week x C'] = a['fixed8_bma_act']
        return d
    got = R.home_conditions(f'm5_{store}_cost_ratio', [('m5', f'm5_{setting}_ps1'), ('m5', f'm5_{setting}_nbnom')])
    P, NB = got[('m5', f'm5_{setting}_ps1')], got[('m5', f'm5_{setting}_nbnom')]
    ids = sorted(P)
    if sorted(NB) != ids: raise SystemExit(f'{store} {setting}: Poisson and NB(10) rows cover different windows')
    a, b = R.arrays(P, ids), R.arrays(NB, ids)
    systems = {'N/N': a['evsi'], 'N/C': a['evsi_design_bma_act'], 'C/N': a['bma_design_evsi_act'], 'C/C': a['bma_evsi'],
               'fixed last week x N': a['fixed_8'], 'NB(10) nominal': b['evsi'], 'fixed last week x NB(10)': b['fixed_8']}
    ids = np.array(ids)
    d = dict(ids=ids, clusters=np.array([i.split(':')[0] for i in ids]), S=float(a['none'].mean()), systems=systems, none=a['none'])
    return R.add_structure_variants(d, f'm5_{store}', setting)


def load_cell(src, setting):
    return load_store(src[3:], setting) if src.startswith('m5_') else A.load_source(src, setting)


def inner_menus(sums, cnt, S_aud, names, menus, level, means):
    """Recommended system of each nested menu inside one resample (arithmetic of audit_deploy.recommend_inner)."""
    q = 1 - (1 - level) / 2
    M = sums / cnt[:, None]
    Dn = 100 * (M - M[:, [names.index('N/N')]]) / S_aud
    U = np.quantile(Dn, q, axis=0)
    pair = lambda k, b: float(np.quantile(Dn[:, names.index(k)] - Dn[:, names.index(b)], q))
    out = {}
    for m, sel in menus.items():
        sub = [names[j] for j in sel]
        out[m] = names.index(A.recommend_from_upper(sub, {names[j]: means[j] for j in sel}, {names[j]: U[j] for j in sel}, pair))
    return out


def temporal(src, setting, B, B_in):
    t0 = time.time()
    d = load_cell(src, setting)
    ids = list(d['ids']); S = d['S']; level = R.reading_level('m5' if src.startswith('m5_') else src, setting)
    names = sorted(d['systems'], key=lambda k: D.MENU[k]['order']); n = len(names)
    models = np.array([D.MENU[k]['models'] for k in names])
    L = {k: np.asarray(v, float) for k, v in d['systems'].items()}; none = np.asarray(d['none'], float)
    boot = A.Boot(ids, A.SEEDS[src], B)
    sw = np.array([int(i.split(':')[1]) for i in ids]); weeks = sorted(set(sw)); W = len(weeks); col = np.searchsorted(weeks, sw)
    i = {k: names.index(k) for k in names}
    menus = {m: sorted(i[k] for k in v if k in i) for m, v in MENUS.items()}
    if menus['D'] != list(range(n)): raise SystemExit(f'{src} {setting}: menu D is not the full menu')
    menu_names = {m: [names[j] for j in v] for m, v in menus.items()}

    def kw(v):
        X = np.zeros((boot.K, W)); np.add.at(X, (boot.inv, col), v); return X
    AA = np.stack([kw(L[k]) for k in names]); Cn = kw(np.ones(len(ids))); Nn = kw(none)

    def audit_choices(am, ac, daf_fn):
        if ac == 0: return {p: i['N/N'] for p in POL}
        ch = dict(keep=i['N/N'], total_loss=i['C/C'] if am[i['C/C']] < am[i['N/N']] else i['N/N'], same_menu=int(np.argmin(am)))
        ch.update(daf_fn())
        return ch

    P_in = A.inner_matrix(boot.K, B_in)
    Xcum = np.concatenate([AA, Cn[None], Nn[None]], 0).cumsum(2)
    Xcum = np.concatenate([np.zeros((n + 2, boot.K, 1)), Xcum[:, :, :-1]], 2)
    XK = np.transpose(Xcum, (1, 0, 2)).reshape(boot.K, -1)

    def inner_choices(Y, s, am, S_aud):
        sums = Y[:, :n, s]; cnt = Y[:, n, s]; ok = cnt > 0; sums, cnt = sums[ok], cnt[ok]
        ch = dict(daf=i[A.recommend_inner(sums, cnt, S_aud, names, list(range(n)), level, am)])
        ch.update({f'daf_{m}': j for m, j in inner_menus(sums, cnt, S_aud, names, menus, level, am).items()})
        return ch

    point_steps = []
    for s in range(1, W):
        aw = sw < weeks[s]
        La = {k: L[k][aw] for k in names}; S_aud = float(none[aw].mean())
        rec, cb = A.recommend_exact(La, d['clusters'][aw], S_aud, level, names)
        full = D.audit(La, d['clusters'][aw], S_aud, level=level, boot=cb)['recommended']['system']
        if full != rec: raise SystemExit(f'{src} {setting} step {weeks[s]}: recommendation ({rec}) differs from daf_report.audit ({full})')
        recm = {m: A.recommend_exact({k: La[k] for k in mn}, None, S_aud, level, mn, boot=cb)[0] for m, mn in menu_names.items()}
        am = np.array([La[k].mean() for k in names])
        point_steps.append(audit_choices(am, int(aw.sum()), lambda: dict(daf=i[rec], **{f'daf_{m}': i[r] for m, r in recm.items()})))

    def deploy_eval(Mrows, choice_fn):
        c = Mrows.shape[0]
        MA = np.stack([Mrows @ AA[j] for j in range(n)], 1); MC = Mrows @ Cn; MN = Mrows @ Nn
        MAc = np.concatenate([np.zeros((c, n, 1)), MA.cumsum(2)[:, :, :-1]], 2)
        MCc = np.concatenate([np.zeros((c, 1)), MC.cumsum(1)[:, :-1]], 1)
        MNc = np.concatenate([np.zeros((c, 1)), MN.cumsum(1)[:, :-1]], 1)
        tot = {p: np.zeros(c) for p in POL}; mod = {p: np.zeros(c) for p in POL}; cnt = np.zeros(c)
        per_sys = np.zeros((c, n)); chosen = {p: np.zeros((c, W - 1), int) for p in POL}
        for b in range(c):
            for s in range(1, W):
                ac = MCc[b, s]
                with np.errstate(invalid='ignore', divide='ignore'):
                    am = MAc[b, :, s] / ac; S_aud = MNc[b, s] / ac
                ch = choice_fn(b, s, am, ac, S_aud); dep = MA[b, :, s]
                for p in POL:
                    tot[p][b] += dep[ch[p]]; mod[p][b] += models[ch[p]] * MC[b, s]; chosen[p][b, s - 1] = ch[p]
                per_sys[b] += dep; cnt[b] += MC[b, s]
        return tot, mod, cnt, per_sys, chosen

    pt = deploy_eval(np.ones((1, boot.K)), lambda b, s, am, ac, S_aud: point_steps[s - 1])
    parts = []
    for lo in range(0, B, A.CHUNK):
        hi = min(lo + A.CHUNK, B); Mm = boot.mult(lo, hi); cache = {}

        def fn(b, s, am, ac, S_aud, lo=lo):
            if ac == 0: return audit_choices(am, 0, None)
            if b not in cache:
                cache.clear(); cache[b] = (P_in @ XK[boot.idx[lo + b]]).reshape(B_in, n + 2, W)
            return audit_choices(am, ac, lambda: inner_choices(cache[b], s, am, S_aud))
        parts.append(deploy_eval(Mm, fn))
        print(f'  {src} {setting}: resamples {hi}/{B} ({time.time() - t0:.0f} s)', flush=True)
    bt = ({p: np.concatenate([q[0][p] for q in parts]) for p in POL}, {p: np.concatenate([q[1][p] for q in parts]) for p in POL},
          np.concatenate([q[2] for q in parts]), np.concatenate([q[3] for q in parts]), {p: np.concatenate([q[4][p] for q in parts]) for p in POL})
    if not np.array_equal(bt[4]['daf_D'], bt[4]['daf']): raise SystemExit(f'{src} {setting}: daf_D differs from daf')

    def summary(T):
        tot, mod, cnt, per_sys, _ = T
        pol = {p: 100 * tot[p] / cnt / S for p in POL}
        pol['oracle'] = 100 * per_sys.min(1) / cnt / S
        return pol, {p: mod[p] / cnt for p in POL}, per_sys
    P0, M0, ps0 = summary(pt); PB, MB, _ = summary(bt)
    dc = np.array([np.sum(sw == w) for w in weeks[1:]], float); chosen = pt[4]
    out = dict(source=NAMES[src], key=f'{src}:{setting}', cost_ratio=A.RATIO[setting], S=S, n=len(ids), clusters=boot.K,
               reading_level=level, seed=A.SEEDS[src], menu=names, nested_menus=menu_names,
               deployment_start_weeks=[int(w) for w in weeks[1:]], deployment_windows=int(np.sum(sw > weeks[0])))
    out['policies'] = {p: dict(mean_pct_S=float(P0[p][0]), interval95=A.pct(PB[p])) for p in P0}
    out['differences'] = {f'{a}_minus_{b}': dict(mean_pct_S=float(P0[a][0] - P0[b][0]), interval95=A.pct(PB[a] - PB[b])) for a, b in PAIRS}
    out['models'] = {p: dict(point_window_mean=float(M0[p][0]), interval95=A.pct(MB[p])) for p in POL}
    out['oracle_system'] = names[int(np.argmin(ps0[0]))]
    out['choice_share_point_windows'] = {p: {names[j]: float(dc[chosen[p][0] == j].sum() / dc.sum()) for j in sorted(set(chosen[p][0]))} for p in ('total_loss', 'daf')}
    return out


def _job(args):
    src, setting, B, B_in, runs = args
    os.environ['OMP_NUM_THREADS'] = '1'
    R.set_runs(runs)
    return (src, setting), temporal(src, setting, B, B_in)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--trend-runs', nargs='+', help='rows of the nominal model without the trend (structure variant; README)')
    ap.add_argument('--periodic-runs', nargs='+', help='rows of model family A, the nominal model without the periodic term (structure variant of model family B)')
    ap.add_argument('--trend-runs-family-a', nargs='+', help='trend variant of model family A, for the setting nosin of model family B (README)')
    ap.add_argument('--B', type=int, default=10000); ap.add_argument('--inner', type=int, default=A.B_INNER)
    ap.add_argument('--workers', type=int, default=9)
    a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit(f'{a.out} exists')
    R.set_runs(a.runs)
    R.set_variant_runs(a.trend_runs, a.periodic_runs, a.trend_runs_family_a)
    order = sorted(CELLS, key=lambda j: (not j[0].startswith('m5'), j[1] != 'ref'))  # slow cells first
    with mp.get_context('fork').Pool(min(a.workers, len(CELLS))) as pool:
        res = dict(pool.map(_job, [(s, st, a.B, a.inner, a.runs) for s, st in order], chunksize=1))
    out = dict(description=__doc__.split('\n')[0], rule_table='daf/RULE_TABLE.md', delta_pct_S=A.DELTA, nested_menus=MENUS,
               bootstrap=dict(resamples=a.B, inner_resamples=a.inner, inner_seed=A.INNER_SEED,
                              seeds={s: A.SEEDS[s] for s in ('retail', 'grocery', 'm5', 'm5_TX_1', 'm5_WI_1')}, level=.95),
               temporal={f'{s}:{st}': res[(s, st)] for s, st in CELLS})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(D.to_json(out), indent=1))
    for k, r in out['temporal'].items():
        print(k, {p: round(x['mean_pct_S'], 2) for p, x in r['differences'].items()})


if __name__ == '__main__':
    main()
