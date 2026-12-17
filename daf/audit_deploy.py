"""From audit to deployment (Section 7.3 and Fig. 6 of the main text; Supplementary Material, Section D.7 and Tables S38 and S43), and transfer of the gift retail audit (Table 7).

Design: the windows of a source are ordered by start week. For each deployment start week s with at least one earlier
start week, the audit uses all windows with start week < s and the deployment the windows with start week == s; deployment
losses are pooled over start weeks. Sources: gift retail, grocery and M5 store CA_1 at the cost ratios 2:1, 4:1 and 9:1.
Losses are the per-window realized losses of daf/rows_loader.py.

Candidate menu (daf/RULE_TABLE.md): every menu system whose rows exist for the source and setting (at 4:1 the ten systems;
fixed last week x C of M5 CA_1 from the run home m5_fixed_last_week).
Policies (audit means = mean loss of a system on the audit windows):
  keep            N/N
  total_loss      C/C if audit(C/C) < audit(N/N) else N/N (the total loss of the upgrade decides)
  daf             recommended system of the rule table on the audit windows (S of the rule = mean no-measurement loss of
                  the audit windows; intervals at the reading level of the source)
  same_menu       lowest audit mean loss over the same menu (ties: complexity order), no reading
  oracle          the single menu system with the lowest pooled deployment loss (chosen with hindsight; not a policy)
Only one module can be replaced (menu N/N, N/C, C/N):
  one_module_daf          the recommended system of the rule table on that menu
  convention_CN           C/N if audit(C/C) < audit(N/N) else N/N (the class measures, the nominal model decides)
  convention_NC           N/C if audit(C/C) < audit(N/N) else N/N (the class decides at the nominal measurement)
  one_module_argmin       lowest audit mean over {N/N, N/C, C/N}
A resample without audit windows for a step keeps N/N under every policy.

Metric: pooled deployment loss = sum of deployment losses over all deployment windows / their number / S, in % of S
(S = mean no-measurement loss of the Poisson nominal condition of the source and setting, full sample, held fixed).
Intervals: product-cluster bootstrap (10,000 resamples, 95% percentile intervals, one seed per source) in which every audit
choice is made again on the resampled audit windows. The rule table needs intervals on the audit windows: at the point
estimate they come from daf_report.ClusterBootstrap on the audit windows (10,000 resamples, seed 20261129, exactly as
daf_report.audit); inside each outer resample from an inner bootstrap of the resampled clusters (B_INNER resamples, one
fixed position matrix shared by every outer resample and step).

Transfer (no audit on the target): the gift retail audit (all windows, reference setting) decides what is transferred to a
target source; effects = target loss of the transferred system minus target N/N, in % of the target S, 95% intervals
(product-cluster bootstrap of the target, 10,000 resamples). Transferred: the full upgrade C/C, the NB(10) nominal system,
the recommended system of the gift retail report; best system of the target menu in hindsight, chosen again in every
resample. Targets: weekly sales, grocery, M5 CA_1, TX_1 and WI_1.

Checks (stop on failure): the vectorised recommendation equals daf_report.audit at every audit step; a loop implementation
with window lists reproduces the first two resamples of each 4:1 cell.

Usage: python daf/audit_deploy.py --runs RUNS [RUNS2 ...] --out OUT/audit_deploy.json [--B 10000] [--inner 2000] [--workers 8]
       [--trend-runs RUNS_T] [--periodic-runs RUNS_A] [--trend-runs-family-a RUNS_AT]   (structure variants; README)
(about 5 minutes with 8 single-thread workers).
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import daf_report as D  # noqa: E402
import rows_loader as R  # noqa: E402

SEEDS = dict(retail=20261131, stw=20261132, grocery=20261133, m5=20261134, m5_TX_1=20261135, m5_WI_1=20261136)
CHUNK = 1000
B_INNER = 2000
INNER_SEED = D.SEED + 4
DELTA = 100 * D.DELTA
ONE_MODULE = ('N/N', 'N/C', 'C/N')
RATIO = dict(c2='2:1', ref='4:1', c9='9:1')


def load_source(src, setting):
    d = R.load(src, setting)
    if src == 'm5' and setting == 'ref': R.add_m5_fixed_last_week(d)
    return d


# ----------------------------------------------------------------------------------------------------------------------
# outer bootstrap: idx = default_rng(seed).integers(K, size=(B, K)), clusters in np.unique order
class Boot:
    def __init__(self, ids, seed, B):
        self.clusters = np.array([i.split(':')[0] for i in ids])
        self.cids, self.inv = np.unique(self.clusters, return_inverse=True); self.K = len(self.cids); self.B = B
        self.idx = np.random.default_rng(seed).integers(self.K, size=(B, self.K))
        self.N = np.bincount(self.inv, minlength=self.K).astype(float); self.den = self.N[self.idx].sum(1)

    def csum(self, v):
        return np.bincount(self.inv, weights=np.asarray(v, float), minlength=self.K)

    def means(self, v):
        return self.csum(v)[self.idx].sum(1) / self.den

    def mult(self, lo=0, hi=None):
        hi = self.B if hi is None else hi; M = np.zeros((hi - lo, self.K))
        for b in range(lo, hi): M[b - lo] = np.bincount(self.idx[b], minlength=self.K)
        return M


def pct(x, level=.95):
    a = (1 - level) / 2; return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


# ----------------------------------------------------------------------------------------------------------------------
# recommended system of the rule table
def recommend_from_upper(names, means, U_nn, U_pair_fn, d=DELTA):
    """names in complexity order; means: audit mean loss per name; U_nn[k]: upper bound of (k - N/N); U_pair_fn(k, b): upper
    bound of (k - b). Returns the recommended name."""
    safe = [k for k in names if k == 'N/N' or U_nn[k] < d]
    best = min(safe, key=lambda k: (means[k], names.index(k)))
    for k in safe:
        if k == best or U_pair_fn(k, best) < d: return k
    raise AssertionError('unreachable')


def recommend_exact(L, clusters, S, level, names, boot=None):
    """Point-estimate recommendation with daf_report's bootstrap (10,000 resamples, seed 20261129) on the audit windows."""
    boot = boot or D.ClusterBootstrap(clusters, D.B_DEFAULT, D.SEED)
    means = {k: float(L[k].mean()) for k in names}
    U_nn = {k: D.ci(D.contrast(boot, L[k], L['N/N'], S), level)[1] for k in names if k != 'N/N'}
    return recommend_from_upper(names, means, U_nn, lambda k, b: D.ci(D.contrast(boot, L[k], L[b], S), level)[1]), boot


def inner_matrix(K, B_in, seed=INNER_SEED):
    idx = np.random.default_rng(seed).integers(K, size=(B_in, K)); P = np.zeros((B_in, K))
    for r in range(B_in): P[r] = np.bincount(idx[r], minlength=K)
    return P


def recommend_inner(sums, cnt, S_aud, names, sel, level, means):
    """Vectorised recommendation inside one outer resample. sums: (B_in, n) inner audit loss sums of all systems (column order = names
    of the full menu), cnt: (B_in,) inner audit counts; sel: indices of the menu used; means: outer audit means (n,)."""
    q = 1 - (1 - level) / 2
    M = sums / cnt[:, None]
    i_nn = names.index('N/N')
    Dn = 100 * (M - M[:, [i_nn]]) / S_aud
    sub = [names[j] for j in sel]
    U = np.quantile(Dn[:, sel], q, axis=0)
    U_nn = {names[j]: U[t] for t, j in enumerate(sel)}
    mm = {names[j]: means[j] for j in sel}
    return recommend_from_upper(sub, mm, U_nn, lambda k, b: float(np.quantile(Dn[:, names.index(k)] - Dn[:, names.index(b)], q)))


# ----------------------------------------------------------------------------------------------------------------------
def temporal(src, setting, B, B_in):
    t0 = time.time()
    d = load_source(src, setting)
    ids = list(d['ids']); S = d['S']; level = R.reading_level(src, setting)
    names = sorted(d['systems'], key=lambda k: D.MENU[k]['order']); n = len(names)
    models = np.array([D.MENU[k]['models'] for k in names])
    L = {k: np.asarray(v, float) for k, v in d['systems'].items()}; none = np.asarray(d['none'], float)
    boot = Boot(ids, SEEDS[src], B)
    sw = np.array([int(i.split(':')[1]) for i in ids]); weeks = sorted(set(sw)); W = len(weeks); col = np.searchsorted(weeks, sw)

    def kw(v):
        A = np.zeros((boot.K, W)); np.add.at(A, (boot.inv, col), v); return A
    A = np.stack([kw(L[k]) for k in names])             # (n, K, W)
    Cn = kw(np.ones(len(ids))); Nn = kw(none)
    i = {k: names.index(k) for k in names}
    one = [i[k] for k in ONE_MODULE]
    BASE = ('keep', 'total_loss', 'daf', 'same_menu', 'one_module_daf', 'convention_CN', 'convention_NC', 'one_module_argmin')
    POL = BASE

    def audit_choices(am, ac, S_aud_fn):
        """am: (n,) audit means of one resample and step; returns {policy: system index}."""
        if ac == 0: return {p: i['N/N'] for p in BASE}
        gain = am[i['C/C']] < am[i['N/N']]
        order = np.arange(n)  # names already in complexity order -> argmin takes the first minimum
        ch = dict(keep=i['N/N'], total_loss=i['C/C'] if gain else i['N/N'],
                  same_menu=int(order[np.argmin(am)]), convention_CN=i['C/N'] if gain else i['N/N'],
                  convention_NC=i['N/C'] if gain else i['N/N'],
                  one_module_argmin=one[int(np.argmin(am[one]))])
        ch.update(S_aud_fn(am))
        return ch

    # ---- point estimate: exact daf_report bootstrap on the audit windows
    point_steps = []
    exact_vs_inner = []
    P_in = inner_matrix(boot.K, B_in)
    Xcum = np.concatenate([A, Cn[None], Nn[None]], 0).cumsum(2)  # (n+2, K, W) cumulative over weeks <= w
    Xcum = np.concatenate([np.zeros((n + 2, boot.K, 1)), Xcum[:, :, :-1]], 2)  # sums over weeks < w
    XK = np.transpose(Xcum, (1, 0, 2)).reshape(boot.K, -1)  # (K, (n+2)*W)

    def inner_choices(Y, s, am, S_aud):
        """Y: (B_in, n+2, W) inner sums for one outer resample."""
        sums = Y[:, :n, s]; cnt = Y[:, n, s]
        ok = cnt > 0
        sums, cnt = sums[ok], cnt[ok]
        return dict(daf=i[recommend_inner(sums, cnt, S_aud, names, list(range(n)), level, am)],
                    one_module_daf=i[recommend_inner(sums, cnt, S_aud, names, one, level, am)])

    Y0 = (P_in @ XK).reshape(B_in, n + 2, W)
    for s in range(1, W):
        aw = sw < weeks[s]
        La = {k: L[k][aw] for k in names}; S_aud = float(none[aw].mean())
        rec, cb = recommend_exact(La, d['clusters'][aw], S_aud, level, names)
        rec1, _ = recommend_exact(La, d['clusters'][aw], S_aud, level, list(ONE_MODULE), boot=cb)
        full = D.audit(La, d['clusters'][aw], S_aud, level=level, boot=cb)['recommended']['system']
        if full != rec: raise SystemExit(f'{src} {setting} step {weeks[s]}: recommendation ({rec}) differs from daf_report.audit ({full})')
        am = np.array([La[k].mean() for k in names])
        ch = audit_choices(am, int(aw.sum()), lambda am_: dict(daf=i[rec], one_module_daf=i[rec1]))
        vi = inner_choices(Y0, s, am, S_aud)
        exact_vs_inner.append(dict(step=int(weeks[s]), exact=[rec, rec1], inner=[names[vi['daf']], names[vi['one_module_daf']]]))
        point_steps.append(ch)

    def deploy_eval(Mrows, choice_fn):
        """Mrows: (c, K) outer multiplicities; choice_fn(b, s, am, ac, S_aud) -> {policy: idx}. Returns pooled sums."""
        c = Mrows.shape[0]
        MA = np.stack([Mrows @ A[j] for j in range(n)], 1); MC = Mrows @ Cn; MN = Mrows @ Nn
        MAc = np.concatenate([np.zeros((c, n, 1)), MA.cumsum(2)[:, :, :-1]], 2)
        MCc = np.concatenate([np.zeros((c, 1)), MC.cumsum(1)[:, :-1]], 1)
        MNc = np.concatenate([np.zeros((c, 1)), MN.cumsum(1)[:, :-1]], 1)
        tot = {p: np.zeros(c) for p in POL}; mod = {p: np.zeros(c) for p in POL}; cnt = np.zeros(c)
        per_sys = np.zeros((c, n)); per_step_best = np.zeros(c)
        chosen = {p: np.zeros((c, W - 1), int) for p in POL}
        for b in range(c):
            for s in range(1, W):
                ac = MCc[b, s]
                with np.errstate(invalid='ignore', divide='ignore'):
                    am = MAc[b, :, s] / ac
                    S_aud = MNc[b, s] / ac
                ch = dict(choice_fn(b, s, am, ac, S_aud))
                dep = MA[b, :, s]
                for p in POL:
                    tot[p][b] += dep[ch[p]]; mod[p][b] += models[ch[p]] * MC[b, s]; chosen[p][b, s - 1] = ch[p]
                per_sys[b] += dep; per_step_best[b] += dep.min(); cnt[b] += MC[b, s]
        return tot, mod, cnt, per_sys, per_step_best, chosen

    # point (identity resample)
    pt = deploy_eval(np.ones((1, boot.K)), lambda b, s, am, ac, S_aud: point_steps[s - 1])
    for p, arm in (('keep', 'N/N'),):
        dep = sw > weeks[0]
        assert abs(pt[0][p][0] / pt[2][0] - L[arm][dep].mean()) < 1e-9

    # bootstrap
    Bq = B
    parts = []
    for lo in range(0, Bq, CHUNK):
        hi = min(lo + CHUNK, Bq); M = boot.mult(lo, hi)
        cache = {}

        def fn(b, s, am, ac, S_aud, lo=lo):
            if ac == 0: return audit_choices(am, 0, None)
            if b not in cache:
                cache.clear(); cache[b] = (P_in @ XK[boot.idx[lo + b]]).reshape(B_in, n + 2, W)
            return audit_choices(am, ac, lambda am_: inner_choices(cache[b], s, am_, S_aud))
        parts.append(deploy_eval(M, fn))
        print(f'  {src} {setting}: resamples {hi}/{Bq} ({time.time() - t0:.0f} s)', flush=True)
    bt = tuple({p: np.concatenate([q[j][p] for q in parts]) for p in POL} for j in (0, 1)) + \
        (np.concatenate([q[2] for q in parts]), np.concatenate([q[3] for q in parts]), np.concatenate([q[4] for q in parts]),
         {p: np.concatenate([q[5][p] for q in parts]) for p in POL})

    def summary(T):
        tot, mod, cnt, per_sys, psb, chosen = T
        pol = {p: 100 * tot[p] / cnt / S for p in POL}
        pol['oracle'] = 100 * per_sys.min(1) / cnt / S
        fixed = {k: 100 * per_sys[:, j] / cnt / S for j, k in enumerate(names)}
        mdl = {p: mod[p] / cnt for p in POL}
        return pol, fixed, mdl, per_sys, cnt
    P0, F0, M0, ps0, c0 = summary(pt); PB, FB, MB, psb, cb_ = summary(bt)
    out = dict(source=R.NAMES[src], setting=setting, cost_ratio=RATIO.get(setting), S=S, n=len(ids), clusters=boot.K,
               reading_level=level, seed=SEEDS[src], resamples=Bq, inner_resamples=B_in, inner_seed=INNER_SEED,
               menu=[dict(system=k, models=int(D.MENU[k]['models'])) for k in names],
               deployment_start_weeks=[int(w) for w in weeks[1:]], deployment_windows=int(np.sum(sw > weeks[0])),
               audit_windows_per_step=[int(np.sum(sw < w)) for w in weeks[1:]])
    out['policies'] = {p: dict(mean_pct_S=float(P0[p][0]), interval95=pct(PB[p])) for p in P0}
    out['fixed_systems'] = {k: dict(mean_pct_S=float(F0[k][0]), interval95=pct(FB[k])) for k in names}
    out['oracle_system'] = names[int(np.argmin(ps0[0]))]
    out['oracle_system_bootstrap_share'] = {names[j]: float(c / Bq) for j, c in Counter(np.argmin(psb, 1)).items()}
    pairs = [('daf', 'total_loss'), ('daf', 'keep'), ('daf', 'same_menu'), ('daf', 'oracle'),
             ('one_module_daf', 'convention_CN'), ('one_module_daf', 'convention_NC')]
    out['differences'] = {}
    for a_, b_ in pairs:
        dd = PB[a_] - PB[b_]
        out['differences'][f'{a_}_minus_{b_}'] = dict(mean_pct_S=float(P0[a_][0] - P0[b_][0]), interval95=pct(dd),
                                                      share_resamples_below_0=float(np.mean(dd < 0)), share_resamples_equal_0=float(np.mean(np.abs(dd) < 1e-12)))
    tot, mod, cnt, _, _, chosen = pt; _, _, _, _, _, chb = bt
    dc = np.array([np.sum(sw == w) for w in weeks[1:]], float)
    out['models'] = {p: dict(point_window_mean=float(M0[p][0]), bootstrap_mean=float(MB[p].mean()), interval95=pct(MB[p]),
                             per_step=[int(models[j]) for j in chosen[p][0]]) for p in POL}
    out['choices_point'] = {p: {str(weeks[s + 1]): names[chosen[p][0, s]] for s in range(W - 1)} for p in POL}
    out['choice_share_point_windows'] = {p: {names[j]: float(dc[chosen[p][0] == j].sum() / dc.sum()) for j in sorted(set(chosen[p][0]))} for p in POL}
    w_b = np.array([[np.sum(sw == w) for w in weeks[1:]]], float)  # deployment windows per step (full sample) as weights
    out['choice_share_bootstrap'] = {}
    for p in POL:
        c = chb[p]; out['choice_share_bootstrap'][p] = {names[j]: float((w_b * (c == j)).sum() / (w_b.sum() * c.shape[0])) for j in np.unique(c)}
    out['check_exact_vs_inner_point'] = exact_vs_inner
    out['check_exact_vs_inner_agree'] = int(sum(e['exact'] == e['inner'] for e in exact_vs_inner))
    out['_raw'] = dict(bt=bt, pt=pt, names=names, weeks=weeks)
    return out


# ----------------------------------------------------------------------------------------------------------------------
def brute_force(src, setting, res, B_in, n_res=3):
    """Independent loop implementation (window lists, scalar rules) for the point estimate and the first resamples."""
    d = load_source(src, setting); ids = list(d['ids']); S = d['S']; level = R.reading_level(src, setting)
    names = sorted(d['systems'], key=lambda k: D.MENU[k]['order']); L = d['systems']; none = d['none']
    boot = Boot(ids, SEEDS[src], max(n_res, 1)); P_in = inner_matrix(boot.K, B_in)
    sw = np.array([int(i.split(':')[1]) for i in ids]); weeks = sorted(set(sw))
    pos_of = boot.inv
    q = 1 - (1 - level) / 2
    report = []
    for b in range(n_res):
        mult = np.bincount(boot.idx[b], minlength=boot.K)
        w = mult[pos_of].astype(float)
        tot = Counter(); cnt = 0.
        for s in range(1, len(weeks)):
            aw = (sw < weeks[s]) & (w > 0); dw = (sw == weeks[s])
            ac = w[aw].sum()
            am = {k: (w[aw] * L[k][aw]).sum() / ac for k in names}
            S_aud = (w[aw] * none[aw]).sum() / ac
            # inner: position j of the outer draw list carries cluster boot.idx[b, j]
            cl_w = P_in @ np.eye(boot.K)[boot.idx[b]] if boot.K <= 600 else np.stack([np.bincount(boot.idx[b], weights=P_in[r], minlength=boot.K) for r in range(B_in)])
            wi = cl_w[:, pos_of] * (sw < weeks[s])[None, :]
            ci_cnt = wi.sum(1); ok = ci_cnt > 0
            mi = {k: (wi @ L[k])[ok] / ci_cnt[ok] for k in names}
            dn = {k: 100 * (mi[k] - mi['N/N']) / S_aud for k in names}

            def rec(menu):
                safe = [k for k in menu if k == 'N/N' or np.quantile(dn[k], q) < DELTA]
                best = safe[0]
                for k in safe:
                    if am[k] < am[best]: best = k
                for k in safe:
                    if k == best or np.quantile(dn[k] - dn[best], q) < DELTA: return k
            gain = am['C/C'] < am['N/N']
            first_min = lambda menu: min(menu, key=lambda k: (am[k], menu.index(k)))
            ch = dict(keep='N/N', total_loss='C/C' if gain else 'N/N', daf=rec(names), same_menu=first_min(names),
                      one_module_daf=rec(list(ONE_MODULE)), convention_CN='C/N' if gain else 'N/N', convention_NC='N/C' if gain else 'N/N',
                      one_module_argmin=first_min(list(ONE_MODULE)))
            for p, k in ch.items(): tot[p] += (w[dw] * L[k][dw]).sum()
            cnt += w[dw].sum()
        here = {p: 100 * v / cnt / S for p, v in tot.items()}
        vec = {p: float(100 * res['_raw']['bt'][0][p][b] / res['_raw']['bt'][2][b] / S) for p in here}
        report.append(dict(resample=b, max_abs_diff=max(abs(here[p] - vec[p]) for p in here)))
    return report


# ----------------------------------------------------------------------------------------------------------------------
def transfer(B, retail_rec, targets):
    out = {}
    for tname, d, seed in targets:
        L = d['systems']; S = d['S']; ids = list(d['ids']); boot = Boot(ids, seed, B)
        names = sorted(L, key=lambda k: D.MENU[k]['order'])
        e = {}
        rows = [('whole_upgrade_CC', 'C/C'), ('component_NB10_nominal', 'NB(10) nominal'), ('recommended', retail_rec)]
        for lab, k in rows:
            if k not in L: e[lab] = None; continue
            dd = 100 * (L[k] - L['N/N']) / S; e[lab] = dict(system=k, minus_keep_mean_pct_S=float(dd.mean()), interval95=pct(boot.means(dd)))
        bm = np.stack([boot.means(100 * (L[k] - L['N/N']) / S) for k in names])
        pm = np.array([100 * (L[k] - L['N/N']).mean() / S for k in names])
        e['oracle'] = dict(system=names[int(np.argmin(pm))], minus_keep_mean_pct_S=float(pm.min()), interval95=pct(bm.min(0)),
                           bootstrap_share={names[j]: float(c / B) for j, c in Counter(np.argmin(bm, 0)).items()})
        for lab, k in rows[2:]:
            if k in L:
                dd = 100 * (L[k] - L['C/C']) / S; e[f'{lab}_minus_whole_upgrade'] = dict(mean_pct_S=float(dd.mean()), interval95=pct(boot.means(dd)))
        e['loss_pct_S'] = {k: float(100 * L[k].mean() / S) for k in names}
        out[tname] = dict(n=len(ids), clusters=boot.K, S=S, seed=seed, menu=names, **e)
    return out


def _job(args):
    src, setting, B, B_in, runs = args
    os.environ['OMP_NUM_THREADS'] = '1'
    R.set_runs(runs)
    r = temporal(src, setting, B, B_in)
    if setting == 'ref':
        r['check_loop_implementation'] = brute_force(src, setting, r, B_in, n_res=2)
        if max(x['max_abs_diff'] for x in r['check_loop_implementation']) > 1e-9: raise SystemExit(f'{src}: loop implementation differs')
    r.pop('_raw')
    return (src, setting), r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--trend-runs', nargs='+', help='rows of the nominal model without the trend (structure variant; README)')
    ap.add_argument('--periodic-runs', nargs='+', help='rows of model family A, the nominal model without the periodic term (structure variant of model family B)')
    ap.add_argument('--trend-runs-family-a', nargs='+', help='trend variant of model family A, for the setting nosin of model family B (README)')
    ap.add_argument('--B', type=int, default=10000); ap.add_argument('--inner', type=int, default=B_INNER)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit(f'{a.out} exists')
    R.set_runs(a.runs)
    R.set_variant_runs(a.trend_runs, a.periodic_runs, a.trend_runs_family_a)
    jobs = [(s, st) for s in ('retail', 'grocery', 'm5') for st in ('ref', 'c2', 'c9')]
    with mp.get_context('fork').Pool(min(a.workers, len(jobs))) as pool:
        res = dict(pool.map(_job, [(s, st, a.B, a.inner, a.runs) for s, st in jobs], chunksize=1))
    out = dict(description=__doc__.split('\n')[0], rule_table='daf/RULE_TABLE.md', delta_pct_S=DELTA,
               bootstrap=dict(resamples=a.B, inner_resamples=a.inner, inner_seed=INNER_SEED, seeds=SEEDS, level=.95), temporal={})
    for s, st in jobs: out['temporal'][f'{s}:{st}'] = res[(s, st)]
    d = R.load('retail', 'ref')
    rep = D.audit(d['systems'], d['clusters'], d['S'], level=R.reading_level('retail', 'ref'))
    rec = rep['recommended']['system']
    targets = [('weekly_sales', R.load('stw', 'ref'), SEEDS['stw'] + 7), ('grocery', R.load('grocery', 'ref'), SEEDS['grocery'] + 7),
               ('m5_CA_1', load_source('m5', 'ref'), SEEDS['m5'] + 7)]
    for st in ('TX_1', 'WI_1'): targets.append((f'm5_{st}', R.load_m5_store(st), SEEDS[f'm5_{st}'] + 7))
    out['transfer'] = dict(audit_source='gift retail, reference setting, all windows', audit_total_status=rep['total_status'],
                           audit_primary_reading=rep['primary_reading'], audit_recommended=rec,
                           targets=transfer(a.B, rec, targets))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(D.to_json(out), indent=1))
    for k, r in out['temporal'].items():
        print(k, {p: round(x['mean_pct_S'], 2) for p, x in r['policies'].items()}, 'oracle', r['oracle_system'], 'agree', r['check_exact_vs_inner_agree'], '/', len(r['check_exact_vs_inner_point']))


if __name__ == '__main__':
    main()
