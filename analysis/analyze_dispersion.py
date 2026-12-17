"""Dispersion analysis (Supplementary Material, Tables S9 and S10). Reads per-instance rows from RUN_HOME.

Part A (dispersion value, retail ps1, 4,489 windows, unit S0 = mean no-measurement loss of the crossed-arm baseline). Reference arms are
not re-run: evsi_P and the enlarged-class arms come from the crossed-arm RUN_HOME, evsi with NB(10) from the component-analysis RUN_HOME (condition retail_nbnom).
  A1(s) = (evsi_NB(s) - evsi_P)/S0, s in {2, 5, 10, 20, 50}
  H14a: A1(5) <= -0.05, H14b: A1(20) <= -0.05          the gain of a dispersed nominal belief does not hinge on size 10
  H15 : T_grid = (bma_dispgrid - evsi_P)/S0 <= -0.05   a class over dispersion values {Poisson, NB 2,5,10,20,50} x kappa 0
  Family of three tests: Bonferroni 98.33% StockCode cluster-bootstrap intervals; criterion = effect <= -0.05 and upper limit < 0.
Part B (second demand source, UCI Sales Transactions Weekly, 1,554 windows, unit S = mean no-measurement loss of stw_ps1).
  H16: A1 = (evsi_NB10 - evsi_P)/S <= -0.05       H17: A2 = (bma_full - evsi_NB10)/S <= -0.05
  H18: T_disp = (bma_disp - evsi_P)/S <= -0.05    H19: T_curv = (bma_curv - evsi_P)/S <= -0.05
  Family of four tests: Bonferroni 98.75% product cluster-bootstrap intervals; same criterion.
Mechanism (secondary, 95%): windows are split at the terciles of the pre-target dispersion index
  I = var(q[0..14], ddof=1) / mean(q[0..14])  (the target week is not used); A1(10) is reported per tercile in each source and the
  difference top - bottom is tested (cluster bootstrap with the cut points fixed on the full sample).
Consistency checks: arms that do not depend on the changed component must reproduce the reference rows.
"""
import argparse, json, sys
from collections import Counter
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import analyze_crossed_arms as A7
import analyze_components as A9

SIZES = (2, 5, 10, 20, 50); ARMS = A9.ARMS; PRIMARY_ONLY = ('none', 'evsi', 'targeted_eig', 'full_eig'); CLASS_ONLY = ('bma_evsi', 'robust_evsi')

def contrast(d, clusters, level, rng, threshold=True): return A9.contrast(d, clusters, level, rng, threshold)

def cell(by, task, cond, ids):
    c = by[(task, cond)]
    if sorted(c) != ids: raise ValueError(f'{cond}: instance set differs from the reference ({len(c)} vs {len(ids)})')
    return {a: np.array([c[i][a]['regret'] for i in ids]) for a in ARMS}, c

def chk(L, R, arms): return {a: dict(windows_differing=int(np.sum(np.abs(L[a] - R[a]) > 1e-9)), max_abs_diff=float(np.max(np.abs(L[a] - R[a])))) for a in arms}

def summary(L): return {a: dict(mean=float(L[a].mean()), median=float(np.median(L[a])), q90=float(np.quantile(L[a], .9)), cvar=A9.cvar(L[a])) for a in L}

def dispersion_index(instances, ids):
    w = {i['instance_id']: np.array(i['weeks'][:15], float) for i in instances}; return np.array([w[i].var(ddof=1) / w[i].mean() for i in ids])

def mechanism(d, index, clusters, rng):
    """A1 per tercile of the pre-target dispersion index, and top - bottom."""
    lo, hi = np.quantile(index, [1 / 3, 2 / 3]); g = np.where(index <= lo, 0, np.where(index <= hi, 1, 2))
    out = dict(cut_points=[float(lo), float(hi)], index_quantiles={q: float(np.quantile(index, float(q))) for q in ('0.1', '0.5', '0.9')},
               terciles=[dict(n=int((g == k).sum()), mean=float(d[g == k].mean()), interval=A7.cluster_boot(d[g == k], clusters[g == k], .95, rng), level=.95) for k in range(3)])
    fn = lambda x, gg: x[gg == 2].mean() - x[gg == 0].mean()
    out['top_minus_bottom'] = dict(point=float(fn(d, g)), interval=A9.boot_stat(fn, [d, g], clusters, .95, rng), level=.95)
    out['top_minus_bottom']['negative'] = bool(out['top_minus_bottom']['interval'][1] < 0)
    return out

def analyse(home, v7_home, v9_home, data_dir, seed=101010):
    rng = np.random.default_rng(seed); rows = A7.load(home); out = dict(failures=dict(A9.failures(rows)))
    by = {}; seen = set()
    for r in rows:
        if r.get('status') != 'OK' or 'method' not in r: continue
        key = (r['task'], r['condition'], r['instance_id'], r['method'])
        if key in seen: raise ValueError(f'duplicate row {key}')
        seen.add(key); by.setdefault((r['task'], r['condition']), {}).setdefault(r['instance_id'], {})[r['method']] = r
    # ---------------- Part A: retail
    ref = {m['none']['instance_id']: m for m in A7.index(A7.load(v7_home))[('retail', 'retail_ps1')]}; ids = sorted(ref); cl = np.array([i.split(':')[0] for i in ids])
    R = {a: np.array([ref[i][a]['regret'] for i in ids]) for a in ARMS}; S0 = float(R['none'].mean())
    nb10 = A9.index(A7.load(v9_home))[('retail', 'retail_nbnom')]
    if sorted(nb10) != ids: raise ValueError('component-analysis retail_nbnom instance set differs')
    E = {10: np.array([nb10[i]['evsi']['regret'] for i in ids])}; N = {10: np.array([nb10[i]['none']['regret'] for i in ids])}; checks = {}; cond_out = {}
    for s in (2, 5, 20, 50):
        L, c = cell(by, 'retail', f'retail_nb{s}', ids); E[s] = L['evsi']; N[s] = L['none']; checks[f'retail_nb{s}_class_arms'] = chk(L, R, CLASS_ONLY)
        cond_out[f'retail_nb{s}'] = dict(loss=summary({a: L[a] for a in ('none', 'evsi')}), design_choice={str(k): int(v) for k, v in sorted(Counter(float(c[i]['evsi']['design']) for i in ids).items())})
    Lg, cg = cell(by, 'retail', 'retail_dispgrid', ids); checks['retail_dispgrid_primary_arms'] = chk(Lg, R, PRIMARY_ONLY)
    cond_out['retail_dispgrid'] = dict(loss=summary(Lg), cross=A9.cross_block(Lg, S0, cl, rng), design_agreement=float(np.mean([cg[i]['evsi']['design_index'] == cg[i]['bma_evsi']['design_index'] for i in ids])))
    A1 = {s: (E[s] - R['evsi']) / S0 for s in SIZES}
    retail = dict(n=len(ids), clusters=int(len(set(cl))), S0=S0, conditions=cond_out,
                  A1_by_size={str(s): contrast(A1[s], cl, .9833 if s in (5, 20) else .95, rng, threshold=s in (5, 20)) for s in SIZES},
                  none_by_size={str(s): contrast((N[s] - R['none']) / S0, cl, .95, rng, threshold=False) for s in SIZES},
                  evsi_loss_by_size={str(s): summary(dict(evsi=E[s]))['evsi'] for s in SIZES}, evsi_poisson=summary(dict(evsi=R['evsi']))['evsi'],
                  bma_full=summary(dict(b=R['bma_evsi']))['b'], total_reference=contrast((R['bma_evsi'] - R['evsi']) / S0, cl, .95, rng, threshold=False),
                  H14a_A1_size5=None, H14b_A1_size20=None,
                  H15_T_dispersion_grid_class=contrast((Lg['bma_evsi'] - R['evsi']) / S0, cl, .9833, rng),
                  grid_minus_nb10=contrast((Lg['bma_evsi'] - E[10]) / S0, cl, .95, rng, threshold=False),
                  grid_minus_full=contrast((Lg['bma_evsi'] - R['bma_evsi']) / S0, cl, .95, rng, threshold=False),
                  best_single_size=int(min(SIZES, key=lambda s: E[s].mean())),
                  size5_minus_size10=contrast((E[5] - E[10]) / S0, cl, .95, rng, threshold=False), size20_minus_size10=contrast((E[20] - E[10]) / S0, cl, .95, rng, threshold=False),
                  size2_minus_size10=contrast((E[2] - E[10]) / S0, cl, .95, rng, threshold=False), size50_minus_size10=contrast((E[50] - E[10]) / S0, cl, .95, rng, threshold=False))
    retail['H14a_A1_size5'] = retail['A1_by_size']['5']; retail['H14b_A1_size20'] = retail['A1_by_size']['20']
    retail['mechanism_A1_size10'] = mechanism(A1[10], dispersion_index(json.load(open(f'{data_dir}/retail_instances.json'))['instances'], ids), cl, rng)
    out['retail'] = retail
    # ---------------- Part B: second demand source
    base = by[('stw', 'stw_ps1')]; sids = sorted(base); scl = np.array([i.split(':')[0] for i in sids]); inst = json.load(open(f'{data_dir}/stw_instances.json'))['instances']
    if sids != sorted(i['instance_id'] for i in inst): raise ValueError('stw_ps1 does not cover the instance file')
    P, cP = cell(by, 'stw', 'stw_ps1', sids); S = float(P['none'].mean()); Es = {}; scond = {}
    for s in SIZES:
        L, c = cell(by, 'stw', f'stw_nb{s}', sids); Es[s] = L['evsi']; checks[f'stw_nb{s}_class_arms'] = chk(L, P, CLASS_ONLY)
        scond[f'stw_nb{s}'] = dict(loss=summary({a: L[a] for a in ('none', 'evsi')}), design_choice={str(k): int(v) for k, v in sorted(Counter(float(c[i]['evsi']['design']) for i in sids).items())})
    Lc, _ = cell(by, 'stw', 'stw_curv', sids); Ld, _ = cell(by, 'stw', 'stw_disp', sids); Lgs, _ = cell(by, 'stw', 'stw_dispgrid', sids)
    for n_, L in (('stw_curv', Lc), ('stw_disp', Ld), ('stw_dispgrid', Lgs)): checks[f'{n_}_primary_arms'] = chk(L, P, PRIMARY_ONLY); scond[n_] = dict(loss=summary({a: L[a] for a in ('bma_evsi', 'robust_evsi')}))
    A1s = {s: (Es[s] - P['evsi']) / S for s in SIZES}
    out['stw'] = dict(n=len(sids), clusters=int(len(set(scl))), S=S, loss=summary(P), conditions=scond, cross=A9.cross_block(P, S, scl, rng),
                      design_agreement=float(np.mean([cP[i]['evsi']['design_index'] == cP[i]['bma_evsi']['design_index'] for i in sids])),
                      design_choice={a: {str(k): int(v) for k, v in sorted(Counter(float(cP[i][a]['design']) for i in sids).items())} for a in ('evsi', 'bma_evsi')},
                      evsi_minus_none=contrast((P['evsi'] - P['none']) / S, scl, .95, rng, threshold=False),
                      robust_evsi_minus_evsi=contrast((P['robust_evsi'] - P['evsi']) / S, scl, .95, rng, threshold=False),
                      total=contrast((P['bma_evsi'] - P['evsi']) / S, scl, .95, rng, threshold=False),
                      H16_A1_dispersed_nominal=contrast(A1s[10], scl, .9875, rng),
                      H17_A2_class_beyond_dispersed_nominal=contrast((P['bma_evsi'] - Es[10]) / S, scl, .9875, rng),
                      H18_T_dispersion_only_class=contrast((Ld['bma_evsi'] - P['evsi']) / S, scl, .9875, rng),
                      H19_T_curvature_only_class=contrast((Lc['bma_evsi'] - P['evsi']) / S, scl, .9875, rng),
                      A1_by_size={str(s): contrast(A1s[s], scl, .95, rng, threshold=False) for s in SIZES},
                      T_dispersion_grid_class=contrast((Lgs['bma_evsi'] - P['evsi']) / S, scl, .95, rng, threshold=False),
                      best_single_size=int(min(SIZES, key=lambda s: Es[s].mean())),
                      mechanism_A1_size10=mechanism(A1s[10], dispersion_index(inst, sids), scl, rng))
    out['checks'] = checks
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('home'); ap.add_argument('--crossed-arms', dest='v7', required=True, help='RUN_HOME of the crossed-arm configuration'); ap.add_argument('--components', dest='v9', required=True, help='RUN_HOME of the component-analysis configuration')
    ap.add_argument('--data', default=str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'data/processed')); ap.add_argument('--out', required=True)
    a = ap.parse_args(); res = analyse(a.home, a.v7, a.v9, a.data); json.dump(res, open(a.out, 'w'), indent=1)
    r, s = res['retail'], res['stw']
    print(json.dumps(dict(failures=res['failures'], retail={k: r[k] for k in ('A1_by_size', 'H15_T_dispersion_grid_class', 'grid_minus_nb10', 'best_single_size', 'mechanism_A1_size10')},
                          stw={k: s[k] for k in ('n', 'S', 'total', 'H16_A1_dispersed_nominal', 'H17_A2_class_beyond_dispersed_nominal', 'H18_T_dispersion_only_class', 'H19_T_curvature_only_class', 'A1_by_size', 'T_dispersion_grid_class', 'mechanism_A1_size10')},
                          checks={k: {a: v['windows_differing'] for a, v in d.items()} for k, d in res['checks'].items()}), indent=1))
