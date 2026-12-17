"""Target-model and order-fractile analysis (Supplementary Material, Table S11). Reads per-instance rows from RUN_HOME.

Question: is the NB(10) retail gain (A1(10) = -8.6% of S0) the higher orders a more diffuse predictive implies at the
0.8 fractile, or window-specific tempering of the posterior? Two belief variants, evaluated on the same windows and arms as the dispersion analysis:
  A  (`*_nbtgt10`): NB(10) observation likelihood AND NB(10) target model in the loss matrix (coherent NB belief).
  A0 (`*_ptgt10`) : Poisson observation likelihood, NB(10) target model (target overdispersion alone).
  B  (`*_qgrid`)  : Poisson belief (unchanged scores and measurement choices) ordering at the q-fractile of its posterior predictive;
                    every q in 0.70..0.97 (step 0.01) is recorded in one run, q* is chosen offline on the development split.
References are archived rows, not re-run: Poisson EVSI retail = crossed-arm `retail_ps1`; NB(10) retail = component-analysis
`retail_nbnom`; second source Poisson and NB(10) = dispersion-analysis `stw_ps1`, `stw_nb10`. Units: S0 = 60.43 (retail) and S = 10.01 (second source), the full-sample Poisson
no-measurement mean losses (fixed scales). Clusters = product. Intervals: product-cluster bootstrap, 10,000 resamples, rng 121212.
Contrasts per source (Bonferroni 98.75%):
  C1 = (EVSI_A - EVSI_P)/S, all windows        improves: effect <= -0.05 and upper < 0
  C2 = (EVSI_A - EVSI_NB10)/S, all windows     read by the Q2 rules (within +-0.02 / upper < 0 / lower > 0)
  C3 = (EVSI_B(q*) - EVSI_P)/S, test windows   improves: same criterion
  C4 = (EVSI_B(q*) - EVSI_NB10)/S, test windows   matches: upper < +0.02 (Q1 (i)); inference effect: lower > 0 (Q1 (ii)); else not separated
Development split: the product hash of the class-weight learning, sha256('split:' + product) % 2 == 0 -> dev (retail 940 products / 2,276 windows,
second source 265 / 774); q* = argmin over the grid of the mean EVSI-arm loss_by_quantile[q] on dev windows, ties to the smaller q, edges
reported and never extended. Secondary cross-fit on all windows: the fold hash of the estimated-dispersion analysis, sha256(product) % 2, one q per fold chosen on the other.
Descriptive (95%): ratio C1/A1(10); C1, C2 and the references on the test windows; A0 contrasts; decision-only C2 and C4 (fixed_j rows at
the NB(10) measurement); crossed effects of A; loss summaries; design agreement; orders (mean, share above target, share at the cap);
per-window better/same/worse than NB(10); the dev curve of mean loss over q; the ten-most-favourable-products-zeroed sensitivity.
Consistency checks (must be exact): class arms of every new condition equal the Poisson reference rows; every arm of `*_qgrid` equals the
Poisson reference rows and loss_by_quantile['0.8'] equals the archived regret for every primary-belief arm.
`--smoke-subset` restricts the references to the windows present (structure/smoke check only; the output is then marked and is not a result).
"""
import argparse, hashlib, json, sys
from collections import Counter
import numpy as np
HERE = __file__.rsplit('/', 1)[0]; sys.path.insert(0, HERE)
import analyze_crossed_arms as A7
import analyze_components as A9

ARMS = A9.ARMS; CMP = ('design_index', 'action', 'regret')
PRIMARY_ARMS = ('none', 'evsi', 'targeted_eig', 'full_eig', 'bma_design_evsi_act') + tuple(f'fixed_{j}' for j in range(9))
CLASS_ARMS = ('bma_evsi', 'robust_evsi')  # design and order from the class only; evsi_design_bma_act takes the primary's design
GRID = [str(round(.70 + .01 * i, 2)) for i in range(28)]  # keys as recorded by the engine (str of the config floats): '0.7', '0.71', ..., '0.97'
Q08 = '0.8'; CAP = 200; NONINF = .02; GAIN = -.05; SEED = 121212

def dev_split(product): return int(hashlib.sha256(('split:' + product).encode()).hexdigest(), 16) % 2 == 0  # = episodic.unit_split(product) == 'dev'
def fold(product): return int(hashlib.sha256(product.encode()).hexdigest(), 16) % 2                         # = analyze_estimated_dispersion.fold

def index_rows(rows, task, cond):
    out = {}
    for r in rows:
        if r.get('status') != 'OK' or 'method' not in r or r['task'] != task or r['condition'] != cond: continue
        if r['method'] in out.setdefault(r['instance_id'], {}): raise ValueError(f'duplicate row {cond} {r["instance_id"]} {r["method"]}')
        out[r['instance_id']][r['method']] = r
    return out

def contrast(d, cl, level, rng, kind=None):
    d = np.asarray(d, float); lo, hi = A7.cluster_boot(d, cl, level, rng); e = dict(mean=float(d.mean()), interval=[lo, hi], level=level, n=int(len(d)))
    if kind == 'gain': e['criterion_met'] = bool(d.mean() <= GAIN and hi < 0)
    if kind == 'match': e.update(noninferior=bool(hi < NONINF), worse=bool(lo > 0), equivalent=bool(lo > -NONINF and hi < NONINF))
    return e

def summary(x): x = np.asarray(x, float); return dict(mean=float(x.mean()), median=float(np.median(x)), q90=float(np.quantile(x, .9)), cvar=A9.cvar(x))
def orders(q, D): q = np.asarray(q, float); D = np.asarray(D, float); return dict(mean_order=float(q.mean()), mean_target=float(D.mean()), share_above_target=float(np.mean(q > D)), share_at_cap=float(np.mean(q >= CAP)))
def compare(x, y): g = np.asarray(y, float) - np.asarray(x, float); return dict(better=float(np.mean(g > 1e-12)), same=float(np.mean(np.abs(g) <= 1e-12)), worse=float(np.mean(g < -1e-12)), median_paired_difference=float(np.median(-g)))
def chk(cell, ref, arms, ids):
    out = {}
    for a in arms:
        diff = [i for i in ids if tuple(cell[i][a][k] for k in CMP) != tuple(ref[i][a][k] for k in CMP)]
        out[a] = dict(windows_differing=len(diff), max_abs_regret_diff=float(max([abs(cell[i][a]['regret'] - ref[i][a]['regret']) for i in ids], default=0.)))
    return out
def zeroed(d, cl, k=10):
    """Mean of the contrast after zeroing the windows of the k products with the most favourable (most negative) summed contrast."""
    d = np.asarray(d, float); tot = Counter()
    for v, c in zip(d, cl): tot[c] += v
    drop = {c for c, _ in sorted(tot.items(), key=lambda kv: kv[1])[:k]}; return float(np.where(np.isin(cl, list(drop)), 0., d).mean())
def argmin_q(curve):
    best = None
    for q in GRID:  # ascending: ties go to the smaller q
        if best is None or curve[q] < curve[best]: best = q
    return best

def source(name, by13, P, N, S, ids, cl, D, rng, smoke=False):
    arr = lambda cell, a: np.array([cell[i][a]['regret'] for i in ids], float)
    des = lambda cell, a: np.array([cell[i][a]['design_index'] for i in ids])
    act = lambda cell, a: np.array([cell[i][a]['action'] for i in ids], float)
    dev = np.array([dev_split(i.split(':')[0]) for i in ids]); test = ~dev; split_note = None
    if smoke and (dev.sum() == 0 or test.sum() == 0): dev = test = np.ones(len(ids), bool); split_note = 'smoke subset: dev/test fallback to all windows'
    out = dict(n=len(ids), clusters=int(len(set(cl))), S=S, split=dict(dev_windows=int(dev.sum()), test_windows=int(test.sum()), dev_products=int(len(set(cl[dev]))), test_products=int(len(set(cl[test]))), note=split_note), checks={}, conditions={})
    EP, EN = arr(P, 'evsi'), arr(N, 'evsi'); A1 = (EN - EP) / S
    out['reference'] = dict(A1_size10=contrast(A1, cl, .95, rng, 'gain'), A1_size10_test=contrast(A1[test], cl[test], .95, rng, 'gain'),
                            loss=dict(P=summary(EP), N=summary(EN), P_test=summary(EP[test]), N_test=summary(EN[test]), none_P=summary(arr(P, 'none'))),
                            orders=dict(P=orders(act(P, 'evsi'), D), N=orders(act(N, 'evsi'), D), P_test=orders(act(P, 'evsi')[test], D[test]), N_test=orders(act(N, 'evsi')[test], D[test])),
                            S_test_own=float(arr(P, 'none')[test].mean()), design_agreement_N_vs_P=float(np.mean(des(P, 'evsi') == des(N, 'evsi'))))
    # ---- variant A (and A0): NB target model
    for key, label in ((f'{name}_nbtgt10', 'A'), (f'{name}_ptgt10', 'A0')):
        if key not in by13:
            if label == 'A': raise ValueError(f'{key} missing')
            continue  # A0 is optional
        c = by13[key]
        if sorted(c) != ids: raise ValueError(f'{key}: instance set differs ({len(c)} vs {len(ids)})')
        out['checks'][f'{key}_class_arms_vs_poisson_reference'] = chk(c, P, CLASS_ARMS, ids)
        L = {a: arr(c, a) for a in ARMS}; E = L['evsi']; jN = des(N, 'evsi'); dec = np.array([c[i][f'fixed_{j}']['regret'] for i, j in zip(ids, jN)], float)
        lvl = .9875 if label == 'A' else .95
        e = dict(loss=summary(E), loss_test=summary(E[test]), none=summary(L['none']), orders=orders(act(c, 'evsi'), D), orders_test=orders(act(c, 'evsi')[test], D[test]),
                 vs_P=contrast((E - EP) / S, cl, lvl, rng, 'gain'), vs_N=contrast((E - EN) / S, cl, lvl, rng, 'match'),
                 vs_P_test=contrast((E[test] - EP[test]) / S, cl[test], .95, rng, 'gain'), vs_N_test=contrast((E[test] - EN[test]) / S, cl[test], .95, rng, 'match'),
                 decision_only_vs_N=contrast((dec - EN) / S, cl, .95, rng, 'match'), none_vs_P_none=contrast((L['none'] - arr(P, 'none')) / S, cl, .95, rng),
                 design_agreement=dict(with_N=float(np.mean(des(c, 'evsi') == jN)), with_P=float(np.mean(des(c, 'evsi') == des(P, 'evsi')))),
                 design_choice={str(k): int(v) for k, v in sorted(Counter(int(j) for j in des(c, 'evsi')).items())},
                 per_window_vs_N=compare(E, EN), per_window_vs_P=compare(E, EP), cross=A9.cross_block(L, S, cl, rng),
                 zeroed_top10_products=dict(vs_P=zeroed((E - EP) / S, cl), vs_N=zeroed((E - EN) / S, cl)), truth_saturated=int(sum(bool(c[i]['evsi'].get('truth_saturated')) for i in ids)))
        if label == 'A':
            e['ratio_C1_over_A1'] = dict(point=float(((E - EP) / S).mean() / A1.mean()) if abs(A1.mean()) > 1e-12 else None,
                                         interval=A9.boot_stat(lambda a, b: a.mean() / b.mean() if abs(b.mean()) > 1e-12 else float('nan'), [(E - EP) / S, A1], cl, .95, rng), level=.95)
            out['C1'] = e['vs_P']; out['C2'] = e['vs_N']
        out['conditions'][label] = e
    # ---- variant B: retuned order fractile
    key = f'{name}_qgrid'; c = by13[key]
    if sorted(c) != ids: raise ValueError(f'{key}: instance set differs ({len(c)} vs {len(ids)})')
    out['checks'][f'{key}_all_arms_vs_poisson_reference'] = chk(c, P, ARMS, ids)
    bad = {a: int(sum((c[i][a]['loss_by_quantile'][Q08], c[i][a]['order_by_quantile'][Q08]) != (P[i][a]['regret'], P[i][a]['action']) for i in ids)) for a in PRIMARY_ARMS}
    out['checks'][f'{key}_critical_fractile_entry_vs_poisson_reference'] = dict(windows_differing_by_arm=bad, total=int(sum(bad.values())))
    LQ = {q: np.array([c[i]['evsi']['loss_by_quantile'][q] for i in ids], float) for q in GRID}; OQ = {q: np.array([c[i]['evsi']['order_by_quantile'][q] for i in ids], float) for q in GRID}
    NQ = {q: np.array([c[i]['none']['loss_by_quantile'][q] for i in ids], float) for q in GRID}
    curve_dev = {q: float(LQ[q][dev].mean()) for q in GRID}; qs = argmin_q(curve_dev); E = LQ[qs]
    jN = des(N, 'evsi'); dec = np.array([c[i][f'fixed_{j}']['loss_by_quantile'][qs] for i, j in zip(ids, jN)], float)
    b = dict(q_star=float(qs), q_star_at_grid_edge=bool(qs in (GRID[0], GRID[-1])), dev_curve=curve_dev, test_curve={q: float(LQ[q][test].mean()) for q in GRID}, all_curve={q: float(LQ[q].mean()) for q in GRID},
             C3=contrast((E[test] - EP[test]) / S, cl[test], .9875, rng, 'gain'), C4=contrast((E[test] - EN[test]) / S, cl[test], .9875, rng, 'match'),
             vs_P_all=contrast((E - EP) / S, cl, .95, rng, 'gain'), vs_N_all=contrast((E - EN) / S, cl, .95, rng, 'match'),
             decision_only_vs_N_test=contrast((dec[test] - EN[test]) / S, cl[test], .95, rng, 'match'),
             none_retuned_vs_P_none_test=contrast((NQ[qs][test] - arr(P, 'none')[test]) / S, cl[test], .95, rng),
             loss_test=summary(E[test]), loss_all=summary(E), orders_test=orders(OQ[qs][test], D[test]), orders_all=orders(OQ[qs], D),
             per_window_vs_N_test=compare(E[test], EN[test]), per_window_vs_P_test=compare(E[test], EP[test]),
             zeroed_top10_products=dict(C3=zeroed((E[test] - EP[test]) / S, cl[test]), C4=zeroed((E[test] - EN[test]) / S, cl[test])))
    # secondary: two-fold product cross-fit on all windows (estimated-dispersion fold hash), one q per fold chosen on the other fold
    f = np.array([fold(i.split(':')[0]) for i in ids]); x = np.zeros(len(ids)); xo = np.zeros(len(ids)); picks = {}
    for k in (0, 1):
        other = f != k; qk = argmin_q({q: float(LQ[q][other].mean()) for q in GRID}); picks[f'fold{k}'] = float(qk); x[~other] = LQ[qk][~other]; xo[~other] = OQ[qk][~other]
    b['crossfit'] = dict(picks=picks, vs_P=contrast((x - EP) / S, cl, .95, rng, 'gain'), vs_N=contrast((x - EN) / S, cl, .95, rng, 'match'), loss=summary(x), orders=orders(xo, D), per_window_vs_N=compare(x, EN))
    out['conditions']['B'] = b; out['C3'] = b['C3']; out['C4'] = b['C4']
    return out

def readings(R, W):
    """Reading rules of Table S11 (Supplementary Material); outcome labels only, no new quantities."""
    def q1(C4): return 'ordering_effect' if C4['interval'][1] < NONINF else ('inference_effect' if C4['interval'][0] > 0 else 'not_separated')
    def q2(C2):
        lo, hi = C2['interval']
        return 'target_model_immaterial' if (lo > -NONINF and hi < NONINF) else ('coherent_nb_better' if hi < 0 else ('nb_target_over_orders' if lo > 0 else 'not_separated'))
    ratio = R['conditions']['A']['ratio_C1_over_A1']; lo, hi = ratio['interval']
    q3 = 'at_least_half_of_the_gain_kept' if lo > .5 else ('less_than_half_kept' if hi < .5 else 'undetermined')
    a0 = R['conditions'].get('A0'); a0r = None
    if a0: a0r = 'target_overdispersion_alone_gains' if a0['vs_P']['criterion_met'] else ('gain_needs_the_observation_likelihood' if abs(a0['vs_P']['mean']) < NONINF and R['reference']['A1_size10']['criterion_met'] else 'other')
    comb = {('ordering_effect', 'target_model_immaterial'): 'ordering effect through the posterior spread', ('inference_effect', 'target_model_immaterial'): 'inference effect, target model irrelevant',
            ('ordering_effect', 'coherent_nb_better'): 'order level is what matters and the Poisson target under-orders', ('inference_effect', 'nb_target_over_orders'): 'tempering effect specific to the mismatched pair'}
    out = dict(Q1_retail=q1(R['C4']), Q1_retail_C3_criterion_met=R['C3']['criterion_met'], Q2_retail=q2(R['C2']), Q3_retail=q3, Q3_retail_A0=a0r,
               combined_retail=comb.get((q1(R['C4']), q2(R['C2'])), 'not in the reading table; report point estimates and intervals'),
               Q4_stw=dict(Q1=q1(W['C4']), Q2=q2(W['C2']), C1=W['C1'], C3=W['C3']),
               q_star=dict(retail=R['conditions']['B']['q_star'], stw=W['conditions']['B']['q_star'],
                           tracks_dispersion=bool(.80 <= W['conditions']['B']['q_star'] <= .82 and R['conditions']['B']['q_star'] >= .83)))
    return out

def analyse(home, v7, v9, v10, data_dir, smoke=False, seed=SEED):
    rng = np.random.default_rng(seed); rows13 = A7.load(home); res = dict(failures=dict(A9.failures(rows13)), grid=GRID, rng_seed=seed, smoke_subset=bool(smoke))
    r7, r9, r10 = A7.load(v7), A7.load(v9), A7.load(v10)
    refs = dict(retail=(index_rows(r7, 'retail', 'retail_ps1'), index_rows(r9, 'retail', 'retail_nbnom')), stw=(index_rows(r10, 'stw', 'stw_ps1'), index_rows(r10, 'stw', 'stw_nb10')))
    for name, fname in (('retail', 'retail_instances.json'), ('stw', 'stw_instances.json')):
        P, N = refs[name]; ids = sorted(P)
        if sorted(N) != ids: raise ValueError(f'{name}: NB(10) reference instance set differs')
        S = float(np.mean([P[i]['none']['regret'] for i in ids]))  # fixed scale from the full reference sample (retail S0 = 60.43; second source 10.01)
        by13 = {c: index_rows(rows13, name, c) for c in (f'{name}_nbtgt10', f'{name}_ptgt10', f'{name}_qgrid')}; by13 = {c: v for c, v in by13.items() if v}
        if smoke:
            ids = sorted(set.intersection(set(ids), *[set(v) for v in by13.values()])); P = {i: P[i] for i in ids}; N = {i: N[i] for i in ids}; by13 = {c: {i: v[i] for i in ids} for c, v in by13.items()}
        cl = np.array([i.split(':')[0] for i in ids]); recs = {r['instance_id']: r for r in json.load(open(f'{data_dir}/{fname}'))['instances']}; D = np.array([recs[i]['target'] for i in ids], float)
        res[name] = source(name, by13, P, N, S, ids, cl, D, rng, smoke)
    res['readings'] = readings(res['retail'], res['stw'])
    return res

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('home'); ap.add_argument('--out', required=True)
    ap.add_argument('--crossed-arms', dest='v7', required=True, help='RUN_HOME of the crossed-arm configuration'); ap.add_argument('--components', dest='v9', required=True, help='RUN_HOME of the component-analysis configuration')
    ap.add_argument('--dispersion', dest='v10', required=True, help='RUN_HOME of the dispersion-analysis configuration')
    ap.add_argument('--data', default=str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'data/processed')); ap.add_argument('--smoke-subset', action='store_true', help='structure check on a subset of windows; output is marked and is not a result')
    a = ap.parse_args(); res = analyse(a.home, a.v7, a.v9, a.v10, a.data, a.smoke_subset); json.dump(res, open(a.out, 'x'), indent=1)
    print(json.dumps(dict(failures=res['failures'], smoke_subset=res['smoke_subset'], checks={k: v for k in ('retail', 'stw') for v in [res[k]['checks']]},
                          **{k: {h: res[k][h] for h in ('C1', 'C2', 'C3', 'C4')} for k in ('retail', 'stw')}, readings=res['readings']), indent=1))
