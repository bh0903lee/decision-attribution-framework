"""Crossed-arm analysis on all windows admitted by the pre-decision eligibility rule (Supplementary Material, Table S15).
Reads per-instance rows from RUN_HOME.

Question: does the crossed-arm decomposition (decision effect D1 at the EVSI measurement) hold on the windows
admitted by the pre-decision eligibility rule (>= 4 of weeks 0..5 positive, max <= 200, targets above 200 kept)? Descriptive
question with mechanical reading rules.
Population (main set): all 8,296 retail windows (3,027 products) of data/processed/retail_prelim_instances.json; second source 1,617
windows (consistency check, no reading). Secondary sets: the cohort subsample (1,242 retail windows evaluated by the
pre-decision cohort; `in_cohort`) and its test-only part (352; `cohort_split == 'test'`). Descriptive: new (3,834) vs overlap (4,462) windows.
Arms and engine = crossed-arm `retail_ps1` (dispersion-analysis `stw_ps1`): none, evsi (E/P), evsi_design_bma_act (E/B),
bma_design_evsi_act (B/E), bma_evsi (B/B).
Per-window engine regret r = realised loss - min_q realised loss (the avoidable loss; = realised loss for targets <= 200,
realised loss - 4(D - 200) above). Estimands (CONTRASTS of analyze_crossed_arms.py, unchanged):
  D1 = mean(r_EB - r_EP)/S   G1 = mean(r_BB - r_EB)/S   G2 = mean(r_BE - r_EP)/S   D2 = mean(r_BB - r_BE)/S
  total = D1 + G1 = G2 + D2  interaction = G1 - G2
  decision-first path share = D1/total (may exceed 1), defined only when total < 0 ('undefined' otherwise); its interval is reported
  only when fewer than 2.5% of the resampled denominators are >= 0 and the total's 95% upper limit is below 0.
Scale bases, the decision label computed mechanically on each (retail main set):
  (a) S_c = mean `none` regret of the set (avoidable no-measurement loss)                              main basis
  (b) realised-loss scale = mean `none` realised loss (regret + 4(D - 200)+); basis (a) rescaled by S_c/S_r on the
      same resamples (signs and interval signs agree exactly; only the 5% criterion can differ)      secondary basis
  (c) windows with target <= 200 only, their own mean `none` loss                                      secondary basis
Every other set uses basis (a) with its own S; D1 per start week uses the full set's S_c.
Intervals: product-cluster bootstrap (A7.cluster_boot), 10,000 resamples, analysis rng 141414. Bonferroni 98.75% for D1, G1, G2, D2
on the main retail set on each basis (and on the cohort and test-only sets for their reading); 95% descriptive for total,
interaction, share, the cohort and test-only sets, D1 per start week, new vs overlap, the second source, tail summaries (CVaR_0.9 of
E/P and E/B and its relative change via A9.boot_stat, 10,000 resamples), design agreement and choices, and the per-window D1
distribution. The share interval is the same product-cluster resampling of the ratio of summed contrasts (vectorised).
Two reading axes: decision labels R1, R3, R3b, R4 (a/b), R5, R6 (first match wins; non-finite input -> R6): `decision_label`; and a design
descriptor (`design_axis`, never changes the label): G1/G2 upper limits at 98.75% and the 95% interaction interval.
Validity is separate from the readings (`validate`): a failed consistency check, a missing job or window, an evaluation failure, a
non-finite published estimate, S <= 0 or an identity error above 1e-12 makes the result INVALID (no result file, exit 2).
Consistency checks (exact): the five arms' (design_index, action, regret) equal the archived rows on every overlap window (4,413
crossed-arm `retail_ps1`, 49 component-analysis `retail_gt200_ps1`, 1,548 dispersion-analysis `stw_ps1`); identities
D1 + G1 = total = G2 + D2 to 1e-12; the processed files carry the pinned eligibility-code and cohort-row hashes and the cohort
counts; every window of the population has rows and no EVALUATION_FAILURE.
Inputs: rows are read through run_rows.py (last attempt of every job, status PASS, rows.json matching its manifest hash). The two
processed files are read once and their SHA-256 must equal INPUT_SHA256 (the files the run used); the same bytes feed the
numerical sensitivity. With --expect FILE (the shipped results/prelim_crossed.json), the SHA-256 of every job's rows.json of the
four run homes, in job order, must equal the hashes recorded in its provenance before any row is read.
Numerical sensitivity (`stable_update_sensitivity`): descriptive.
`--smoke-subset` restricts everything to the windows present (structure check only; the output is marked and is not a result).

Usage (DEP = archive of per-instance rows, see README):
  python analysis/analyze_prelim_crossed.py DEP/prelim_crossed --crossed-arms DEP/crossed_arms --components DEP/component_analysis
      --dispersion DEP/dispersion_analysis --expect results/prelim_crossed.json --out OUT/prelim_crossed.json
The output equals results/prelim_crossed.json except for `provenance`, which the shipped file records in more detail.

Internal labels: `v7`, `v9` and `v10` name the run homes of the crossed-arm, component and dispersion analyses (README).
"""
import argparse, copy, hashlib, json, os, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import analyze_crossed_arms as A7
import analyze_components as A9
import run_rows
PKG = Path(HERE).parent
sys.path.insert(0, str(PKG / 'src'))
from acquisition_study import real, design as v5

ARMS = ('none', 'evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'bma_evsi'); CMP = ('design_index', 'action', 'regret')
CONTRASTS = A7.CONTRASTS; PRIMARY = A7.PRIMARY  # D1, G1, G2, D2 (+ total)
GAIN = -.05; BONF = .9875; DESC = .95; SEED = 141414; B = 10000; CU = 4.; CAP = 200
CODE_SHA256 = '83064de6f9b68d44596f0f5c76bbf584bbafaf31ddbfdef15bb6a7865577c849'; EXPORT_SHA256 = 'a7d8fa5c4ae7b31f197535e314671551c0b3e7858dd7d33dd77eadf31b7c9567'
EXPECTED = dict(retail=dict(n=8296, overlap_main=4413, overlap_gt200=49, new=3834, cohort=1242, cohort_test=352), stw=dict(n=1617, overlap_main=1548, overlap_gt200=0, new=69, cohort=537, cohort_test=131))
V10_STW = dict(D1=.28, total=.21)  # second-source reference signs (dispersion analysis `stw_ps1`)
V9_GT200_MEAN_GAIN = -76.  # reference point (mean decision gain on the 50 high-target windows of the component analysis, loss units)
RULES = ('R1', 'R3', 'R3b', 'R4', 'R5', 'R6')
ESTIMANDS = ('D1', 'G1', 'G2', 'D2', 'total', 'interaction')

# ------------------------------------------------------------------------------------------- reading rules (pure functions)
NEEDED = ('D1', 'l1', 'u1', 'D2', 'l2', 'u2', 'G1', 'lG1', 'uG1', 'G2', 'lG2', 'uG2', 'total', 'lI', 'uI')

def share_met(s):
    """share >= 0.5, counted as not met when total >= 0 (share undefined) or the share is missing/non-finite."""
    sh = s.get('share')
    return bool(sh is not None and np.isfinite(sh) and np.isfinite(s['total']) and s['total'] < 0 and sh >= .5)

def rule_conditions(s):
    """Unordered conditions of the decision table. R3b and R4 already contain 'R3 not met' / 'D1 > -0.05'."""
    r3 = bool(s['u1'] < 0 and s['D1'] <= GAIN and s['u2'] < 0 and s['D2'] <= GAIN and share_met(s))
    return dict(R1=bool(s['l1'] > 0), R3=r3,
                R3b=bool(s['u1'] < 0 and s['D1'] <= GAIN and not r3), R4=bool(s['u1'] < 0 and s['D1'] > GAIN),
                R5=bool(s['u1'] >= 0 and s['l1'] > GAIN), R6=bool(s['u1'] >= 0 and s['l1'] <= GAIN))

def decision_label(s):
    """Mechanical decision label: the first matching rule in the order R1, R3, R3b, R4, R5, R6; catch-all R6 for missing or non-finite
    estimates/limits (a defensive guard; validity is decided separately by `validate`). u = 0 counts as u >= 0; D1 = -0.05 and share = 0.5 meet."""
    try:
        if any(s.get(k) is None or not np.isfinite(float(s[k])) for k in NEEDED): return 'R6'
    except (TypeError, ValueError): return 'R6'
    c = rule_conditions(s)
    for k in RULES:
        if c[k]: return k
    return 'R6'

def r4_sublabel(s):
    """R4a: u2 < 0 and share >= 0.5; R4b otherwise (only meaningful when decision_label(s) == 'R4')."""
    return 'R4a' if (s['u2'] < 0 and share_met(s)) else 'R4b'

def design_axis(s):
    """Design descriptor (never changes the decision label). G limits at the reading level (98.75%), interaction at 95%."""
    b1, b2 = s['uG1'] < 0, s['uG2'] < 0
    kind = 'both' if b1 and b2 else 'class_only' if b1 else 'nominal_only' if b2 else 'none_detected'
    return dict(kind=kind, harm=bool(s['lG1'] > 0 or s['lG2'] > 0),
                robust_design_criterion=bool(s['G1'] <= GAIN and s['uG1'] < 0 and s['G2'] <= GAIN and s['uG2'] < 0),
                belief_dependence='class_larger' if s['uI'] < 0 else 'nominal_larger' if s['lI'] > 0 else 'not_established',
                conditional_pattern_replicated=bool(kind == 'class_only' and s['uI'] < 0))

# ------------------------------------------------------------------------------------------- estimation helpers
def index_rows(rows, task, cond):
    out = {}
    for r in rows:
        if r.get('status') != 'OK' or 'method' not in r or r['task'] != task or r['condition'] != cond: continue
        if r['method'] in out.setdefault(r['instance_id'], {}): raise ValueError(f'duplicate row {cond} {r["instance_id"]} {r["method"]}')
        out[r['instance_id']][r['method']] = r
    return out

def contrast(d, cl, level, rng):
    d = np.asarray(d, float); lo, hi = A7.cluster_boot(d, cl, level, rng, B=B)
    return dict(mean=float(d.mean()), interval=[lo, hi], level=level, n=int(len(d)), criterion_met=bool(d.mean() <= GAIN and hi < 0))

def ratio_boot(a, b, cl, level, rng, total_upper=None):
    """Product-cluster bootstrap of sum(a)/sum(b) (= mean ratio), the same resampling scheme as A7.cluster_boot. The interval is
    reported only when fewer than 2.5% of the resampled denominators are >= 0 and the total's 95% upper limit is below 0."""
    ids, inv = np.unique(cl, return_inverse=True); A = np.bincount(inv, np.asarray(a, float)); Bs = np.bincount(inv, np.asarray(b, float))
    idx = rng.integers(len(ids), size=(B, len(ids))); den = Bs[idx].sum(1); r = np.where(den != 0, A[idx].sum(1) / np.where(den != 0, den, 1.), np.nan)
    q = (1 - level) / 2; fin = r[np.isfinite(r)]
    out = dict(interval=None, frac_den_nonneg=float(np.mean(den >= 0)), frac_nonfinite=float(np.mean(~np.isfinite(r))), reason=None)
    if out['frac_den_nonneg'] >= .025 or total_upper is None or not total_upper < 0: out['reason'] = 'denominator interval includes zero'
    elif not len(fin): out['reason'] = 'no finite resampled ratio'
    else: out['interval'] = [float(np.quantile(fin, q)), float(np.quantile(fin, 1 - q))]
    return out

def diffs(L):
    return {k: L[a] - L[b] for k, (a, b) in CONTRASTS.items()}

def family(L, S, cl, rng, level):
    """D1, G1, G2, D2 at `level` (the reading family)."""
    d = diffs(L); return {k: contrast(d[k] / S, cl, level, rng) for k in PRIMARY}

def crossed(L, S, cl, rng, level):
    """D1..D2 at `level`; total, interaction and the decision-first path share at 95%; identities."""
    d = diffs(L); out = family(L, S, cl, rng, level)
    out['total'] = contrast(d['total'] / S, cl, DESC, rng)
    out['interaction'] = contrast((d['G1'] - d['G2']) / S, cl, DESC, rng)
    tot = float(d['total'].mean()); d1 = float(d['D1'].mean())
    sh = dict(label='decision-first path share D1/total; may exceed 1', point=d1 / tot if tot < 0 else None, defined=bool(tot < 0), level=DESC)
    if tot < 0: sh.update(ratio_boot(d['D1'], d['total'], cl, DESC, rng, total_upper=out['total']['interval'][1]))
    else: sh.update(interval=None, reason='total >= 0: share undefined')
    out['decision_first_share'] = sh
    out['identity_max_abs'] = float(max(abs(out['D1']['mean'] + out['G1']['mean'] - out['total']['mean']), abs(out['G2']['mean'] + out['D2']['mean'] - out['total']['mean'])))
    return out

def rescale(c, f):  # f = S_c/S_r > 0; same resamples, deterministic
    out = copy.deepcopy(c)
    for k in ESTIMANDS:
        out[k]['mean'] *= f; out[k]['interval'] = [x * f for x in out[k]['interval']]
        out[k]['criterion_met'] = bool(out[k]['mean'] <= GAIN and out[k]['interval'][1] < 0)
    out['identity_max_abs'] *= f; return out

def bases(L, D, cl, rng):
    """Bases (a), (b), (c) of the retail primary set. The rng draws are (a) then (c), and this is the first use of the analysis rng,
    so `stable_update_sensitivity` reproduces the same resample indices with a fresh rng."""
    hind = CU * np.maximum(D - CAP, 0.); Sc = float(L['none'].mean()); Sr = float((L['none'] + hind).mean()); low = D <= CAP
    a = crossed(L, Sc, cl, rng, BONF)
    prim = dict(a=dict(basis='avoidable-loss scale S_c (main basis)', n=len(D), products=int(len(set(cl))), S=Sc, **a),
                b=dict(basis='realised-loss scale (H13 convention); basis (a) rescaled by S_c/S_r', n=len(D), products=int(len(set(cl))), S=Sr, **rescale(a, Sc / Sr)))
    Ll = {k: v[low] for k, v in L.items()}; Sl = float(Ll['none'].mean())
    prim['c'] = dict(basis='targets <= 200, own scale', n=int(low.sum()), products=int(len(set(cl[low]))), S=Sl, **crossed(Ll, Sl, cl[low], rng, BONF))
    return prim

def stats_for_rules(c):
    I = c['interaction']; sh = c['decision_first_share']['point']
    return dict(D1=c['D1']['mean'], l1=c['D1']['interval'][0], u1=c['D1']['interval'][1], D2=c['D2']['mean'], l2=c['D2']['interval'][0], u2=c['D2']['interval'][1],
                G1=c['G1']['mean'], lG1=c['G1']['interval'][0], uG1=c['G1']['interval'][1], G2=c['G2']['mean'], lG2=c['G2']['interval'][0], uG2=c['G2']['interval'][1],
                total=c['total']['mean'], I=I['mean'], lI=I['interval'][0], uI=I['interval'][1], share=sh if sh is not None else float('nan'))

def reading(c):
    s = stats_for_rules(c); v = decision_label(s)
    try: d = design_axis(s) if all(np.isfinite(float(s[k])) for k in ('G1', 'lG1', 'uG1', 'G2', 'lG2', 'uG2', 'lI', 'uI')) else None
    except (TypeError, ValueError): d = None
    sh = c['decision_first_share']
    return dict(label=v, sublabel=r4_sublabel(s) if v == 'R4' else None, design=d,
                headline=dict(D1_upper_below_0=bool(s['u1'] < 0), decision_first_share=sh['point'], share_defined=sh['defined']),
                criterion_D1=bool(s['D1'] <= GAIN and s['u1'] < 0), stats={k: (None if isinstance(v_, float) and not np.isfinite(v_) else v_) for k, v_ in s.items()})

def descriptives(L, R, S, cl, rng, ids, cell, tail=True):
    """Design agreement and choices, per-window D1 distribution, EVSI - none, tail summaries (realised and avoidable loss)."""
    des = lambda a: np.array([cell[i][a]['design_index'] for i in ids])
    g = L['evsi'] - L['evsi_design_bma_act']; order = np.argsort(-g); top = max(1, int(np.ceil(.1 * len(g))))
    out = dict(design_agreement=float(np.mean(des('evsi') == des('bma_evsi'))),
               design_choice={a: {str(k): int(v) for k, v in sorted(Counter(int(j) for j in des(a)).items())} for a in ('evsi', 'bma_evsi')},
               D1_distribution=dict(better=float(np.mean(g > 1e-12)), same=float(np.mean(np.abs(g) <= 1e-12)), worse=float(np.mean(g < -1e-12)), median_gain=float(np.median(g)), mean_gain=float(g.mean()),
                                    top10pct_share_of_total_gain=float(g[order[:top]].sum() / g.sum()) if abs(g.sum()) > 1e-12 else None),
               evsi_minus_none=contrast((L['evsi'] - L['none']) / S, cl, DESC, rng), mean_regret={a: float(L[a].mean()) for a in ARMS}, mean_realised={a: float(R[a].mean()) for a in ARMS})
    if tail:
        rel = lambda a, b: A9.cvar(b) / A9.cvar(a) - 1. if A9.cvar(a) > 0 else float('nan')
        def rel_entry(X):
            p = rel(X['evsi'], X['evsi_design_bma_act']); iv = A9.boot_stat(rel, [X['evsi'], X['evsi_design_bma_act']], cl, DESC, rng, B=B)
            ok = np.isfinite(p) and all(np.isfinite(iv))
            return dict(point=float(p) if np.isfinite(p) else None, interval=iv if ok else None, level=DESC, reason=None if ok else 'CVaR of E/P is zero in the sample or a resample')
        out['tail'] = {kind: dict(cvar_EP=A9.cvar(X['evsi']), cvar_EB=A9.cvar(X['evsi_design_bma_act']), cvar={a: A9.cvar(X[a]) for a in ARMS},
                                  relative_change_EP_to_EB=rel_entry(X))
                       for kind, X in (('realised', R), ('avoidable', L))}
    return out

def chk(cell, ref, ids):
    """Exact equality of (design_index, action, regret) of the five arms on the windows shared with an archived condition."""
    common = [i for i in ids if i in ref]; out = dict(windows=len(common), by_arm={})
    for a in ARMS:
        diff = [i for i in common if tuple(cell[i][a][k] for k in CMP) != tuple(ref[i][a][k] for k in CMP)]
        out['by_arm'][a] = dict(windows_differing=len(diff), max_abs_regret_diff=float(max([abs(cell[i][a]['regret'] - ref[i][a]['regret']) for i in common], default=0.)))
    out['windows_differing'] = int(sum(v['windows_differing'] for v in out['by_arm'].values())); return out

# ------------------------------------------------------------------------------------------- per source
def source(name, cell, recs, refs, rng, smoke=False):
    ids = sorted(cell); rec = {r['instance_id']: r for r in recs}; out = dict(n=len(ids), population=len(recs), checks={})
    missing = sorted(set(rec) - set(cell)); extra = sorted(set(cell) - set(rec))
    if extra: raise ValueError(f'{name}: rows for windows outside the population: {extra[:3]}')
    out['checks']['missing_windows'] = len(missing)
    arm_missing = [i for i in ids if any(a not in cell[i] for a in ARMS)]
    if arm_missing: raise ValueError(f'{name}: windows without all five arms: {arm_missing[:3]}')
    D = np.array([rec[i]['target'] for i in ids], float)
    out['checks']['target_matches_processed'] = int(sum(int(cell[i]['none']['target']) != rec[i]['target'] for i in ids))
    cl = np.array([i.split(':')[0] for i in ids]); sw = np.array([rec[i]['start_week'] for i in ids])
    flag = lambda k: np.array([bool(rec[i][k]) for i in ids]); in_main, in_gt, in_coh = flag('in_main'), flag('in_gt200'), flag('in_cohort')
    test = np.array([rec[i]['cohort_split'] == 'test' for i in ids]); overlap = in_main | in_gt; high = D > CAP
    L = {a: np.array([cell[i][a]['regret'] for i in ids], float) for a in ARMS}; hind = CU * np.maximum(D - CAP, 0.); R = {a: L[a] + hind for a in ARMS}
    # consistency against the archived rows (crossed arms retail_ps1 + components retail_gt200_ps1; dispersion stw_ps1)
    for key, ref in refs.items(): out['checks'][f'archived_{key}'] = chk(cell, ref, [i for i, m in zip(ids, in_main if key != 'v9_retail_gt200_ps1' else in_gt) if m])
    exp = EXPECTED[name]
    out['checks']['overlap_counts'] = dict(main=int(in_main.sum()), gt200=int(in_gt.sum()), expected_main=exp['overlap_main'], expected_gt200=exp['overlap_gt200'])
    sub = lambda m: ({a: v[m] for a, v in L.items()}, {a: v[m] for a, v in R.items()}, cl[m], [i for i, k in zip(ids, m) if k])
    def describe(m, level, reading_level=None, tail=False):
        Lm, Rm, clm, idm = sub(m)
        if len(idm) == 0 or len(set(clm)) < 2: return dict(n=int(len(idm)), note='fewer than two products; not estimated')
        S = float(Lm['none'].mean()); e = dict(n=int(len(idm)), products=int(len(set(clm))), S=S, S_realised=float(Rm['none'].mean()), target_gt200=int((D[m] > CAP).sum()), **crossed(Lm, S, clm, rng, level))
        if reading_level: e['family_%s' % str(reading_level).replace('.', '')] = family(Lm, S, clm, rng, reading_level)
        e.update(descriptives(Lm, Rm, S, clm, rng, idm, cell, tail=tail)); return e
    g = L['evsi_design_bma_act'] - L['evsi']  # raw decision gain (loss units; negative = the class decision is better)
    out['decision_gain_contribution'] = dict(new=float(g[~overlap].sum() / g.sum()), overlap=float(g[overlap].sum() / g.sum())) if abs(g.sum()) > 1e-12 else None
    if name == 'retail':
        prim = bases(L, D, cl, rng); Sc = prim['a']['S']
        out['primary'] = prim; out['primary_descriptives'] = descriptives(L, R, Sc, cl, rng, ids, cell, tail=True)
        out['high_target'] = dict(n=int(high.sum()), mean_decision_gain=float(g[high].mean()) if high.any() else None, reference_v9_mean_decision_gain=V9_GT200_MEAN_GAIN,
                                  share_of_summed_decision_gain=float(g[high].sum() / g.sum()) if abs(g.sum()) > 1e-12 else None,
                                  D1_without=dict(mean=prim['c']['D1']['mean'], interval=prim['c']['D1']['interval'], level=BONF, note='= basis (c)'))
        out['by_start_week'] = {}
        for w in sorted(set(sw.tolist())):
            m = sw == w; out['by_start_week'][str(w)] = dict(n=int(m.sum()), D1=contrast(g[m] / Sc, cl[m], DESC, rng) if len(set(cl[m])) >= 2 else dict(mean=float(g[m].mean() / Sc), interval=None, note='fewer than two products'))
        out['sets'] = dict(new=describe(~overlap, DESC), overlap=describe(overlap, DESC), cohort=describe(in_coh, DESC, BONF, tail=True), cohort_test=describe(in_coh & test, DESC, BONF))
    else:
        S = float(L['none'].mean())
        out['full'] = dict(n=len(ids), products=int(len(set(cl))), S=S, S_realised=float(R['none'].mean()), **crossed(L, S, cl, rng, DESC), **descriptives(L, R, S, cl, rng, ids, cell, tail=True))
        out['full']['sign_vs_v10'] = dict(reference=V10_STW, D1_same_sign=bool(np.sign(out['full']['D1']['mean']) == np.sign(V10_STW['D1'])), total_same_sign=bool(np.sign(out['full']['total']['mean']) == np.sign(V10_STW['total'])))
        out['sets'] = dict(new=describe(~overlap, DESC), overlap=describe(overlap, DESC), cohort=describe(in_coh, DESC))
    out['counts'] = dict(new=int((~overlap).sum()), overlap=int(overlap.sum()), cohort=int(in_coh.sum()), cohort_test=int((in_coh & test).sum()), target_gt200=int(high.sum()),
                         d0_zero=int(sum(rec[i]['d0'] == [0, 0] for i in ids)), truth_saturated=int(sum(bool(cell[i]['evsi'].get('truth_saturated')) for i in ids)))
    return out

def consistent(name, X, failures, header, smoke):
    """True when every exact check of the source passes (in smoke mode the population and count checks are restricted to the windows present)."""
    c = X['checks']; ok = all(v['windows_differing'] == 0 for k, v in c.items() if k.startswith('archived_')) and c['target_matches_processed'] == 0 and not failures
    if X.get('primary'): ok = ok and all(X['primary'][b]['identity_max_abs'] <= 1e-12 for b in 'abc')
    ok = ok and header['eligibility_code_sha256'] == CODE_SHA256 and header['cohort_export_sha256'] == EXPORT_SHA256
    if not smoke:
        e = EXPECTED[name]; o = c['overlap_counts']
        ok = ok and c['missing_windows'] == 0 and X['n'] == e['n'] and o['main'] == e['overlap_main'] and o['gt200'] == e['overlap_gt200'] and all(c[f'archived_{k}']['windows'] == v for k, v in (
            (('v7_retail_ps1', e['overlap_main']), ('v9_retail_gt200_ps1', e['overlap_gt200'])) if name == 'retail' else (('v10_stw_ps1', e['overlap_main']),)))
        ok = ok and X['counts']['cohort'] == e['cohort'] and X['counts']['cohort_test'] == e['cohort_test'] and X['counts']['new'] == e['new']
    return bool(ok)

def readings(Rt):
    """Readings: decision label and design descriptor on each basis (a), (b), (c); descriptive
    qualifiers never change a label. Validity is decided separately (`validate`)."""
    out = dict(bases={b: reading(Rt['primary'][b]) for b in 'abc'})
    labels = {b: out['bases'][b]['label'] for b in 'abc'}; out['bases_agree'] = len(set(labels.values())) == 1
    a = out['bases']['a']; out['headline'] = a['headline']; out['label'] = a['label']; out['sublabel'] = a['sublabel']; out['design'] = a['design']
    q = {}
    ws = Rt['by_start_week']; neg = sum(1 for v in ws.values() if v['D1']['mean'] < 0); neg_u = sum(1 for v in ws.values() if v['D1'].get('interval') and v['D1']['interval'][1] < 0)
    q['start_weeks'] = dict(D1_negative=neg, D1_upper_below_0=neg_u, of=len(ws), depends_on_calendar=bool(neg < 4))
    new = Rt['sets']['new']; nu = new.get('D1', {}).get('interval')
    q['new_windows'] = dict(D1=new.get('D1'), interval_includes_zero=bool(nu is not None and nu[0] <= 0 <= nu[1]))
    q['decision_gain_contribution'] = Rt.get('decision_gain_contribution')
    for k in ('cohort', 'cohort_test'):
        s = Rt['sets'][k]; f = s.get('family_09875')
        if f: c = dict(f, total=s['total'], interaction=s['interaction'], decision_first_share=s['decision_first_share']); q[k] = reading(c)
        else: q[k] = dict(label='R6', design=None, note=s.get('note'))
    out['qualifiers'] = q; return out

# ------------------------------------------------------------------------------------------- numerical sensitivity
NOMINAL_ARMS = ('evsi', 'bma_design_evsi_act'); CLASS_ARMS = ('evsi_design_bma_act', 'bma_evsi')

def log_posterior(log_prior_d0, loglik):
    """Posterior from log weights (log prior + D0 log-likelihood) and the log-likelihood of the realised outcome, normalised in log space."""
    lw = np.asarray(log_prior_d0, float) + np.asarray(loglik, float)
    if not np.isfinite(lw).any(): raise ValueError('undefined: zero likelihood at every grid state')
    return np.exp(lw - logsumexp(lw))

def stable_update_sensitivity(cell, recs, cfg_cond, prim, seed=SEED, dataset='retail_prelim'):
    """Sensitivity to the legacy realised-posterior update (design.py: zero likelihood sum -> pre-measurement posterior; class
    evidence floored at 1e-300). Flags every window/arm whose recorded design hits either branch, recomputes the terminal action there
    with a log-space update, and re-evaluates bases (a)-(c) with the same resample indices (`bases` with a fresh rng). No engine change."""
    cfg, cond = cfg_cond; ids = sorted(cell); rec = {r['instance_id']: r for r in recs}
    pos = {r['instance_id']: k for k, r in enumerate(real.load(dataset)['instances'])}
    L = {a: np.array([cell[i][a]['regret'] for i in ids], float) for a in ARMS}; L2 = {a: v.copy() for a, v in L.items()}
    flagged = {a: [] for a in NOMINAL_ARMS + CLASS_ARMS}; changed = {a: [] for a in flagged}
    for n, i in enumerate(ids):
        p = real.retail_problem(cfg, cond, pos[i], dataset=dataset); d0 = p['d0']; y = p['y']
        center = float(np.log(np.asarray(d0).mean() + 1.)); grid, _ = v5.inventory_grid(center=center, scale=cond.get('prior_scale', 1.))
        def loglik(b, j):
            ll = v5.count_logpmf(y[j], v5.inventory_rate(grid, v5.INVENTORY_DESIGNS[j], b.kappa), b.size)
            if not np.array_equal(np.exp(ll), b.density_at(j, y[j])): raise ValueError(f'{i}: grid reconstruction differs from the engine')
            return ll
        def legacy_bad(b, j):
            w, _ = b.posterior_d0(d0); s_ = float((w * b.density_at(j, y[j])).sum()); return s_ == 0 or 0 < s_ < 1e-300
        best = float(p['truth_loss'].min())
        for a in flagged:
            j = cell[i][a]['design_index']
            if a in NOMINAL_ARMS:
                if not legacy_bad(p['belief'], j): continue
                b = p['belief']; post = log_posterior(np.log(np.maximum(b.prior, 1e-300)) + b.d0_loglik(d0), loglik(b, j)); act = int(np.argmin(post @ b.loss))
            else:
                if not any(legacy_bad(m, j) for m in p['robust']): continue
                lps = [np.log(np.maximum(m.prior, 1e-300)) + m.d0_loglik(d0) + loglik(m, j) for m in p['robust']]
                lom = np.array([logsumexp(lp) if np.isfinite(lp).any() else -np.inf for lp in lps])
                if not np.isfinite(lom).any(): raise ValueError(f'undefined: every class member has zero likelihood ({i}, {a})')
                keep = [k for k in range(len(lps)) if np.isfinite(lom[k])]; wts = np.exp(lom[keep] - logsumexp(lom[keep]))
                act = v5.bma_action([np.exp(lps[k] - lom[k]) for k in keep], wts, [p['robust'][k].loss for k in keep])
            flagged[a].append(i)
            if act != cell[i][a]['action']: changed[a].append(i); L2[a][n] = float(p['truth_loss'][act] - best)
    D = np.array([rec[i]['target'] for i in ids], float); cl = np.array([i.split(':')[0] for i in ids])
    out = dict(flagged_windows_by_arm={a: len(v) for a, v in flagged.items()}, flagged_windows=len(set().union(*flagged.values())),
               actions_changed_by_arm={a: len(v) for a, v in changed.items()}, changed_windows=sorted(set().union(*changed.values())))
    d0, d1 = diffs(L), diffs(L2); out['raw_summed_contrast_change'] = {k: float(d1[k].sum() - d0[k].sum()) for k in d0}
    if not any(changed.values()):
        out.update(bases={b: dict(identical_to_primary=True) for b in 'abc'}, reading_changed=False); return out
    sens = bases(L2, D, cl, np.random.default_rng(seed)); out['bases'] = {}; changed_reading = False
    for b in 'abc':
        r0, r1 = reading(prim[b]), reading(sens[b])
        out['bases'][b] = dict({k: dict(mean=sens[b][k]['mean'], interval=sens[b][k]['interval']) for k in ESTIMANDS[:5]}, label=r1['label'], sublabel=r1['sublabel'], design=r1['design'],
                               delta_vs_primary={k: sens[b][k]['mean'] - prim[b][k]['mean'] for k in ESTIMANDS[:5]})
        changed_reading |= (r0['label'], r0['sublabel'], (r0['design'] or {}).get('kind')) != (r1['label'], r1['sublabel'], (r1['design'] or {}).get('kind'))
    out['primary_a'] = out['bases']['a']; out['reading_changed'] = bool(changed_reading); return out

# ------------------------------------------------------------------------------------------- inputs
INPUTS = {name: f'data/processed/{name}_prelim_instances.json' for name in ('retail', 'stw')}
INPUT_SHA256 = {'retail': '6e7e4a6c37d22a057b2093510fdfffeabda16914bb5702d78a1c6b12b6da0ac7', 'stw': '13e761db920613f46a424aec3365ec5decc6db01e23164c633add835b775fefe'}

def read_inputs(data_dir):
    """Read each processed input once and require SHA-256(bytes read) == INPUT_SHA256; the analysis decodes these same bytes."""
    docs, prov = {}, {}
    for name, rel in INPUTS.items():
        raw = (Path(data_dir) / Path(rel).name).read_bytes(); got = hashlib.sha256(raw).hexdigest()
        if got != INPUT_SHA256[name]: raise ValueError(f'{rel}: SHA-256 {got} differs from the file the run used ({INPUT_SHA256[name]})')
        docs[name] = json.loads(raw); prov[name] = dict(sha256=got, read_as=rel)
    return docs, prov

def job_hashes(home):
    """{job: {attempt, rows_sha256}} of the last attempt of every job (job order); no other check."""
    return {job: dict(attempt=os.path.basename(a), rows_sha256=hashlib.sha256(open(os.path.join(a, 'rows.json'), 'rb').read()).hexdigest())
            for job, a in run_rows.last_attempts(home).items()}

def check_expected_rows(homes, expect):
    """Rows hashes of the run home and the three reference homes, in job order, equal those recorded in the shipped provenance."""
    prov = json.loads(Path(expect).read_text())['provenance']
    recorded = dict(prelim_crossed=prov['attempts'], **prov['references'])
    for key, home in homes.items():
        got = [v['rows_sha256'] for v in job_hashes(home).values()]; want = [v['rows_sha256'] for v in recorded[key].values()]
        if got != want: raise ValueError(f'{home}: rows.json hashes differ from the provenance of {expect} ({key})')

def analyse(home, v7, v9, v10, data_dir, smoke=False, seed=SEED, inputs=None):
    rng = np.random.default_rng(seed)
    if inputs is None: inputs, _ = read_inputs(data_dir)
    for name, doc in inputs.items(): real._CACHE[f'{name}_prelim'] = copy.deepcopy(doc)  # stable_update_sensitivity sees the checked bytes
    rows = A7.load(home); attempts = job_hashes(home)
    fails = A9.failures(rows)
    res = dict(failures=dict(fails), rng_seed=seed, resamples=B, smoke_subset=bool(smoke))
    r7, r9, r10 = A7.load(v7), A7.load(v9), A7.load(v10); ref_att = dict(v7=job_hashes(v7), v9=job_hashes(v9), v10=job_hashes(v10))
    refs = dict(retail=dict(v7_retail_ps1=index_rows(r7, 'retail', 'retail_ps1'), v9_retail_gt200_ps1=index_rows(r9, 'retail_gt200', 'retail_gt200_ps1')), stw=dict(v10_stw_ps1=index_rows(r10, 'stw', 'stw_ps1')))
    del r7, r9, r10
    cfg = json.loads((PKG / 'configs/prelim_crossed.json').read_text()); headers = {}; cells = {}; recs_by = {}
    for name in ('retail', 'stw'):
        doc = inputs[name]; headers[name] = {k: v for k, v in doc.items() if k != 'instances'}
        cell = index_rows(rows, f'{name}_prelim', f'{name}_prelim_ps1'); recs = doc['instances']
        if smoke: recs = [r for r in recs if r['instance_id'] in cell]
        res[name] = source(name, cell, recs, refs[name], rng, smoke); cells[name] = cell; recs_by[name] = recs
        res[name]['checks']['header'] = dict(eligibility_code_sha256=headers[name]['eligibility_code_sha256'], cohort_export_sha256=headers[name]['cohort_export_sha256'])
        res[name]['consistent'] = consistent(name, res[name], {k: v for k, v in fails.items()}, headers[name], smoke)
    res['readings'] = readings(res['retail'])
    res['retail']['numerical_sensitivity'] = stable_update_sensitivity(cells['retail'], recs_by['retail'], (cfg, cfg['conditions']['retail_prelim'][0]), res['retail']['primary'], seed)
    res['_attempts'] = attempts; res['_reference_attempts'] = ref_att
    return res

# ------------------------------------------------------------------------------------------- validity (separate from the readings)
def _finite(x): return x is None or (isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x))

def validate(res):
    """(status, reasons): INVALID on failures, a failed consistency check, missing jobs/windows/sets, a non-finite published estimate
    or limit, S <= 0 or an identity error above 1e-12. Undefined descriptive values must be None (with a reason), never NaN."""
    reasons = []; smoke = bool(res.get('smoke_subset'))
    if res.get('failures'): reasons.append('evaluation failures: %s' % dict(res['failures']))
    for k in ('retail', 'stw'):
        X = res.get(k)
        if X is None: reasons.append(f'{k}: missing'); continue
        if X.get('consistent') is not True: reasons.append(f'{k}: consistency check failed')
        if X['checks'].get('missing_windows') and not smoke: reasons.append(f'{k}: {X["checks"]["missing_windows"]} windows without rows')
    def crossed_entry(where, c):
        if 'note' in c and 'D1' not in c:
            if not smoke: reasons.append(f'{where}: not estimated ({c["note"]})')
            return
        for e in ESTIMANDS:
            v = c.get(e)
            if v is None or not _finite(v.get('mean')) or v.get('mean') is None or not v.get('interval') or not all(_finite(x) and x is not None for x in v['interval']): reasons.append(f'{where}.{e}: missing or non-finite')
        sh = c.get('decision_first_share') or {}
        if not _finite(sh.get('point')) or (sh.get('interval') is not None and not all(_finite(x) and x is not None for x in sh['interval'])): reasons.append(f'{where}.decision_first_share: non-finite')
        if not (_finite(c.get('S')) and c.get('S') is not None and c['S'] > 0): reasons.append(f'{where}: S <= 0 or non-finite')
        if not (_finite(c.get('identity_max_abs')) and c.get('identity_max_abs') is not None and c['identity_max_abs'] <= 1e-12): reasons.append(f'{where}: identity error above 1e-12')
    R = res.get('retail') or {}; W = res.get('stw') or {}
    for b in 'abc':
        if (R.get('primary') or {}).get(b) is None: reasons.append(f'retail.primary.{b}: missing')
        else: crossed_entry(f'retail.primary.{b}', R['primary'][b])
    for k, c in (R.get('sets') or {}).items(): crossed_entry(f'retail.sets.{k}', c)
    for k, c in (W.get('sets') or {}).items(): crossed_entry(f'stw.sets.{k}', c)
    if W.get('full') is None: reasons.append('stw.full: missing')
    else: crossed_entry('stw.full', W['full'])
    for w, e in (R.get('by_start_week') or {}).items():
        d = e['D1']
        if not _finite(d.get('mean')) or d.get('mean') is None or (d.get('interval') is not None and not all(_finite(x) and x is not None for x in d['interval'])): reasons.append(f'retail.by_start_week.{w}: non-finite')
    H = R.get('high_target') or {}
    for k in ('mean_decision_gain', 'share_of_summed_decision_gain'):
        if not _finite(H.get(k)): reasons.append(f'retail.high_target.{k}: non-finite')
    return ('PASS' if not reasons else 'INVALID'), reasons

def structure(res):
    """Console summary for smoke runs: counts and checks only, no estimate and no reading."""
    out = dict(failures=res['failures'], smoke_subset=res['smoke_subset'], validation_status=res.get('validation_status'), validation_reasons=res.get('validation_reasons'))
    for k in ('retail', 'stw'):
        X = res[k]; out[k] = dict(n=X['n'], consistent=X['consistent'], counts=X['counts'], checks={c: (v['windows'], v['windows_differing']) if isinstance(v, dict) and 'windows_differing' in v else v for c, v in X['checks'].items()},
                                  sets={s: v.get('n') for s, v in X['sets'].items()}, keys=sorted(X))
    ns = res['retail']['numerical_sensitivity']; out['numerical_sensitivity_counts'] = dict(flagged=ns['flagged_windows_by_arm'], changed=ns['actions_changed_by_arm'])
    out['reading_keys'] = sorted(res['readings']); return out

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('home', help='run home of configs/prelim_crossed.json'); ap.add_argument('--out', required=True)
    ap.add_argument('--crossed-arms', required=True, help='run home of the crossed-arm analysis (reference rows)'); ap.add_argument('--components', required=True, help='run home of the component analysis (reference rows)')
    ap.add_argument('--dispersion', required=True, help='run home of the dispersion analysis (reference rows)')
    ap.add_argument('--expect', help='results/prelim_crossed.json: require the rows hashes recorded in its provenance before reading any row')
    ap.add_argument('--data', default=str(PKG / 'data/processed')); ap.add_argument('--smoke-subset', action='store_true', help='structure check on a subset of windows; output is marked and is not a result')
    a = ap.parse_args(argv); out = Path(a.out)
    try:
        inputs, input_prov = read_inputs(a.data)
        if a.expect: check_expected_rows(dict(prelim_crossed=a.home, v7=a.crossed_arms, v9=a.components, v10=a.dispersion), a.expect)
    except (ValueError, OSError, json.JSONDecodeError, KeyError, run_rows.RunInputError) as e:
        print('REFUSED before reading any row: %s' % e, file=sys.stderr); sys.exit(2)
    try: res = analyse(a.home, a.crossed_arms, a.components, a.dispersion, a.data, smoke=a.smoke_subset, inputs=inputs)
    except ValueError as e:
        print('INVALID input: %s' % e, file=sys.stderr); sys.exit(2)
    res['provenance'] = dict(inputs=input_prov, attempts=res['_attempts'], references=res['_reference_attempts']) if not a.smoke_subset else dict(note='smoke structure check')
    res.pop('_attempts', None); res.pop('_reference_attempts', None)
    status, reasons = validate(res); res['validation_status'] = status; res['validation_reasons'] = reasons; res['publishable'] = bool(status == 'PASS' and not a.smoke_subset)
    if status != 'PASS':
        bad = dict(validation_status='INVALID', validation_reasons=reasons, smoke_subset=res['smoke_subset'], failures=res['failures'],
                   checks={k: res[k]['checks'] for k in ('retail', 'stw') if k in res}, consistent={k: res[k].get('consistent') for k in ('retail', 'stw') if k in res})
        with open(str(out) + '.INVALID.json', 'w') as fh: json.dump(bad, fh, indent=1, default=str)
        print(json.dumps(dict(validation_status='INVALID', reasons=reasons), indent=1), file=sys.stderr); sys.exit(2)
    with open(out, 'x') as fh: json.dump(res, fh, indent=1, allow_nan=False)
    if a.smoke_subset: print(json.dumps(structure(res), indent=1))
    else: print(json.dumps(dict(validation_status=status, failures=res['failures'], consistent={k: res[k]['consistent'] for k in ('retail', 'stw')}, readings={k: res['readings'][k] for k in ('label', 'sublabel', 'bases_agree', 'headline', 'design')},
                                bases={b: res['readings']['bases'][b]['label'] for b in 'abc'}, numerical_sensitivity_reading_changed=res['retail']['numerical_sensitivity']['reading_changed']), indent=1))

if __name__ == '__main__':
    main()
