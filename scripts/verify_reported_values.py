"""Recompute the synthetic-comparison values (Table S16), check the cross-file consistency of results/ and the Table S15 values.

Usage: python scripts/verify_reported_values.py [--results results] [--synthetic-rows RUN_HOME]

(1) From the per-instance regrets in results/synthetic_comparison_test_regrets.jsonl.gz (or, with --synthetic-rows, from a
run home of configs/synthetic_comparison_test.json) the script recomputes the per-condition mean regrets and harm fractions
(Table S16), the four primary contrasts with the development scale and comparator and their 98.75% bootstrap
intervals (Table S16) and the interaction estimand, and compares every value with results/synthetic_comparison_summary.json.
The bootstrap depends on the row order, which the extract preserves.
(2) It checks that the values the paper reports from two result files agree (interval levels of Tables S5 and S7, which
Tables S32 and S35 repeat; the Poisson and best-fixed-size rows of Table S9 and Table S24 of the Supplementary Material in
dispersion_analysis.json and estimated_dispersion.json).
(3) Table S15 (results/prelim_crossed.json): it re-applies the reading rules and the validity check of
analysis/analyze_prelim_crossed.py to the stored estimates and compares the labels, design descriptors and qualifiers with the
stored readings; checks the identities D1 + G1 = total = G2 + D2, the decision-first share D1/total, basis (b) as basis (a)
rescaled by S_c/S_r, the population counts, the exact-match checks against the archived rows and the SHA-256 of the processed
inputs; and compares the values quoted in the text (rounded as printed) with the file. The estimates themselves are recomputed
from the per-instance rows by analysis/analyze_prelim_crossed.py (README).
Exit status 1 if any value differs. Needs numpy (and, for (3), scipy and the package modules); about ten seconds.
"""
import argparse
import gzip
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
METHODS = ['none', 'random', 'full_eig', 'targeted_eig', 'evsi', 'robust_eig', 'robust_evsi', 'true_model_bayes']
# Table S16 conditions in table order
CONDITIONS = {'inventory': ['inv_k0.25_pois_c4', 'inv_k0_pois_c4', 'inv_k0.5_pois_c4', 'inv_k0_nb20_c4', 'inv_k0_nb5_c4', 'inv_k0.25_pois_c1', 'inv_k0.25_pois_c9'],
              'maintenance': ['m_k0.15_s0.1', 'm_k0_s0.1', 'm_k0.3_s0.1', 'm_k0.15_s0.03', 'm_k0.15_s0.3', 'm_k0_sens0.5', 'm_k0_sens2', 'm_k0_prior_tilt']}


def load(results, rows_home):
    """Per-condition lists of {method: regret} in archived row order, the development-scale values (header key of the extract) and the job count."""
    cells = defaultdict(list)
    if rows_home is not None:
        sys.path.insert(0, str(PKG / 'scripts'))
        import extract_synthetic_comparison as X
        dev, njobs, by = X.collect(rows_home)
        for (task, cond, inst), m in by.items(): cells[(task, cond)].append(m)
        return cells, dev, njobs
    with gzip.open(Path(results) / 'synthetic_comparison_test_regrets.jsonl.gz', 'rt') as stream:
        head = json.loads(stream.readline())
        for line in stream:
            task, cond, inst, m = json.loads(line); cells[(task, cond)].append(m)
    return cells, head['locked'], head['jobs']


def boot_mean(v, level, rng, B=10000):
    v = np.asarray(v); idx = rng.integers(len(v), size=(B, len(v))); mm = v[idx].mean(1); a = (1 - level) / 2
    return [float(np.quantile(mm, a)), float(np.quantile(mm, 1 - a))]


def synthetic_summary(cells, dev, njobs):
    rng = np.random.default_rng(710071)
    out = dict(jobs=njobs, rows_instances={f'{t}/{c}': len(ms) for (t, c), ms in cells.items()}, cells={})
    for task, conds in CONDITIONS.items():
        for cond in conds:
            ms = cells.get((task, cond))
            if not ms: continue
            means = {m: float(np.mean([x[m] for x in ms])) for m in METHODS}; S = means['none']
            harm = float(np.mean([x['evsi'] > x['none'] + .01 * S for x in ms])) if S > 1e-6 else float('nan')
            out['cells'][f'{task}/{cond}'] = dict(n=len(ms), mean_regret=means, harm_fraction=harm)
    prim = {}
    for task, cond in (('inventory', 'inv_k0.25_pois_c4'), ('maintenance', 'm_k0.15_s0.1')):
        ms = cells[(task, cond)]; L = dev[task]; S = L['scale_S']
        for comp in ('full_eig', L['strong_comparator']):
            dd = np.array([(m['evsi'] - m[comp]) / S for m in ms]); iv = boot_mean(dd, .9875, rng)
            prim[f'{task}/{comp}'] = dict(mean=float(dd.mean()), interval=iv, met=bool(dd.mean() <= -.05 and iv[1] < 0), S=S, n=len(ms))
    # Interaction estimand: the misspecified belief's EIG-EVSI gap minus the correct belief's gap on the same instance, units of S.
    inter = {}; S_inv = dev['inventory']['scale_S']
    for cond in ('inv_k0.25_pois_c4', 'inv_k0.5_pois_c4'):
        g = np.array([(m['full_eig'] - m['evsi']) / S_inv - (m['full_eig_correct'] - m['true_model_bayes']) / S_inv for m in cells[('inventory', cond)]])
        inter[cond] = dict(mean=float(g.mean()), ci95=boot_mean(g, .95, rng), n=len(g))
    out.update(primary=prim, interaction_same_truth=inter, locked=dev)
    return out


def r(x, d): return round(x, d) + 0.0


def consistency(J):
    """(name, ok) pairs for values reported from two result files."""
    checks = []
    r7 = {x['condition']: x for x in J('crossed_arms.json')['real']}; rt, tb = r7['retail_ps1'], r7['turbofan_pc0']; X = J('component_analysis.json')['F3']['cross']
    for k in ('D1', 'G1', 'G2', 'D2', 'total'):
        checks.append((f'Table S5 {k}: 98.75% (retail, restored windows), 95% (turbofan)', rt[k]['level'] == X[k]['level'] == .9875 and tb[k]['level'] == .95))
    W = J('dispersion_analysis.json')['stw']
    for name, e in (('total', W['total']), ('H16', W['H16_A1_dispersed_nominal']), ('H17', W['H17_A2_class_beyond_dispersed_nominal']),
                    ('H19', W['H19_T_curvature_only_class']), ('H18', W['H18_T_dispersion_only_class']), ('EVSI - none', W['evsi_minus_none']),
                    ('D1', W['cross']['D1']), ('G1', W['cross']['G1']), ('G2', W['cross']['G2'])):
        checks.append((f'Table S7 second source {name}: interval level', abs(e['level'] - (.9875 if 'criterion_met' in e else .95)) < 1e-12))
    D = J('dispersion_analysis.json'); E = J('estimated_dispersion.json'); R, R11, W11 = D['retail'], E['retail'], E['stw']
    checks.append(('Table S9 Poisson row, retail mean loss', r(R11['estimators']['W']['loss']['evsi_poisson']['mean'], 1) == r(R['evsi_poisson']['mean'], 1)))
    checks.append(('Table S9 Poisson row, second-source mean loss', r(W11['estimators']['W']['loss']['evsi_poisson']['mean'], 2) == r(W['loss']['evsi']['mean'], 2)))
    for src, X11, A, loss, d in (('retail', R11, R['A1_by_size'], lambda s: R['evsi_loss_by_size'][s], 1),
                                 ('second source', W11, W['A1_by_size'], lambda s: W['conditions']['stw_nb' + s]['loss']['evsi'], 2)):
        e = X11['estimators']['W']; best = str(e['best_fixed'])
        checks.append((f'Table S9 best fixed size NB {best}, {src} A1', r(e['A1_95']['mean'] - e['minus_best_fixed']['mean'], 3) == r(A[best]['mean'], 3)))
        checks.append((f'Table S9 best fixed size NB {best}, {src} mean loss', r(e['loss']['best_fixed']['mean'], d) == r(loss(best)['mean'], d)))
    return checks


def prelim_crossed(J, results):
    """(name, ok, detail) triples for Table S15 (results/prelim_crossed.json)."""
    import hashlib
    sys.path.insert(0, str(PKG / 'analysis'))
    import analyze_prelim_crossed as V
    res = J('prelim_crossed.json'); R, W = res['retail'], res['stw']; P = R['primary']; out = []
    status, reasons = V.validate(res)
    out.append(('Table S15 validity (re-checked)', status == 'PASS' == res['validation_status'] and not reasons and res['publishable'] is True and res['smoke_subset'] is False and not res['failures'], ''))
    mine = V.readings(R)
    out.append(('Table S15 readings (labels, design descriptors, qualifiers) re-derived from the stored estimates', json.dumps(mine, sort_keys=True) == json.dumps(res['readings'], sort_keys=True),
                f": bases {[mine['bases'][b]['label'] + (mine['bases'][b]['sublabel'] or '')[2:] for b in 'abc']}, design {mine['design']['kind']}"))
    ident = all(abs(P[b]['D1']['mean'] + P[b]['G1']['mean'] - P[b]['total']['mean']) <= 1e-12 and abs(P[b]['G2']['mean'] + P[b]['D2']['mean'] - P[b]['total']['mean']) <= 1e-12 for b in 'abc')
    out.append(('Table S15 identities D1 + G1 = total = G2 + D2 (bases a, b, c)', ident, ''))
    share = all(abs(P[b]['decision_first_share']['point'] - P[b]['D1']['mean'] / P[b]['total']['mean']) <= 1e-12 for b in 'abc')
    out.append(('Table S15 decision-first share = D1/total (bases a, b, c)', share, f": {P['a']['decision_first_share']['point']:.3f}"))
    f = P['a']['S'] / P['b']['S']
    resc = all(abs(P['b'][k]['mean'] - f * P['a'][k]['mean']) <= 1e-12 and all(abs(x - f * y) <= 1e-12 for x, y in zip(P['b'][k]['interval'], P['a'][k]['interval'])) for k in V.ESTIMANDS)
    out.append(('Table S15 basis (b) = basis (a) rescaled by S_c/S_r', resc, f": S_c = {P['a']['S']:.2f}, S_r = {P['b']['S']:.2f}"))
    e, w = V.EXPECTED['retail'], V.EXPECTED['stw']; c = R['counts']; chk = R['checks']; cw = W['checks']
    counts = (R['n'] == P['a']['n'] == e['n'] and P['a']['products'] == 3027 and c['new'] == e['new'] and c['overlap'] == e['overlap_main'] + e['overlap_gt200'] and c['cohort'] == e['cohort']
              and c['cohort_test'] == e['cohort_test'] and W['n'] == w['n'] and W['counts']['new'] == w['new'] and chk['missing_windows'] == 0 == cw['missing_windows'])
    out.append(('Table S15 population counts (8,296 retail windows, 3,834 new, cohort 1,242, test 352; 1,617 second source)', counts, ''))
    arch = (chk['archived_v7_retail_ps1']['windows'] == e['overlap_main'] and chk['archived_v9_retail_gt200_ps1']['windows'] == e['overlap_gt200'] and cw['archived_v10_stw_ps1']['windows'] == w['overlap_main']
            and all(x['windows_differing'] == 0 for x in (chk['archived_v7_retail_ps1'], chk['archived_v9_retail_gt200_ps1'], cw['archived_v10_stw_ps1'])) and R['consistent'] is True is W['consistent'])
    out.append(('Table S15 overlap windows equal to the archived rows (4,413 + 49 retail, 1,548 second source)', arch, ''))
    shas = {k: hashlib.sha256((PKG / v).read_bytes()).hexdigest() for k, v in V.INPUTS.items()}
    out.append(('Table S15 processed inputs: SHA-256 equal to the files the run used', shas == V.INPUT_SHA256 == {k: v['sha256'] for k, v in res['provenance']['inputs'].items()}, ''))
    pct = lambda x: round(100 * x, 1) + 0.0
    a = P['a']; ws = R['by_start_week']
    quoted = [('D1, basis (a), % of S_c', pct(a['D1']['mean']), -5.7), ('D1 98.75% lower limit, basis (a)', pct(a['D1']['interval'][0]), -7.3), ('D1 98.75% upper limit, basis (a)', pct(a['D1']['interval'][1]), -4.0),
              ('decision-first share, basis (a)', round(a['decision_first_share']['point'], 2), 0.65), ('D1, basis (b), % of S_r', pct(P['b']['D1']['mean']), -3.8), ('D1, basis (c), % of S', pct(P['c']['D1']['mean']), -4.3),
              ('G1, basis (a)', pct(a['G1']['mean']), -3.0), ('G2, basis (a)', pct(a['G2']['mean']), -0.2), ('start weeks with D1 < 0', sum(v['D1']['mean'] < 0 for v in ws.values()), 6),
              ('second source D1, % of S', pct(W['full']['D1']['mean']), 28.0)]
    for name, got, want in quoted: out.append((f'Table S15 / text: {name}', got == want, f': {got}'))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default=str(PKG / 'results'))
    ap.add_argument('--synthetic-rows', help='run home of configs/synthetic_comparison_test.json (per-instance row archive) instead of the extract')
    a = ap.parse_args()
    J = lambda name: json.loads((Path(a.results) / name).read_text())
    failures = 0
    def report(name, ok, detail=''):
        nonlocal failures
        failures += not ok; print(f"{'OK  ' if ok else 'DIFF'} {name}{detail}")
    mine = synthetic_summary(*load(a.results, os.path.abspath(a.synthetic_rows) if a.synthetic_rows else None))
    ref = J('synthetic_comparison_summary.json')
    for k in ('jobs', 'rows_instances', 'locked'): report(f'synthetic_comparison_summary.json {k}', mine[k] == ref[k])
    for part in ('cells', 'primary', 'interaction_same_truth'):
        for key in sorted(set(mine[part]) | set(ref[part])):
            m, e = mine[part].get(key), ref[part].get(key)
            ok = json.dumps(m, sort_keys=True) == json.dumps(e, sort_keys=True)
            detail = ''
            if part != 'cells' and m is not None:
                iv = m.get('interval', m.get('ci95')); detail = f": {m['mean']:.3f} [{iv[0]:.3f}, {iv[1]:.3f}]" + (f", {'met' if m['met'] else 'not met'}" if 'met' in m else '')
            report(f'synthetic_comparison_summary.json {part}/{key}', ok, detail)
    for name, ok in consistency(J): report(name, ok)
    for name, ok, detail in prelim_crossed(J, a.results): report(name, ok, detail)
    print('PASS' if not failures else f'FAIL: {failures} value(s) differ')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
