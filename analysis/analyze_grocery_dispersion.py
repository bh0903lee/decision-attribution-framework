"""Grocery source: dispersion of the nominal belief, component classes, estimated dispersion and per-arm summaries.

Descriptive analysis (Supplementary Material, Section C.1, Tables S20 and S21). Units of S = mean 'none' loss of
grocery_ps1. Reads the rows of configs/grocery.json (grocery_ps1, grocery_nb10) and of configs/grocery_dispersion.json
(grocery_nb{2,5,20,50}, grocery_curv, grocery_disp); conventions and bootstrap in three_sources.py (95% intervals;
98.75% added for the contrasts that carry a reading: 'meets' = mean <= -0.05 and upper 98.75% limit < 0, 'harm' = mean
>= 0.05 and lower 98.75% limit > 0, otherwise 'neither').

  crossed_effects        total, D1, G1, G2, D2, A1, A2 of analyze_grocery.py on the common resample matrix; their means must
                         equal results/grocery.json (check)
  a_nb_nominal           NB(r) nominal beliefs, r in {2, 5, 10, 20, 50}: 'none' and EVSI losses, A1(r) = (evsi_NB(r) - evsi_P)/S
  b_component_classes    curvature-only and dispersion-only class: T = (bma_evsi of the class - evsi_P)/S, difference from the
                         full class, crossed contrasts within the condition
  c_estimated_dispersion window estimator ('diff_window') and, secondary, window-plus-history estimator ('diff_history') of
                         real.estimated_size. The loss of the estimated rule in a window is the loss of the fixed-size
                         condition named by the estimate (Poisson -> grocery_ps1), the identity that
                         analyze_estimated_dispersion.py verifies on the other two sources; no separate run.
  d_arms                 mean, median and worst-decile loss per arm; chosen measurement weeks; fixed-time arms; paired shares
  e_variance_to_mean_weeks0_14  per-window variance-to-mean ratio of weeks 0..14 (sample variance over the mean)

Consistency checks (the script stops if one fails): the arms 'none' and 'fixed_0..8' of grocery_curv and grocery_disp
equal those of grocery_ps1 and the class arm 'bma_evsi' of grocery_nb* equals that of grocery_ps1 in every window; S and
the seven effect means equal results/grocery.json. The 'evsi' arm of the two component conditions can differ from
grocery_ps1 in windows whose value of measurement is numerically zero, because the outcome grid depends on the class
members (README, Determinism); such windows are counted, not listed, and T uses the grocery_ps1 rows, as
analyze_components.py does on retail.

Usage: python analysis/analyze_grocery_dispersion.py --grocery RUN_HOME --grocery-dispersion RUN_HOME --out FILE.json
           [--effects results/grocery.json]
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import three_sources as C
from acquisition_study import real

SIZES = (2, 5, 10, 20, 50); LV = (.95, .9875)
lab = lambda s: 'Poisson' if s is None else str(s)


def reading(e):
    m, iv = e['mean'], e['interval98_75']
    return 'meets' if (m <= -.05 and iv[1] < 0) else 'harm' if (m >= .05 and iv[0] > 0) else 'neither'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); names = C.add_arguments(ap, ('grocery', 'grocery_dispersion'))
    ap.add_argument('--effects', default=str(C.ROOT / 'results/grocery.json'), help='output of analyze_grocery.py (consistency check)')
    ap.add_argument('--out', required=True); a = ap.parse_args(); C.configure(a, names)
    data, recs, ids, weeks = C.load_data('grocery'); boot = C.Boot(ids); n = len(ids)
    cells = {None: C.cell('grocery', None), **{s: C.cell('grocery', s) for s in SIZES}}
    curv = C.cell('grocery', condition='grocery_curv', home='grocery_dispersion'); disp = C.cell('grocery', condition='grocery_disp', home='grocery_dispersion')
    P = cells[None]; L = lambda c, m: C.arr(c, ids, m); J = lambda c, m: C.arr(c, ids, m, 'design_index')
    none = L(P, 'none'); S = float(none.mean()); evsi = L(P, 'evsi'); bma = L(P, 'bma_evsi'); eb = L(P, 'evsi_design_bma_act'); be = L(P, 'bma_design_evsi_act')
    target = weeks[:, 15]
    assert np.allclose(none, C.realised_loss(C.arr(P, ids, 'none', 'action'), target)) and target.max() <= 200
    def con(d, levels=LV):
        e = boot.contrast(np.asarray(d, float) / S, levels)
        if .9875 in levels: e['reading'] = reading(e)
        return e
    out = dict(description='Grocery source: dispersion sizes, component classes, estimated dispersion and per-arm summaries; units of S',
               n=n, clusters=int(len(boot.cids)), S=S, bootstrap=dict(seed=C.BOOT_SEED, resamples=C.B, levels=LV))

    # ---- consistency checks (stop on failure)
    prim = ['none', 'evsi'] + [f'fixed_{j}' for j in range(9)]
    def differ(c, ref, arms): return {m: int(np.sum((np.abs(L(c, m) - L(ref, m)) > 1e-9) | (C.arr(c, ids, m, 'action') != C.arr(ref, ids, m, 'action')))) for m in arms}
    chk = dict(curv_primary_arms_vs_ps1=differ(curv, P, prim), disp_primary_arms_vs_ps1=differ(disp, P, prim),
               class_arm_bma_evsi_vs_ps1={f'nb{s}': differ(cells[s], P, ['bma_evsi'])['bma_evsi'] for s in SIZES})
    first = json.loads(Path(a.effects).read_text())
    eff = dict(total=bma - evsi, D1=eb - evsi, G1=bma - eb, G2=be - evsi, D2=bma - be, A1=L(cells[10], 'evsi') - evsi, A2=bma - L(cells[10], 'evsi'))
    chk['effect_means_max_abs_diff_from_grocery_json'] = float(max(abs(float((v / S).mean()) - first['effects'][k]['mean']) for k, v in eff.items()))
    chk['S_equals_grocery_json'] = bool(abs(S - first['S']) < 1e-12)
    strict = [v for k in ('curv_primary_arms_vs_ps1', 'disp_primary_arms_vs_ps1') for m, v in chk[k].items() if m != 'evsi'] + list(chk['class_arm_bma_evsi_vs_ps1'].values())
    def evsi_ties(c):
        """Windows whose 'evsi' row differs from grocery_ps1 (design or action): counts and the size of the believed value of measurement."""
        bad = [i for i in ids if c[i]['evsi']['design_index'] != P[i]['evsi']['design_index'] or c[i]['evsi']['action'] != P[i]['evsi']['action']]
        value = [max(P[i]['evsi']['no_assay_belief_risk'] - P[i]['evsi']['score'], c[i]['evsi']['no_assay_belief_risk'] - c[i]['evsi']['score']) for i in bad]
        return dict(windows=len(bad), windows_with_different_loss=int(sum(abs(c[i]['evsi']['regret'] - P[i]['evsi']['regret']) > 1e-9 for i in bad)),
                    max_believed_value_of_measurement=float(max(value)) if bad else None,
                    min_no_measurement_belief_risk=float(min(P[i]['evsi']['no_assay_belief_risk'] for i in bad)) if bad else None)
    chk['evsi_arm_differences'] = dict(curv=evsi_ties(curv), disp=evsi_ties(disp))
    chk['evsi_mean_over_S_in_condition'] = dict(ps1=float(evsi.mean() / S), curv=float(L(curv, 'evsi').mean() / S), disp=float(L(disp, 'evsi').mean() / S))
    chk['passed'] = bool(all(v == 0 for v in strict) and chk['effect_means_max_abs_diff_from_grocery_json'] < 1e-12 and chk['S_equals_grocery_json'])
    out['checks'] = chk
    if not chk['passed']: raise SystemExit(f'consistency checks failed: {json.dumps(chk)}')

    # ---- crossed and dispersed-nominal effects on the common matrix
    out['crossed_effects'] = {k: con(v) for k, v in eff.items()}

    # ---- a. NB(r) nominal beliefs
    E = {s: L(cells[s], 'evsi') for s in cells}; N0 = {s: L(cells[s], 'none') for s in cells}
    out['a_nb_nominal'] = {lab(s): dict(none=C.summary(N0[s], S, boot), evsi=C.summary(E[s], S, boot),
                                        A1_evsi_minus_poisson_evsi=con(E[s] - evsi) if s else None, none_minus_poisson_none=con(N0[s] - none) if s else None,
                                        evsi_minus_own_none=con(E[s] - N0[s], (.95,)), A2_bma_evsi_minus_evsi=con(bma - E[s]),
                                        design_choice=dict(sorted(Counter(int(j) for j in J(cells[s], 'evsi')).items())))
                           for s in (None,) + SIZES}
    # ---- b. component classes
    bc, bd = L(curv, 'bma_evsi'), L(disp, 'bma_evsi')
    out['b_component_classes'] = dict(
        curvature_only=dict(bma_evsi=C.summary(bc, S, boot), T_curv=con(bc - evsi), minus_full_class=con(bc - bma),
                            cross={k: con(v) for k, v in dict(D1=L(curv, 'evsi_design_bma_act') - L(curv, 'evsi'), G1=bc - L(curv, 'evsi_design_bma_act'),
                                                              G2=L(curv, 'bma_design_evsi_act') - L(curv, 'evsi'), D2=bc - L(curv, 'bma_design_evsi_act')).items()},
                            design_agreement_with_poisson_evsi=float(np.mean(J(curv, 'bma_evsi') == J(P, 'evsi')))),
        dispersion_only=dict(bma_evsi=C.summary(bd, S, boot), T_disp=con(bd - evsi), minus_full_class=con(bd - bma), minus_nb10_evsi=con(bd - E[10]),
                             cross={k: con(v) for k, v in dict(D1=L(disp, 'evsi_design_bma_act') - L(disp, 'evsi'), G1=bd - L(disp, 'evsi_design_bma_act'),
                                                               G2=L(disp, 'bma_design_evsi_act') - L(disp, 'evsi'), D2=bd - L(disp, 'bma_design_evsi_act')).items()},
                             design_agreement_with_poisson_evsi=float(np.mean(J(disp, 'bma_evsi') == J(P, 'evsi')))))
    # ---- c. estimated dispersion (assembled per window from the fixed-size conditions)
    best = min(cells, key=lambda s: E[s].mean()); est = {}
    for name, rule in (('window_W', 'diff_window'), ('history_H_secondary', 'diff_history')):
        sizes = [real.estimated_size(data, r, rule) for r in recs]; k = np.arange(n)
        eh = np.array([E[s][i] for s, i in zip(sizes, k)]); nh = np.array([N0[s][i] for s, i in zip(sizes, k)]); cnt = Counter(lab(s) for s in sizes); d = (eh - evsi) / S
        e = dict(size_counts={q: cnt.get(q, 0) for q in ('2', '5', '10', '20', '50', 'Poisson')}, size_shares={q: cnt.get(q, 0) / n for q in ('2', '5', '10', '20', '50', 'Poisson')},
                 evsi=C.summary(eh, S, boot), none=C.summary(nh, S, boot), A1_evsi_minus_poisson_evsi=con(eh - evsi), minus_nb10_evsi=con(eh - E[10], (.95,)),
                 best_fixed_in_hindsight=lab(best), minus_best_fixed=con(eh - E[best], (.95,)), none_minus_poisson_none=con(nh - none, (.95,)), by_size={})
        for q in e['size_counts']:
            m = np.array([lab(s) == q for s in sizes])
            if m.sum() >= 30: e['by_size'][q] = dict(n=int(m.sum()), mean=float(d[m].mean()), nb10_minus_poisson_in_cell=float(((E[10] - evsi) / S)[m].mean()))
        if rule == 'diff_history': e['windows_with_history'] = int(sum(bool(real.history_sequences(data, r)) for r in recs))
        est[name] = e
        if rule == 'diff_window': hat_w = eh
    out['c_estimated_dispersion'] = est
    # ---- d. per-arm summaries
    f8 = L(P, 'fixed_8'); arms = dict(none=none, poisson_evsi=evsi, nb10_evsi=E[10], bma_evsi=bma, E_B=eb, B_E=be, fixed_t09_poisson=f8, window_estimator_evsi=hat_w,
                                      nb10_none=N0[10])
    rel = lambda x, y: C.cvar(y) / C.cvar(x) - 1.
    jd = lambda c, m: {str(j + 6): int(v) for j, v in sorted(Counter(int(j) for j in J(c, m)).items())}
    out['d_arms'] = dict(
        summary={k: C.summary(v, S, boot) for k, v in arms.items()},
        fixed_time_poisson_mean_over_S={f'week{j + 6}': float(L(P, f'fixed_{j}').mean() / S) for j in range(9)},
        E_B_vs_poisson_evsi_windows=dict(better=float(np.mean(eb - evsi < -1e-12)), same=float(np.mean(np.abs(eb - evsi) <= 1e-12)), worse=float(np.mean(eb - evsi > 1e-12))),
        nb10_evsi_vs_poisson_evsi_windows=dict(better=float(np.mean(E[10] - evsi < -1e-12)), same=float(np.mean(np.abs(E[10] - evsi) <= 1e-12)), worse=float(np.mean(E[10] - evsi > 1e-12))),
        worst_decile_relative_change=dict(E_B_vs_poisson_evsi=dict(point=rel(evsi, eb), interval95=boot.stat(rel, [evsi, eb])),
                                          nb10_evsi_vs_poisson_evsi=dict(point=rel(evsi, E[10]), interval95=boot.stat(rel, [evsi, E[10]])),
                                          bma_evsi_vs_poisson_evsi=dict(point=rel(evsi, bma), interval95=boot.stat(rel, [evsi, bma]))),
        measurement_week_counts=dict(poisson_evsi=jd(P, 'evsi'), bma_evsi=jd(P, 'bma_evsi'), nb10_evsi=jd(cells[10], 'evsi')),
        week_agreement=dict(poisson_evsi_vs_bma_evsi=float(np.mean(J(P, 'evsi') == J(P, 'bma_evsi'))), poisson_evsi_vs_nb10_evsi=float(np.mean(J(P, 'evsi') == J(cells[10], 'evsi'))),
                            nb10_evsi_vs_bma_evsi=float(np.mean(J(cells[10], 'evsi') == J(P, 'bma_evsi')))),
        poisson_evsi_minus_fixed_t09=dict(**con(evsi - f8), same_week=float(np.mean(J(P, 'evsi') == 8)), equal_loss=float(np.mean(np.abs(evsi - f8) <= 1e-12)),
                                          evsi_lower=float(np.mean(evsi - f8 < -1e-12)), evsi_higher=float(np.mean(evsi - f8 > 1e-12))),
        nb10_evsi_minus_nb10_fixed_t09=con(E[10] - L(cells[10], 'fixed_8')), nb10_fixed_t09=C.summary(L(cells[10], 'fixed_8'), S, boot),
        evsi_minus_none=con(evsi - none), nb10_evsi_minus_poisson_none=con(E[10] - none))
    # ---- e. dispersion of the windows
    h = weeks[:, :15].astype(float); vmr = h.var(axis=1, ddof=1) / h.mean(axis=1)
    out['e_variance_to_mean_weeks0_14'] = dict(median=float(np.median(vmr)), q10=float(np.quantile(vmr, .1)), q90=float(np.quantile(vmr, .9)), q25=float(np.quantile(vmr, .25)),
                                               q75=float(np.quantile(vmr, .75)), share_above_1=float(np.mean(vmr > 1)))
    with open(a.out, 'x') as f: json.dump(out, f, indent=1)
    print(json.dumps(dict(checks=chk, crossed_effects=out['crossed_effects']), indent=1))


if __name__ == '__main__':
    main()
