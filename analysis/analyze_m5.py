"""M5 source (Walmart unit sales; descriptive): the quantities reported for the grocery source.

Reads the rows of four run homes (one configuration each):
  --m5             configs/m5.json                   m5_ps1 (Poisson nominal + enlarged class + crossed arms), m5_nb10 (NB(10) nominal)
  --dispersion     configs/m5_dispersion.json        m5_nb{2,5,20,50} (one-member class), m5_curv, m5_disp
  --cost-ratio     configs/m5_cost_ratio.json        m5_c{2,9}_ps1, m5_c{2,9}_nbnom (4:1 = m5_ps1 / m5_nb10)
  --six            configs/m5_six_initial_weeks.json m5_w6_ps1 (enlarged class + crossed arms), m5_w6_nb{2,5,10,20,50} (one-member class)

Units: S = mean realized 'none' loss of m5_ps1 (4:1); at 2:1 and 9:1, S of the Poisson nominal model at that ratio. Loss =
realized newsvendor loss cu(D-q)+ + co(q-D)+ on week 15 (every target <= 200). Intervals: product-cluster bootstrap of
three_sources.Boot (cluster = instance_id before the colon; 10,000 resamples on one resample matrix, seed 20261113;
95%, and 98.75% for the contrasts that carry a reading).

  crossed           total = bma_evsi - evsi; D_N = evsi_design_bma_act - evsi; G_C = bma_evsi - evsi_design_bma_act;
                    G_N = bma_design_evsi_act - evsi; D_C = bma_evsi - bma_design_evsi_act; A1 = evsi[NB10] - evsi;
                    A2 = bma_evsi - evsi[NB10]; reading per contrast: 'meets' = mean <= -0.05 and upper 98.75% limit < 0,
                    'harm' = mean >= 0.05 and lower 98.75% limit > 0, else 'neither'. Module reading (Table 5b rule):
                    'Gain'/'Harm' by the sign of total, then 'decision model' if D_N/total >= 0.5, else 'measurement rule'
                    if G_N/total >= 0.5, else 'both jointly'. Share A1/total with a 95% interval.
  nb_sizes          A1(r) = evsi[NB(r)] - evsi[Poisson], r in {2,5,10,20,50}; 'none' contrasts; chosen measurement weeks
  component_classes T_curv = bma_evsi[m5_curv] - evsi[m5_ps1]; T_disp = bma_evsi[m5_disp] - evsi[m5_ps1]; minus the full class
  dispersion_rule   real.estimated_size(data, window, 'diff_window'); the loss of the rule in a window is that of the fixed-size
                    condition named by the estimate (Poisson -> m5_ps1). Rule - Poisson, rule - NB(10), rule - best fixed size
                    (best in hindsight, not re-selected in the bootstrap); size distribution
  cost_ratio        per ratio 2:1, 4:1, 9:1: total, D_N, G_C, G_N, D_C, nb = NB(10) - Poisson nominal, class - NB(10), shares
                    of windows in which the class system is better / same / worse, share of orders at 200
  six_weeks         at six initial weeks: nb<r> - Poisson, rule - Poisson, rule - NB(10), rule - best fixed; six minus two
                    weeks per likelihood and for the rule; class crossed contrasts at six weeks
  tails             mean, median and worst-decile loss per system; worst-decile relative change of class, NB(10) and E_B
                    vs the Poisson nominal system; window shares better / same / worse
  measured_weeks    shares of the chosen measurement week (6..14) for Poisson EVSI, class EVSI and NB(10) EVSI
  variance_to_mean  per-window sample variance / mean of weeks 0..14 (quantiles, share above 1)

Checks (stop without output on failure): every condition covers the same windows as the data file; no non-OK row; the
realized loss of every 'none'/'evsi' row equals the loss of its recorded order; the 'none' and 'fixed_*' arms of m5_curv
and m5_disp equal those of m5_ps1; the 'none' arm of each NB(r) condition is the same across the two-week configurations
in which it appears. Reported only: windows whose 'evsi' row differs between m5_ps1 and m5_curv / m5_disp / one-member
conditions (outcome grids depend on the class members; numerically zero value of measurement).

Usage: python analysis/analyze_m5.py --m5 HOME --dispersion HOME --cost-ratio HOME --six HOME --out FILE.json
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import three_sources as C
from acquisition_study import real

SIZES = (2, 5, 10, 20, 50); KEYS = (None,) + SIZES; LV = (.95, .9875)
assert SIZES == real.SIZE_GRID
C.DATA['m5'] = C.ROOT / 'data/processed/m5_instances.json'
TWO = {None: ('m5', 'm5_ps1'), 10: ('m5', 'm5_nb10'), **{s: ('dispersion', f'm5_nb{s}') for s in (2, 5, 20, 50)}}
SIX = {None: ('six', 'm5_w6_ps1'), **{s: ('six', f'm5_w6_nb{s}') for s in SIZES}}
CROSS = {'total': ('bma_evsi', 'evsi'), 'D_N': ('evsi_design_bma_act', 'evsi'), 'G_C': ('bma_evsi', 'evsi_design_bma_act'),
         'G_N': ('bma_design_evsi_act', 'evsi'), 'D_C': ('bma_evsi', 'bma_design_evsi_act')}
name = lambda s: 'poisson' if s is None else f'nb{s}'


def reading(e):
    m, iv = e['mean'], e['interval98_75']
    return 'meets' if (m <= -.05 and iv[1] < 0) else 'harm' if (m >= .05 and iv[0] > 0) else 'neither'


def module_reading(t, dn, gn):
    if abs(t) < 1e-12: return 'no effect'
    return ('Gain' if t < 0 else 'Harm') + (': decision model' if dn / t >= .5 else ': measurement rule' if gn / t >= .5 else ': both jointly')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for n in ('m5', 'dispersion', 'cost_ratio', 'six'): ap.add_argument('--' + n.replace('_', '-'), required=True, metavar='RUN_HOME')
    ap.add_argument('--out', required=True); a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit(f'{a.out} exists')
    for n in ('m5', 'dispersion', 'cost_ratio', 'six'):
        C.HOMES[n] = getattr(a, n); C.run_rows.require_ok(C.home_rows(n))
    data, recs, ids, weeks = C.load_data('m5'); n = len(ids); boot = C.Boot(ids); target = weeks[:, 15]
    if target.max() > 200: raise SystemExit('target above the action set')
    cell = lambda home, cond: C.cell('m5', condition=cond, home=home)
    two = {s: cell(*TWO[s]) for s in KEYS}; six = {s: cell(*SIX[s]) for s in KEYS}
    curv, disp = cell('dispersion', 'm5_curv'), cell('dispersion', 'm5_disp')
    cost = {r: dict(ps1=cell('cost_ratio', f'm5_c{r}_ps1'), nb=cell('cost_ratio', f'm5_c{r}_nbnom')) for r in (2, 9)}
    cost[4] = dict(ps1=two[None], nb=two[10])
    L = lambda c, m: C.arr(c, ids, m); Q = lambda c, m: C.arr(c, ids, m, 'action'); J = lambda c, m: C.arr(c, ids, m, 'design_index')
    P = two[None]; none = L(P, 'none'); S = float(none.mean()); evsi = L(P, 'evsi'); bma = L(P, 'bma_evsi')

    # ---- checks
    def loss_at(q, cu): return cu * np.maximum(target - q, 0) + 1. * np.maximum(q - target, 0)
    bad_loss = 0
    for cu, cells in [(4., list(two.values()) + list(six.values()) + [curv, disp])] + [(float(r), [cost[r]['ps1'], cost[r]['nb']]) for r in (2, 9)]:
        for c in cells:
            for m in ('none', 'evsi'): bad_loss += int(np.sum(np.abs(L(c, m) - loss_at(Q(c, m), cu)) > 1e-9))
    prim = ['none'] + [f'fixed_{j}' for j in range(9)]
    def differ(c, ref, arms): return int(sum(np.sum((np.abs(L(c, m) - L(ref, m)) > 1e-9) | (Q(c, m) != Q(ref, m))) for m in arms))
    def evsi_diff(c, ref): return int(np.sum((J(c, 'evsi') != J(ref, 'evsi')) | (Q(c, 'evsi') != Q(ref, 'evsi'))))
    chk = dict(windows=n, rows_with_loss_not_equal_to_realised=bad_loss, curv_primary_arms_vs_ps1=differ(curv, P, prim), disp_primary_arms_vs_ps1=differ(disp, P, prim),
               reported_only_evsi_rows_differing=dict(curv=evsi_diff(curv, P), disp=evsi_diff(disp, P)))
    chk['passed'] = chk['rows_with_loss_not_equal_to_realised'] == 0 and chk['curv_primary_arms_vs_ps1'] == 0 and chk['disp_primary_arms_vs_ps1'] == 0
    if not chk['passed']: raise SystemExit(f'checks failed: {json.dumps(chk)}')

    def con(d, levels=LV, s=S):
        e = boot.contrast(np.asarray(d, float) / s, levels)
        if .9875 in levels: e['reading'] = reading(e)
        return e
    def paired(x, y, s=S): return C.paired(x, y, s, boot)
    out = dict(description='M5 source (Walmart unit sales, store CA_1, hash-sampled items): grocery-source quantities; units of S',
               n=n, clusters=int(len(boot.cids)), S=S, bootstrap=dict(seed=C.BOOT_SEED, resamples=C.B, levels=LV), checks=chk)

    # ---- crossed effects and A1 / A2
    E = {s: L(two[s], 'evsi') for s in KEYS}; N0 = {s: L(two[s], 'none') for s in KEYS}
    eff = {k: L(P, x) - L(P, y) for k, (x, y) in CROSS.items()}; eff['A1'] = E[10] - evsi; eff['A2'] = bma - E[10]
    cr = {k: con(v) for k, v in eff.items()}
    cr['module_reading'] = module_reading(eff['total'].mean(), eff['D_N'].mean(), eff['G_N'].mean())
    cr['share_A1_of_total'] = dict(point=float(eff['A1'].mean() / eff['total'].mean()) if abs(eff['total'].mean()) > 1e-12 else None,
                                   interval95=boot.stat(lambda x, t: x.mean() / t.mean(), [eff['A1'], eff['total']]))
    cr['mean_loss'] = {k: float(L(P, k).mean()) for k in ('none', 'evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act')} | dict(evsi_nb10=float(E[10].mean()), none_nb10=float(N0[10].mean()))
    out['crossed'] = cr

    # ---- NB sizes
    out['nb_sizes'] = {name(s): dict(none=C.summary(N0[s], S, boot), evsi=C.summary(E[s], S, boot),
                                     A1_evsi_minus_poisson_evsi=con(E[s] - evsi) if s else None, none_minus_poisson_none=con(N0[s] - none, (.95,)) if s else None,
                                     evsi_minus_own_none=con(E[s] - N0[s], (.95,)), class_minus_evsi=con(bma - E[s], (.95,)),
                                     design_choice={str(j + 6): int(v) for j, v in sorted(Counter(int(j) for j in J(two[s], 'evsi')).items())})
                         for s in KEYS}

    # ---- component classes
    bc, bd = L(curv, 'bma_evsi'), L(disp, 'bma_evsi')
    sub = lambda c, b: {k: con(L(c, x) - L(c, y), (.95,)) for k, (x, y) in CROSS.items() if k != 'total'}
    out['component_classes'] = dict(T_curv=con(bc - evsi), curv_minus_full_class=con(bc - bma, (.95,)), curv_cross=sub(curv, bc),
                                    T_disp=con(bd - evsi), disp_minus_full_class=con(bd - bma, (.95,)), disp_minus_nb10_evsi=con(bd - E[10], (.95,)), disp_cross=sub(disp, bd),
                                    T_full=con(bma - evsi))

    # ---- dispersion rule (window estimator)
    sizes = [real.estimated_size(data, r, 'diff_window') for r in recs]
    pick = lambda cells, m, f='regret': np.array([cells[s][i][m][f] for s, i in zip(sizes, ids)])
    def rule_block(cells, base_S=S):
        res = {}
        for m in ('evsi', 'none'):
            loss = {s: L(cells[s], m) for s in KEYS}; rl = pick(cells, m); best = min(KEYS, key=lambda s: loss[s].mean())
            res[m] = dict(rule=C.summary(rl, base_S, boot), rule_minus_poisson=paired(rl, loss[None]), rule_minus_nb10=paired(rl, loss[10]),
                          best_fixed=name(best), rule_minus_best_fixed=paired(rl, loss[best]),
                          **{f'{name(s)}_minus_poisson': paired(loss[s], loss[None]) for s in SIZES})
        return res
    cnt = Counter(name(s) for s in sizes)
    out['dispersion_rule'] = dict(size_counts={name(s): cnt.get(name(s), 0) for s in KEYS}, two_weeks=rule_block(two))

    # ---- cost ratios
    cells = []
    for r in (2, 4, 9):
        Pc, Nc = cost[r]['ps1'], cost[r]['nb']; Sr = float(L(Pc, 'none').mean()); nbe = L(Nc, 'evsi')
        e = dict(cost_ratio=f'{r}:1', S=Sr, **{k: con(L(Pc, x) - L(Pc, y), (.95,), Sr) for k, (x, y) in CROSS.items()})
        e['nb'] = con(nbe - L(Pc, 'evsi'), (.95,), Sr); e['class_minus_nb'] = con(L(Pc, 'bma_evsi') - nbe, (.95,), Sr)
        d = L(Pc, 'bma_evsi') - L(Pc, 'evsi')
        e['class_vs_nominal'] = dict(better=float(np.mean(d < -1e-12)), same=float(np.mean(np.abs(d) <= 1e-12)), worse=float(np.mean(d > 1e-12)))
        e['module_reading'] = module_reading(d.mean(), (L(Pc, 'evsi_design_bma_act') - L(Pc, 'evsi')).mean(), (L(Pc, 'bma_design_evsi_act') - L(Pc, 'evsi')).mean())
        e['share_orders_at_200'] = {k: float(np.mean(Q(Pc, k) >= 200)) for k in ('none', 'evsi', 'bma_evsi')} | dict(nb10_evsi=float(np.mean(Q(Nc, 'evsi') >= 200)))
        cells.append(e)
    out['cost_ratio'] = cells

    # ---- six initial weeks
    S6 = dict(six_weeks=rule_block(six))
    S6['information'] = {m: {f'{name(s)}_six_minus_two': paired(L(six[s], m), L(two[s], m)) for s in KEYS} | dict(rule_six_minus_two=paired(pick(six, m), pick(two, m)),
                                                                                                                two_week_rule_minus_six_week_poisson=paired(pick(two, m), L(six[None], m)))
                         for m in ('evsi', 'none')}
    W = six[None]
    S6['class_six_weeks'] = {k: paired(L(W, x), L(W, y)) for k, (x, y) in CROSS.items()} | dict(class_minus_nb10=paired(L(W, 'bma_evsi'), L(six[10], 'evsi')),
                                                                                              class_minus_rule=paired(L(W, 'bma_evsi'), pick(six, 'evsi')))
    S6['reported_only_one_member_class_rows_differing_from_poisson_nominal'] = int(sum(np.sum(J(six[s], 'bma_evsi') != J(six[None], 'evsi')) for s in SIZES))
    out['six_initial_weeks'] = S6

    # ---- tails and measured weeks
    eb = L(P, 'evsi_design_bma_act'); rel = lambda x, y: C.cvar(y) / C.cvar(x) - 1.
    arms = dict(none=none, poisson_evsi=evsi, nb10_evsi=E[10], bma_evsi=bma, E_B=eb, B_E=L(P, 'bma_design_evsi_act'), rule_evsi=pick(two, 'evsi'))
    share = lambda d: dict(better=float(np.mean(d < -1e-12)), same=float(np.mean(np.abs(d) <= 1e-12)), worse=float(np.mean(d > 1e-12)))
    out['tails'] = dict(summary={k: C.summary(v, S, boot) for k, v in arms.items()},
                        worst_decile_relative_change={k: dict(point=rel(evsi, v), interval95=boot.stat(rel, [evsi, v])) for k, v in (('bma_evsi', bma), ('nb10_evsi', E[10]), ('E_B', eb))},
                        windows_vs_poisson_evsi={k: share(v - evsi) for k, v in (('bma_evsi', bma), ('nb10_evsi', E[10]), ('E_B', eb))})
    wk = lambda c, m: {str(j + 6): float(v / n) for j, v in enumerate(np.bincount(J(c, m), minlength=9))}
    out['measured_weeks'] = dict(poisson_evsi=wk(P, 'evsi'), bma_evsi=wk(P, 'bma_evsi'), nb10_evsi=wk(two[10], 'evsi'),
                                 agreement=dict(poisson_vs_class=float(np.mean(J(P, 'evsi') == J(P, 'bma_evsi'))), poisson_vs_nb10=float(np.mean(J(P, 'evsi') == J(two[10], 'evsi')))))
    h = weeks[:, :15].astype(float); vmr = h.var(axis=1, ddof=1) / h.mean(axis=1)
    out['variance_to_mean_weeks0_14'] = dict(median=float(np.median(vmr)), **{f'q{int(q * 100)}': float(np.quantile(vmr, q)) for q in (.1, .25, .75, .9)}, share_above_1=float(np.mean(vmr > 1)))
    with open(a.out, 'x') as f: json.dump(out, f, indent=1)
    pct = lambda e: f"{100 * e['mean']:+.1f} [{100 * e['interval95'][0]:+.1f}, {100 * e['interval95'][1]:+.1f}]"
    print('n', n, 'S', round(S, 3), 'checks', json.dumps(chk))
    for k in list(CROSS) + ['A1', 'A2']: print(f'  {k:6s} {pct(cr[k])} {cr[k]["reading"]}')
    print('  module reading:', cr['module_reading'])
    for k in ('T_curv', 'T_disp'): print(f'  {k:6s} {pct(out["component_classes"][k])}')
    print('  rule sizes', out['dispersion_rule']['size_counts'], 'rule - Poisson', pct(out['dispersion_rule']['two_weeks']['evsi']['rule_minus_poisson']))
    for e in cells: print(f"  {e['cost_ratio']} total {pct(e['total'])} D_N {pct(e['D_N'])} G_N {pct(e['G_N'])} nb {pct(e['nb'])} -> {e['module_reading']}")


if __name__ == '__main__':
    main()
