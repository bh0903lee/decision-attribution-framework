"""Equal-information comparison of the dispersion rule: every nominal system updates on the six pre-decision weeks (descriptive).

The dispersion rule of real.estimated_size ('diff_window') selects the observation likelihood of a window from weeks 0..5,
whereas the systems of the main analyses update on two of these weeks (weeks 0 and 5). The reduction of loss by the rule
could therefore come from the four additional weeks instead of the selected likelihood. configs/six_initial_weeks.json
evaluates, on the main windows of gift retail (task 'retail') and weekly sales (task 'stw'), systems whose beliefs update
on all six pre-decision weeks (condition option initial_weeks = 6 of real.retail_problem): the Poisson nominal system with
the enlarged class and the crossed arms ('<task>_w6_ps1'), and the NB(r) nominal systems, r in {2, 5, 10, 20, 50}
('<task>_w6_nb<r>'; their class is reduced to one member because only the nominal arms are read). The prior is centred
on log(mean of the six counts + 1), the rule of the pre-decision cohort; candidate weeks, target week, costs (4:1), prior
scale, action set and measurement criterion are those of the main analyses.

The six-week dispersion rule is assembled per window from the six-week fixed-size rows: the window's size is
real.estimated_size(data, window, 'diff_window') and its loss is that of the condition with this size (Poisson ->
'_w6_ps1'). The same identity holds for the two-week rule and is checked on the archived rows.

Per source, in units of S = mean realized no-measurement loss of the two-week Poisson nominal model (the S of the paper):
  six_weeks      nb<r> - poisson, rule - poisson, rule - nb10, rule - best fixed size, for the systems with the
                 measurement ('evsi') and without it ('none'). The best fixed size is the one with the lowest mean loss on
                 the same windows (named in the output); it is known in hindsight only and is not re-selected in the bootstrap
  two_weeks      the same contrasts for the two-week systems of the main analyses, and initial_pair_rule - poisson: a rule
                 that takes its size from the two initial weeks alone, real.snap_size(dispersion_index([d0])), so that it
                 sees no more data than the two-week systems (one pair of counts five weeks apart: trend and dispersion mix)
  information    six-week system minus two-week system of the same likelihood (poisson, nb<r>, rule); the two-week rule
                 minus the six-week Poisson nominal system (likelihood selection without the four weeks against the four
                 weeks without the selection); the six-week rule minus the two-week Poisson nominal system
  class          class system minus Poisson nominal system at six weeks with the crossed effects D_N, G_C, G_N, D_C;
                 class system minus NB(10) nominal system; class system minus six-week rule
with 95% product-cluster bootstrap intervals on the resample matrix of three_sources.Boot, and mean, median and
worst-decile loss and mean order of every system. A six-week system updates on, and centres its prior on, six weeks.

Checks (the script stops without a result file if one fails): every condition covers the windows of the source; the
realized loss of every row equals 4(D-q)+ + (q-D)+ of its recorded order; the no-measurement order of every six-week
nominal belief equals the order recomputed here from weeks 0..5 (full_record_orders.orders_for), and those of the Poisson
and NB(10) beliefs equal PolicyPair(weeks[:6]).action('P') and .action('N') of the cohort code; the archived two-week rule rows equal the
archived fixed-size rows named by the recomputed size. Reported without stopping: the number of rows in which the
one-member Poisson class of a reduced-class condition differs from the Poisson nominal system (the outcome grids differ).

Usage: python analysis/six_initial_weeks.py RUN_HOME --crossed-arms RUN_HOME --components RUN_HOME --dispersion RUN_HOME
           --estimated RUN_HOME --out FILE.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import three_sources as C
import full_record_orders as FR
from acquisition_study import real

SIZES = (2, 5, 10, 20, 50); KEYS = (None,) + SIZES
assert SIZES == real.SIZE_GRID
SOURCES = {'retail': 'gift_retail', 'stw': 'weekly_sales'}
name = lambda s: 'poisson' if s is None else f'nb{s}'
CROSS = {'total': ('bma_evsi', 'evsi'), 'D_N': ('evsi_design_bma_act', 'evsi'), 'G_C': ('bma_evsi', 'evsi_design_bma_act'),
         'G_N': ('bma_design_evsi_act', 'evsi'), 'D_C': ('bma_evsi', 'bma_design_evsi_act')}


def six_cell(source, s):
    return C.cell(source, condition=f'{source}_w6_' + ('ps1' if s is None else f'nb{s}'), home='six')


def cohort_none_orders(weeks):
    sys.path.insert(0, str(C.ROOT / 'cohort' / 'src'))
    from cohort_analysis import model
    out = []
    for w in weeks:
        pair = model.PolicyPair(w[:6].tolist()); out.append((pair.action('P'), pair.action('N')))
    return np.array(out)


def analyse(source):
    data, recs, ids, weeks = C.load_data(source); target = weeks[:, 15]; boot = C.Boot(ids)
    two = {s: C.cell(source, s) for s in KEYS}; six = {s: six_cell(source, s) for s in KEYS}; hat = C.cell(source, 'hat_w')
    L = lambda cell, m: C.arr(cell, ids, m); Q = lambda cell, m: C.arr(cell, ids, m, 'action')
    S = float(L(two[None], 'none').mean())
    sizes = [real.estimated_size(data, r, 'diff_window') for r in recs]
    pick = lambda cells, m, f='regret': np.array([cells[s][i][m][f] for s, i in zip(sizes, ids)])
    # ---- checks
    bad_loss = 0
    for cell in list(two.values()) + list(six.values()):
        for m in ('none', 'evsi'): bad_loss += int(np.sum(np.abs(L(cell, m) - C.realised_loss(Q(cell, m), target)) > 1e-9))
    for m in CROSS['total'] + ('evsi_design_bma_act', 'bma_design_evsi_act'):
        bad_loss += int(np.sum(np.abs(L(six[None], m) - C.realised_loss(Q(six[None], m), target)) > 1e-9))
    coh = cohort_none_orders(weeks)
    direct = [FR.orders_for(w, list(range(6)), list(range(6)), target_variant=False) for w in weeks]
    bad_direct = {name(s): int(sum(d[name(s)]['poisson_target'] != q for d, q in zip(direct, Q(six[s], 'none')))) for s in KEYS}
    bad_member = int(sum(np.sum(C.arr(six[s], ids, 'bma_evsi', f) != C.arr(six[None], ids, 'evsi', f)) for s in SIZES for f in ('action', 'design_index')))
    checks = dict(windows=len(ids), rows_with_loss_not_equal_to_realised=bad_loss, six_week_none_orders_differing_from_direct_computation=sum(bad_direct.values()),
                  one_member_class_rows_differing_from_poisson_nominal_reported_only=bad_member,
                  six_week_none_order_differs_from_cohort_poisson=int(np.sum(Q(six[None], 'none') != coh[:, 0])),
                  six_week_none_order_differs_from_cohort_nb10=int(np.sum(Q(six[10], 'none') != coh[:, 1])),
                  two_week_rule_size_mismatches=int(sum(hat[i]['evsi'].get('belief_size_used', 'missing') != s for i, s in zip(ids, sizes))),
                  two_week_rule_rows_differing_from_fixed_size=int(sum(np.sum(pick(two, m, f) != C.arr(hat, ids, m, f)) for m in ('none', 'evsi') for f in ('regret', 'action', 'design_index') if not (m == 'none' and f == 'design_index'))))
    checks['passed'] = all(v == 0 for k, v in checks.items() if k != 'windows' and not k.endswith('reported_only'))
    out = dict(n=len(ids), clusters=int(len(boot.cids)), S=S, checks=checks)
    if not checks['passed']: return out
    # ---- systems
    loss = {'two': {}, 'six': {}}; order = {'two': {}, 'six': {}}
    for tag, cells in (('two', two), ('six', six)):
        for m in ('none', 'evsi'):
            for s in KEYS: loss[tag][(name(s), m)] = L(cells[s], m); order[tag][(name(s), m)] = Q(cells[s], m)
            loss[tag][('rule', m)] = pick(cells, m); order[tag][('rule', m)] = pick(cells, m, 'action')
    for m in ('bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act'): loss['six'][('class', m)] = L(six[None], m); order['six'][('class', m)] = Q(six[None], m)
    out['systems'] = {tag: {f'{k}|{m}': C.summary(v, S, boot, order[tag][(k, m)]) for (k, m), v in loss[tag].items()} for tag in loss}
    out['rule_size_distribution'] = {name(k): int(sum(s == k for s in sizes)) for k in KEYS}
    pair_sizes = [real.snap_size(*real.dispersion_index([r['d0']])) for r in recs]  # size from the two initial weeks alone
    out['initial_pair_rule_size_distribution'] = {name(k): int(sum(s == k for s in pair_sizes)) for k in KEYS}
    pair_pick = lambda m: np.array([two[s][i][m]['regret'] for s, i in zip(pair_sizes, ids)])
    out['measurement_week'] = {tag: {name(s): np.bincount(C.arr(cells[s], ids, 'evsi', 'design_index'), minlength=9).tolist() for s in KEYS} for tag, cells in (('two', two), ('six', six))}

    def con(a, b): return C.paired(a, b, S, boot)
    blocks = {}
    for tag in ('two', 'six'):
        b = {}
        for m in ('evsi', 'none'):
            best = min(KEYS, key=lambda s: loss[tag][(name(s), m)].mean()); P = loss[tag][('poisson', m)]
            e = {f'{name(s)}_minus_poisson': con(loss[tag][(name(s), m)], P) for s in SIZES}
            e['rule_minus_poisson'] = con(loss[tag][('rule', m)], P)
            if tag == 'two': e['initial_pair_rule_minus_poisson'] = con(pair_pick(m), P); e['initial_pair_rule_minus_rule'] = con(pair_pick(m), loss[tag][('rule', m)])
            e['rule_minus_nb10'] = con(loss[tag][('rule', m)], loss[tag][('nb10', m)])
            e['best_fixed'] = name(best); e['rule_minus_best_fixed'] = con(loss[tag][('rule', m)], loss[tag][(name(best), m)])
            b[m] = e
        blocks[tag] = b
    out['six_weeks'] = blocks['six']; out['two_weeks'] = blocks['two']
    info = {}
    for m in ('evsi', 'none'):
        e = {f'{k}_six_minus_two': con(loss['six'][(k, m)], loss['two'][(k, m)]) for k in [name(s) for s in KEYS] + ['rule']}
        e['two_week_rule_minus_six_week_poisson'] = con(loss['two'][('rule', m)], loss['six'][('poisson', m)])
        e['six_week_rule_minus_two_week_poisson'] = con(loss['six'][('rule', m)], loss['two'][('poisson', m)])
        info[m] = e
    out['information'] = info
    A = dict(evsi=loss['six'][('poisson', 'evsi')], bma_evsi=loss['six'][('class', 'bma_evsi')], evsi_design_bma_act=loss['six'][('class', 'evsi_design_bma_act')],
             bma_design_evsi_act=loss['six'][('class', 'bma_design_evsi_act')])
    cl = {k: con(A[a], A[b]) for k, (a, b) in CROSS.items()}
    cl['class_minus_nb10'] = con(A['bma_evsi'], loss['six'][('nb10', 'evsi')])
    cl['class_minus_rule'] = con(A['bma_evsi'], loss['six'][('rule', 'evsi')])
    out['class_six_weeks'] = cl
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('home')
    names = C.add_arguments(ap, ('crossed_arms', 'components', 'dispersion', 'estimated')); ap.add_argument('--out', required=True); a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit(f'{a.out} exists')
    for n in names: C.HOMES[n] = getattr(a, n)
    C.HOMES['six'] = a.home
    C.run_rows.require_ok(C.home_rows('six'), lambda r: r.get('task') in SOURCES)
    res = dict(description='Nominal systems that update on the six pre-decision weeks, and the dispersion rule under equal information; effects in units of S (two-week Poisson no-measurement loss) per source',
               bootstrap=dict(seed=C.BOOT_SEED, resamples=C.B, level=.95))
    for s, label in SOURCES.items():
        res[label] = analyse(s); print(label, json.dumps(res[label]['checks']), flush=True)
    if not all(res[label]['checks']['passed'] for label in SOURCES.values()): raise SystemExit('checks failed; no result file written')
    with open(a.out, 'x') as f: json.dump(res, f, indent=1)
    pct = lambda e: f"{100 * e['mean']:+.1f} [{100 * e['interval95'][0]:+.1f}, {100 * e['interval95'][1]:+.1f}]"
    for label in SOURCES.values():
        r = res[label]; print(label, 'S', round(r['S'], 3), 'rule sizes', r['rule_size_distribution'])
        for tag in ('two', 'six'):
            print(' ', tag, {k: round(100 * v['mean_over_S'], 1) for k, v in r['systems'][tag].items()})
        for blk in ('two_weeks', 'six_weeks'):
            for k, e in r[blk]['evsi'].items():
                if isinstance(e, dict): print(f'  {blk:9s} {k:24s} {pct(e)}')
        for k, e in r['information']['evsi'].items(): print(f'  info      {k:40s} {pct(e)}')
        for k, e in r['class_six_weeks'].items(): print(f'  class6    {k:24s} {pct(e)}')


if __name__ == '__main__':
    main()
