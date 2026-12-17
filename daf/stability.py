"""Readings of the rule table across settings (Section 7.5 of the main text; Supplementary Material, Section D.8 and Tables S40 and S41).

Settings: reference (prior scale 1, cost ratio 4:1, model family B, two initial weeks); prior scale 0.5 and 2 (gift retail
and weekly sales); cost ratio 2:1 and 9:1; model family A, without the within-window periodic term (gift retail, weekly sales, grocery); six
initial weeks (every system updates on the six pre-decision weeks). Sources: gift retail, weekly sales, grocery, M5 store
CA_1. Units: % of each setting's own S (mean no-measurement loss of the Poisson nominal model in that setting); S of the
reference setting is also given. Per cell: total effect, crossed effects, module reading and flags, NB(10) nominal system
against the class system, reference measurement rule under each decision model with rows, recommended system; each cell
is compared with the reference cell of its source. Reading level: 98.75% for the gift retail reference cell, 95% otherwise
(every cell also gives its reading at 95%). One resample matrix per source (10,000 resamples, seed 20261129).

--cells selects the cells (comma-separated source:setting); the default is the 23 cells of Table S40.

Checks (stop on failure, nothing written): point effects in reference-S units equal results/six_initial_weeks.json,
gap_checks.json and m5.json (six initial weeks; model family A) to 1e-9, and the rounded total effects, total readings,
module readings and recommended systems equal the printed values of Tables S40 and S41. With --family A (rows of model family A) the
files of results/family_A are compared instead, and the printed values of Tables S40 and S41, which concern model family B, are not.

Usage: python daf/stability.py --runs RUNS [RUNS2 ...] --out OUT/stability.json [--cells ...] [--family A|B]
       [--trend-runs RUNS_T] [--periodic-runs RUNS_A] [--trend-runs-family-a RUNS_AT]   (structure variants; README)
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import daf_report as D  # noqa: E402
import rows_loader as R  # noqa: E402

RES = R.PKG / 'results'
PRINTED = True   # compare with the printed values of Tables S40 and S41 (model family B, with the structure variants)
KEYS = ('total', 'D_N', 'G_N', 'G_C', 'D_C')
SETTINGS = ('ref', 'p0.5', 'p2', 'c2', 'c9', 'nosin', 'w6')
PAPER_CELLS = [('retail', s) for s in SETTINGS] + [('stw', s) for s in SETTINGS] + \
              [('grocery', s) for s in ('ref', 'c2', 'c9', 'nosin', 'w6')] + [('m5', s) for s in ('ref', 'c2', 'c9', 'w6')]
# Supplementary Tables S40 (total effect, % of S) and S41 (total reading, module reading, recommended system)
TABLE10 = {
    ('retail', 'ref'): (-8.2, 'gain', 'decision model', 'fixed last week x NB(10)'), ('retail', 'p0.5'): (-2.6, 'gain within margin', 'joint replacement', 'C/C'),
    ('retail', 'p2'): (-1.8, 'gain within margin', 'joint replacement', 'fixed last week x NB(10)'), ('retail', 'c2'): (-4.7, 'gain', 'joint replacement', 'fixed last week x NB(10)'),
    ('retail', 'c9'): (-16.9, 'gain', 'decision model', 'C/C'), ('retail', 'nosin'): (-4.3, 'gain', 'decision model', 'fixed last week x NB(10)'),
    ('retail', 'w6'): (-11.9, 'gain', 'either module alone', 'fixed last week x NB(10)'),
    ('stw', 'ref'): (21.3, 'harm', 'decision model', 'nominal without the trend'), ('stw', 'p0.5'): (22.6, 'harm', 'decision model', 'N/N'),
    ('stw', 'p2'): (18.1, 'harm', 'decision model', 'N/N'), ('stw', 'c2'): (14.5, 'harm', 'decision model', 'nominal without the trend'),
    ('stw', 'c9'): (29.2, 'harm', 'decision model', 'nominal without the trend'), ('stw', 'nosin'): (6.5, 'harm', 'decision model', 'nominal without the trend'),
    ('stw', 'w6'): (8.6, 'harm', 'decision model', 'fixed last week x N'),
    ('grocery', 'ref'): (-13.7, 'gain', 'measurement rule', 'nominal without the periodic term'), ('grocery', 'c2'): (-13.5, 'gain', 'measurement rule', 'nominal without the periodic term'),
    ('grocery', 'c9'): (-18.5, 'gain', 'measurement rule', 'fixed last week x NB(10)'), ('grocery', 'nosin'): (0.4, 'not detectable', 'none', 'fixed last week x NB(10)'),
    ('grocery', 'w6'): (-9.8, 'gain', 'measurement rule', 'fixed last week x NB(10)'),
    ('m5', 'ref'): (1.9, 'not detectable', 'offsetting', 'nominal without the periodic term'), ('m5', 'c2'): (1.7, 'not detectable', 'offsetting', 'nominal without the periodic term'),
    ('m5', 'c9'): (-1.3, 'not detectable', 'offsetting', 'nominal without the periodic term'), ('m5', 'w6'): (-2.0, 'not detectable', 'none', 'fixed last week x NB(10)'),
}


def summarise(rep, rep95):
    nb = rep['variants'].get('NB(10) nominal')
    cc_nb = None
    if nb:
        e = nb['minus_class']; lo, hi = D.ci(e, rep['reading_level'])
        cc_nb = dict(mean=-e['mean'], ci=[-hi, -lo], equivalent=bool(-hi >= -2 and -lo <= 2), status_nb10_vs_class=nb['minus_class_status'])
    ref = {dm: dict(status=v['status'], sufficient=v['status'] in ('reference rule suffices', 'measurement rule defect'),
                    mean=v['scored_minus_fixed']['mean']) for dm, v in rep['reference_rule'].items()}
    return dict(sign='-' if rep['contrasts_pct_S']['total']['mean'] < 0 else '+', total_status=rep['total_status'],
                reading=rep['primary_reading'], flags=[k for k, v in rep['flags'].items() if v], reading_at_95=rep95['primary_reading'],
                total_status_at_95=rep95['total_status'], class_minus_nb10=cc_nb, reference_rule=ref,
                recommended=rep['recommended']['system'], recommended_models=rep['recommended']['models'],
                hidden_component_gain=[k for k, v in rep['variants'].items() if 'hidden component gain' in v['labels']])


def checks(cells):
    out = []

    def cmp(name, here, stored):
        if abs(here - stored) > 1e-9: raise SystemExit(f'check failed: {name}: {here} vs {stored}')
        out.append(name)
    six = json.loads((RES / 'six_initial_weeks.json').read_text()); gap = json.loads((RES / 'gap_checks.json').read_text())
    m5 = json.loads((RES / 'm5.json').read_text())
    stored6 = dict(retail=six['gift_retail']['class_six_weeks'], stw=six['weekly_sales']['class_six_weeks'],
                   grocery=gap['grocery_six_weeks']['class_six'], m5=m5['six_initial_weeks']['class_six_weeks'])
    for src, e in stored6.items():
        if (src, 'w6') not in cells: continue
        c = cells[(src, 'w6')]; f = c['S'] / c['S_reference']
        for k in KEYS:
            if k in e: cmp(f'{src} w6 {k}', c['contrasts'][k]['mean'] * f, 100 * e[k]['mean'])
    for src, key in (('grocery', 'grocery_no_seasonal'), ('stw', 'weekly_sales_no_seasonal')):
        if (src, 'nosin') not in cells: continue
        c = cells[(src, 'nosin')]; f = c['S'] / c['S_reference']; e = gap[key]['without_seasonal']
        for k in KEYS: cmp(f'{src} nosin {k}', c['contrasts'][k]['mean'] * f, 100 * e[k]['mean'])
    for key, (tot, st, rd, rec) in TABLE10.items():
        if key not in cells or not PRINTED: continue
        c = cells[key]
        here = (round(c['contrasts']['total']['mean'], 1), c['total_status'], c['reading'], c['recommended'])
        if here != (tot, st, rd, rec): raise SystemExit(f'check failed: Tables S40 and S41 {key}: {here} vs {(tot, st, rd, rec)}')
        out.append(f'Tables S40 and S41 {key}')
    return dict(compared=len(out), all_equal=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--trend-runs', nargs='+', help='rows of the nominal model without the trend (structure variant; README)')
    ap.add_argument('--periodic-runs', nargs='+', help='rows of model family A, the nominal model without the periodic term (structure variant of model family B)')
    ap.add_argument('--trend-runs-family-a', nargs='+', help='trend variant of model family A, for the setting nosin of model family B (README)')
    ap.add_argument('--cells', default='', help='comma-separated source:setting (default: the cells of Table S40)')
    ap.add_argument('--family', choices=('A', 'B'), default='B', help='model family of the rows (A: without the within-window periodic term)')
    a = ap.parse_args()
    global RES, PRINTED
    if a.family == 'A': RES, PRINTED = R.PKG / 'results' / 'family_A', False
    if Path(a.out).exists(): raise SystemExit(f'{a.out} exists')
    R.set_runs(a.runs)
    R.set_variant_runs(a.trend_runs, a.periodic_runs, a.trend_runs_family_a)
    wanted = [tuple(x.split(':')) for x in a.cells.split(',')] if a.cells else PAPER_CELLS
    for w in wanted:
        if not R.available(*w): raise SystemExit(f'no rows for {w}')
    cells = {}
    for src in dict.fromkeys(s for s, _ in wanted):
        boot = None
        for st in [t for s, t in wanted if s == src]:
            d = R.load(src, st)
            boot = boot or D.ClusterBootstrap(d['clusters'], D.B_DEFAULT, D.SEED)
            lv = R.reading_level(src, st)
            kw = dict(B=D.B_DEFAULT, boot=boot, S_reference=d['S_reference'], label=R.label(src, st))
            rep = D.audit(d['systems'], d['clusters'], d['S'], level=lv, **kw)
            rep95 = rep if lv == .95 else D.audit(d['systems'], d['clusters'], d['S'], level=.95, **kw)
            cells[(src, st)] = dict(source=src, setting=st, setting_name=R.SETTING_NAMES[st], n=rep['n'], S=rep['S'], S_reference=rep['S_reference'],
                                    reading_level=lv, contrasts={k: D.to_json(v) for k, v in rep['contrasts_pct_S'].items()},
                                    variant_means={k: v['minus_nominal']['mean'] for k, v in rep['variants'].items()},
                                    systems_present=sorted(d['systems']), **summarise(rep, rep95))
            print(src, st, cells[(src, st)]['total_status'], '|', cells[(src, st)]['reading'], '|', cells[(src, st)]['recommended'], flush=True)
    chk = checks(cells)
    comp = []
    for (src, st), c in cells.items():
        if st == 'ref' or (src, 'ref') not in cells: continue
        r = cells[(src, 'ref')]
        row = dict(source=src, setting=st, sign_kept=c['sign'] == r['sign'], direction_kept=D.direction(c['total_status']) == D.direction(r['total_status']),
                   reading_kept=c['reading'] == r['reading'], reading_kept_at_95=c['reading_at_95'] == r['reading_at_95'],
                   nb10_equivalence_kept=(c['class_minus_nb10'] or {}).get('equivalent') == (r['class_minus_nb10'] or {}).get('equivalent'))
        common = sorted(set(c['reference_rule']) & set(r['reference_rule']))
        row['reference_rule_kept'] = {dm: c['reference_rule'][dm]['sufficient'] == r['reference_rule'][dm]['sufficient'] for dm in common}
        comp.append(row)
    summary = dict(cells=len(cells), cells_compared=len(comp), sign_kept=sum(x['sign_kept'] for x in comp),
                   direction_kept=sum(x['direction_kept'] for x in comp), reading_kept=sum(x['reading_kept'] for x in comp),
                   reading_kept_at_95=sum(x['reading_kept_at_95'] for x in comp),
                   nb10_equivalence_kept=sum(x['nb10_equivalence_kept'] for x in comp),
                   recommended_single_model=sum(c['recommended_models'] == 1 for c in cells.values()))
    out = dict(description=__doc__.split('\n')[0], rule_table='daf/RULE_TABLE.md', units="% of the setting's own S", delta_pct_S=100 * D.DELTA,
               bootstrap=dict(resamples=D.B_DEFAULT, seed=D.SEED, one_matrix_per_source=True), checks=chk,
               cells=list(cells.values()), comparison_with_reference=comp, summary=summary)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
