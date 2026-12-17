"""DAF reports for gift retail, weekly sales, grocery and M5 store CA_1 at the cost ratios 2:1, 4:1 and 9:1, and for the M5
stores TX_1 and WI_1 at 4:1, 2:1 and 9:1 (daf/daf_report.py; rule table: daf/RULE_TABLE.md).

Writes OUT/daf_reports.json (twelve reports; Tables 5 and 6 and Figs. 2 and S9 of the paper, Tables S30 and S32 to S35) and OUT/m5_stores.json
(TX_1 and WI_1; Tables 5 and 6; Supplementary Material, Section D.3, Table S31 and Fig. S6) and OUT/m5_stores_cost_ratio.json
(TX_1 and WI_1 at 2:1 and 9:1, run homes m5_<store>_cost_ratio; Fig. 2). The reference measurement rule
with the class deciding enters the 4:1 reports of the three M5 stores (run homes m5_fixed_last_week, m5_TX_1_fixed_last_week
and m5_WI_1_fixed_last_week). One resample matrix per source (product clusters,
10,000 resamples, seed 20261129) is shared by every cost ratio of that source.

Checks (stop on failure, nothing written): crossed effects equal results/cost_ratio_sensitivity.json (gift retail, weekly
sales), results/grocery_cost_ratio.json and results/m5.json (M5 CA_1, also the NB(10) nominal system and the partial
classes) to 1e-9; reference-rule contrasts equal results/fixed_last_week.json to 1e-9; the rounded values equal the printed
values of Tables S32, S33 and S35 of the Supplementary Material. With --family A (rows of model family A, without the within-window periodic
term) the files of results/family_A are compared instead, and the printed-value checks, which concern model family B, are
not made.

Usage: python daf/run_reports.py --runs RUNS [RUNS2 ...] --out OUT [--B 10000] [--family A|B]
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
PRINTED = True   # compare with the printed values of the paper (model family B)
RATIO = dict(c2='2:1', ref='4:1', c9='9:1')
SNAME = dict(retail='gift_retail', stw='weekly_sales', grocery='grocery')
KEYS = ('total', 'D_N', 'G_N', 'G_C', 'D_C')


def checks(reports):
    out = []

    def cmp(name, here, stored, tol=1e-9):
        if abs(here - stored) > tol: raise SystemExit(f'check failed: {name}: {here} vs {stored}')
        out.append(name)

    cr = {(c['source'], c['cost_ratio']): c for f in ('cost_ratio_sensitivity.json', 'grocery_cost_ratio.json')
          for c in json.loads((RES / f).read_text())['cells']}
    for (src, st), rep in reports.items():
        if src == 'm5': continue
        cell = cr[(SNAME[src], RATIO[st])]
        cmp(f'{src} {st} S', rep['S'], cell['S'])
        for k in KEYS: cmp(f'{src} {st} {k}', rep['contrasts_pct_S'][k]['mean'], 100 * cell[k]['mean'])
        cmp(f'{src} {st} NB10-N/N', rep['variants']['NB(10) nominal']['minus_nominal']['mean'], 100 * cell['nb']['mean'])
    m5 = json.loads((RES / 'm5.json').read_text())
    for st in ('c2', 'ref', 'c9'):
        rep = reports[('m5', st)]
        cell = m5['crossed'] if st == 'ref' else next(c for c in m5['cost_ratio'] if c['cost_ratio'] == RATIO[st])
        for k in KEYS: cmp(f'm5 {st} {k}', rep['contrasts_pct_S'][k]['mean'], 100 * cell[k]['mean'])
        nb = cell['A1'] if st == 'ref' else cell['nb']; cn = cell['A2'] if st == 'ref' else cell['class_minus_nb']
        cmp(f'm5 {st} NB10-N/N', rep['variants']['NB(10) nominal']['minus_nominal']['mean'], 100 * nb['mean'])
        cmp(f'm5 {st} C/C-NB10', -rep['variants']['NB(10) nominal']['minus_class']['mean'], 100 * cn['mean'])
    rep = reports[('m5', 'ref')]
    cmp('m5 curvature-only - N/N', rep['variants']['curvature-only class']['minus_nominal']['mean'], 100 * m5['component_classes']['T_curv']['mean'])
    cmp('m5 dispersion-only - N/N', rep['variants']['dispersion-only class']['minus_nominal']['mean'], 100 * m5['component_classes']['T_disp']['mean'])
    flw = {c['source']: c for c in json.loads((RES / 'fixed_last_week.json').read_text())['cells']}
    for src in ('retail', 'stw', 'grocery'):
        rep = reports[(src, 'ref')]; c = flw[SNAME[src]]
        for dm, key in (('N', 'evsi_value_nominal'), ('C', 'evsi_value_class'), ('NB(10)', 'evsi_value_nb10')):
            cmp(f'{src} reference rule {dm}', rep['reference_rule'][dm]['scored_minus_fixed']['mean'], 100 * c[key]['mean'])
    if not PRINTED: return dict(compared=len(out), all_equal=True)
    # printed values of Table S35 (component variants), Table S32 (mean losses, S) and Table S33 (crossed effects)
    t7 = {'retail': dict(cc=-8.2, nb=-8.6, ccnb=+0.3, disp=-6.9, curv=-1.5), 'stw': dict(cc=+21.3, nb=+1.2, ccnb=+20.1, disp=-3.1, curv=+17.5),
          'grocery': dict(cc=-13.7, nb=-18.2, ccnb=+4.6, disp=-13.2, curv=+1.9)}
    for src, v in t7.items():
        rep = reports[(src, 'ref')]; var = rep['variants']
        here = dict(cc=rep['contrasts_pct_S']['total']['mean'], nb=var['NB(10) nominal']['minus_nominal']['mean'],
                    ccnb=-var['NB(10) nominal']['minus_class']['mean'], disp=var['dispersion-only class']['minus_nominal']['mean'],
                    curv=var['curvature-only class']['minus_nominal']['mean'])
        for k in v: cmp(f'Table S35 {src} {k}', round(here[k], 1), v[k], tol=1e-6)
    t6 = {'retail': {'N/N': 49.39, 'N/C': 46.36, 'C/N': 49.61, 'C/C': 44.42, 'S': 60.43}, 'stw': {'N/N': 7.64, 'N/C': 10.46, 'C/N': 7.51, 'C/C': 9.78, 'S': 10.01}}
    for src, v in t6.items():
        rep = reports[(src, 'ref')]
        for k, x in v.items(): cmp(f'Table S32 {src} {k}', round(rep['S'] if k == 'S' else rep['mean_loss'][k], 2), x, tol=1e-6)
    t6b = {('retail', 'c2'): (-4.7, +0.2, +0.6, -5.0, -5.3), ('retail', 'ref'): (-8.2, -5.0, +0.4, -3.2, -8.6), ('retail', 'c9'): (-16.9, -15.8, -1.4, -1.1, -15.5),
           ('stw', 'c2'): (14.5, 22.3, -2.6, -7.8, 17.2), ('stw', 'ref'): (21.3, 28.2, -1.3, -6.9, 22.6), ('stw', 'c9'): (29.2, 35.5, -0.3, -6.3, 29.5),
           ('grocery', 'c2'): (-13.5, 5.5, -12.2, -19.0, -1.3), ('grocery', 'ref'): (-13.7, 4.1, -12.3, -17.7, -1.3), ('grocery', 'c9'): (-18.5, -1.4, -13.6, -17.0, -4.8),
           ('m5', 'c2'): (1.7, 12.4, -2.2, -10.7, 3.9), ('m5', 'ref'): (1.9, 12.1, -1.7, -10.2, 3.5), ('m5', 'c9'): (-1.3, 8.3, -2.1, -9.7, 0.7)}
    for key, v in t6b.items():
        c = reports[key]['contrasts_pct_S']
        for k, x in zip(KEYS, v): cmp(f'Table S33 {key} {k}', round(c[k]['mean'], 1), x, tol=1e-6)
    return dict(compared=len(out), all_equal=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--trend-runs', nargs='+', help='rows of the nominal model without the trend (structure variant; README)')
    ap.add_argument('--periodic-runs', nargs='+', help='rows of model family A, the nominal model without the periodic term (structure variant of model family B)')
    ap.add_argument('--trend-runs-family-a', nargs='+', help='trend variant of model family A, for the setting nosin of model family B (README)')
    ap.add_argument('--B', type=int, default=D.B_DEFAULT)
    ap.add_argument('--family', choices=('A', 'B'), default='B', help='model family of the rows (A: without the within-window periodic term)')
    a = ap.parse_args()
    global RES, PRINTED
    if a.family == 'A': RES, PRINTED = R.PKG / 'results' / 'family_A', False
    out_dir = Path(a.out)
    for f in ('daf_reports.json', 'm5_stores.json', 'm5_stores_cost_ratio.json'):
        if (out_dir / f).exists(): raise SystemExit(f'{out_dir / f} exists')
    R.set_runs(a.runs)
    R.set_variant_runs(a.trend_runs, a.periodic_runs, a.trend_runs_family_a)
    reports = {}
    for src in ('retail', 'stw', 'grocery', 'm5'):
        boot = None
        for st in ('c2', 'ref', 'c9'):
            d = R.load(src, st)
            if (src, st) == ('m5', 'ref'): R.add_m5_fixed_last_week(d)   # last candidate week with the class deciding (4:1 only)
            boot = boot or D.ClusterBootstrap(d['clusters'], a.B, D.SEED)   # one resample matrix per source
            rep = D.audit(d['systems'], d['clusters'], d['S'], level=R.reading_level(src, st), B=a.B, boot=boot,
                          S_reference=d['S_reference'], label=f'{R.NAMES[src]}, cost ratio {RATIO[st]}')
            rep['source'], rep['setting'], rep['cost_ratio'] = src, st, RATIO[st]
            reports[(src, st)] = rep
            print(src, RATIO[st], rep['total_status'], '|', rep['primary_reading'], '|', rep['recommended']['system'], flush=True)
    chk = checks(reports)
    stores, ids = {}, {}
    for st in ('TX_1', 'WI_1'):
        d = R.add_m5_store_fixed_last_week(R.load_m5_store(st), st); ids[st] = list(d['ids'])
        stores[st] = D.to_json(D.audit(d['systems'], d['clusters'], d['S'], level=.95, B=a.B, label=f'M5 {st}, cost ratio 4:1'))
    store_ratios = {}
    for st in ('TX_1', 'WI_1'):   # the other cost ratios of the stores (same windows and resample matrix as 4:1)
        store_ratios[st] = {}
        for c in ('c2', 'c9'):
            d = R.load_m5_store(st, c)
            if list(d['ids']) != ids[st]: raise SystemExit(f'M5 {st} {RATIO[c]}: windows differ from 4:1')
            rep = D.audit(d['systems'], d['clusters'], d['S'], level=.95, B=a.B, S_reference=stores[st]['S'],
                          label=f'M5 {st}, cost ratio {RATIO[c]}')
            rep['source'], rep['setting'], rep['cost_ratio'] = 'm5' + st, c, RATIO[c]
            store_ratios[st][RATIO[c]] = D.to_json(rep)
            print(st, RATIO[c], rep['total_status'], '|', rep['primary_reading'], '|', rep['recommended']['system'], flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = dict(description='DAF reports for four demand sources at three cost ratios', rule_table='daf/RULE_TABLE.md', delta_pct_S=100 * D.DELTA,
               bootstrap=dict(resamples=a.B, seed=D.SEED, one_matrix_per_source=True), checks=chk,
               reports=[D.to_json(r) for r in reports.values()])
    (out_dir / 'daf_reports.json').write_text(json.dumps(out, indent=1))
    (out_dir / 'm5_stores.json').write_text(json.dumps(stores, indent=1))
    (out_dir / 'm5_stores_cost_ratio.json').write_text(json.dumps(store_ratios, indent=1))
    print(reports[('m5', 'ref')]['report_text'])
    print('checks:', chk['compared'], 'equal')


if __name__ == '__main__':
    main()
