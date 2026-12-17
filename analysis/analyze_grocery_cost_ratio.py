"""Cost-ratio sensitivity on the grocery source (descriptive): the analysis of analysis/cost_ratio_sensitivity.py applied to
the rows of grocery_cost_ratio.json (conditions grocery_c{2,4,9}_ps1 and grocery_c{2,4,9}_nbnom).

Same quantities, units (S at each ratio), bootstrap (product clusters, 10,000 resamples, seed 161616, 95%) and summaries as
for gift retail and weekly sales. Check: the 4:1 cells must equal the stored grocery analysis (results/grocery.json: S, mean
losses and the effects total, D1, G1, G2, D2; and A1 = NB(10) minus Poisson nominal system); a difference stops the analysis.

Usage: python analysis/analyze_grocery_cost_ratio.py RUN_HOME --out OUT.json   (needs the grocery windows in data/processed, DATA_NOTICE.md)
"""
import argparse, json, sys


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('home'); ap.add_argument('--pkg', default=str(__import__('pathlib').Path(__file__).resolve().parents[1])); ap.add_argument('--out', required=True)
    a = ap.parse_args()
    sys.path.insert(0, a.pkg + '/analysis')
    import cost_ratio_sensitivity as CR
    import run_rows
    CR.SOURCES = {'grocery': 'grocery'}
    res = CR.analyse(run_rows.load(a.home))
    ref = json.load(open(a.pkg + '/results/grocery.json'))
    c4 = next(c for c in res['cells'] if c['cost_ratio'] == '4:1'); E = ref['effects']
    checks = [('S', c4['S'], ref['S']), ('n', c4['n'], ref['n'])]
    for mine, theirs in (('total', 'total'), ('D_N', 'D1'), ('G_C', 'G1'), ('G_N', 'G2'), ('D_C', 'D2')): checks.append((mine, c4[mine]['mean'], E[theirs]['mean']))
    checks.append(('nb', c4['nb']['mean'], (ref['mean_loss']['evsi_nb10'] - ref['mean_loss']['evsi']) / ref['S']))
    for arm in ('none', 'evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act'): checks.append(('mean_loss_' + arm, c4['mean_loss'][arm], ref['mean_loss'][arm]))
    res['checks_against_grocery_analysis'] = [dict(quantity=q, here=h, stored=s, abs_diff=abs(h - s)) for q, h, s in checks]
    bad = [c for c in res['checks_against_grocery_analysis'] if c['abs_diff'] > 1e-9]
    if bad: raise SystemExit('4:1 cells differ from the stored grocery analysis: %s' % bad)
    json.dump(res, open(a.out, 'x'), indent=1)
    for c in res['cells']:
        f = lambda k: '%+.1f [%+.1f, %+.1f]' % (100 * c[k]['mean'], 100 * c[k]['interval'][0], 100 * c[k]['interval'][1])
        print(c['cost_ratio'], 'S %.2f' % c['S'], ' '.join('%s %s' % (k, f(k)) for k in ('total', 'D_N', 'G_N', 'G_C', 'D_C', 'nb', 'class_minus_nb')),
              'better/worse %.0f/%.0f' % (100 * c['class_vs_nominal']['better'], 100 * c['class_vs_nominal']['worse']))


if __name__ == '__main__':
    main()
