"""Readings of the rule table for the second decision structure (Supplementary Material, Section C.6 and Table S26).

Applies the total-effect and module readings of daf/daf_report.py (margin 2% of S, 95% intervals) to the effects and
intervals stored in results/order_cost.json: the newsvendor reference and the four structures (initial stock = mean or half
the mean of weeks 0 and 5; fixed order cost 0.1S or 0.3S) on gift retail, weekly sales and grocery.

Usage: python daf/decision_structure_readings.py --out OUT/order_cost_readings.json [--results results]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import daf_report as D  # noqa: E402

KEYS = ('total', 'D_N', 'G_N', 'G_C', 'D_C')


def reading(e, d=100 * D.DELTA):
    cis = {k: [100 * x for x in e[k]['interval95']] for k in KEYS}
    st = D.total_status(cis['total'], d); s = D.direction(st)
    flags = dict(offsetting_decision_first=bool(D.offsetting(cis['D_N'], cis['G_C'], d)),
                 offsetting_measurement_first=bool(D.offsetting(cis['G_N'], cis['D_C'], d)))
    return dict(total_status=st, module_reading=D.module_reading(s, cis, d, flags), flags=flags)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True); ap.add_argument('--results', default=str(HERE.parent / 'results'))
    a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit(f'{a.out} exists')
    cells = json.loads((Path(a.results) / 'order_cost.json').read_text())['cells']
    out = {}
    for c in cells:
        bs = c['by_structure']
        r = dict(newsvendor=reading(bs['mean|0.1S']['newsvendor_reference']))
        for key in ('mean|0.1S', 'mean|0.3S', 'half|0.1S', 'half|0.3S'): r[key] = reading(bs[key]['effects'])
        out[c['source']] = r
        print(c['source'], {k: f"{v['total_status']}; {v['module_reading']}" for k, v in r.items()})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(description=__doc__.split('\n')[0], delta_pct_S=100 * D.DELTA, level=.95, readings=out), indent=1))


if __name__ == '__main__':
    main()
