"""Weekly sales: class system and decision effect by start week (0, 16, 32), descriptive (Supplementary Material, Section B.4,
paragraph "Weekly sales").

Per start week, in units of the weekly sales S (mean no-measurement loss of stw_ps1 over all windows), with 95%
product-cluster bootstrap intervals (10,000 resamples, seed 20261123; analysis/fills_from_rows.py Boot):
  total = (bma_evsi - evsi) / S;  D_N = (evsi_design_bma_act - evsi) / S

Usage: python analysis/weekly_start_weeks.py --dispersion DEP/dispersion_analysis --out OUT/weekly_start_weeks.json
(DEP/dispersion_analysis: rows of configs/dispersion_analysis.json)
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fills_from_rows import Boot, L, cell  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dispersion', required=True, help='run home of configs/dispersion_analysis.json')
    ap.add_argument('--out', required=True); a = ap.parse_args()
    P = cell(a.dispersion, 'stw', 'stw_ps1'); ids = sorted(P); S = L(P, ids, 'none').mean(); out = {}
    for w in (0, 16, 32):
        sub = [i for i in ids if int(i.split(':')[1]) == w]; b = Boot(sub)
        eff95 = lambda d: {k: v for k, v in b.eff(d, S).items() if k != 'interval98_75'}  # the 95% intervals only
        out[str(w)] = dict(n=len(sub), total=eff95(L(P, sub, 'bma_evsi') - L(P, sub, 'evsi')),
                           D_N=eff95(L(P, sub, 'evsi_design_bma_act') - L(P, sub, 'evsi')))
    with open(a.out, 'w') as f: json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
