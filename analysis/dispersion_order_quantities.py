"""Descriptive summary of the dispersion-analysis rows.
Order quantities of the arms on the second demand source: how much each arm orders relative to the recorded target demand.
Usage: python analysis/dispersion_order_quantities.py RUN_HOME --out OUT.json   (RUN_HOME of configs/dispersion_analysis.json)"""
import argparse, json, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import run_rows

CELLS = [('stw_ps1', m) for m in ('none', 'evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act')] + \
        [('stw_curv', 'bma_evsi'), ('stw_disp', 'bma_evsi'), ('stw_dispgrid', 'bma_evsi')] + [(f'stw_nb{s}', 'evsi') for s in (2, 5, 10, 20, 50)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('home'); ap.add_argument('--out', required=True); a = ap.parse_args()
    by = {}
    for _, rows in run_rows.row_files(a.home):
        run_rows.require_ok(rows, lambda r: r.get('condition') in {c for c, _ in CELLS})
        for r in rows:
            if r.get('status') == 'OK' and (r.get('condition'), r.get('method')) in CELLS:
                c = by.setdefault((r['condition'], r['method']), {})
                if r['instance_id'] in c: raise ValueError('duplicate row')
                c[r['instance_id']] = (r['action'], r['target'], r['regret'])
    out = {}
    for cond, m in CELLS:
        v = np.array(list(by[(cond, m)].values()), float); q, d = v[:, 0], v[:, 1]
        out[f'{cond}/{m}'] = dict(n=len(v), mean_order=float(q.mean()), median_order=float(np.median(q)), mean_target=float(d.mean()), share_order_above_target=float(np.mean(q > d)),
                                  mean_overage=float(np.maximum(q - d, 0).mean()), mean_underage=float(np.maximum(d - q, 0).mean()), mean_loss=float(v[:, 2].mean()))
    json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))

if __name__ == '__main__': main()
