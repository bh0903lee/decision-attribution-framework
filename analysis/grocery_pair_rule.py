"""Grocery: dispersion rule with the size selected from weeks 0 and 5 alone (descriptive; Table S24 of the Supplementary Material, row "Weeks 0
and 5", grocery column).

The size of each window is real.snap_size(*real.dispersion_index([d0])), computed from the two initial weeks only (the data of
the other systems); the loss of the rule in a window is the 'evsi' loss of the fixed-size condition named by that size
(Poisson -> grocery_ps1), the identity that analysis/analyze_estimated_dispersion.py verifies on the other two sources, so no
separate run is needed. Effect: (rule - Poisson nominal system) / S, S = mean no-measurement loss of grocery_ps1, with a 95%
product-cluster bootstrap interval (10,000 resamples, seed 20261123).

Usage: python analysis/grocery_pair_rule.py --grocery RUN/grocery --grocery-dispersion RUN/grocery_dispersion --out OUT/grocery_pair_rule.json
RUN/grocery and RUN/grocery_dispersion hold the rows of configs/grocery.json and configs/grocery_dispersion.json; the grocery
windows must be in data/processed/ (Grocery source in the README).
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PKG, 'src')); sys.path.insert(0, HERE)
from acquisition_study import real  # noqa: E402
import run_rows  # noqa: E402

SEED, B = 20261123, 10000


def rows(home, conds):
    out = {}
    for r in run_rows.load(home):
        if r.get('condition') in conds and 'method' in r:
            if r.get('status', 'OK') != 'OK': raise ValueError(r)
            out.setdefault(r['condition'], {}).setdefault(r['instance_id'], {})[r['method']] = r
    missing = set(conds) - set(out)
    if missing: raise ValueError(f'{home}: no rows of {sorted(missing)}')
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--grocery', required=True, help='run home of configs/grocery.json')
    ap.add_argument('--grocery-dispersion', required=True, help='run home of configs/grocery_dispersion.json')
    ap.add_argument('--out', required=True); a = ap.parse_args()
    A = rows(a.grocery, {'grocery_ps1', 'grocery_nb10'}); Bd = rows(a.grocery_dispersion, {'grocery_nb2', 'grocery_nb5', 'grocery_nb20', 'grocery_nb50'})
    cell = {None: A['grocery_ps1'], 10: A['grocery_nb10'], 2: Bd['grocery_nb2'], 5: Bd['grocery_nb5'], 20: Bd['grocery_nb20'], 50: Bd['grocery_nb50']}
    ids = sorted(cell[None])
    if any(sorted(c) != ids for c in cell.values()): raise ValueError('the conditions cover different windows')
    S = np.mean([cell[None][i]['none']['regret'] for i in ids])
    path = os.path.join(PKG, 'data', 'processed', 'grocery_instances.json')
    if not os.path.isfile(path): raise SystemExit(f'{path} is not included; build it as described in DATA_NOTICE.md')
    rec = {r['instance_id']: r for r in json.load(open(path))['instances']}
    pair = [real.snap_size(*real.dispersion_index([rec[i]['d0']])) for i in ids]
    P = np.array([cell[None][i]['evsi']['regret'] for i in ids]); PR = np.array([cell[s][i]['evsi']['regret'] for s, i in zip(pair, ids)])
    cl = np.array([i.split(':')[0] for i in ids]); u, inv = np.unique(cl, return_inverse=True)
    idx = np.random.default_rng(SEED).integers(len(u), size=(B, len(u))); n = np.bincount(inv)
    s = np.bincount(inv, weights=(PR - P) / S); m = s[idx].sum(1) / n[idx].sum(1)
    out = dict(n=len(ids), S=float(S), pair_rule_minus_poisson=dict(mean=float((PR - P).mean() / S), interval95=[float(np.quantile(m, .025)), float(np.quantile(m, .975))]))
    with open(a.out, 'w') as f: json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
