"""Analysis of the grocery source (Hierarchical Sales Data): crossed arms and the NB(10) nominal belief.

Supplementary Material, Section C.1 (reading rules below). Reads the
per-instance rows of configs/grocery.json from RUN_HOME.

Effects in units of S = mean 'none' loss of grocery_ps1 (regret = realised loss; every target is <= 200):
  total = (bma_evsi - evsi)/S
  D1 = (evsi_design_bma_act - evsi)/S; G1 = (bma_evsi - evsi_design_bma_act)/S
  G2 = (bma_design_evsi_act - evsi)/S; D2 = (bma_evsi - bma_design_evsi_act)/S
  A1 = (evsi_NB10 - evsi_Poisson)/S; A2 = (bma_evsi - evsi_NB10)/S
Intervals: product-cluster bootstrap (analyze_crossed_arms.cluster_boot), 10,000 resamples, Bonferroni 98.75%, seed
20261111, effects bootstrapped in the order listed. Ratio A1/total: 95% (analyze_components.boot_stat, 4,000 resamples).
Reading rules: 'meets' = mean <= -0.05 and upper limit < 0; 'harm' = mean >= 0.05 and lower limit > 0; otherwise
'neither'. R1: total meets. R2: D1 meets. R3: A1 meets. R4: |A2| < 0.05 and the interval inside (-0.05, 0.05).
Overall: 'replicates' if R1, R2 and R3 hold; 'partial' if R1 holds but R2 or R3 does not; 'does not replicate' if R1 fails
without harm; 'reverses' if total is a harm. Descriptive: G1, G2, D2, the chosen designs and the effects by start week.

Usage: python analysis/analyze_grocery.py RUN_HOME --out FILE.json
"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_rows, analyze_crossed_arms as A7, analyze_components as AC

ORDER = ('total', 'D1', 'G1', 'G2', 'D2', 'A1', 'A2')


def reading(m, iv):
    if m <= -.05 and iv[1] < 0: return 'meets (gain >= 5% of S)'
    if m >= .05 and iv[0] > 0: return 'harm (loss >= 5% of S)'
    return 'neither'


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('home'); ap.add_argument('--out', required=True); a = ap.parse_args()
    rows = run_rows.load(a.home); run_rows.require_ok(rows)
    by = {}; seen = set()
    for r in rows:
        if 'method' not in r: continue
        key = (r['condition'], r['instance_id'], r['method'])
        if key in seen: raise ValueError(f'duplicate {key}')
        seen.add(key); by.setdefault(r['condition'], {}).setdefault(r['instance_id'], {})[r['method']] = r
    P, N = by['grocery_ps1'], by['grocery_nb10']
    if sorted(P) != sorted(N): raise ValueError('instance sets differ between conditions')
    ids = sorted(P); cl = np.array([i.split(':')[0] for i in ids])
    if any(P[i]['none']['target'] > 200 for i in ids): raise ValueError('target above the action set')
    L = {m: np.array([P[i][m]['regret'] for i in ids]) for m in ('none', 'evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act')}
    L['evsi_nb10'] = np.array([N[i]['evsi']['regret'] for i in ids]); L['none_nb10'] = np.array([N[i]['none']['regret'] for i in ids])
    S = float(L['none'].mean())
    d = dict(total=L['bma_evsi'] - L['evsi'], D1=L['evsi_design_bma_act'] - L['evsi'], G1=L['bma_evsi'] - L['evsi_design_bma_act'],
             G2=L['bma_design_evsi_act'] - L['evsi'], D2=L['bma_evsi'] - L['bma_design_evsi_act'], A1=L['evsi_nb10'] - L['evsi'], A2=L['bma_evsi'] - L['evsi_nb10'])
    rng = np.random.default_rng(20261111); eff = {}
    for k in ORDER:
        v = d[k] / S; iv = A7.cluster_boot(v, cl, .9875, rng); eff[k] = dict(mean=float(v.mean()), interval=iv, level=.9875, reading=reading(float(v.mean()), iv))
    share = dict(point=float(d['A1'].mean() / d['total'].mean()) if abs(d['total'].mean()) > 1e-12 else None,
                 interval=AC.boot_stat(lambda x, t: x.mean() / t.mean(), [d['A1'] / S, d['total'] / S], cl, .95, rng), level=.95)
    R = dict(R1_total_meets=eff['total']['reading'].startswith('meets'), R2_D1_meets=eff['D1']['reading'].startswith('meets'),
             R3_A1_meets=eff['A1']['reading'].startswith('meets'),
             R4_A2_within_5pct=bool(abs(eff['A2']['mean']) < .05 and eff['A2']['interval'][0] > -.05 and eff['A2']['interval'][1] < .05),
             robust_design_G1_and_G2_meet=eff['G1']['reading'].startswith('meets') and eff['G2']['reading'].startswith('meets'))
    if eff['total']['reading'].startswith('harm'): overall = 'reverses'
    elif not R['R1_total_meets']: overall = 'does not replicate'
    elif R['R2_D1_meets'] and R['R3_A1_meets']: overall = 'replicates'
    else: overall = 'partial'
    out = dict(n=len(ids), clusters=int(len(set(cl))), S=S, mean_loss={k: float(v.mean()) for k, v in L.items()},
               S_nb10_own=float(L['none_nb10'].mean()), effects=eff, share_A1_of_total=share, rules=R, overall=overall,
               descriptive=dict(evsi_minus_none=float((L['evsi'] - L['none']).mean() / S), evsi_nb10_minus_none=float((L['evsi_nb10'] - L['none']).mean() / S),
                                design_agreement_evsi_vs_bma=float(np.mean([P[i]['evsi']['design_index'] == P[i]['bma_evsi']['design_index'] for i in ids])),
                                design_choice={m: dict(sorted(Counter(P[i][m]['design_index'] for i in ids).items())) for m in ('evsi', 'bma_evsi')},
                                D1_window_better_same_worse=[float(np.mean(-d['D1'] > 1e-12)), float(np.mean(np.abs(d['D1']) <= 1e-12)), float(np.mean(-d['D1'] < -1e-12))],
                                by_start_week={sw: dict(n=int(sum(1 for i in ids if i.endswith(':' + sw))), **{k: float(np.mean([d[k][j] / S for j, i in enumerate(ids) if i.endswith(':' + sw)])) for k in ('total', 'D1', 'A1')})
                                               for sw in sorted({i.split(':')[1] for i in ids}, key=int)}))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'x') as f: json.dump(out, f, indent=1)
    print(json.dumps(dict(n=out['n'], clusters=out['clusters'], S=S, effects=eff, share=share, rules=R, overall=overall), indent=1))


if __name__ == '__main__':
    main()
