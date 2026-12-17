"""Descriptive 2x2 factorial view of the crossed arms on retail demand (prior scale 1).

Factors: design in {EVSI choice, BMA choice} x terminal belief in {primary, enlarged class}. Cells (mean realised loss):
  (EVSI design, primary)  = evsi                  (EVSI design, BMA)  = evsi_design_bma_act
  (BMA design, primary)   = bma_design_evsi_act   (BMA design, BMA)   = bma_evsi
Interaction I = G1 - G2 = [(bma_evsi - evsi_design_bma_act) - (bma_design_evsi_act - evsi)] / S, StockCode cluster bootstrap.
Also: the same four contrasts restricted to windows where the two designs agree / disagree (within the agree subset G1 = G2 = 0 by
construction, so the split shows how much of D1 comes from each subset), and the interaction by start week.
Usage: python analysis/crossed_arms_factorial.py RUN_HOME --out OUT.json   (RUN_HOME of configs/crossed_arms.json)
"""
import argparse
import json
import sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import analyze_crossed_arms as A

_ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); _ap.add_argument('home'); _ap.add_argument('--out', required=True); _args = _ap.parse_args()
home = _args.home
out = _args.out
rows = A.load(home); cells = A.index(rows); ms = cells[('retail', 'retail_ps1')]
def loss(m, k): return m[k]['regret']  # retail: regret = realised loss (hindsight minimum is 0)
S = float(np.mean([loss(m, 'none') for m in ms])); n = len(ms)
clusters = np.array([m['none']['instance_id'].split(':')[0] for m in ms])
rng = np.random.default_rng(20261013)
arms = ['evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'bma_evsi']
L = {a: np.array([loss(m, a) for m in ms]) for a in arms}
agree = np.array([m['evsi']['design_index'] == m['bma_evsi']['design_index'] for m in ms])
def contrast(d, mask=None, level=.9875):
    d = np.asarray(d); c = clusters
    if mask is not None: d = d[mask]; c = c[mask]
    return dict(mean=float(d.mean()), interval=A.cluster_boot(d, c, level, rng), n=int(len(d)))
G1 = (L['bma_evsi'] - L['evsi_design_bma_act']) / S; G2 = (L['bma_design_evsi_act'] - L['evsi']) / S
D1 = (L['evsi_design_bma_act'] - L['evsi']) / S; D2 = (L['bma_evsi'] - L['bma_design_evsi_act']) / S
res = dict(condition='retail_ps1', n=n, S=S, clusters=int(len(set(clusters))), design_agreement=float(agree.mean()),
           cells=dict(evsi_design_primary=float(L['evsi'].mean()), evsi_design_bma=float(L['evsi_design_bma_act'].mean()),
                      bma_design_primary=float(L['bma_design_evsi_act'].mean()), bma_design_bma=float(L['bma_evsi'].mean())),
           interaction_G1_minus_G2=contrast(G1 - G2),
           by_agreement={name: dict(D1=contrast(D1, mask), G1=contrast(G1, mask), G2=contrast(G2, mask), D2=contrast(D2, mask),
                                    share_of_total_D1=float((D1[mask].sum()) / D1.sum()))
                         for name, mask in (('agree', agree), ('disagree', ~agree))},
           by_start_week={})
for sw in sorted({m['none']['instance_id'].split(':')[1] for m in ms}, key=int):
    mask = np.array([m['none']['instance_id'].split(':')[1] == sw for m in ms])
    res['by_start_week'][sw] = dict(n=int(mask.sum()), interaction=float((G1 - G2)[mask].mean()))
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != 'by_start_week'}, indent=1))
