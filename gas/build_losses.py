"""Gas-sensor array with the classifier settings tuned in time order: step 2, one losses file per protocol in the format of
gas/run.py, assembled from the grid of gas/tune_run.py. The analyses gas/analyze.py, gas/analyze_draws.py and gas/rolling.py
then run on these files unchanged.

F(s, u, k, learner, cfg): fit on batches < u plus the calibration exposures of batch u, scored on the rest of batch u.
For target batch t the released analysis needs the "test" fit F(t) and the "risk" fit F(t-1) of every candidate k.

Protocols (hyperparameters per learner and candidate; ties go to the earlier grid entry, the fixed setting of gas/run.py first):
  default  : the fixed settings of gas/run.py everywhere, evaluated inside the grid (results/gas_tuning/*_default.json).
  tuned    : main protocol (Table 8). Every fit for batch u uses the setting with the lowest error of F(u-1, .), i.e. validated on the most
             recent completed batch with a model that never saw it; so the test fit of t is tuned on batch t-1 and the
             risk fit (batch t-1) on batch t-2. No exposure of batch u enters the choice of the setting used on batch u.
  tuned_shared : sensitivity. Test and risk fits of target t share the setting with the lowest error of F(t-1, .); the
             risk estimates are then selected on the batch they are computed on.
Usage: python gas/build_losses.py --grid WORK/grid.npz --grid-meta WORK/grid_meta.json --work WORK --summary OUT/tuning_summary.json
Writes WORK/losses_<protocol>.npz and WORK/meta_<protocol>.json for the protocols default, tuned and tuned_shared.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--grid", required=True); ap.add_argument("--grid-meta", required=True)
ap.add_argument("--work", required=True); ap.add_argument("--summary", required=True)
A = ap.parse_args(); W = Path(A.work)
G = dict(np.load(A.grid)); M = json.loads(Path(A.grid_meta).read_text())
SEEDS, J, TARGETS = M["seeds"], len(M["candidates"]), [7, 8, 9, 10]
NC = {lr: len(M["grids"][lr]) for lr in ("h0", "h1")}


def err(s, u, k, lr, ci): return G[f"s{s}_u{u}_k{k}_{lr}_c{ci}_err"]
def best(s, u, k, lr):  # setting with the lowest error on batch u (model fitted before batch u)
    return int(np.argmin([err(s, u, k, lr, ci).mean() for ci in range(NC[lr])]))


def cfg(proto, s, u, k, lr, t):
    if proto == "default": return 0
    if proto == "tuned": return best(s, u - 1, k, lr)
    if proto == "tuned_shared": return best(s, t - 1, k, lr)
    raise ValueError(proto)


summary = {}
for proto in ("default", "tuned", "tuned_shared"):
    save = {}; chosen = {lr: Counter() for lr in NC}; e7 = {lr: [] for lr in NC}
    for s in SEEDS:
        for t in TARGETS:
            pre = f"s{s}_t{t}_"
            save[pre + "y"] = G[f"s{s}_u{t}_y"]
            for lr, tag in (("h0", "T0"), ("h1", "T1")):
                ct = [cfg(proto, s, t, k, lr, t) for k in range(J)]; cr = [cfg(proto, s, t - 1, k, lr, t) for k in range(J)]
                save[pre + tag] = np.stack([err(s, t, k, lr, ct[k]) for k in range(J)], 1).astype(float)
                save[pre + f"R_{lr}"] = np.stack([err(s, t - 1, k, lr, cr[k]) for k in range(J)], 1).astype(float)
                save[pre + f"conf_{lr}"] = G[f"s{s}_u{t}_k0_{lr}_c{ct[0]}_conf"]
                save[pre + f"conf_risk_{lr}"] = G[f"s{s}_u{t - 1}_k0_{lr}_c{cr[0]}_conf"]
                for k in range(J): chosen[lr][json.dumps(M["grids"][lr][ct[k]])] += 1
                if t == 7: e7[lr].append(save[pre + tag].mean(0))
    np.savez_compressed(W / f"losses_{proto}.npz", **save)
    meta = dict(protocol=proto, K_cal=M["K_cal"], candidates=M["candidates"], sensors=M["sensors"], prices=[0.005, 0.01], main_price=0.005,
                targets=TARGETS, seed=SEEDS[0], seeds=SEEDS, leakage_check_ok=None, scaler_train_only_ok=None,
                convergence_warnings=M["convergence_warnings"], versions=M["versions"])
    (W / f"meta_{proto}.json").write_text(json.dumps(meta, indent=1))
    summary[proto] = dict(settings_of_test_fits={lr: dict(chosen[lr].most_common()) for lr in NC},
                          share_default={lr: round(chosen[lr][json.dumps(M["grids"][lr][0])] / sum(chosen[lr].values()), 3) for lr in NC},
                          batch7_error_x100_by_candidate={lr: dict(zip(M["candidates"], (100 * np.mean(e7[lr], 0)).round(2).tolist())) for lr in NC})
Path(A.summary).write_text(json.dumps(summary, indent=1))
print(json.dumps(summary, indent=1))
