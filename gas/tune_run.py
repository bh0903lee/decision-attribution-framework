"""Gas-sensor array with the classifier settings tuned in time order (Table 8 and Section 7.4 of the main text;
Supplementary Material, Section D.5, Hyperparameters tuned in time order): step 1, the grid of fits.

Unit fit F(seed, u, k, learner, cfg): trained on all batches < u plus K labelled calibration exposures per gas of batch u
(same weights as gas/run.py), evaluated on batch u without the calibration exposures. In gas/run.py the
"test" fit of target t is F(t) and its "risk" fit is F(t-1), so every protocol below is a post-processing of this grid.

Grids (the first entry of each is the fixed setting of gas/run.py):
  logistic regression  C in {1, 0.01, 0.1, 10, 100}
  SVM (RBF)            C in {10, 1, 100, 1000}  x  gamma in {1, 0.1, 0.3, 3} x "scale"
Writes per-exposure errors (and the confidence of the group-A-only models) for u = 5..10.

Usage: python gas/tune_run.py --data WORK/gas270.npz --out WORK/grid.npz --meta WORK/grid_meta.json [--n-jobs 32]
(12,600 fits; about 20 minutes with 32 workers)
"""
import argparse, json, sys, time, warnings
from pathlib import Path
import numpy as np
import sklearn
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run as R  # noqa: E402  (split, slog, X0, CANDS of gas/run.py)

LR_GRID = [dict(C=c) for c in (1.0, 0.01, 0.1, 10.0, 100.0)]
SVM_GRID = [dict(C=c, g=g) for c in (10.0, 1.0, 100.0, 1000.0) for g in (1.0, 0.1, 0.3, 3.0)]
GRID = {"h0": LR_GRID, "h1": SVM_GRID}
BATCHES = [5, 6, 7, 8, 9, 10]
SEEDS = list(range(261130, 261150))


def make(lr, cfg, nfeat, prob):
    if lr == "h0":
        return make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=5000))
    # after StandardScaler every feature has unit variance, so gamma="scale" equals 1 / n_features
    gamma = "scale" if cfg["g"] == 1.0 else cfg["g"] / nfeat
    return make_pipeline(StandardScaler(), SVC(C=cfg["C"], gamma=gamma, probability=prob, random_state=0))


def job(X, y, batch, seed, u, k, lr, ci):
    c = R.X0 + R.CANDS[k][1]
    tr, w, ev = R.split(y, batch, u, seed)
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always", ConvergenceWarning)
        m = make(lr, GRID[lr][ci], len(c), prob=(k == 0))
        m.fit(X[tr][:, c], y[tr], **{m.steps[-1][0] + "__sample_weight": w})
    conv = sum(issubclass(x.category, ConvergenceWarning) for x in ws)
    err = (m.predict(X[ev][:, c]) != y[ev]).astype(np.int8)
    conf = m.predict_proba(X[ev][:, c]).max(1).astype(np.float64) if k == 0 else None
    return (seed, u, k, lr, ci), err, conf, conv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--n-jobs", type=int, default=32)
    a = ap.parse_args()
    for f in (a.out, a.meta):
        if Path(f).exists(): raise SystemExit(f"{f} exists")
    z = np.load(a.data)
    X, y, batch = R.slog(z["X"]), z["y"], z["batch"]
    jobs = [(s, u, k, lr, ci) for s in SEEDS for u in BATCHES for k in range(R.J) for lr in ("h0", "h1") for ci in range(len(GRID[lr]))]
    t0 = time.time()
    out = Parallel(n_jobs=a.n_jobs, verbose=1)(delayed(job)(X, y, batch, *j) for j in jobs)
    save = {}
    for (s, u, k, lr, ci), err, conf, _ in out:
        save[f"s{s}_u{u}_k{k}_{lr}_c{ci}_err"] = err
        if conf is not None: save[f"s{s}_u{u}_k{k}_{lr}_c{ci}_conf"] = conf
    for s in SEEDS:
        for u in BATCHES:
            save[f"s{s}_u{u}_y"] = y[R.split(y, batch, u, s)[2]]
    np.savez_compressed(a.out, **save)
    meta = dict(grids=GRID, batches=BATCHES, seeds=SEEDS, fits=len(jobs), convergence_warnings=int(sum(o[3] for o in out)),
                seconds=round(time.time() - t0, 1), versions=dict(sklearn=sklearn.__version__, numpy=np.__version__),
                K_cal=R.K_CAL, candidates=[c[0] for c in R.CANDS], sensors=[c[2] for c in R.CANDS])
    Path(a.meta).write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("fits", "convergence_warnings", "seconds")}))


if __name__ == "__main__":
    main()
