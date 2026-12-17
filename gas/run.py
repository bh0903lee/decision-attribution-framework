"""Gas-sensor array (Section 7.4 of the main text; Supplementary Material, Section D.5): fit every module per target batch
and write per-exposure losses.

Protocol for a target batch t (7 = audit, 8-10 = deployment):
  * calibration set K_t: K labelled exposures per gas drawn at random from batch t (seeded); the decision models are
    refit on all earlier batches plus K_t, K_t carrying the same total weight as the earlier batches;
  * evaluation episodes: batch t without K_t;
  * held-out "risk" episodes for the measurement rules are produced by the same protocol one batch earlier (fit on
    batches < t-1 plus K_{t-1}, score batch t-1 without K_{t-1}): per-episode loss of every candidate and the confidence
    max_y p(y | X0) of the X0-only model; the contextual rules (analyze.py) see only X0 through that confidence.
Nothing from the evaluation episodes of batch t (or later batches) enters any fit, scaler or choice made for batch t.

Usage: python gas/run.py --data WORK/gas270.npz --out WORK/losses.npz --meta WORK/run_meta.json [--n-jobs 8]
       python gas/run.py --data WORK/gas270.npz --out WORK/losses_draws.npz --meta WORK/run_meta_draws.json --seeds $(seq 261130 261149)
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

N_JOBS = 8
K_CAL = 10                       # calibration exposures per gas in each batch
PRICES = [0.005, 0.01]           # price per sensor read (misclassification cost = 1)
MAIN_PRICE = 0.005


def block(s):
    return list(range(8 * (s - 1), 8 * s))


# Four groups of four sensors with near-identical responses (the array holds four units of each of four sensor types;
# grouping checked on batch 1 in group_check()).
GROUPS = {"A": [1, 2, 9, 10], "B": [3, 4, 11, 12], "C": [5, 6, 13, 14], "D": [7, 8, 15, 16]}
GCOLS = {g: sum((block(s) for s in v), []) for g, v in GROUPS.items()}
X0 = GCOLS["A"]                                        # initial information: group A (4 sensors, 32 features)
CANDS = [("none", [], 0), ("B", GCOLS["B"], 4), ("C", GCOLS["C"], 4), ("D", GCOLS["D"], 4),
         ("BCD", GCOLS["B"] + GCOLS["C"] + GCOLS["D"], 12)]   # candidate measurements: (name, extra columns, sensors)
J = len(CANDS)


def make_h0():
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))


def make_h1():
    return make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale", probability=True, random_state=0))


MAKE = {"h0": make_h0, "h1": make_h1}


def slog(A):
    return np.sign(A) * np.log1p(np.abs(A))


def calib_mask(y, batch, t, seed):
    rng = np.random.default_rng([seed, t])
    m = np.zeros(len(y), bool)
    for c in range(1, 7):
        idx = np.flatnonzero((batch == t) & (y == c))
        if len(idx):
            m[rng.choice(idx, min(K_CAL, len(idx)), replace=False)] = True
    return m


def split(y, batch, t, seed):
    """Training mask, weights and evaluation mask for target batch t."""
    cm = calib_mask(y, batch, t, seed)
    win = batch < t
    tr = win | cm
    w = np.where(cm, win.sum() / cm.sum(), 1.0)[tr]
    ev = (batch == t) & ~cm
    return tr, w, ev


def fit_predict(learner, Xa, ya, wa, Xb):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", ConvergenceWarning)
        m = MAKE[learner]()
        m.fit(Xa, ya, **{m.steps[-1][0] + "__sample_weight": wa})
    conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
    scaler_ok = bool(np.allclose(m.steps[0][1].mean_, Xa.mean(0)))
    return m.predict(Xb), m.predict_proba(Xb).max(1), conv, scaler_ok, m


def group_check(Xraw, batch):
    """GROUPS are the correlation groups of the steady-state response on batch 1 (training data only)."""
    F = slog(Xraw[batch == 1][:, 0::8])
    Cm = np.corrcoef(F.T)
    within = [Cm[i - 1, j - 1] for v in GROUPS.values() for i in v for j in v if i < j]
    between = [Cm[i - 1, j - 1] for g, v in GROUPS.items() for h, w in GROUPS.items() if g < h for i in v for j in w]
    return dict(min_within=round(float(min(within)), 3), mean_within=round(float(np.mean(within)), 3),
                mean_between=round(float(np.mean(between)), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, nargs="+", default=[7, 8, 9, 10])
    ap.add_argument("--seed", type=int, default=261130, help="seed of the labelled exposures drawn from each target batch")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="several calibration draws (for gas/analyze_draws.py), e.g. 261130 ... 261149; overrides --seed")
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--n-jobs", type=int, default=N_JOBS)
    a = ap.parse_args()
    a.seeds = a.seeds or [a.seed]
    a.seed = a.seeds[0]
    for f in (a.out, a.meta):
        if Path(f).exists(): raise SystemExit(f"{f} exists")
    z = np.load(a.data)
    X, y, batch = slog(z["X"]), z["y"], z["batch"]
    assert X.shape[1] == 128   # sensor features only: batch id and concentration are never inputs
    jobs = [(seed, t, k, lr, kind) for seed in a.seeds for t in a.targets for k in range(J) for lr in ("h0", "h1")
            for kind in ("risk", "test")]

    def job(seed, t, k, lr, kind):
        c = X0 + CANDS[k][1]
        tr, w, ev = split(y, batch, t - 1 if kind == "risk" else t, seed)
        p, conf, conv, ok, m = fit_predict(lr, X[tr][:, c], y[tr], w, X[ev][:, c])
        leak = None
        if k == 0:
            # leakage test for the confidence used by the contextual rules: permute every non-X0 column across the
            # evaluation episodes; the X0-only model's confidence must not change
            rng = np.random.default_rng(0)
            Xp = X[ev].copy(); perm = rng.permutation(len(Xp)); other = [q for q in range(128) if q not in X0]
            Xp[:, other] = Xp[perm][:, other]
            leak = bool(np.array_equal(m.predict_proba(Xp[:, X0]).max(1), conf)) and m.n_features_in_ == 32
        return (seed, t, k, lr, kind), ((p != y[ev]).astype(np.int8), conf), conv, ok, leak

    out = Parallel(n_jobs=a.n_jobs)(delayed(job)(*j) for j in jobs)
    E = {key: e[0] for key, e, _, _, _ in out}
    CONF = {key: e[1] for key, e, _, _, _ in out if key[2] == 0}
    conv = int(sum(c for _, _, c, _, _ in out)); scaler_ok = all(o for _, _, _, o, _ in out)
    leak_ok = all(l for _, _, _, _, l in out if l is not None)
    print(f"fits done, convergence warnings {conv}", flush=True)
    meta = dict(protocol="models refitted per target batch on all earlier batches and K labelled exposures per gas of the target batch; "
                         "upgraded measurement rule = confidence cascade", leakage_check_ok=leak_ok,
                K_cal=K_CAL, groups=GROUPS, group_check_batch1=group_check(z["X"], batch), x0="group A",
                candidates=[c[0] for c in CANDS], sensors=[c[2] for c in CANDS], prices=PRICES, main_price=MAIN_PRICE,
                targets=a.targets, seed=a.seed, **(dict(seeds=a.seeds) if len(a.seeds) > 1 else {}), convergence_warnings=conv, scaler_train_only_ok=scaler_ok,
                versions=dict(sklearn=sklearn.__version__))
    save = {}
    for seed in a.seeds:
        for t in a.targets:
            R = {lr: np.stack([E[(seed, t, k, lr, "risk")] for k in range(J)], 1).astype(float) for lr in ("h0", "h1")}
            T = {lr: np.stack([E[(seed, t, k, lr, "test")] for k in range(J)], 1).astype(float) for lr in ("h0", "h1")}
            _, _, ev_r = split(y, batch, t - 1, seed); tr_t, _, ev = split(y, batch, t, seed)
            assert not (tr_t & ev).any()
            pre = f"s{seed}_t{t}_"
            save[pre + "T0"], save[pre + "T1"], save[pre + "y"] = T["h0"], T["h1"], y[ev]
            for lr in ("h0", "h1"):
                save[pre + f"R_{lr}"] = R[lr]                       # held-out losses (risk episodes), n_r x J
                save[pre + f"conf_risk_{lr}"] = CONF[(seed, t, 0, lr, "risk")]
                save[pre + f"conf_{lr}"] = CONF[(seed, t, 0, lr, "test")]
            if seed == a.seeds[0]:
                meta.setdefault("risk_label_mean", {})[str(t)] = {lr: dict(zip([c[0] for c in CANDS], R[lr].mean(0).round(4).tolist())) for lr in R}
                meta.setdefault("test_error_mean", {})[str(t)] = {lr: dict(zip([c[0] for c in CANDS], T[lr].mean(0).round(4).tolist())) for lr in T}
                meta.setdefault("n", {})[str(t)] = dict(train_window=int((batch < t).sum()), calibration=int((tr_t & (batch == t)).sum()),
                                                        risk_episodes=int(ev_r.sum()), evaluation=int(ev.sum()))
    np.savez_compressed(a.out, **save)
    Path(a.meta).parent.mkdir(parents=True, exist_ok=True)
    Path(a.meta).write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("group_check_batch1", "n", "test_error_mean", "risk_label_mean")}, indent=0))
    print("leakage ok:", leak_ok, "scaler ok:", scaler_ok)


if __name__ == "__main__":
    main()
