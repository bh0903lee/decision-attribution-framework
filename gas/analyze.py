"""Gas-sensor array: crossed audit on batch 7 (DAF report, daf/daf_report.py), deployment on batches 8-10 and policies
(Supplementary Material, Section D.5 and Table S36, first calibration draw) at the sensor prices 0.005 and 0.01.

Loss per exposure = 1[wrong gas] + price x (sensors read beyond group A). S = 1 (absolute units), margin delta = 0.01.
Intervals: 10,000 resamples of exposures within batches (seed 20261129), 95%; pooled deployment = size-weighted over batches.
Deployment intervals condition on the systems chosen on the audit batch (each policy's system and the best system in
hindsight are fixed at their point choices) and on the observed batches; only the evaluated exposures are resampled, so a
difference between a policy and the hindsight-best system is [0, 0] when both chose the same system. Effects are printed as
loss x 100 (the margin 0.01 is 1 point on that scale).

Usage: python gas/analyze.py --losses WORK/losses.npz --meta WORK/run_meta.json --out OUT/gas.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "daf"))
import daf_report as DR  # noqa: E402

B, SEED, DELTA, LEVEL = 10_000, 20261129, 0.01, 0.95
AUDIT, DEPLOY = 7, [8, 9, 10]
META = SENS = CANDS = MAIN_SEED = None


def set_meta(path):
    global META, SENS, CANDS, MAIN_SEED
    META = json.loads(Path(path).read_text())
    SENS = np.array(META["sensors"], float); CANDS = META["candidates"]; MAIN_SEED = META["seed"]
GAS_MENU = {
    "N/N": dict(order=1, models=1, measurement="fixed group g0 (best for LR)", decision="LR"),
    "N/C": dict(order=2, models=1, measurement="fixed group g0", decision="SVM"),
    "F/C": dict(order=3, models=1, measurement="fixed group f1 (best for SVM)", decision="SVM"),
    "CN0": dict(order=4, models=2, measurement="confidence cascade on LR", decision="LR"),
    "C/C": dict(order=5, models=2, measurement="confidence cascade on SVM", decision="SVM"),
    "C/N": dict(order=6, models=3, measurement="confidence cascade on SVM", decision="LR"),
}
NAMES = {"CN0": "adaptive sensing with the nominal model (confidence cascade on LR, LR decides)",
         "F/C": "fixed best group for SVM, SVM decides (reference measurement rule under C)"}


def cascade(R, conf, pr):
    """Contextual measurement rule of one decision model, fit on its held-out (risk) episodes: stop after X0 when the
    X0-only model's confidence max_y p(y|X0) is at least tau, otherwise acquire candidate j. The fixed rules are the
    limits tau = -inf (always stop) and tau = +inf (always j), so they are nested. Returns (tau, j, held-out loss)."""
    grid = np.unique(np.quantile(conf, np.linspace(0, 1, 201)))
    best = (float(np.mean(R[:, 0])), -np.inf, 1)                      # always stop
    for j in range(1, R.shape[1]):
        lj = float(np.mean(R[:, j] + pr[j]))
        if lj < best[0] - 1e-12:
            best = (lj, np.inf, j)                                    # always acquire j
        for tau in grid:
            l = float(np.mean(np.where(conf >= tau, R[:, 0], R[:, j] + pr[j])))
            if l < best[0] - 1e-12:
                best = (l, float(tau), j)
    return best[1], best[2], best[0]


def systems(Z, t, price, seed):
    """Per-episode loss of every system at target batch t."""
    pr = price * SENS
    pre = f"s{seed}_t{t}_"
    T0, T1 = Z[pre + "T0"], Z[pre + "T1"]
    L0, L1 = T0 + pr, T1 + pr
    R0, R1 = Z[pre + "R_h0"], Z[pre + "R_h1"]
    g0 = int(np.argmin(R0.mean(0) + pr)); f1 = int(np.argmin(R1.mean(0) + pr))
    tau1, j1, _ = cascade(R1, Z[pre + "conf_risk_h1"], pr); tau0, j0, _ = cascade(R0, Z[pre + "conf_risk_h0"], pr)
    ch1 = np.where(Z[pre + "conf_h1"] >= tau1, 0, j1); ch0 = np.where(Z[pre + "conf_h0"] >= tau0, 0, j0)
    i = np.arange(len(T0))
    S = {"N/N": L0[:, g0], "N/C": L1[:, g0], "C/N": L0[i, ch1], "C/C": L1[i, ch1], "CN0": L0[i, ch0]}
    S["F/C"] = L1[:, f1]          # equals N/C when the two fixed choices coincide
    err = {"N/N": T0[:, g0], "N/C": T1[:, g0], "C/N": T0[i, ch1], "C/C": T1[i, ch1], "CN0": T0[i, ch0], "F/C": T1[:, f1]}
    nsens = {"N/N": np.full(len(i), SENS[g0]), "N/C": np.full(len(i), SENS[g0]), "C/N": SENS[ch1], "C/C": SENS[ch1],
             "CN0": SENS[ch0], "F/C": np.full(len(i), SENS[f1])}
    ref = {"X0 only, LR": L0[:, 0], "X0 only, SVM": L1[:, 0], "all 16 sensors, LR": L0[:, -1], "all 16 sensors, SVM": L1[:, -1]}
    info = dict(g0=CANDS[g0], f1=CANDS[f1], g1=dict(tau=tau1, acquire=CANDS[j1]), g_CN0=dict(tau=tau0, acquire=CANDS[j0]),
                choice_freq_g1={CANDS[k]: int((ch1 == k).sum()) for k in range(len(CANDS))},
                choice_freq_CN0={CANDS[k]: int((ch0 == k).sum()) for k in range(len(CANDS))})
    return S, err, nsens, ref, info


class WithinBatch:
    """Episode bootstrap within batch: B multinomial count vectors per batch, fixed per batch (shared by all systems)."""

    def __init__(self, sizes, seed=SEED):
        rng = np.random.default_rng(seed)
        self.M = {}
        for t, n in sizes.items():
            idx = rng.integers(n, size=(B, n))
            M = np.zeros((B, n), np.float32)
            for b in range(B):
                M[b] = np.bincount(idx[b], minlength=n)
            self.M[t] = M / n

    def mean(self, vecs):
        """vecs: {t: per-episode values}; returns size-weighted bootstrap means over the batches given."""
        n = {t: self.M[t].shape[1] for t in vecs}; w = sum(n.values())
        return sum(self.M[t] @ np.asarray(v, np.float32) * (n[t] / w) for t, v in vecs.items())


def est(point, draws):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(est=round(float(point), 5), lo=round(float(lo), 5), hi=round(float(hi), 5))


def pooled_point(vecs):
    n = sum(len(v) for v in vecs.values())
    return sum(float(np.sum(v)) for v in vecs.values()) / n


def module_reading_on(boot, Sy, ts):
    """Rule-table reading (total, module reading, flags) on a period, using the within-batch bootstrap."""
    def ci_pct(a, b):
        d = boot.mean({t: Sy[t][a] - Sy[t][b] for t in ts})
        return [100 * x for x in np.percentile(d, [2.5, 97.5])], 100 * pooled_point({t: Sy[t][a] - Sy[t][b] for t in ts})
    pairs = {"total": ("C/C", "N/N"), "D_N": ("N/C", "N/N"), "G_C": ("C/C", "N/C"), "G_N": ("C/N", "N/N"), "D_C": ("C/C", "C/N")}
    cis, means = {}, {}
    for k, (a, b) in pairs.items():
        cis[k], means[k] = ci_pct(a, b)
    I = boot.mean({t: (Sy[t]["C/C"] - Sy[t]["N/C"]) - (Sy[t]["C/N"] - Sy[t]["N/N"]) for t in ts})
    cis["I"] = [100 * x for x in np.percentile(I, [2.5, 97.5])]
    means["I"] = 100 * pooled_point({t: (Sy[t]["C/C"] - Sy[t]["N/C"]) - (Sy[t]["C/N"] - Sy[t]["N/N"]) for t in ts})
    d = 100 * DELTA
    st = DR.total_status(cis["total"], d); s = DR.direction(st)
    flags = dict(interaction=bool(cis["I"][0] > 0 or cis["I"][1] < 0),
                 offsetting_decision_first=bool(DR.offsetting(cis["D_N"], cis["G_C"], d)),
                 offsetting_measurement_first=bool(DR.offsetting(cis["G_N"], cis["D_C"], d)))
    return dict(total_status=st, primary_reading=DR.module_reading(s, cis, d, flags), flags=flags,
                contrasts_x100={k: dict(mean=round(means.get(k, float("nan")), 3), ci95=[round(x, 3) for x in v]) for k, v in cis.items()})


def daf_audit(S, label, delta=DELTA):
    present = {k: v for k, v in S.items()}
    rep = DR.audit(present, np.arange(len(S["N/N"])), 1.0, level=LEVEL, delta=delta, B=B, seed=SEED,
                   menu={k: GAS_MENU[k] for k in present}, label=label, units="loss (misclassification = 1) x 100", cluster_label="exposures")
    # reference measurement rule with the gas pairs: scored rule minus fixed rule for each decision model
    boot = DR.ClusterBootstrap(np.arange(len(S["N/N"])), B, SEED)
    ref = {}
    for dm, (scored, fixed) in {"N (LR)": ("CN0", "N/N"), "C (SVM)": ("C/C", "F/C" if "F/C" in S else "N/C")}.items():
        e = DR.contrast(boot, S[scored], S[fixed], 1.0)
        ref[dm] = dict(scored=scored, fixed=fixed, scored_minus_fixed=DR._strip(e),
                       status=DR.reference_status(DR.ci(e, LEVEL), 100 * delta))
    rep["reference_rule"] = ref
    return DR.to_json(rep)


def analyze(Z, price, seed, boot, full=True, delta=DELTA):
    targets = [AUDIT] + DEPLOY
    Sy, Ey, Ny, Ry, info = {}, {}, {}, {}, {}
    for t in targets:
        Sy[t], Ey[t], Ny[t], Ry[t], info[t] = systems(Z, t, price, seed)
    # candidate menu; F/C is a separate system only when its fixed group differs from g0 on the audit batch
    menu = [k for k in GAS_MENU if k != "F/C" or info[AUDIT]["f1"] != info[AUDIT]["g0"]]
    rep = daf_audit({k: Sy[AUDIT][k] for k in menu}, f"gas batch 7, price {price}/sensor", delta)
    # policies chosen on the audit batch
    aud = {k: float(Sy[AUDIT][k].mean()) for k in menu}
    dep = {k: pooled_point({t: Sy[t][k] for t in DEPLOY}) for k in menu}
    choice = dict(keep="N/N", total_loss="C/C" if aud["C/C"] < aud["N/N"] else "N/N",
                  DAF=rep["recommended"]["system"], same_menu_argmin=min(menu, key=lambda k: (aud[k], GAS_MENU[k]["order"])),
                  oracle=min(menu, key=lambda k: (dep[k], GAS_MENU[k]["order"])))
    out = dict(price_per_sensor=price, calibration_seed=seed, delta=delta, menu=menu, choices=choice,
               daf_recommended=rep["recommended"]["system"], total_status=rep["total_status"],
               primary_reading=rep["primary_reading"], flags=rep["flags"], fixed_choice=info[AUDIT]["g0"])
    if not full:
        out["audit_mean"] = {k: round(v, 5) for k, v in aud.items()}
        out["deploy_pooled_mean"] = {k: round(v, 5) for k, v in dep.items()}
        out["deploy_pooled_by_policy"] = {p: round(dep[k], 5) for p, k in choice.items()}
        out["audit_contrasts_x100"] = {k: dict(mean=round(v["mean"], 3), ci95=[round(x, 3) for x in v["ci95"]])
                                       for k, v in rep["contrasts_pct_S"].items()}
        out["reference_rule"] = {k: v["status"] for k, v in rep["reference_rule"].items()}
        return out
    cells = {}
    for t in targets:
        cells[f"b{t}"] = {}
        for k in list(Sy[t]) + list(Ry[t]):
            v = Sy[t][k] if k in Sy[t] else Ry[t][k]
            c = est(v.mean(), boot.mean({t: v}))
            if k in Ey[t]:
                c.update(error_rate=round(float(Ey[t][k].mean()), 5), mean_sensors_acquired=round(float(Ny[t][k].mean()), 3))
            cells[f"b{t}"][k] = c
    cells["deploy_pooled"] = {k: dict(**est(dep[k], boot.mean({t: Sy[t][k] for t in DEPLOY})),
                                      error_rate=round(pooled_point({t: Ey[t][k] for t in DEPLOY}), 5),
                                      mean_sensors_acquired=round(pooled_point({t: Ny[t][k] for t in DEPLOY}), 3)) for k in menu}
    readings = {f"b{t}": module_reading_on(boot, Sy, [t]) for t in DEPLOY}
    readings["deploy_pooled"] = module_reading_on(boot, Sy, DEPLOY)
    pol = {}
    for p, k in choice.items():
        row = dict(system=k, models=GAS_MENU[k]["models"], audit_b7=est(aud[k], boot.mean({AUDIT: Sy[AUDIT][k]})))
        for t in DEPLOY:
            row[f"deploy_b{t}"] = est(Sy[t][k].mean(), boot.mean({t: Sy[t][k]}))
        row["deploy_pooled"] = est(dep[k], boot.mean({t: Sy[t][k] for t in DEPLOY}))
        row["deploy_pooled_error_rate"] = round(pooled_point({t: Ey[t][k] for t in DEPLOY}), 5)
        row["deploy_pooled_mean_sensors"] = round(pooled_point({t: Ny[t][k] for t in DEPLOY}), 3)
        pol[p] = row
    diffs = {}
    for a, b in [("DAF", "total_loss"), ("DAF", "keep"), ("total_loss", "keep"), ("DAF", "same_menu_argmin"), ("DAF", "oracle")]:
        ka, kb = choice[a], choice[b]
        diffs[f"{a}_minus_{b}"] = est(dep[ka] - dep[kb], boot.mean({t: Sy[t][ka] - Sy[t][kb] for t in DEPLOY}))
    out.update(cells=cells, daf_report_audit_b7=rep, module_readings_deployment=readings, policies=pol, policy_differences=diffs,
               choice_info={f"b{t}": info[t] for t in targets})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--losses", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit(f"{a.out} exists")
    set_meta(a.meta)
    Z = dict(np.load(a.losses))
    sizes = {t: len(Z[f"s{MAIN_SEED}_t{t}_y"]) for t in [AUDIT] + DEPLOY}
    boot = WithinBatch(sizes)
    res = dict(n=sizes, delta=DELTA, S=1.0, reading_level=LEVEL,
               bootstrap=dict(B=B, seed=SEED, scheme="exposures resampled within batch; pooled = size-weighted"),
               run_meta=META)
    res["main"] = analyze(Z, META["main_price"], MAIN_SEED, boot)
    res["full_by_price"] = {str(p): analyze(Z, p, MAIN_SEED, boot) for p in META["prices"] if p != META["main_price"]}
    rep = res["main"]["daf_report_audit_b7"]
    res["checks"] = dict(identity_max_abs_error_audit=rep["identity_max_abs_error"], identity_ok=rep["identity_max_abs_error"] < 1e-9,
                         leakage_check_ok=META.get("leakage_check_ok"), scaler_train_only_ok=META["scaler_train_only_ok"],
                         inputs="128 sensor features only (no batch id, no concentration)",
                         convergence_warnings=META["convergence_warnings"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(DR.to_json(res), indent=1))
    m = res["main"]
    print(rep["report_text"])
    print(json.dumps(dict(choices=m["choices"], policies={p: (v["system"], v["deploy_pooled"]) for p, v in m["policies"].items()},
                          diffs=m["policy_differences"]), indent=0))


if __name__ == "__main__":
    main()
