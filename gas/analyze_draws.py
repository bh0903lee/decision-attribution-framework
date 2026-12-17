"""Gas-sensor array over several calibration draws: for each draw the audit of batch 7 chooses the system of every policy,
which is evaluated on batches 8-10 pooled; means over the draws with intervals (Table 8 and Section 7.4 of the main text;
Supplementary Material, Section D.5).

A draw is one seed of the labelled calibration exposures K_t drawn from each target batch (gas/run.py --seeds). Per draw,
the systems, the DAF report of batch 7 and the policy choices are those of gas/analyze.py: keep N/N; total-loss choice
(the lower audit loss of N/N and C/C); DAF recommendation (daf/daf_report.py with the gas menu); lowest audit loss over
the menu; best system in hindsight (lowest pooled deployment loss).

Intervals. The exposures of a batch are indexed over the whole batch; a draw evaluates the batch without its calibration
exposures. One bootstrap resample is one multiplicity vector per batch over all its exposures (10,000 resamples, seed
20261129), shared by every draw, policy and contrast; for a resample, the pooled mean of a draw is the resampled loss of
its evaluated exposures divided by their resampled count, and the statistic is the mean over the draws. The point
estimate is the mean over draws of the pooled loss of each draw. lo, hi: percentile 95% interval of this resampling.
ci95_draws_resampled and ci95_two_stage also resample the draws (on the point values, and jointly with the exposures);
sd_over_draws is the standard deviation over draws. Each policy's system is fixed at the draw's point choice. Values are
loss x 100 (the margin 0.01 is 1 point).
The readings of the means over draws (total status, module reading, flags, reference rule, hidden component gain) apply the
rule table to the unrounded ci95_two_stage, the interval of Table 8 (ci_source); lo, hi are the exposure-only interval.

Usage: python gas/analyze_draws.py --losses WORK/losses_draws.npz --meta WORK/run_meta_draws.json --data WORK/gas270.npz
       --out OUT/gas_draws.json [--workers 8]
"""
import argparse, json, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

B, SEED, LEVEL = A.B, A.SEED, A.LEVEL
AUDIT, DEPLOY = A.AUDIT, A.DEPLOY
POLICIES = ("keep", "total_loss", "DAF", "same_menu_argmin", "oracle")
DIFFS = (("DAF", "total_loss"), ("DAF", "same_menu_argmin"), ("DAF", "oracle"), ("DAF", "keep"), ("total_loss", "keep"))
CONTRASTS = {"total": ("C/C", "N/N"), "D_N": ("N/C", "N/N"), "G_C": ("C/C", "N/C"), "G_N": ("C/N", "N/N"), "D_C": ("C/C", "C/N")}
Z = YB = None


def set_meta(path):
    A.set_meta(path)


def calib_mask_same_as_run(y, batch, t, seed, K=10):
    """Calibration exposures K_t of gas/run.py (same generator and K)."""
    rng = np.random.default_rng([seed, t])
    m = np.zeros(len(y), bool)
    for c in range(1, 7):
        idx = np.flatnonzero((batch == t) & (y == c))
        if len(idx):
            m[rng.choice(idx, min(K, len(idx)), replace=False)] = True
    return m


def per_draw(job):
    """One (price, draw): gas/analyze.py summary plus the per-exposure loss vectors of every system on batches 7-10."""
    price, seed = job
    r = A.analyze(Z, price, seed, None, full=False)
    y, batch = YB
    vec, mask = {}, {}
    for t in [AUDIT] + DEPLOY:
        S, _, _, _, _ = A.systems(Z, t, price, seed)
        ev = ((batch == t) & ~calib_mask_same_as_run(y, batch, t, seed))[batch == t]
        assert ev.sum() == len(S["N/N"]) and np.array_equal(y[batch == t][ev], Z[f"s{seed}_t{t}_y"])
        mask[t] = ev
        vec[t] = {k: v for k, v in S.items()}
    return r, vec, mask


class DrawBoot:
    """Multiplicities over all exposures of each batch (B x n_t), one matrix per batch, shared by draws and statistics."""

    def __init__(self, sizes, seed=SEED):
        rng = np.random.default_rng(seed)
        self.M = {}
        for t, n in sizes.items():
            idx = rng.integers(n, size=(B, n))
            M = np.zeros((B, n), np.float32)
            for b in range(B):
                M[b] = np.bincount(idx[b], minlength=n)
            self.M[t] = M

    def stat(self, ts, vals, masks):
        """vals[t]: n_t x D (zeros where not evaluated), masks[t]: n_t x D. Returns (point, B resampled values) of the mean
        over draws of the pooled mean over batches ts."""
        num = sum(vals[t].sum(0) for t in ts); den = sum(masks[t].sum(0) for t in ts)
        point = float(np.mean(num / den))
        bnum = sum(self.M[t] @ vals[t].astype(np.float32) for t in ts)
        bden = sum(self.M[t] @ masks[t].astype(np.float32) for t in ts)
        mat = bnum / bden                                     # B x D: per-draw pooled mean for each resample
        self.last = (num / den, mat)
        return point, mat.mean(1)

    def draw_intervals(self, scale, nd):
        """Intervals that also treat the draws as sampled: resample the draws (D with replacement, fixed index matrix,
        seed SEED + 1) on the point values (draws only) and jointly with the exposure resamples (two-stage)."""
        per, mat = self.last
        D = len(per)
        if getattr(self, "_idx", None) is None or self._idx.shape[1] != D:
            self._idx = np.random.default_rng(SEED + 1).integers(D, size=(B, D))
        draws_only = per[self._idx].mean(1)
        two_stage = np.take_along_axis(mat, self._idx, 1).mean(1)
        self.two_stage = [scale * float(v) for v in np.percentile(two_stage, [2.5, 97.5])]   # unrounded, for the readings
        q = lambda x: [round(scale * float(v), nd) for v in np.percentile(x, [2.5, 97.5])]
        return dict(ci95_draws_resampled=q(draws_only), ci95_two_stage=q(two_stage), sd_over_draws=round(scale * float(np.std(per, ddof=1)), nd))


def est(point, draws, scale=1.0, nd=5):
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(est=round(scale * point, nd), lo=round(scale * float(lo), nd), hi=round(scale * float(hi), nd))


def summarize(price, rows, vecs, masks, boot, sizes):
    D = len(rows)
    ch = [r["choices"] for r in rows]

    def stack(t, getter):
        V = np.zeros((sizes[t], D)); Mk = np.zeros((sizes[t], D))
        for d in range(D):
            V[masks[d][t], d] = getter(d, t); Mk[masks[d][t], d] = 1
        return V, Mk

    out = dict(price_per_sensor=price, draws=D)
    pol = {}
    for p in POLICIES:
        V, Mk = {}, {}
        for t in DEPLOY:
            V[t], Mk[t] = stack(t, lambda d, t: vecs[d][t][ch[d][p]])
        pt, bs = boot.stat(DEPLOY, V, Mk)
        per = [r["deploy_pooled_by_policy"][p] for r in rows]
        pol[p] = dict(deploy_pooled_x100=dict(**est(pt, bs, 100, 3), **boot.draw_intervals(100, 3)), per_draw_mean_x100=round(100 * float(np.mean(per)), 3),
                      systems=dict(Counter(c[p] for c in ch)))
    out["policies"] = pol
    dif = {}
    for a, b in DIFFS:
        V, Mk = {}, {}
        for t in DEPLOY:
            V[t], Mk[t] = stack(t, lambda d, t: vecs[d][t][ch[d][a]] - vecs[d][t][ch[d][b]])
        pt, bs = boot.stat(DEPLOY, V, Mk)
        per = np.array([r["deploy_pooled_by_policy"][a] - r["deploy_pooled_by_policy"][b] for r in rows])
        dif[f"{a}_minus_{b}"] = dict(x100=dict(**est(pt, bs, 100, 3), **boot.draw_intervals(100, 3)), per_draw_x100=[round(100 * x, 3) for x in per],
                                     lower=int((per < -1e-12).sum()), equal=int((np.abs(per) <= 1e-12).sum()),
                                     higher=int((per > 1e-12).sum()), min_x100=round(100 * per.min(), 3), max_x100=round(100 * per.max(), 3))
    out["policy_differences"] = dif
    # crossed contrasts averaged over draws, on the audit batch and on the pooled deployment batches, and their readings
    d = 100 * A.DELTA
    for name, ts in (("audit_b7", [AUDIT]), ("deploy_pooled", DEPLOY)):
        cis, means, extra, ex = {}, {}, {}, {}
        for k, (a, b) in list(CONTRASTS.items()) + [("I", (None, None))]:
            V, Mk = {}, {}
            for t in ts:
                if k == "I":
                    g = lambda d, t: (vecs[d][t]["C/C"] - vecs[d][t]["N/C"]) - (vecs[d][t]["C/N"] - vecs[d][t]["N/N"])
                else:
                    g = lambda d, t, a=a, b=b: vecs[d][t][a] - vecs[d][t][b]
                V[t], Mk[t] = stack(t, g)
            pt, bs = boot.stat(ts, V, Mk)
            e = est(pt, bs, 100, 3); means[k] = 100 * pt; extra[k] = boot.draw_intervals(100, 3); cis[k] = boot.two_stage
            ex[k] = [e["lo"], e["hi"]]
        st = A.DR.total_status(cis["total"], d); s = A.DR.direction(st)
        flags = dict(interaction=bool(cis["I"][0] > 0 or cis["I"][1] < 0),
                     offsetting_decision_first=bool(A.DR.offsetting(cis["D_N"], cis["G_C"], d)),
                     offsetting_measurement_first=bool(A.DR.offsetting(cis["G_N"], cis["D_C"], d)))
        out[f"contrasts_{name}_x100"] = {k: dict(est=round(means[k], 3), lo=ex[k][0], hi=ex[k][1], **extra[k]) for k in means}
        out[f"reading_{name}_of_draw_mean"] = dict(total_status=st, primary_reading=A.DR.module_reading(s, cis, d, flags), flags=flags,
                                                  ci_source="ci95_two_stage")
    # identity on the draw means
        if name == "audit_b7":
            out["identity_max_abs_error_x100"] = max(abs(means["total"] - means["D_N"] - means["G_C"]), abs(means["total"] - means["G_N"] - means["D_C"]))
    # audit batch: mean loss of every system, the nominal cascade variant and the reference measurement rule
    def audit_stat(g):
        V, Mk = stack(AUDIT, g)
        pt, bs = boot.stat([AUDIT], {AUDIT: V}, {AUDIT: Mk})
        e = dict(**est(pt, bs, 100, 3), **boot.draw_intervals(100, 3))
        return e, boot.two_stage
    out["audit_b7_mean_loss_x100"] = {k: audit_stat(lambda d, t, k=k: vecs[d][t][k])[0] for k in ("N/N", "N/C", "C/N", "C/C", "CN0", "F/C")}
    tot_status = out["reading_audit_b7_of_draw_mean"]["total_status"]
    v, ci = audit_stat(lambda d, t: vecs[d][t]["CN0"] - vecs[d][t]["N/N"])
    v["hidden_component_gain"] = bool(ci[1] < -d and A.DR.direction(tot_status) != "gain"); v["ci_source"] = "ci95_two_stage"
    out["audit_b7_CN0_minus_NN_x100"] = v
    ref = {}
    for dm, (sc, fx) in {"N (LR)": ("CN0", "N/N"), "C (SVM)": ("C/C", "F/C")}.items():
        e, ci = audit_stat(lambda d, t, sc=sc, fx=fx: vecs[d][t][sc] - vecs[d][t][fx])
        e["status_of_draw_mean"] = A.DR.reference_status(ci, d); e["ci_source"] = "ci95_two_stage"
        e["status_per_draw"] = dict(Counter(r["reference_rule"][dm] for r in rows))
        ref[dm] = e
    out["audit_b7_reference_rule_x100"] = ref
    out["total_loss_choice_fraction"] = {k: round(v / D, 3) for k, v in sorted(Counter(c["total_loss"] for c in ch).items())}
    out["DAF_choice_fraction"] = {k: round(v / D, 3) for k, v in sorted(Counter(c["DAF"] for c in ch).items())}
    out["DAF_equals_total_loss_fraction"] = round(float(np.mean([c["DAF"] == c["total_loss"] for c in ch])), 3)
    out["DAF_equals_oracle_fraction"] = round(float(np.mean([c["DAF"] == c["oracle"] for c in ch])), 3)
    out["readings_per_draw"] = dict(Counter(f'{r["total_status"]} | {r["primary_reading"]}' for r in rows))
    out["per_draw"] = {str(r["calibration_seed"]): dict(choices=r["choices"], reading=[r["total_status"], r["primary_reading"]],
                                                        deploy_pooled_by_policy=r["deploy_pooled_by_policy"],
                                                        audit_contrasts_x100={k: r["audit_contrasts_x100"][k]["mean"] for k in CONTRASTS})
                       for r in rows}
    return out


def init(losses, data):
    global Z, YB
    Z = dict(np.load(losses)); z = np.load(data); YB = (z["y"], z["batch"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--losses", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prices", type=float, nargs="+", default=[0.005, 0.01])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if Path(a.out).exists(): raise SystemExit(f"{a.out} exists")
    set_meta(a.meta); init(a.losses, a.data)
    seeds = A.META["seeds"]
    jobs = [(p, s) for p in a.prices for s in seeds]
    with Pool(a.workers) as pool:   # fork: workers inherit Z, YB and the metadata
        res = pool.map(per_draw, jobs)
    y, batch = YB
    sizes = {t: int((batch == t).sum()) for t in [AUDIT] + DEPLOY}
    boot = DrawBoot(sizes)
    out = dict(description="gas-sensor array over calibration draws; policies chosen per draw on batch 7, evaluated on batches 8-10 pooled",
               seeds=seeds, n_batch_all_exposures=sizes, delta=A.DELTA, S=1.0,
               bootstrap=dict(B=B, seed=SEED, scheme="exposures resampled within batch over all exposures of the batch; per resample, "
                              "pooled mean of each draw over its evaluated exposures, averaged over draws; percentile 95%"),
               leakage_check_ok=A.META.get("leakage_check_ok"), scaler_train_only_ok=A.META.get("scaler_train_only_ok"),
               convergence_warnings=A.META.get("convergence_warnings"), by_price={})
    for p in a.prices:
        idx = [i for i, j in enumerate(jobs) if j[0] == p]
        out["by_price"][str(p)] = summarize(p, [res[i][0] for i in idx], [res[i][1] for i in idx], [res[i][2] for i in idx], boot, sizes)
    Path(a.out).write_text(json.dumps(A.DR.to_json(out), indent=1))
    for p, v in out["by_price"].items():
        print("price", p)
        for k, x in v["policies"].items(): print("  ", k, x["deploy_pooled_x100"], x["systems"])
        for k, x in v["policy_differences"].items(): print("  ", k, x["x100"], "lower/equal/higher", x["lower"], x["equal"], x["higher"])
        print("  audit contrasts", {k: (x["est"], x["lo"], x["hi"]) for k, x in v["contrasts_audit_b7_x100"].items()})
        print("  reading of draw mean (audit)", v["reading_audit_b7_of_draw_mean"])
        print("  DAF choice fraction", v["DAF_choice_fraction"], "readings", v["readings_per_draw"])


if __name__ == "__main__":
    main()
