"""Selection stability and margin sensitivity of the recommended system (Section 7.5 of the main text; Supplementary
Material, Sections E.1 and E.2 and Tables S46 and S47).

Audits: the six demand data sets (gift retail, weekly sales, grocery, M5 stores CA_1, TX_1 and WI_1) at the 4:1 cost ratio
with the reference prior, under the model family of the rows given; menus, S, product clusters and reading levels as in
daf/run_reports.py.

(a) Margin sensitivity (Table S47): daf_report.audit with delta = 1, 2, 3 and 5% of S on the same resample matrix; only the
    margin changes.
(b) Selection stability (Table S46): 10,000 outer resamples of the product clusters (seed 20261222 + index of the data set).
    In each resample the selection rule is applied again to the losses of the resampled windows, without refitting any
    model: S is the mean no-measurement loss of the resample, the intervals that the rule needs come from an inner
    bootstrap of the resampled clusters (2,000 resamples, as in daf/audit_deploy.py), and the menu, margin (2% of S),
    reading level and complexity order are those of the full-sample audit. The share of resamples whose recommended system
    equals that of the full sample, and the share whose recommended system has the same number of models, are reported.

The recommendation of the inner bootstrap on the full sample is stored as inner_on_full_sample next to that of
daf_report.audit (stability.point). The two agree in eleven of the twelve audits; on M5 store WI_1 under model family A two
one-model systems are near a tie and the two differ (Supplementary Material, Section E.1).

Usage: python daf/selection_margin.py --runs RUNS --out OUT/selection_margin.json [--family A|B] [--workers 6]
       [--trend-runs RUNS_T] [--periodic-runs RUNS_A] [--trend-runs-family-a RUNS_AT]   (structure variants; README)
Model family B: --runs RUNS --trend-runs RUNS_T --periodic-runs RUNS_A --trend-runs-family-a RUNS_AT
Model family A: --family A --runs RUNS_A --trend-runs RUNS_AT
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import daf_report as D  # noqa: E402
import rows_loader as R  # noqa: E402
import audit_deploy as AD  # noqa: E402

SETS = ('retail', 'stw', 'grocery', 'm5', 'TX_1', 'WI_1')
NAMES = dict(retail='gift retail', stw='weekly sales', grocery='grocery', m5='M5 CA_1', TX_1='M5 TX_1', WI_1='M5 WI_1')
SEED0 = 20261222
DELTAS = (.01, .02, .03, .05)
ARGS = None


def load(ds):
    if ds in ('TX_1', 'WI_1'): return R.add_m5_store_fixed_last_week(R.load_m5_store(ds), ds), .95
    d = R.load(ds, 'ref')
    if ds == 'm5': R.add_m5_fixed_last_week(d)
    return d, R.reading_level(ds, 'ref')


def job(args):
    fam, ds, B, B_in = args
    R.set_runs(ARGS.runs); R.set_variant_runs(ARGS.trend_runs, ARGS.periodic_runs, ARGS.trend_runs_family_a)
    t0 = time.time()
    d, level = load(ds)
    names = sorted(d['systems'], key=lambda k: D.MENU[k]['order']); n = len(names)
    L = {k: np.asarray(v, float) for k, v in d['systems'].items()}; none = np.asarray(d['none'], float)
    out = dict(data_set=NAMES[ds], family=fam, level=level, n=len(none), menu=names, models={k: int(D.MENU[k]['models']) for k in names})
    # (a) margin sensitivity
    boot0 = D.ClusterBootstrap(d['clusters'], D.B_DEFAULT, D.SEED)
    out['delta'] = {}
    for dl in DELTAS:
        rep = D.audit(d['systems'], d['clusters'], d['S'], level=level, delta=dl, boot=boot0)
        out['delta'][f'{100 * dl:g}'] = dict(recommended=rep['recommended']['system'], models=rep['recommended']['models'],
                                             total_status=rep['total_status'], primary_reading=rep['primary_reading'],
                                             safe_set=rep['recommended']['safe_set'], lowest=rep['recommended']['lowest_mean_loss_safe_system'])
    point = out['delta']['2']['recommended']
    # (b) selection stability
    cl = np.asarray(d['clusters']); cids, inv = np.unique(cl, return_inverse=True); K = len(cids)
    Xk = np.stack([np.bincount(inv, weights=L[k], minlength=K) for k in names] + [np.bincount(inv, minlength=K).astype(float),
                                                                                  np.bincount(inv, weights=none, minlength=K)], 1)  # (K, n+2)
    idx = np.random.default_rng(SEED0 + SETS.index(ds)).integers(K, size=(B, K))
    P_in = AD.inner_matrix(K, B_in)
    Y = P_in @ Xk; am = Xk[:, :n].sum(0) / Xk[:, n].sum(); S_a = Xk[:, n + 1].sum() / Xk[:, n].sum()
    out['inner_on_full_sample'] = AD.recommend_inner(Y[:, :n], Y[:, n], S_a, names, list(range(n)), level, am)
    rec = []
    for b in range(B):
        Xb = Xk[idx[b]]; Y = P_in @ Xb; tot = Xb.sum(0)
        rec.append(AD.recommend_inner(Y[:, :n], Y[:, n], tot[n + 1] / tot[n], names, list(range(n)), level, tot[:n] / tot[n]))
    c = Counter(rec); mdl = Counter(out['models'][k] for k in rec)
    out['stability'] = dict(point=point, resamples=B, inner=B_in, seed=SEED0 + SETS.index(ds), clusters=int(K),
                            share_same_system=c[point] / B, share_same_model_count=mdl[out['models'][point]] / B,
                            shares={k: v / B for k, v in c.most_common()}, model_count_shares={str(k): v / B for k, v in sorted(mdl.items())},
                            seconds=round(time.time() - t0, 1))
    print(fam, NAMES[ds], point, round(c[point] / B, 3), round(mdl[out['models'][point]] / B, 3), flush=True)
    return (ds, out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--trend-runs', nargs='+', help='rows of the nominal model without the trend (structure variant; README)')
    ap.add_argument('--periodic-runs', nargs='+', help='rows of model family A, the nominal model without the periodic term (structure variant of model family B)')
    ap.add_argument('--trend-runs-family-a', nargs='+', help='trend variant of model family A (README)')
    ap.add_argument('--family', choices=('A', 'B'), default='B', help='model family of the rows (A: without the within-window periodic term)')
    ap.add_argument('--B', type=int, default=10000); ap.add_argument('--inner', type=int, default=2000)
    ap.add_argument('--workers', type=int, default=6)
    ARGS = ap.parse_args()
    if Path(ARGS.out).exists(): raise SystemExit(f'{ARGS.out} exists')
    with mp.get_context('fork').Pool(ARGS.workers) as pool:
        res = dict(pool.map(job, [(ARGS.family, ds, ARGS.B, ARGS.inner) for ds in SETS], chunksize=1))
    Path(ARGS.out).write_text(json.dumps(D.to_json(dict(description=__doc__.split('\n')[0], family=ARGS.family,
                                                        deltas_pct_S=[100 * x for x in DELTAS], data_sets=res)), indent=1))
