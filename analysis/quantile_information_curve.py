"""Distribution-free order under different amounts of information, on the three demand sources (descriptive).

Order = empirical_quantile_baseline.saa_order: the ceil(0.8 n)-th order statistic of the n weekly counts it is given,
clipped to 0..200; loss = realised loss on week 15; S = mean 'none' loss of the source's Poisson condition. Conventions
and bootstrap (95% intervals) in three_sources.py.

  most_recent      information set = the n most recent weeks before the target, weeks 15-n..14, n = 1..15
  initial_history  information set = the first n weeks of the window, weeks 0..n-1, n = 2..15 (n = 15 equals most_recent)
Each point: mean order, mean loss, mean loss / S with interval, median, worst decile, and the paired difference from each
reference arm. Reference arms (each sees weeks 0 and 5 and one chosen week): EVSI of the Poisson nominal belief, EVSI of
the NB(10) nominal belief, BMA-EVSI of the enlarged class, EVSI with the window estimator of the dispersion (retail and
second source: conditions *_hat_w; grocery: assembled per window from the fixed-size conditions, as in
analyze_grocery_dispersion.py). Thresholds per reference arm, on point estimates of means: the smallest n with
mean order loss <= mean arm loss ('first_n') and the smallest n from which this holds for every larger n ('stable_n').

Check (the script stops if it fails): the three information sets of empirical_quantile_baseline.py, {0,5}, {0,5,14} and
{0..14}, give 86.4 / 78.3 / 64.4 % of S on retail and 82.5 / 72.1 / 63.8 % on the second source, with S 60.43 and 10.01.

Usage: python analysis/quantile_information_curve.py --crossed-arms RUN_HOME --components RUN_HOME --dispersion RUN_HOME
           --estimated RUN_HOME --grocery RUN_HOME --grocery-dispersion RUN_HOME --out FILE.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import three_sources as C
import empirical_quantile_baseline as EQ  # definition of the order
from acquisition_study import real

REPORTED = dict(retail=dict(S=60.43, sets=(86.4, 78.3, 64.4)), stw=dict(S=10.01, sets=(82.5, 72.1, 63.8)))
SETS = {'initial': [0, 5], 'initial_latest': [0, 5, 14], 'all_pre_target': list(range(15))}


def grocery_window_estimator(data, recs, ids):
    """EVSI loss under the window estimator, assembled per window from the fixed-size grocery conditions."""
    cells = {k: C.cell('grocery', k) for k in (None, 2, 5, 10, 20, 50)}
    sizes = [real.estimated_size(data, r, 'diff_window') for r in recs]
    return np.array([cells[s][i]['evsi']['regret'] for s, i in zip(sizes, ids)])


def point(weeks, cols, target, S, boot):
    q = np.array([EQ.saa_order(w[cols]) for w in weeks]); loss = C.realised_loss(q, target)
    return q, loss, dict(weeks=[int(c) for c in cols], n=len(cols), **C.summary(loss, S, boot, q))


def thresholds(curve, ref_mean):
    ns = sorted(curve); below = {n: curve[n] <= ref_mean for n in ns}
    first = next((n for n in ns if below[n]), None)
    stable = next((n for n in ns if all(below[m] for m in ns if m >= n)), None)
    return dict(first_n=first, stable_n=stable)


def analyse(source):
    data, recs, ids, weeks = C.load_data(source); target = weeks[:, 15]; boot = C.Boot(ids)
    P = C.cell(source, None); none = C.arr(P, ids, 'none'); S = float(none.mean())
    assert np.allclose(none, C.realised_loss(C.arr(P, ids, 'none', 'action'), target)), "archived 'none' regret differs from the realised loss"
    arms = {'poisson_evsi': C.arr(P, ids, 'evsi'), 'nb10_evsi': C.arr(C.cell(source, 10), ids, 'evsi'), 'bma_evsi': C.arr(P, ids, 'bma_evsi')}
    arms['window_estimator_evsi'] = grocery_window_estimator(data, recs, ids) if source == 'grocery' else C.arr(C.cell(source, 'hat_w'), ids, 'evsi')
    out = dict(n=len(ids), clusters=int(len(boot.cids)), S=S, mean_target=float(target.mean()),
               reference_arms={k: C.summary(v, S, boot) for k, v in arms.items()}, reported_check=None, reported_sets={}, curves={})
    for name, cols in SETS.items():
        _, loss, p = point(weeks, cols, target, S, boot); p['minus_poisson_evsi'] = C.paired(loss, arms['poisson_evsi'], S, boot); out['reported_sets'][name] = p
    if source in REPORTED:
        got = tuple(round(100 * out['reported_sets'][k]['mean_over_S'], 1) for k in SETS); exp = REPORTED[source]
        ok = bool(got == exp['sets'] and round(S, 2) == exp['S']); out['reported_check'] = dict(expected=exp, got=dict(S=S, sets=got), passed=ok)
        if not ok: raise SystemExit(f'{source}: check against the reported information sets failed: {out["reported_check"]}')
    for cname, sets in (('most_recent', {n: list(range(15 - n, 15)) for n in range(1, 16)}), ('initial_history', {n: list(range(n)) for n in range(2, 16)})):
        pts, means = {}, {}
        for n, cols in sets.items():
            _, loss, p = point(weeks, cols, target, S, boot); means[n] = p['mean']
            p['minus_arm'] = {k: C.paired(loss, v, S, boot) for k, v in arms.items()}; pts[str(n)] = p
        out['curves'][cname] = dict(points=pts, thresholds={k: thresholds(means, float(v.mean())) for k, v in arms.items()})
    out['paired_n3_most_recent'] = out['curves']['most_recent']['points']['3']['minus_arm']
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); names = C.add_arguments(ap); ap.add_argument('--out', required=True)
    a = ap.parse_args(); C.configure(a, names)
    res = dict(description='Distribution-free (empirical 0.8-quantile) order by the number of weeks it is given; units of S per source',
               bootstrap=dict(seed=C.BOOT_SEED, resamples=C.B, level=.95))
    for s in C.SOURCES: res[s] = analyse(s)
    with open(a.out, 'x') as f: json.dump(res, f, indent=1)
    for s in C.SOURCES:
        r = res[s]; print(s, 'n', r['n'], 'S', round(r['S'], 4), 'check', r['reported_check'] and r['reported_check']['passed'])
        print('  arms %S:', {k: round(100 * v['mean_over_S'], 2) for k, v in r['reference_arms'].items()})
        for cn, c in r['curves'].items():
            print('  ', cn, ' '.join(f"{n}:{100 * p['mean_over_S']:.1f}" for n, p in c['points'].items())); print('     thresholds', c['thresholds'])
        print('  n=3 recent minus arm:', {k: [round(100 * v['mean'], 2)] + [round(100 * x, 2) for x in v['interval95']] for k, v in r['paired_n3_most_recent'].items()})


if __name__ == '__main__':
    main()
