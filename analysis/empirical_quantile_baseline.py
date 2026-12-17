"""Descriptive distribution-free comparison (Supplementary Material, Section C.7).

Distribution-free comparator for the two demand sources: the sample-average-approximation (SAA) newsvendor order at the
critical fractile cu/(cu+co) = 0.8, i.e. the empirical 0.8-quantile of the observed weekly quantities (the smallest order
q such that the empirical distribution function at q is at least 0.8, which is the ceil(0.8 n)-th order statistic of n
observations). The order is clipped to the action set {0, ..., 200} and evaluated with the realised newsvendor loss
4(D-q)+ + (q-D)+ on the recorded target week, on the same windows and with the same product-cluster bootstrap as the
Bayesian arms. Three information sets:

  initial          weeks 0 and 5 (the initial data D0 of every Bayesian arm; n = 2, so the order is the larger count)
  initial_latest   weeks 0, 5 and 14 (D0 plus the latest candidate measurement, t = .9; n = 3, so the order is the maximum)
  all_pre_target   weeks 0 to 14 (every week before the target; n = 15; NOT like-for-like: the Bayesian arms observe only
                   D0 and one chosen candidate week)

For n = 2 and n = 3 the minimiser of the empirical newsvendor loss is unique. For n = 15, 0.8 n = 12 is an integer, so
every order between the 12th and the 13th order statistic minimises it; the policy uses the smallest (the 12th order
statistic), and the loss of the largest minimiser (the 13th, clipped) is reported as 'largest_minimiser'.

Effects are reported in units of each source's no-measurement mean loss S. If the per-instance rows of the crossed-arm
analysis (retail) and of the dispersion analysis (second source) are given, the script also
  (i)   checks that the realised loss formula reproduces the archived 'none' and fixed-design regrets of every window and
        that S equals the archived value;
  (ii)  reports paired contrasts against the Poisson EVSI arm with 95% product-cluster bootstrap intervals (10,000
        resamples);
  (iii) lists the mean loss (units of S) of every one-measurement arm found in the rows of that source (every condition
        and method except no measurement, the hindsight-optimal action 'full_information' and the truth-based arms
        'true_model_bayes' and 'full_eig_correct', which have no meaning on recorded data), with the minimum, and states
        for each information set whether the SAA order has a lower mean loss than every listed arm;
  (iv)  reports paired same-week contrasts of the three-count order (initial_latest, which always uses week 14) against
        the fixed-time t = .9 arm ('fixed_8') of the Poisson belief and of the size-10 negative-binomial nominal belief
        (retail: condition 'retail_nbnom' of the component analysis, read only if --retail-extra-rows is given; second
        source: condition 'stw_nb10' of the dispersion analysis).
Optional further run homes (--retail-extra-rows, --second-extra-rows) add their one-measurement arms to the list in (iii);
the summaries (i), (ii) and the S value use only the primary rows. The bootstraps of (iv) use a separate generator, so the
intervals of (ii) do not depend on which rows are given. Without rows, only the SAA means and their own intervals are
computed, and S is read from the result files.

Usage: python analysis/empirical_quantile_baseline.py --out results/empirical_quantile_baseline.json
          [--retail-rows RUN_HOME_crossed_arms] [--second-rows RUN_HOME_dispersion_analysis]
          [--retail-extra-rows RUN_HOME ...] [--second-extra-rows RUN_HOME ...]
"""
import argparse, json, pathlib, sys
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import run_rows

ROOT = pathlib.Path(__file__).resolve().parents[1]
CU, CO, QMAX, FRACTILE = 4.0, 1.0, 200, 0.8
SOURCES = {'retail': dict(data='retail_instances.json', condition='retail_ps1', task='retail', nb10='retail_nbnom',
                          result=('public_data.json', 'real')),
           'second': dict(data='stw_instances.json', condition='stw_ps1', task='stw', nb10='stw_nb10',
                          result=('dispersion_analysis.json', 'stw'))}
INFO = {'initial': [0, 5], 'initial_latest': [0, 5, 14], 'all_pre_target': list(range(15))}
NOT_ONE_MEASUREMENT = {'none', 'full_information', 'true_model_bayes', 'full_eig_correct'}


def realised_loss(q, d):
    return CU * np.maximum(d - q, 0) + CO * np.maximum(q - d, 0)


def saa_order(samples):
    """Smallest q with empirical CDF >= FRACTILE: the ceil(FRACTILE * n)-th order statistic, clipped to the action set."""
    s = np.sort(np.asarray(samples)); k = int(np.ceil(FRACTILE * len(s))) - 1
    return int(min(max(s[k], 0), QMAX))


def saa_order_largest(samples):
    """Largest minimiser of the empirical newsvendor loss: the (k+1)-th order statistic when FRACTILE * n = k is an integer."""
    s = np.sort(np.asarray(samples)); x = FRACTILE * len(s); k = int(np.ceil(x)) - 1
    if np.isclose(x, round(x)) and k + 1 < len(s): k += 1
    return int(min(max(s[k], 0), QMAX))


def cluster_boot(values, clusters, level, rng, B=10000):
    """Same resampling as the main analyses: resample product clusters, ratio-of-sums mean, percentile interval."""
    values = np.asarray(values, float); clusters = np.asarray(clusters); ids = np.unique(clusters)
    S = np.array([values[clusters == c].sum() for c in ids]); N = np.array([(clusters == c).sum() for c in ids])
    idx = rng.integers(len(ids), size=(B, len(ids))); means = S[idx].sum(1) / N[idx].sum(1); a = (1 - level) / 2
    return [float(np.quantile(means, a)), float(np.quantile(means, 1 - a))]


def load_rows(home, condition=None, task=None):
    """Rows of the last attempt of every job, keyed by (instance_id, method) for one condition, or by
    (condition, instance_id, method) for every condition of one task."""
    by = {}
    for _, rows in run_rows.row_files(home):
        run_rows.require_ok(rows, lambda r: r.get('condition') == condition if condition is not None else r.get('task') == task)
        for r in rows:
            if r.get('status') != 'OK' or 'method' not in r: continue
            if condition is not None:
                if r.get('condition') != condition: continue
                key = (r['instance_id'], r['method'])
            else:
                if r.get('task') != task: continue
                key = (r['condition'], r['instance_id'], r['method'])
            if key in by: raise ValueError(f'duplicate row {key}')
            by[key] = r
    return by


def summary(loss, S):
    k = max(1, int(np.ceil(0.1 * len(loss)))); tail = np.sort(loss)[-k:]
    return dict(mean=float(loss.mean()), mean_over_S=float(loss.mean() / S), median=float(np.median(loss)), worst_decile_mean=float(tail.mean()))


def one_measurement_arms(homes, task, ids, S):
    """Mean loss / S of every one-measurement arm (condition/method) with a row for every window of the source."""
    arms, skipped, origin = {}, [], {}
    for home in homes:
        rows = load_rows(home, task=task); keys = {}
        for (c, i, m) in rows: keys.setdefault((c, m), set()).add(i)
        for (c, m), have in sorted(keys.items()):
            if m in NOT_ONE_MEASUREMENT: continue
            name = f'{c}/{m}'
            if name in arms: raise ValueError(f'arm {name} found in two run homes')
            if not set(ids) <= have: skipped.append(name); continue
            arms[name] = float(np.mean([rows[(c, i, m)]['regret'] for i in ids]) / S); origin[name] = pathlib.Path(home).name
    best = min(arms, key=arms.get)
    return dict(excluded_methods=sorted(NOT_ONE_MEASUREMENT), run_homes=[pathlib.Path(h).name for h in homes], count=len(arms),
                mean_over_S=arms, skipped_incomplete=skipped, minimum=dict(arm=best, mean_over_S=arms[best]))


def analyse(source, rows_home, rng, rng_extra, extra_homes=()):
    spec = SOURCES[source]
    data = json.load(open(ROOT / 'data/processed' / spec['data']))['instances']
    ids = [i['instance_id'] for i in data]; clusters = [i['stock_code'] for i in data]
    weeks = np.array([i['weeks'] for i in data], int); target = np.array([i['target'] for i in data], int)
    assert np.array_equal(weeks[:, 15], target) and np.array_equal(weeks[:, [0, 5]], np.array([i['d0'] for i in data]))
    out = dict(n=len(data), clusters=len(set(clusters)), condition=spec['condition'], S_source=None, checks=None, policies={})
    evsi = None
    if rows_home:
        rows = load_rows(rows_home, spec['condition'])
        none = np.array([rows[(i, 'none')]['regret'] for i in ids]); q_none = np.array([rows[(i, 'none')]['action'] for i in ids])
        evsi = np.array([rows[(i, 'evsi')]['regret'] for i in ids])
        fixed8 = np.array([rows[(i, 'fixed_8')]['regret'] for i in ids]); q_fixed8 = np.array([rows[(i, 'fixed_8')]['action'] for i in ids])
        S = float(none.mean())
        out['checks'] = dict(none_regret_equals_realised_loss=bool(np.allclose(none, realised_loss(q_none, target))),
                             fixed_t09_regret_equals_realised_loss=bool(np.allclose(fixed8, realised_loss(q_fixed8, target))),
                             windows_checked=len(ids), S_from_rows=S)
        if 'target' in rows[(ids[0], 'none')]:
            out['checks']['archived_target_equals_processed_target'] = bool(all(rows[(i, 'none')]['target'] == t for i, t in zip(ids, target)))
        out['S_source'] = 'rows'
        out['evsi'] = summary(evsi, S)
    else:
        f, key = spec['result']; res = json.load(open(ROOT / 'results' / f))
        S = float(next(e['S'] for e in res[key]) if isinstance(res[key], list) else res[key]['S'])
        if isinstance(res[key], list): S = float(next(e['S'] for e in res[key] if e['condition'] == spec['condition']))
        out['S_source'] = f
    out['S'] = S
    losses = {}
    for name, cols in INFO.items():
        q = np.array([saa_order(w[cols]) for w in weeks]); loss = realised_loss(q, target); losses[name] = loss
        p = dict(weeks=cols, like_for_like=name != 'all_pre_target', mean_order=float(q.mean()), mean_target=float(target.mean()),
                 share_order_above_target=float(np.mean(q > target)), **summary(loss, S))
        p['mean_over_S_interval95'] = cluster_boot(loss / S, clusters, .95, rng)
        if evsi is not None:
            d = (loss - evsi) / S
            p['minus_poisson_evsi'] = dict(mean=float(d.mean()), interval95=cluster_boot(d, clusters, .95, rng),
                                           better=float(np.mean(d < 0)), same=float(np.mean(d == 0)), worse=float(np.mean(d > 0)))
        out['policies'][name] = p
    # Post-pass: tie sensitivity, the list of one-measurement arms and the same-week contrasts (separate generator).
    for name, cols in INFO.items():
        q_hi = np.array([saa_order_largest(w[cols]) for w in weeks])
        out['policies'][name]['largest_minimiser'] = dict(share_windows_differing=float(np.mean(q_hi != np.array([saa_order(w[cols]) for w in weeks]))),
                                                         mean_over_S=float(realised_loss(q_hi, target).mean() / S))
    if rows_home:
        arms = one_measurement_arms([rows_home, *extra_homes], spec['task'], ids, S); out['one_measurement_arms'] = arms
        for name in INFO:
            m = out['policies'][name]['mean_over_S']
            out['policies'][name]['below_every_one_measurement_arm'] = bool(m < arms['minimum']['mean_over_S'])
            out['policies'][name]['minus_lowest_one_measurement_arm'] = float(m - arms['minimum']['mean_over_S'])
        loss3 = losses['initial_latest']; same = {}
        refs = {'poisson_fixed_t09': (rows_home, spec['condition'])}
        for h in [rows_home, *extra_homes]:
            if any(r[0] == spec['nb10'] for r in load_rows(h, task=spec['task'])):
                refs['nb10_fixed_t09'] = (h, spec['nb10']); break
        for label, (h, cond) in refs.items():
            rr = load_rows(h, cond); ref = np.array([rr[(i, 'fixed_8')]['regret'] for i in ids])
            assert np.allclose(ref, realised_loss(np.array([rr[(i, 'fixed_8')]['action'] for i in ids]), target))
            d = (loss3 - ref) / S
            same[label] = dict(condition=cond, method='fixed_8', reference_mean_over_S=float(ref.mean() / S), mean=float(d.mean()),
                               interval95=cluster_boot(d, clusters, .95, rng_extra),
                               better=float(np.mean(d < 0)), same=float(np.mean(d == 0)), worse=float(np.mean(d > 0)))
        out['policies']['initial_latest']['minus_same_week_fixed'] = same
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True)
    ap.add_argument('--retail-rows', help='RUN_HOME of configs/crossed_arms.json (per-instance rows)')
    ap.add_argument('--second-rows', help='RUN_HOME of configs/dispersion_analysis.json (per-instance rows)')
    ap.add_argument('--retail-extra-rows', nargs='*', default=[], help='further RUN_HOMEs with retail arms (e.g. component_analysis)')
    ap.add_argument('--second-extra-rows', nargs='*', default=[], help='further RUN_HOMEs with second-source arms')
    a = ap.parse_args(); rng = np.random.default_rng(202610); rng_extra = np.random.default_rng(202620)
    retail = analyse('retail', a.retail_rows, rng, rng_extra, a.retail_extra_rows)
    second = analyse('second', a.second_rows, rng, rng_extra, a.second_extra_rows)
    out = dict(description='Empirical 0.8-quantile (SAA newsvendor) order policies; descriptive', retail=retail, second=second)
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1) + '\n'); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
