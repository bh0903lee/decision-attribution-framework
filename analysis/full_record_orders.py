"""No-measurement order of the nominal beliefs given larger sets of initial weeks, on the three demand sources (descriptive).

real.retail_problem places two initial observations at D0_TIMES = (-.5, 0). This script evaluates the same belief with an
arbitrary set I of initial weeks, using the functions of src/acquisition_study/design.py (inventory_grid, inventory_rate,
count_logpmf, newsvendor_loss); it reproduces Belief.posterior_d0 and the no-measurement action of evaluate_instance.

  clock      week w at t = (w - 5)/10 (week 0 -> -0.5, week 5 -> 0, week 14 -> 0.9, target week 15 -> 1)
  prior      centre of the level parameter = log(mean of all counts in I + 1), the rule of the pre-decision cohort
             (cohort_analysis.model.PolicyPair); inventory_grid(center, scale = 1); same family (kappa = 0)
  posterior  prior x product over w in I of pmf(count_w | rate(t_w)); Poisson, or NB(r) for r in {2, 5, 10, 20, 50}
  order      argmin over 0..200 of the posterior-expected loss with newsvendor_loss(rate(t = 1), 4, 1, size = None), i.e.
             Poisson target demand given the rate, as in the headline analyses ('poisson_target', primary). Secondary
             variant 'nb_target': the NB(r) target model in the loss matrix (the target_size option of real.py).
  sets       w0_14 (weeks 0..14; primary), w0_5 (weeks 0..5), w0_5_14 (weeks 0..5 and 14), w0_5only ({0, 5})
Reported per source, belief and set: mean order, mean loss, mean loss / S with 95% interval, median, worst decile, and the
paired differences from the empirical 0.8-quantile order of weeks 0..14, from that of the same weeks, and from the
two-observation order of the same belief. Conventions and bootstrap in three_sources.py.

Checks in every window of the three sources (the script stops without a result file if one fails): (a) with I = {0, 5} the order
equals the archived 'none' action of the Poisson and of the NB(10) nominal belief; (b) with the prior centred on {0, 5}
and the likelihood of weeks {0, 5, 14} it equals the archived 'fixed_8' action (Poisson and NB(10)); (c) with I = weeks
0..5 it equals PolicyPair(weeks[:6]).action('P') and .action('N') of the cohort code.

Usage: python analysis/full_record_orders.py --crossed-arms RUN_HOME --components RUN_HOME --dispersion RUN_HOME
           --grocery RUN_HOME --out FILE.json [--workers N]
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import three_sources as C
import empirical_quantile_baseline as EQ
from acquisition_study import design as v5

SIZES = (None, 2, 5, 10, 20, 50)
SETS = {'w0_5only': [0, 5], 'w0_5': list(range(6)), 'w0_5_14': list(range(6)) + [14], 'w0_14': list(range(15))}
name = lambda s: 'poisson' if s is None else f'nb{s}'


def clock(week): return (week - 5) / 10.


def orders_for(weeks, prior_weeks, lik_weeks, target_variant=True):
    """{belief: {'poisson_target': order, 'nb_target': order}} for the prior centred on prior_weeks and the likelihood of lik_weeks."""
    w = np.asarray(weeks, float); center = float(np.log(w[prior_weeks].mean() + 1.))
    grid, prior = v5.inventory_grid(center=center, scale=1.); lam1 = v5.inventory_rate(grid, 1., 0.)
    lp = np.log(np.maximum(prior, 1e-300)); out = {}
    loss_p = v5.newsvendor_loss(lam1, C.CU, C.CO, size=None)
    for s in SIZES:
        lw = lp + sum(v5.count_logpmf(w[k], v5.inventory_rate(grid, clock(k), 0.), s) for k in lik_weeks)
        post = np.exp(lw - logsumexp(lw)); o = dict(poisson_target=int(np.argmin(post @ loss_p)))
        if s is not None and target_variant: o['nb_target'] = int(np.argmin(post @ v5.newsvendor_loss(lam1, C.CU, C.CO, size=s)))
        out[name(s)] = o
    return out


def eval_window(weeks):
    out = {k: orders_for(weeks, cols, cols) for k, cols in SETS.items()}
    out['check_fixed8'] = orders_for(weeks, [0, 5], [0, 5, 14], target_variant=False)
    return out


def cohort_orders(weeks):
    sys.path.insert(0, str(C.ROOT / 'cohort' / 'src'))
    from cohort_analysis import model
    pair = model.PolicyPair(weeks[:6]); return pair.action('P'), pair.action('N')


def work(weeks):
    return eval_window(weeks), cohort_orders(weeks)


def analyse(source, pool):
    data, recs, ids, weeks = C.load_data(source)
    P, N = C.cell(source, None), C.cell(source, 10); S = float(C.arr(P, ids, 'none').mean())
    target = weeks[:, 15]; boot = C.Boot(ids)
    res = list(pool.map(work, [w.tolist() for w in weeks], chunksize=8)); ev = [r[0] for r in res]; coh = np.array([r[1] for r in res])
    def q(setname, belief, variant='poisson_target'): return np.array([e[setname][belief][variant] for e in ev])
    sub = lambda c, m, f: np.array([c[i][m][f] for i in ids])
    checks = dict(
        a_none_action_poisson=int(np.sum(q('w0_5only', 'poisson') != sub(P, 'none', 'action'))),
        a_none_action_nb10=int(np.sum(q('w0_5only', 'nb10') != sub(N, 'none', 'action'))),
        b_fixed8_action_poisson=int(np.sum(q('check_fixed8', 'poisson') != sub(P, 'fixed_8', 'action'))),
        b_fixed8_action_nb10=int(np.sum(q('check_fixed8', 'nb10') != sub(N, 'fixed_8', 'action'))),
        c_cohort_action_poisson=int(np.sum(q('w0_5', 'poisson') != coh[:, 0])), c_cohort_action_nb10=int(np.sum(q('w0_5', 'nb10') != coh[:, 1])),
        archived_none_regret_equals_realised=bool(np.allclose(sub(P, 'none', 'regret'), C.realised_loss(sub(P, 'none', 'action'), target))), windows=len(ids))
    checks['passed'] = bool(all(v == 0 for k, v in checks.items() if k[:2] in ('a_', 'b_', 'c_')) and checks['archived_none_regret_equals_realised'])
    out = dict(n=len(ids), clusters=int(len(boot.cids)), S=S, checks=checks, saa={}, beliefs={})
    if not checks['passed']: return out
    saa = {}
    for k, cols in SETS.items():
        qq = np.array([EQ.saa_order(w[cols]) for w in weeks]); saa[k] = C.realised_loss(qq, target); out['saa'][k] = dict(weeks=cols, **C.summary(saa[k], S, boot, qq))
    for setname, cols in SETS.items():
        cellout = {}
        for s in SIZES:
            for variant in (('poisson_target',) if s is None else ('poisson_target', 'nb_target')):
                qq = q(setname, name(s), variant); loss = C.realised_loss(qq, target)
                e = dict(**C.summary(loss, S, boot, qq), share_order_above_target=float(np.mean(qq > target)),
                         minus_saa_w0_14=C.paired(loss, saa['w0_14'], S, boot), minus_saa_same_weeks=C.paired(loss, saa[setname], S, boot),
                         minus_two_observation_none_same_belief=C.paired(loss, C.realised_loss(q('w0_5only', name(s), variant), target), S, boot))
                cellout[f'{name(s)}|{variant}'] = e
        out['beliefs'][setname] = dict(weeks=cols, arms=cellout)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); names = C.add_arguments(ap, ('crossed_arms', 'components', 'dispersion', 'grocery'))
    ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=1); a = ap.parse_args(); C.configure(a, names)
    res = dict(description='No-measurement order of the nominal beliefs given larger sets of initial weeks; main target model = poisson_target; units of S per source',
               bootstrap=dict(seed=C.BOOT_SEED, resamples=C.B, level=.95))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for s in C.SOURCES:
            res[s] = analyse(s, pool); print(s, json.dumps(res[s]['checks']), flush=True)
    if not all(res[s]['checks']['passed'] for s in C.SOURCES): raise SystemExit('checks failed; no result file written')
    with open(a.out, 'x') as f: json.dump(res, f, indent=1)
    for s in C.SOURCES:
        r = res[s]
        print(s, 'S', round(r['S'], 4), 'SAA %S', {k: round(100 * v['mean_over_S'], 2) for k, v in r['saa'].items()})
        for setname, c in r['beliefs'].items():
            for k, e in c['arms'].items():
                d = e['minus_saa_w0_14']
                print(f"  {setname:9s} {k:22s} {100 * e['mean_over_S']:7.2f} [{100 * e['mean_over_S_interval95'][0]:.2f}, {100 * e['mean_over_S_interval95'][1]:.2f}]  -SAA15 {100 * d['mean']:+.2f} [{100 * d['interval95'][0]:+.2f}, {100 * d['interval95'][1]:+.2f}]  order {e['mean_order']:.1f}")


if __name__ == '__main__':
    main()
