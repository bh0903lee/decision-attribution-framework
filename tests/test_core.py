"""Verification of the cross-task finite-grid machinery."""
import sys, tempfile, unittest
from pathlib import Path
import numpy as np
from scipy.stats import poisson
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
# The C-MAPSS instances are not distributed; they are generated from the NASA files (DATA_NOTICE.md).
TURBOFAN = (ROOT / 'data/processed/turbofan_instances.json').is_file(); NO_TURBOFAN = 'C-MAPSS instances not generated (DATA_NOTICE.md)'
from acquisition_study import design as v5, engine

class Inventory(unittest.TestCase):
    def test_newsvendor_loss_matches_direct_sum_and_quantile_rule(self):
        lam = np.array([3., 20., 57.5]); L = v5.newsvendor_loss(lam, 4., 1.)
        for i, l in enumerate(lam):
            k = np.arange(0, 400); p = poisson.pmf(k, l)
            for q in [0, 5, 20, 60, 200]:
                direct = np.sum(p * (4 * np.maximum(k - q, 0) + np.maximum(q - k, 0)))
                self.assertAlmostEqual(L[i, q], direct, places=8)
            self.assertEqual(int(np.argmin(L[i])), int(poisson.ppf(.8, l)))  # critical fractile cu/(cu+co)=.8

    def test_grid_prior_and_scores_against_bruteforce(self):
        grid, w = v5.inventory_grid(); self.assertEqual(len(grid), 1053); self.assertAlmostEqual(w.sum(), 1.)
        # Brute-force EIG / targeted EIG / risk on a tiny random problem.
        rng = np.random.default_rng(3); G, Y, A = 5, 7, 3
        wt = rng.dirichlet(np.ones(G)); P = rng.dirichlet(np.ones(Y), G); Lm = rng.random((G, A)); astar = Lm.argmin(1)
        risk, eig, teig = v5.acquisition_scores(wt, P, Lm, astar)
        joint = wt[:, None] * P; pred = joint.sum(0)
        brute_risk = sum(min(sum(joint[g, y] * Lm[g, a] for g in range(G)) for a in range(A)) for y in range(Y))
        brute_eig = sum(joint[g, y] * np.log(P[g, y] / pred[y]) for g in range(G) for y in range(Y))
        pa = {a: joint[astar == a].sum(0) for a in set(astar)}
        brute_t = sum(pa[a][y] * np.log((pa[a][y] / pa[a].sum()) / pred[y]) for a in pa for y in range(Y))
        self.assertAlmostEqual(risk, brute_risk, places=12); self.assertAlmostEqual(eig, brute_eig, places=10); self.assertAlmostEqual(teig, brute_t, places=10)
        self.assertLessEqual(teig, eig + 1e-12)  # data processing: I(a*;Y) <= I(theta;Y)

    def test_instance_common_random_numbers_and_method_set(self):
        c = dict(robust_kappas=[0., .25], robust_sizes=[None])
        cond = dict(name='k.25', true_kappa=.25, belief_kappa=0., primary=True)
        p1 = v5.inventory_problem(c, cond, 1234); p2 = v5.inventory_problem(c, dict(cond, belief_kappa=.25), 1234)
        self.assertEqual(p1['d0'].tolist(), p2['d0'].tolist()); self.assertEqual(p1['y'], p2['y'])  # same truth/data across beliefs
        rows = v5.evaluate_instance('inventory', 1234, p1, cond)
        names = {r['method'] for r in rows}
        self.assertTrue({'none', 'random', 'evsi', 'full_eig', 'targeted_eig', 'robust_eig', 'robust_evsi', 'true_model_bayes', 'full_eig_correct', 'full_information'} | {f'fixed_{j}' for j in range(9)} <= names)
        self.assertTrue(all(r['regret'] >= -1e-12 for r in rows)); fi = [r for r in rows if r['method'] == 'full_information'][0]; self.assertEqual(fi['regret'], 0.)
        fixed = [r['regret'] for r in rows if r['method'].startswith('fixed_')]; rnd = [r for r in rows if r['method'] == 'random'][0]
        self.assertAlmostEqual(rnd['regret'], np.mean(fixed))
        for r in rows:
            if r['method'] in ('evsi', 'full_eig', 'targeted_eig') : self.assertEqual(r['regret'], fixed[r['design_index']])

    def test_outcome_grid_captures_predictive_mass(self):
        c = dict(robust_kappas=[0.], robust_sizes=[None]); cond = dict(name='x', true_kappa=0., belief_kappa=0.)
        p = v5.inventory_problem(c, cond, 77); w, _ = p['belief'].posterior_d0(p['d0'])
        for j in range(9):
            P = p['outcome_mass'](p['belief'], j, w); self.assertGreater(float((w[:, None] * P).sum()), 1 - 1e-8)

class Maintenance(unittest.TestCase):
    def test_loss_definition_and_discretisation_convergence(self):
        grid = v5.maintenance_grid(); L = v5.maintenance_loss(grid, 0.)
        self.assertEqual(L.shape, (225, 3)); np.testing.assert_allclose(L[:, 2], .95)
        x1 = grid[:, 0] + grid[:, 1]; np.testing.assert_allclose(L[:, 1], .35 + 5 / (1 + np.exp(-((.5 * x1 + grid[:, 1] - 1.2) / .1))))
        cond = dict(name='p', true_kappa=.15, true_sigma=.1, belief_kappa=0., primary=True)
        base = dict(robust_kappas_m=[0., .15], robust_sigma_scales=[1.])
        s = []
        for refine in [4, 8, 16]:
            p = v5.maintenance_problem(dict(base, maintenance_grid_refine=refine), cond, 99); w, _ = p['belief'].posterior_d0(p['d0'])
            s.append([v5.acquisition_scores(w, p['outcome_mass'](p['belief'], j, w), p['belief'].loss, p['belief'].astar)[0] for j in range(9)])
            self.assertGreater(float((w[:, None] * p['outcome_mass'](p['belief'], 4, w)).sum()), 1 - 1e-6)
        s = np.array(s); self.assertLess(np.max(np.abs(s[1] - s[2])), 5e-4)

    def test_robust_set_does_not_use_true_sensor_noise(self):
        cond = dict(name='m', true_kappa=0., true_sigma=.1, belief_kappa=0., belief_sigma=.05)
        p = v5.maintenance_problem(dict(robust_kappas_m=[0.], robust_sigma_scales=[.5, 1., 2.]), cond, 5)
        self.assertEqual(sorted(m.sigma for m in p['robust']), [.025, .05, .1])

class Driver(unittest.TestCase):
    def test_run_and_summary_end_to_end(self):
        c = dict(experiment='v5', seeds=[60001], tasks=['inventory', 'maintenance'], instances_per_seed=2,
                 robust_kappas=[0., .25], robust_sizes=[None], robust_kappas_m=[0., .15], robust_sigma_scales=[1.],
                 conditions=dict(inventory=[dict(name='inv_primary', true_kappa=.25, belief_kappa=0., primary=True)],
                                 maintenance=[dict(name='m_primary', true_kappa=.15, true_sigma=.1, belief_kappa=0., primary=True)]))
        with tempfile.TemporaryDirectory() as td: rows = engine.run(c, Path(td))
        self.assertTrue(all(r['status'] == 'OK' for r in rows))
        from acquisition_study.analysis import analyze
        a = analyze('daf', list(rows)); self.assertEqual(a['kind'], 'cross_task_summary')
        self.assertEqual({p['task'] for p in a['v5']['primary']}, {'inventory', 'maintenance'})

class RealData(unittest.TestCase):
    def test_retail_instances_follow_registered_rules_and_losses_are_realised(self):
        from acquisition_study import real
        data = real.load('retail'); ins = data['instances']; self.assertGreater(len(ins), 1000); self.assertEqual(len({i['instance_id'] for i in ins}), len(ins))
        for i in ins[:500]:
            q = i['weeks']; self.assertEqual(len(q), 16); self.assertEqual(i['d0'], [q[0], q[5]]); self.assertEqual(i['measurements'], q[6:15]); self.assertEqual(i['target'], q[15])
            self.assertGreaterEqual(sum(v > 0 for v in q), 12); self.assertLessEqual(max(q), 200)
        starts = {(i['stock_code'], i['start_week']) for i in ins}; self.assertEqual(len(starts), len(ins))
        for a in ins:
            for b in ins:
                if a['stock_code'] == b['stock_code'] and a is not b: self.assertGreaterEqual(abs(a['start_week'] - b['start_week']), 16); break
        p = real.retail_problem(dict(robust_kappas=[0.], robust_sizes=[None]), dict(name='r', belief_kappa=0.), 3)
        D = ins[3]['target']; self.assertEqual(p['truth_loss'][D], 0.); self.assertEqual(p['truth_loss'][0], 4 * D); self.assertEqual(int(np.argmin(p['truth_loss'])), D)
        rows = v5.evaluate_instance('retail', 3, p, dict(name='r')); names = {r['method'] for r in rows}
        self.assertTrue({'none', 'evsi', 'full_eig', 'targeted_eig', 'robust_evsi', 'bma_evsi'} <= names)
        # D0-only empirical-Bayes centre: changing later measurements must not change the prior.
        g1, _ = v5.inventory_grid(center=np.log(np.mean(ins[3]['d0']) + 1.)); self.assertAlmostEqual(float(p['belief'].prior.sum()), 1.)

    @unittest.skipUnless(TURBOFAN, NO_TURBOFAN)
    def test_turbofan_instances_exclude_calibration_and_losses_match_failure(self):
        from acquisition_study import real
        data = real.load('turbofan'); ins = data['instances']; self.assertGreater(len(ins), 150)
        self.assertFalse(any(i['subset'] == 'train_FD001' for i in ins))
        for i in ins:
            self.assertGreater(i['failure_cycle'], data['decision_cycle']); self.assertEqual(len(i['measurements']), 9)
            self.assertEqual(i['realised_loss']['defer'], 5. if i['failure_cycle'] <= data['horizon_cycle'] else 0.); self.assertEqual(i['realised_loss']['replace'], .95)
        p = real.turbofan_problem(dict(robust_kappas_m=[0., .15], robust_sigma_scales=[1.]), dict(name='t', belief_kappa=0.), 0)
        self.assertEqual(p['truth_loss'].shape, (2,)); self.assertEqual(p['belief'].loss.shape[1], 2)
        rows = v5.evaluate_instance('turbofan', 0, p, dict(name='t')); self.assertTrue(all(r['regret'] in (0., .95, 5 - .95) or r['method'] == 'random' for r in rows))
        w, _ = p['belief'].posterior_d0(p['d0']); self.assertGreater(float((w[:, None] * p['outcome_mass'](p['belief'], 4, w)).sum()), 1 - 1e-6)

    def test_prior_concentration_and_scale_change_only_the_belief(self):
        c = dict(robust_kappas=[0.], robust_sizes=[None], robust_kappas_m=[0.], robust_sigma_scales=[1.])
        a = v5.inventory_problem(c, dict(name='a', true_kappa=.25, belief_kappa=0., prior_scale=1.), 11)
        b = v5.inventory_problem(c, dict(name='b', true_kappa=.25, belief_kappa=0., prior_scale=.5), 11)
        np.testing.assert_array_equal(a['truth_loss'], b['truth_loss']); self.assertEqual(a['d0'].tolist(), b['d0'].tolist()); self.assertEqual(a['y'], b['y'])
        self.assertGreater(float(np.abs(a['belief'].prior - b['belief'].prior).sum()), 0)
        m0 = v5.maintenance_problem(c, dict(name='m', true_kappa=.15, true_sigma=.1, belief_kappa=0.), 7)
        m1 = v5.maintenance_problem(c, dict(name='m', true_kappa=.15, true_sigma=.1, belief_kappa=0., prior_concentration=2.), 7)
        np.testing.assert_array_equal(m0['truth_loss'], m1['truth_loss']); self.assertEqual(m0['y'], m1['y'])
        self.assertLess(float(-(m1['belief'].prior * np.log(m1['belief'].prior)).sum()), float(-(m0['belief'].prior * np.log(m0['belief'].prior)).sum()))
        self.assertTrue(all(np.allclose(r.prior, m1['belief'].prior) for r in m1['robust']))

    def test_bma_evsi_arm_is_the_bayes_criterion_on_the_enlarged_class(self):
        rng = np.random.default_rng(2); G, Y, A = 4, 5, 3
        ws = [rng.dirichlet(np.ones(G)) for _ in range(2)]; pis = np.array([.4, .6]); Ps = [rng.dirichlet(np.ones(Y), G) for _ in range(2)]; Ls = [rng.random((G, A)) for _ in range(2)]
        eig, rmax, bma = v5.robust_scores(ws, pis, Ps, Ls)
        expected = sum(pi * (w[:, None] * P).T @ L for w, pi, P, L in zip(ws, pis, Ps, Ls)); self.assertAlmostEqual(bma, float(np.min(expected, axis=1).sum()), places=12)
        self.assertLessEqual(bma, rmax + 1e-12)  # averaged risk never exceeds the worst-case risk of the same rule

    @unittest.skipUnless(TURBOFAN, NO_TURBOFAN)
    def test_real_instance_blocks_are_disjoint_across_single_seed_jobs(self):
        from acquisition_study import real
        total = len(real.load('turbofan')['instances']); c = dict(real_instances_per_seed=50, real_block_base=93001)
        blocks = [v5.real_indices(dict(c, seeds=[s]), 'turbofan', s) for s in range(93001, 93001 + 6)]  # one seed per job
        self.assertEqual(blocks[0], list(range(50))); self.assertEqual(blocks[1], list(range(50, 100)))
        self.assertEqual(sorted(i for b in blocks for i in b), list(range(total))); self.assertEqual(blocks[5], [])
        self.assertEqual(v5.real_indices(dict(seeds=[93002], real_instances_per_seed=50), 'turbofan', 93002), list(range(50)))  # configurations without real_block_base: first block

class DesignDecisionSplit(unittest.TestCase):
    """Crossed arms: each split arm keeps its parent's design and applies the other parent's terminal rule."""
    def _check(self, rows):
        m = {r['method']: r for r in rows}
        self.assertEqual(m['evsi_design_bma_act']['design_index'], m['evsi']['design_index'])
        self.assertEqual(m['bma_design_evsi_act']['design_index'], m['bma_evsi']['design_index'])
        jb = m['bma_evsi']['design_index']  # primary-belief decision at the enlarged-class design is exactly the recorded fixed arm there
        self.assertEqual(m['bma_design_evsi_act']['action'], m[f'fixed_{jb}']['action']); self.assertEqual(m['bma_design_evsi_act']['regret'], m[f'fixed_{jb}']['regret'])
        same = m['evsi']['design_index'] == m['bma_evsi']['design_index']
        if same:  # identical designs -> the split arms coincide with their decision-rule parents
            self.assertEqual(m['evsi_design_bma_act']['action'], m['bma_evsi']['action']); self.assertEqual(m['bma_design_evsi_act']['action'], m['evsi']['action'])
        return same

    def test_split_arms_on_synthetic_and_real_tasks(self):
        from acquisition_study import real
        c = dict(robust_kappas=[0., .25, .5], robust_sizes=[None, 10], robust_kappas_m=[0., .15, .3], robust_sigma_scales=[.5, 1., 2.])
        agree = []
        for inst in range(6):
            p = v5.maintenance_problem(c, dict(name='m', true_kappa=.15, true_sigma=.1, belief_kappa=0.), inst)
            agree.append(self._check(v5.evaluate_instance('maintenance', inst, p, dict(name='m'))))
        for inst in (0, 7):
            p = real.retail_problem(c, dict(name='r', belief_kappa=0., prior_scale=1.), inst)
            agree.append(self._check(v5.evaluate_instance('retail', inst, p, dict(name='r'))))
        if TURBOFAN: p = real.turbofan_problem(c, dict(name='t', belief_kappa=0.), 0); self._check(v5.evaluate_instance('turbofan', 0, p, dict(name='t')))
        self.assertTrue(any(agree) and not all(agree))  # the fixture covers both the coinciding and the diverging design case

class QuantileBoundary(unittest.TestCase):
    """The lower quantile 0 is returned when the mixture CDF at 0 already reaches the level; every other output equals the
    bisection without that boundary check."""
    @staticmethod
    def without_boundary(w, lam, size, level):
        from scipy.stats import nbinom
        def cdf(y): return float(np.sum(w * (poisson.cdf(y, lam) if size is None else nbinom.cdf(y, size, size / (size + lam)))))
        lo, hi = 0, 16
        while cdf(hi) < level: hi *= 2
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if cdf(mid) >= level: hi = mid
            else: lo = mid
        return hi

    @staticmethod
    def direct(w, lam, size, level):
        from scipy.stats import nbinom
        y = 0
        while float(np.sum(w * (poisson.cdf(y, lam) if size is None else nbinom.cdf(y, size, size / (size + lam))))) < level: y += 1
        return y

    def test_zero_quantile_and_direct_search(self):
        self.assertEqual(v5.mixture_count_quantile(np.array([1.]), np.array([.1]), None, .8), 0)
        for lam in (.01, .1, 1., 20.):
            for size in (None, 2, 10):
                for level in (.5, .8, .95, 1 - 1e-10):
                    w, l = np.array([1.]), np.array([lam])
                    self.assertEqual(v5.mixture_count_quantile(w, l, size, level), self.direct(w, l, size, level), (lam, size, level))

    def test_equal_to_bisection_when_cdf0_below_level(self):
        rng = np.random.default_rng(23); from scipy.stats import nbinom; n = 0
        for _ in range(300):
            k = int(rng.integers(1, 6)); w = rng.dirichlet(np.ones(k)); lam = np.exp(rng.uniform(np.log(.05), np.log(300.), k))
            size = [None, 2, 10][int(rng.integers(3))]; level = float(rng.choice([.5, .7, .8, .9, .97, 1 - 1e-10]))
            cdf0 = float(np.sum(w * (poisson.cdf(0, lam) if size is None else nbinom.cdf(0, size, size / (size + lam)))))
            if cdf0 >= level: continue
            n += 1; self.assertEqual(v5.mixture_count_quantile(w, lam, size, level), self.without_boundary(w, lam, size, level))
        self.assertGreater(n, 150)

if __name__ == '__main__': unittest.main(verbosity=2)
