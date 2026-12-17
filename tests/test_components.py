"""Component analysis (source-of-gain ablations) and the windows excluded for target > 200."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from acquisition_study import real, design as v5

C = dict(robust_kappas=[0., .25, .5], robust_sizes=[None, 10])
BASE = dict(name='retail_ps1', belief_kappa=0., prior_scale=1., cost=[4., 1.])

def by_method(rows): return {r['method']: r for r in rows}

class ClassOverride(unittest.TestCase):
    def test_condition_overrides_the_enlarged_class_and_default_is_unchanged(self):
        p = real.retail_problem(C, BASE, 7); self.assertEqual([(m.kappa, m.size) for m in p['robust']], [(k, s) for k in (0., .25, .5) for s in (None, 10)])
        p = real.retail_problem(C, dict(BASE, robust_sizes=[None]), 7); self.assertEqual([(m.kappa, m.size) for m in p['robust']], [(0., None), (.25, None), (.5, None)])
        p = real.retail_problem(C, dict(BASE, robust_kappas=[0.]), 7); self.assertEqual([(m.kappa, m.size) for m in p['robust']], [(0., None), (0., 10)])
        self.assertIsNone(p['belief'].size); self.assertEqual(real.retail_problem(C, dict(BASE, belief_size=10), 7)['belief'].size, 10)

    def test_degenerate_class_equal_to_the_primary_reproduces_evsi(self):
        # Class = {primary}: model averaging over one member is the primary belief, so every enlarged-class arm must equal EVSI.
        for inst in (0, 11, 300):
            m = by_method(v5.evaluate_instance('retail', inst, real.retail_problem(C, dict(BASE, robust_kappas=[0.], robust_sizes=[None]), inst), BASE))
            for arm in ('bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act'):
                self.assertEqual((m[arm]['design_index'], m[arm]['action']), (m['evsi']['design_index'], m['evsi']['action']), arm)

    def test_primary_only_arms_do_not_depend_on_the_class_and_class_arms_do_not_depend_on_the_primary(self):
        for inst in (3, 40, 1234):
            full = by_method(v5.evaluate_instance('retail', inst, real.retail_problem(C, BASE, inst), BASE))
            for over in (dict(robust_sizes=[None]), dict(robust_kappas=[0.])):
                m = by_method(v5.evaluate_instance('retail', inst, real.retail_problem(C, dict(BASE, **over), inst), BASE))
                for arm in ('none', 'evsi', 'full_eig', 'targeted_eig') + tuple(f'fixed_{j}' for j in range(9)):
                    self.assertEqual((m[arm]['design_index'], m[arm]['action']), (full[arm]['design_index'], full[arm]['action']), arm)
            nb = by_method(v5.evaluate_instance('retail', inst, real.retail_problem(C, dict(BASE, belief_size=10), inst), BASE))
            for arm in ('bma_evsi', 'robust_evsi', 'robust_eig'):
                self.assertEqual((nb[arm]['design_index'], nb[arm]['action']), (full[arm]['design_index'], full[arm]['action']), arm)

class NoSeasonal(unittest.TestCase):
    def test_grid_is_the_gamma_zero_slice_with_the_alpha_beta_marginal(self):
        p = real.retail_problem(C, dict(BASE, no_seasonal=True), 5); b = p['belief']; rec = real.load('retail')['instances'][5]
        grid, prior = v5.inventory_grid(center=float(np.log(np.mean(rec['d0']) + 1.)))
        self.assertEqual(len(b.prior), 13 * 9); self.assertAlmostEqual(b.prior.sum(), 1.)
        marg = prior.reshape(13, 9, 9).sum(2).ravel(); np.testing.assert_allclose(b.prior, marg, rtol=1e-12)
        for m in p['robust']: self.assertEqual(len(m.prior), 117)

    def test_scores_equal_the_full_grid_with_the_seasonal_coefficient_forced_to_zero(self):
        # Independent construction: keep all 1,053 states but zero the gamma column (9 duplicated states per (alpha, beta)).
        inst = 21; p = real.retail_problem(C, dict(BASE, no_seasonal=True), inst); b = p['belief']; w, _ = b.posterior_d0(p['d0'])
        rec = real.load('retail')['instances'][inst]; grid, prior = v5.inventory_grid(center=float(np.log(np.mean(rec['d0']) + 1.))); g0 = grid.copy(); g0[:, 2] = 0.
        lw = np.log(prior) + sum(v5.count_logpmf(rec['d0'][i], v5.inventory_rate(g0, t, 0.), None) for i, t in enumerate(v5.D0_TIMES)); wf = np.exp(lw - np.logaddexp.reduce(lw))
        loss = v5.newsvendor_loss(v5.inventory_rate(g0, 1., 0.), 4., 1.)
        for j in (0, 4, 8):
            P = p['outcome_mass'](b, j, w); ys = np.arange(P.shape[1]); Pf = v5.count_pmf_matrix(ys, v5.inventory_rate(g0, v5.INVENTORY_DESIGNS[j], 0.), None)
            a = v5.acquisition_scores(w, P, b.loss, b.astar); f = v5.acquisition_scores(wf, Pf, loss, np.argmin(loss, 1))
            self.assertAlmostEqual(a[0], f[0], places=8); self.assertAlmostEqual(a[2], f[2], places=8)  # risk and targeted EIG (full EIG differs: duplicated states carry no extra information about theta but the entropy bookkeeping is identical only for the action)
        rows = by_method(v5.evaluate_instance('retail', inst, p, BASE)); self.assertIn('bma_evsi', rows)

class ExcludedWindows(unittest.TestCase):
    def test_gt200_file_holds_exactly_the_windows_the_main_list_dropped(self):
        main = real.load('retail'); ex = real.load('retail_gt200'); ids = {i['instance_id'] for i in main['instances']}
        self.assertEqual(ex['n_instances'], main['dropped_target_gt200']); self.assertEqual(len(ex['instances']), 50); self.assertEqual(ex['raw_sha256'], main['raw_sha256'])
        for i in ex['instances']:
            self.assertGreater(i['target'], 200); self.assertNotIn(i['instance_id'], ids); q = np.array(i['weeks'])
            self.assertGreaterEqual(int((q[:15] > 0).sum()), 12); self.assertLessEqual(int(q[:15].max()), 200)
            self.assertEqual(i['d0'], [q[0], q[5]]); self.assertEqual(i['measurements'], q[6:15].tolist()); self.assertEqual(i['target'], q[15])

    def test_realised_loss_is_defined_above_the_action_set(self):
        p = v5.PROBLEMS['retail_gt200'](C, BASE, 0); D = p['target']; self.assertGreater(D, 200); self.assertTrue(p['truth_saturated'])
        self.assertEqual(len(p['truth_loss']), 201); np.testing.assert_array_equal(p['truth_loss'], 4. * (D - np.arange(201)))  # every order is short
        rows = by_method(v5.evaluate_instance('retail_gt200', 0, p, BASE)); self.assertEqual(rows['full_information']['action'], 200)
        for arm in ('none', 'evsi', 'bma_evsi'):
            self.assertAlmostEqual(rows[arm]['regret'] + 4. * (D - 200), 4. * (D - rows[arm]['action']))  # regret + hindsight minimum = realised loss

class Driver(unittest.TestCase):
    def test_run_covers_new_task_and_conditions_and_records_the_target(self):
        import tempfile
        c = dict(C, seeds=[96001], real_block_base=96001, real_instances_per_seed=2, tasks=['retail', 'retail_gt200'], split='test',
                 conditions=dict(retail=[dict(BASE, name='retail_nosin', no_seasonal=True, primary=False), dict(BASE, name='retail_disp', robust_kappas=[0.], primary=False)],
                                 retail_gt200=[dict(BASE, name='retail_gt200_ps1')]))
        with tempfile.TemporaryDirectory() as d:
            rows = list(v5.run(c, Path(d)))
        ok = [r for r in rows if r.get('status') == 'OK']; self.assertEqual(len(ok), len(rows))
        self.assertEqual({(r['task'], r['condition']) for r in ok}, {('retail', 'retail_nosin'), ('retail', 'retail_disp'), ('retail_gt200', 'retail_gt200_ps1')})
        self.assertEqual(len({r['instance_id'] for r in ok if r['task'] == 'retail_gt200'}), 2)
        for r in ok: self.assertIn('target', r); self.assertEqual(r['target'] > 200, r['task'] == 'retail_gt200')

if __name__ == '__main__':
    unittest.main()
