"""Dispersion-value sensitivity and the second demand source."""
import csv
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from acquisition_study import real, design as v5

C = dict(robust_kappas=[0., .25, .5], robust_sizes=[None, 10])
BASE = dict(name='x_ps1', belief_kappa=0., prior_scale=1., cost=[4., 1.])
RAW = ROOT / 'data/raw/sales_transactions_weekly/Sales_Transactions_Dataset_Weekly.csv'

def by_method(rows): return {r['method']: r for r in rows}

class SecondDemandSource(unittest.TestCase):
    def test_instance_file_obeys_the_retail_window_rule(self):
        d = real.load('stw'); ins = d['instances']; self.assertEqual(d['n_instances'], len(ins)); self.assertEqual(len(ins), 1554)
        self.assertEqual(len({i['instance_id'] for i in ins}), len(ins)); self.assertEqual(d['dropped_target_gt200'], 0)
        self.assertEqual([i['instance_id'] for i in ins], sorted((i['instance_id'] for i in ins), key=lambda s: (s.split(':')[0], int(s.split(':')[1]))))
        for i in ins:
            q = np.array(i['weeks']); self.assertEqual(len(q), 16); self.assertIn(i['start_week'], (0, 16, 32)); self.assertEqual(i['instance_id'], f"{i['stock_code']}:{i['start_week']}")
            self.assertGreaterEqual(int((q[:15] > 0).sum()), 12); self.assertLessEqual(int(q.max()), 200)
            self.assertEqual(i['d0'], [q[0], q[5]]); self.assertEqual(i['measurements'], q[6:15].tolist()); self.assertEqual(i['target'], q[15])

    @unittest.skipUnless(RAW.is_file(), 'raw file is not distributed (see DATA_NOTICE.md)')
    def test_instance_file_equals_an_independent_reading_of_the_raw_table(self):
        # Independent of prepare_real_data.stw(): DictReader by column name, eligibility recomputed with plain Python.
        want = {}
        with open(RAW, newline='') as f:
            for row in csv.DictReader(f):
                s = [int(row[f'W{w}']) for w in range(52)]
                for start in (0, 16, 32):
                    q = s[start:start + 16]
                    if sum(v > 0 for v in q[:15]) >= 12 and max(q[:15]) <= 200 and q[15] <= 200: want[f"{row['Product_Code']}:{start}"] = q
        got = {i['instance_id']: i['weeks'] for i in real.load('stw')['instances']}; self.assertEqual(got, want)
        import hashlib; self.assertEqual(hashlib.sha256(RAW.read_bytes()).hexdigest(), real.load('stw')['raw_sha256'])

    def test_problem_uses_the_same_construction_as_retail(self):
        rec = real.load('stw')['instances'][17]; p = v5.PROBLEMS['stw'](C, BASE, 17); D = rec['target']; k = np.arange(201)
        self.assertEqual(p['instance_id'], rec['instance_id']); self.assertEqual(p['target'], D); self.assertEqual(p['y'], rec['measurements'])
        np.testing.assert_array_equal(p['truth_loss'], 4. * np.maximum(D - k, 0) + np.maximum(k - D, 0)); self.assertFalse(p['truth_saturated'])
        grid, prior = v5.inventory_grid(center=float(np.log(np.mean(rec['d0']) + 1.))); np.testing.assert_allclose(p['belief'].prior, prior)
        self.assertEqual([(m.kappa, m.size) for m in p['robust']], [(k_, s) for k_ in (0., .25, .5) for s in (None, 10)])
        rows = by_method(v5.evaluate_instance('stw', 17, p, BASE))
        for arm in ('none', 'evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act'):
            self.assertAlmostEqual(rows[arm]['regret'], float(p['truth_loss'][rows[arm]['action']]))  # demand: regret is the realised loss

class DispersionValue(unittest.TestCase):
    def test_size_is_the_negative_binomial_shape_with_variance_mean_plus_mean_squared_over_size(self):
        ys = np.arange(0, 4000); mean = np.array([30.])
        for size in (2, 5, 10, 20, 50):
            p = v5.count_pmf_matrix(ys, mean, size)[0]; m = float((p * ys).sum()); v = float((p * (ys - m) ** 2).sum())
            self.assertAlmostEqual(p.sum(), 1., places=10); self.assertAlmostEqual(m, 30., places=6); self.assertAlmostEqual(v, 30. + 900. / size, places=4)

    def test_belief_size_reaches_the_primary_belief_only(self):
        for s in (2, 5, 20, 50):
            p = real.retail_problem(C, dict(BASE, belief_size=s), 9); self.assertEqual(p['belief'].size, s)
            self.assertEqual([(m.kappa, m.size) for m in p['robust']], [(k_, z) for k_ in (0., .25, .5) for z in (None, 10)])

    def test_large_size_recovers_the_poisson_policy(self):
        # NB(size -> infinity) is Poisson: the primary-belief arms must choose the Poisson design and order.
        for task, inst in (('retail', 5), ('retail', 2000), ('stw', 40), ('stw', 900)):
            a = by_method(v5.evaluate_instance(task, inst, v5.PROBLEMS[task](C, BASE, inst), BASE))
            b = by_method(v5.evaluate_instance(task, inst, v5.PROBLEMS[task](C, dict(BASE, belief_size=1e9), inst), BASE))
            for arm in ('none', 'evsi', 'targeted_eig'):
                self.assertEqual((a[arm]['design_index'], a[arm]['action']), (b[arm]['design_index'], b[arm]['action']), (task, inst, arm))

    def test_smaller_size_orders_more_without_measurement(self):
        # Under a 4:1 cost ratio the optimal order is the 0.8 predictive quantile, which grows with dispersion (direction check of the size axis).
        for task, inst in (('retail', 100), ('retail', 3000), ('stw', 300)):
            q = [by_method(v5.evaluate_instance(task, inst, v5.PROBLEMS[task](C, dict(BASE, belief_size=s), inst), BASE))['none']['action'] for s in (50, 20, 10, 5, 2)]
            self.assertEqual(q, sorted(q), (task, inst, q))

    def test_dispersion_grid_class(self):
        cond = dict(BASE, robust_kappas=[0.], robust_sizes=[None, 2, 5, 10, 20, 50]); p = real.retail_problem(C, cond, 12)
        self.assertEqual([(m.kappa, m.size) for m in p['robust']], [(0., s) for s in (None, 2, 5, 10, 20, 50)]); self.assertIsNone(p['belief'].size)
        full = by_method(v5.evaluate_instance('retail', 12, real.retail_problem(C, BASE, 12), BASE)); g = by_method(v5.evaluate_instance('retail', 12, p, cond))
        for arm in ('none', 'evsi', 'targeted_eig', 'full_eig'):  # primary-only arms do not depend on the class
            self.assertEqual((g[arm]['design_index'], g[arm]['action']), (full[arm]['design_index'], full[arm]['action']), arm)

    def test_single_member_class_equals_evsi_with_that_belief(self):
        # Class = {NB(5), kappa 0}: its model-averaged arm is the EVSI policy of a nominal NB(5) belief (links the class axis to the belief_size axis).
        for task, inst in (('retail', 77), ('stw', 500)):
            a = by_method(v5.evaluate_instance(task, inst, v5.PROBLEMS[task](C, dict(BASE, robust_kappas=[0.], robust_sizes=[5]), inst), BASE))
            b = by_method(v5.evaluate_instance(task, inst, v5.PROBLEMS[task](C, dict(BASE, belief_size=5, robust_kappas=[0.], robust_sizes=[5]), inst), BASE))
            self.assertEqual((a['bma_evsi']['design_index'], a['bma_evsi']['action']), (b['evsi']['design_index'], b['evsi']['action']), (task, inst))

class Driver(unittest.TestCase):
    def test_run_covers_the_second_source_and_blocks_do_not_overlap(self):
        import tempfile
        c = dict(C, seeds=[97001, 97002], real_block_base=97001, real_instances_per_seed=2, tasks=['retail', 'stw'], split='test',
                 conditions=dict(retail=[dict(BASE, name='retail_nb5', belief_size=5)], stw=[dict(BASE, name='stw_ps1'), dict(BASE, name='stw_disp', robust_kappas=[0.])]))
        with tempfile.TemporaryDirectory() as d:
            rows = list(v5.run(c, Path(d)))
        ok = [r for r in rows if r.get('status') == 'OK']; self.assertEqual(len(ok), len(rows))
        self.assertEqual({(r['task'], r['condition']) for r in ok}, {('retail', 'retail_nb5'), ('stw', 'stw_ps1'), ('stw', 'stw_disp')})
        ids = [i['instance_id'] for i in real.load('stw')['instances'][:4]]
        self.assertEqual(sorted({r['instance_id'] for r in ok if r['task'] == 'stw'}), sorted(ids))
        self.assertEqual({r['instance_id'] for r in ok if r['task'] == 'stw' and r['seed'] == 97002}, set(ids[2:]))
        for r in ok: self.assertIn('target', r); self.assertIn('truth_saturated', r)
        self.assertEqual(v5.real_indices(dict(c, real_instances_per_seed=50), 'stw', 97001 + 31), list(range(1550, 1554))); self.assertEqual(v5.real_indices(dict(c, real_instances_per_seed=50), 'stw', 97001 + 32), [])

if __name__ == '__main__':
    unittest.main()
