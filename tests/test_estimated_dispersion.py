"""Nominal belief whose dispersion is estimated from pre-decision data."""
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from acquisition_study import real, design as v5

C = dict(robust_kappas=[0., .25, .5], robust_sizes=[None, 10])
BASE = dict(name='x', belief_kappa=0., prior_scale=1., cost=[4., 1.])

def by_method(rows): return {r['method']: r for r in rows}

class Estimator(unittest.TestCase):
    def test_index_formula_by_hand(self):
        idx, m = real.dispersion_index([[4, 6, 5], [10, 10]])
        self.assertAlmostEqual(idx, (4 + 1 + 0) / (10 + 11 + 20)); self.assertAlmostEqual(m, (10 + 11 + 20) / (2 * 3))
        self.assertTrue(np.isnan(real.dispersion_index([[3]])[0])); self.assertTrue(np.isnan(real.dispersion_index([[0, 0, 0]])[0]))

    def test_index_is_one_for_poisson_and_recovers_nb_size(self):
        rng = np.random.default_rng(1)
        q = [rng.poisson(20 + 10 * np.sin(np.arange(200) / 30)) for _ in range(50)]  # slowly varying mean: not dispersion
        self.assertAlmostEqual(real.dispersion_index(q)[0], 1., delta=.03)
        for size in (2, 5, 10, 20):
            q = [rng.negative_binomial(size, size / (size + 30.), 400) for _ in range(20)]; idx, m = real.dispersion_index(q)
            self.assertAlmostEqual(m / (idx - 1), size, delta=.15 * size)

    def test_snapping(self):
        # implied size = mean/(index-1); cut points sqrt(10), sqrt(50), sqrt(200), sqrt(1000), 100
        for raw, want in ((.5, 2), (3.1, 2), (3.2, 5), (7.0, 5), (7.1, 10), (14.1, 10), (14.2, 20), (31.6, 20), (31.7, 50), (99., 50), (101., None)):
            self.assertEqual(real.snap_size(1 + 10. / raw, 10.), want, raw)
        self.assertIsNone(real.snap_size(1., 10.)); self.assertIsNone(real.snap_size(.7, 10.)); self.assertIsNone(real.snap_size(float('nan'), 0.))

    def test_window_estimator_uses_weeks_0_to_5_only(self):
        for name in ('retail', 'stw'):
            d = real.load(name)
            for rec in d['instances'][:300:7]:
                want = real.snap_size(*real.dispersion_index([rec['weeks'][:6]]))
                self.assertEqual(real.estimated_size(d, rec, 'diff_window'), want)
                alt = dict(rec, weeks=rec['weeks'][:6] + [999] * 10, target=999, measurements=[999] * 9)  # candidate and target weeks do not matter
                self.assertEqual(real.estimated_size(d, alt, 'diff_window'), want)

    def test_history_is_earlier_windows_of_the_same_product(self):
        for name in ('retail', 'stw'):
            d = real.load(name); ins = d['instances']; with_hist = 0
            for rec in ins[::11]:
                h = real.history_sequences(d, rec)
                want = [r['weeks'] for r in sorted((r for r in ins if r['stock_code'] == rec['stock_code'] and r['start_week'] < rec['start_week']), key=lambda r: r['start_week'])]
                self.assertEqual(h, want)  # windows do not overlap, so 'starts earlier' = 'ends before this one starts'
                with_hist += bool(h)
                self.assertEqual(real.estimated_size(d, rec, 'diff_history'), real.snap_size(*real.dispersion_index(want + [rec['weeks'][:6]])))
            self.assertGreater(with_hist, 0)
            first = [r for r in ins if not real.history_sequences(d, r)][:20]
            for rec in first: self.assertEqual(real.estimated_size(d, rec, 'diff_history'), real.estimated_size(d, rec, 'diff_window'))
        with self.assertRaises(ValueError): real.estimated_size(d, ins[0], 'other')

class Engine(unittest.TestCase):
    def test_estimated_belief_equals_the_fixed_size_condition(self):
        # The plug-in condition is the fixed-size condition of the snapped value: every arm is identical, window by window.
        for task, ds in (('retail', 'retail'), ('stw', 'stw')):
            d = real.load(ds); seen = set()
            for inst in range(0, len(d['instances']), 37):
                for est in ('diff_window', 'diff_history'):
                    s = real.estimated_size(d, d['instances'][inst], est)
                    if (s, est) in seen: continue
                    seen.add((s, est))
                    p = v5.PROBLEMS[task](C, dict(BASE, belief_size=est), inst); self.assertEqual(p['belief_size'], s); self.assertEqual(p['belief'].size, s)
                    a = by_method(v5.evaluate_instance(task, inst, p, BASE)); b = by_method(v5.evaluate_instance(task, inst, v5.PROBLEMS[task](C, dict(BASE, belief_size=s), inst), BASE))
                    self.assertEqual(set(a), set(b))
                    for m in a: self.assertEqual((a[m]['design_index'], a[m]['action'], a[m]['regret']), (b[m]['design_index'], b[m]['action'], b[m]['regret']), (task, inst, est, m))
                if len(seen) >= 8: break

    def test_run_records_the_estimated_size(self):
        import tempfile
        c = dict(C, seeds=[98001], real_block_base=98001, real_instances_per_seed=2, tasks=['stw'], split='test',
                 conditions=dict(stw=[dict(BASE, name='stw_hat_w', belief_size='diff_window'), dict(BASE, name='stw_ps1')]))
        with tempfile.TemporaryDirectory() as t:
            rows = [r for r in v5.run(c, Path(t)) if r.get('status') == 'OK']
        d = real.load('stw')
        for r in rows:
            if r['condition'] == 'stw_hat_w': self.assertEqual(r['belief_size_used'], real.estimated_size(d, d['instances'][r['instance']], 'diff_window'))
            else: self.assertNotIn('belief_size_used', r)

if __name__ == '__main__':
    unittest.main()
