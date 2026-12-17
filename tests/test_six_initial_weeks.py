"""Six-initial-week variant of the demand problem (condition option initial_weeks)."""
import json
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'cohort' / 'src'))
from acquisition_study import real, design as v5
from cohort_analysis import model

C = dict(robust_kappas=[0.], robust_sizes=[None])
BASE = dict(name='x', belief_kappa=0., prior_scale=1., cost=[4., 1.])

def by_method(rows): return {r['method']: r for r in rows}

class SixInitialWeeks(unittest.TestCase):
    def test_initial_data_times_and_prior_centre(self):
        rec = real.load('retail')['instances'][3]
        two = real.retail_problem(C, BASE, 3); six = real.retail_problem(C, dict(BASE, initial_weeks=6), 3)
        self.assertEqual(list(two['d0']), [rec['weeks'][0], rec['weeks'][5]]); self.assertEqual(list(six['d0']), rec['weeks'][:6])
        self.assertEqual(six['y'], rec['weeks'][6:15]); self.assertEqual(six['target'], rec['weeks'][15])
        grid, prior = v5.inventory_grid(center=float(np.log(np.mean(rec['weeks'][:6]) + 1.)))
        want = np.log(prior) + sum(v5.count_logpmf(rec['weeks'][w], v5.inventory_rate(grid, (w - 5) / 10., 0.), None) for w in range(6))
        want = np.exp(want - want.max()); want /= want.sum()
        np.testing.assert_allclose(six['belief'].posterior_d0(six['d0'])[0], want, rtol=1e-10, atol=1e-300)

    def test_only_six_is_accepted(self):
        for bad in (2, 5, 7, '6'):
            with self.assertRaises(ValueError): real.retail_problem(C, dict(BASE, initial_weeks=bad), 0)

    def test_orders_equal_the_cohort_policies(self):
        """Poisson and NB(10) systems with six initial weeks against the separately written cohort code: order without
        measurement, measured week and order after the measurement."""
        for task, insts in (('retail', (0, 7, 1203)), ('stw', (2, 811))):
            for inst in insts:
                rec = real.load(task)['instances'][inst]; pair = model.PolicyPair(rec['weeks'][:6]); pair.score()
                for name, size in (('P', None), ('N', 10)):
                    cond = dict(BASE, initial_weeks=6, **({} if size is None else dict(belief_size=size)))
                    m = by_method(v5.evaluate_instance(task, inst, v5.PROBLEMS[task](C, cond, inst), cond))
                    j = pair.designs[name]['index']
                    self.assertEqual(m['none']['action'], pair.action(name), (task, inst, name))
                    self.assertEqual(m['evsi']['design_index'], j, (task, inst, name))
                    self.assertEqual(m['evsi']['action'], pair.action(name, j, rec['weeks'][6 + j]), (task, inst, name))

    def test_configuration_covers_every_window_once(self):
        c = json.loads((ROOT / 'configs/six_initial_weeks.json').read_text())
        self.assertEqual((c['tasks'], c['seeds'], c['real_block_base'], c['real_instances_per_seed']), (['retail', 'stw'], list(range(100001, 100091)), 100001, 50))
        for t in ('retail', 'stw'):
            covered = [i for s in c['seeds'] for i in v5.real_indices(c, t, s)]
            self.assertEqual(covered, list(range(len(real.load(t)['instances']))), t)
            self.assertEqual([k['name'] for k in c['conditions'][t]], [f'{t}_w6_ps1'] + [f'{t}_w6_nb{s}' for s in (2, 5, 10, 20, 50)])
            self.assertTrue(all(k['initial_weeks'] == 6 and k['cost'] == [4., 1.] and k['prior_scale'] == 1. for k in c['conditions'][t]))

if __name__ == '__main__':
    unittest.main()
