"""The synthetic comparison used the module in legacy/. In the tilted-prior maintenance condition its enlarged-class members use
a uniform prior, whereas src/ gives them the belief prior. This test documents that one difference on an archived instance
(expected values are the archived rows of seed 91001, instance 910010000) and checks that both modules agree elsewhere."""
import importlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ('src', 'legacy'):
    if str(ROOT / sub) not in sys.path: sys.path.insert(0, str(ROOT / sub))
current = importlib.import_module('acquisition_study.design')
legacy = importlib.import_module('acquisition_study_synthetic.design')

CONFIG = json.loads((ROOT / 'configs/synthetic_comparison_test.json').read_text())
INSTANCE = 910010000


def rows(module, name):
    cond = next(c for c in CONFIG['conditions']['maintenance'] if c['name'] == name)
    problem = module.maintenance_problem(CONFIG, cond, INSTANCE)
    return {r['method']: r for r in module.evaluate_instance('maintenance', INSTANCE, problem, cond)}


class SyntheticComparisonModule(unittest.TestCase):
    def test_tilted_prior_condition_reproduces_archive_only_with_legacy_module(self):
        old = rows(legacy, 'm_k0_prior_tilt'); new = rows(current, 'm_k0_prior_tilt')
        self.assertEqual((old['robust_eig']['design_index'], old['robust_eig']['action']), (8, 1))
        self.assertAlmostEqual(old['robust_eig']['regret'], 0.34739703316767173, places=12)
        self.assertEqual((old['robust_evsi']['design_index'], old['robust_evsi']['action']), (0, 2))
        self.assertAlmostEqual(old['robust_evsi']['regret'], 0.9465760533334732, places=12)
        self.assertEqual(new['robust_eig']['action'], 0)
        self.assertEqual(new['robust_eig']['regret'], 0.0)
        for m in ('none', 'evsi', 'full_eig', 'targeted_eig', 'true_model_bayes'):  # arms that do not use the enlarged class
            self.assertEqual((old[m]['design_index'], old[m]['action'], old[m]['regret']), (new[m]['design_index'], new[m]['action'], new[m]['regret']), m)

    def test_primary_maintenance_condition_agrees(self):
        old = rows(legacy, 'm_k0.15_s0.1'); new = rows(current, 'm_k0.15_s0.1')
        self.assertEqual((old['robust_eig']['design_index'], old['robust_eig']['action'], old['robust_eig']['regret']), (8, 1, 0.0))
        self.assertAlmostEqual(old['evsi']['regret'], 0.5811671149507078, places=12)
        for m, r in old.items():
            self.assertEqual((r.get('design_index'), r.get('action'), r.get('regret')), (new[m].get('design_index'), new[m].get('action'), new[m].get('regret')), m)

    def test_design_constants_are_shared(self):
        self.assertEqual(legacy.VERSION, current.VERSION)
        self.assertTrue(set(current.TASK_ID.items()) <= set(legacy.TASK_ID.items()))  # the synthetic tasks keep their stream keys
        self.assertEqual({k: v for k, v in current.STREAM.items() if k in legacy.STREAM}, {k: legacy.STREAM[k] for k in current.STREAM if k in legacy.STREAM})


if __name__ == '__main__':
    unittest.main()
