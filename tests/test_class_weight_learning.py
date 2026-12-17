"""Verification of the episodic class-weight learning: learned model-class weights from a unit's earlier episodes."""
import json, sys, tempfile, unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'src'))
from acquisition_study import design as v5, real, episodic as ep

C = dict(robust_kappas=[0., .25, .5], robust_sizes=[None, 10], robust_kappas_m=[0., .15, .3], robust_sigma_scales=[.5, 1., 2.])
V = {'ep_L': dict(rule='lik'), 'ep_H1': dict(rule='hedge', eta=1.), 'ep_A1': dict(rule='audit', eta=1.)}
RETAIL = dict(name='retail_ps1', belief_kappa=0., cost=[4., 1.], prior_scale=1., primary=True)

class Priors(unittest.TestCase):
    def test_rules_and_empty_history(self):
        self.assertTrue(all(v is None for v in ep.log_priors([], V, 60.).values()))
        h = [dict(loglik=[-1., -5., -2.], loss=[10., 40., 10.], pred=[12., 5., 20.]), dict(loglik=[-1., -1., -1.], loss=[0., 0., 0.], pred=[0., 0., 0.])]
        lp = ep.log_priors(h, V, 10.)
        np.testing.assert_allclose(lp['ep_L'], [-2., -6., -3.]); np.testing.assert_allclose(lp['ep_H1'], [-1., -4., -1.])
        np.testing.assert_allclose(lp['ep_A1'], [0., -3.5, 0.])  # only realised loss ABOVE the believed risk is penalised
        with self.assertRaises(ValueError): ep.log_priors(h, {'x': dict(rule='nope')}, 1.)

class Sharding(unittest.TestCase):
    def test_sku_shards_partition_windows_and_keep_a_sku_together(self):
        data = real.load('retail'); c = dict(real_block_base=95001, real_shards=90, seeds=[95001])
        shards = [real.sku_indices(dict(c, seeds=[s]), 'retail', s) for s in range(95001, 95001 + 90)]
        self.assertEqual(sorted(i for b in shards for i in b), list(range(len(data['instances']))))
        for b in shards:
            codes = {data['instances'][i]['stock_code'] for i in b}
            self.assertTrue(all(ep.sku_shard(code, 90) == shards.index(b) for code in codes))
        self.assertEqual(real.sku_indices(dict(c, seeds=[95091]), 'retail', 95091), [])
        plan = v5.episode_plan('retail', shards[0], 95001, dict(episodes=8))
        starts = {}
        for i in shards[0]: starts.setdefault(plan[i], []).append(data['instances'][i]['start_week'])
        self.assertTrue(all(s == sorted(s) for s in starts.values()))  # episodes appear in time order within a unit
        self.assertEqual({ep.unit_split(u) for u in plan.values()} <= {'dev', 'test'}, True)
        syn = v5.episode_plan('inventory', [95001 * 10000 + u * 10 + e for u in range(2) for e in range(8)], 95001, dict(episodes=8))
        self.assertEqual(sorted(set(syn.values())), ['95001:0', '95001:1'])

class LearnedArms(unittest.TestCase):
    def test_empty_history_equals_bma_evsi_and_base_arms_are_untouched(self):
        p = real.retail_problem(C, RETAIL, 0); plain = {r['method']: r for r in v5.evaluate_instance('retail', 0, p, RETAIL)}
        p = real.retail_problem(C, RETAIL, 0); hook = dict(unit='u', index=0, split='dev', log_priors=ep.log_priors([], V, 60.43))
        rows = v5.evaluate_instance('retail', 0, p, RETAIL, episodic=hook); m = {r['method']: r for r in rows}
        for k in plain: self.assertEqual((m[k]['design_index'], m[k]['action'], m[k]['regret']), (plain[k]['design_index'], plain[k]['action'], plain[k]['regret']))
        for k in V:
            self.assertEqual((m[k]['design_index'], m[k]['action'], m[k]['regret']), (m['bma_evsi']['design_index'], m['bma_evsi']['action'], m['bma_evsi']['regret']))
            self.assertEqual((m[k]['unit'], m[k]['episode_index'], m[k]['unit_split']), ('u', 0, 'dev'))
        rec = p['episode_record']; L = len(p['robust'])
        self.assertEqual(len(rec['loglik']), L); self.assertTrue(all(x <= 1e-12 for x in rec['loglik']))
        for i, b in enumerate(p['robust']):  # the audit record is model i's own policy: EVSI design, posterior action, realised loss
            w, _ = b.posterior_d0(p['d0']); risks = [v5.acquisition_scores(w, p['outcome_mass'](b, j, w), b.loss, b.astar)[0] for j in range(9)]
            self.assertEqual(rec['design'][i], int(np.argmin(risks))); self.assertAlmostEqual(rec['pred'][i], min(risks), places=9)
            self.assertEqual(rec['loss'][i], float(p['realised_loss'][rec['action'][i]]))
        self.assertAlmostEqual(sum(m['ep_L']['model_weights']), 1., places=12)

    def test_history_moves_weight_away_from_models_with_large_realised_losses(self):
        p = real.retail_problem(C, RETAIL, 1); M = len(p['robust'])
        bad = 2; h = dict(loglik=[0.] * M, loss=[0.] * M, pred=[0.] * M); h['loss'][bad] = 500.; h['loglik'][bad] = -50.
        hook = dict(unit='u', index=1, split='test', log_priors=ep.log_priors([h], V, 60.43))
        m = {r['method']: r for r in v5.evaluate_instance('retail', 1, p, RETAIL, episodic=hook)}
        base = m['bma_evsi']; ref = np.exp(np.array([p['robust'][i].posterior_d0(p['d0'])[1] for i in range(M)])); ref /= ref.sum()
        for k in V: self.assertLess(m[k]['model_weights'][bad], ref[bad] * .01)

    def test_synthetic_inventory_target_is_reproducible_and_loss_vector_is_newsvendor(self):
        cond = dict(name='inv_ep_k0.25_ps1', true_kappa=.25, belief_kappa=0., prior_scale=1., cost=[4., 1.])
        a = v5.inventory_problem(C, cond, 950010003); b = v5.inventory_problem(C, cond, 950010003)
        self.assertEqual(a['target'], b['target']); k = np.arange(len(a['truth_loss']))
        np.testing.assert_allclose(a['realised_loss'], 4 * np.maximum(a['target'] - k, 0) + np.maximum(k - a['target'], 0))
        np.testing.assert_array_equal(a['truth_loss'], b['truth_loss'])  # pre-existing streams unchanged by the new target stream
        self.assertEqual(a['y'], b['y'])

class Driver(unittest.TestCase):
    def test_run_builds_per_unit_histories(self):
        c = dict(C, experiment='v5', topic='daf', stage='poc', split='development', tasks=['inventory'], instances_per_seed=1, seeds=[95001],
                 conditions=dict(inventory=[dict(name='inv_ep_k0.25_ps1', true_kappa=.25, belief_kappa=0., prior_scale=1., cost=[4., 1.], primary=True)]),
                 episodic=dict(tasks=['inventory'], episodes=3, loss_scale=60.43, variants=V))
        with tempfile.TemporaryDirectory() as d:
            rows = list(v5.run(c, Path(d)))
        ok = [r for r in rows if r.get('status') == 'OK' and r['method'] in V]
        self.assertEqual(sorted({r['episode_index'] for r in ok}), [0, 1, 2]); self.assertEqual({r['unit'] for r in ok}, {'95001:0'})
        first = {r['method']: r for r in rows if r.get('status') == 'OK' and r['instance'] == 95001 * 10000 and 'method' in r}
        for k in V: self.assertEqual(first[k]['regret'], first['bma_evsi']['regret'])
        audits = [r for r in rows if r.get('method') == 'model_audit']; self.assertEqual(len(audits), 3)
        self.assertEqual(sum(1 for r in rows if r.get('status') != 'OK'), 0)

if __name__ == '__main__': unittest.main(verbosity=2)
