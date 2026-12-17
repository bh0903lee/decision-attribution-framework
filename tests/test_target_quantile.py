"""NB target model and retuned order fractile as comparators for the NB(10) retail gain (configs/target_quantile.json;
Table S11). Includes regression checks for configurations without the target-model or order-quantile options.

The archived-row checks need the per-instance rows of the per-instance row archive: set ROWS_ARCHIVE to the archive folder (one run home
per experiment, see README); without it they are skipped or replaced by a recomputation."""
import json
import os
import sys
import unittest
from pathlib import Path
import numpy as np
from scipy.stats import nbinom, poisson
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'analysis'))
from acquisition_study import real, design as v5
from run_rows import last_attempts

C = dict(robust_kappas=[0., .25, .5], robust_sizes=[None, 10])
BASE = dict(name='x', belief_kappa=0., prior_scale=1., cost=[4., 1.])
GRID = [round(.70 + .01 * i, 2) for i in range(28)]
SAME_WINDOWS = 'cost_ratio_sensitivity.json'  # same recorded windows and block labels at other cost ratios
NBTGT = dict(BASE, belief_size=10, target_size=10); PTGT = dict(BASE, belief_size=None, target_size=10); QGRID = dict(BASE, order_quantile_grid=GRID)
RETAIL = (0, 7, 100, 777, 1234, 2000, 2500, 3000, 3333, 4000, 4321, 4488); STW = (17, 40, 99, 300, 500, 640, 777, 900, 1000, 1200, 1400, 1553)
CMP = ('design_index', 'action', 'regret'); CLASS_ARMS = ('bma_evsi', 'robust_evsi', 'robust_eig')  # design and order from the class only; evsi_design_bma_act takes the primary's design
DEP = Path(os.environ.get('ROWS_ARCHIVE', '/nonexistent'))
HOMES = {'crossed_arms': DEP / 'crossed_arms', 'component_analysis': DEP / 'component_analysis', 'dispersion_analysis': DEP / 'dispersion_analysis'}
REF = {'retail': dict(poisson=('crossed_arms', 'retail_ps1'), nb10=('component_analysis', 'retail_nbnom')), 'stw': dict(poisson=('dispersion_analysis', 'stw_ps1'), nb10=('dispersion_analysis', 'stw_nb10'))}

def by_method(rows): return {r['method']: r for r in rows}
def tup(r): return tuple(r[k] for k in CMP)
def evaluate(task, inst, cond): return by_method(v5.evaluate_instance(task, inst, v5.PROBLEMS[task](C, cond, inst), cond))

def archived(task, kind, inst):
    """Rows of one window from an archived run home (one seed per job, block = inst // 50 as in design.real_indices; last attempt)."""
    home, cond = HOMES[REF[task][kind][0]], REF[task][kind][1]
    f = Path(list(last_attempts(str(home)).values())[inst // 50]) / 'rows.json'
    return by_method([r for r in json.loads(Path(f).read_text()) if r['task'] == task and r['condition'] == cond and r['instance'] == inst and r.get('status') == 'OK'])

class TargetModel(unittest.TestCase):
    def test_poisson_loss_path_is_unchanged(self):
        lam = np.array([3., 20., 57.5, 140.]); L = v5.newsvendor_loss(lam, 4., 1.)
        np.testing.assert_array_equal(L, v5.newsvendor_loss(lam, 4., 1., size=None))
        D = np.arange(0, 3000)
        for i, l in enumerate(lam):
            p = poisson.pmf(D, l)
            for q in (0, 5, 17, 60, 200): self.assertAlmostEqual(L[i, q], float(np.sum(p * (4. * np.maximum(D - q, 0) + np.maximum(q - D, 0)))), places=6)
        # a condition without the new keys builds the same beliefs and rows as before (keys absent or None are the old path)
        for task, inst in (('retail', 9), ('stw', 33)):
            p0 = v5.PROBLEMS[task](C, BASE, inst); p1 = v5.PROBLEMS[task](C, dict(BASE, target_size=None, order_quantile_grid=None), inst)
            self.assertIsNone(p0['belief'].target_size); self.assertIsNone(p0['belief'].order_quantile_grid)
            np.testing.assert_array_equal(p0['belief'].loss, p1['belief'].loss)
            for m0, m1 in zip(p0['robust'], p1['robust']): np.testing.assert_array_equal(m0.loss, m1.loss); self.assertIsNone(m1.target_size)
            a = evaluate(task, inst, BASE); b = by_method(v5.evaluate_instance(task, inst, p1, BASE)); self.assertEqual(set(a), set(b))
            for m in a:
                self.assertEqual(tup(a[m]), tup(b[m]), (task, inst, m)); self.assertNotIn('order_by_quantile', a[m]); self.assertNotIn('order_by_quantile', b[m])

    def test_nb_target_loss_equals_a_direct_pmf_sum_and_tends_to_poisson(self):
        lam = np.array([3., 20., 57.5, 140.]); D = np.arange(0, 20000); LP = v5.newsvendor_loss(lam, 4., 1.)
        for size in (2, 10):
            L = v5.newsvendor_loss(lam, 4., 1., size=size)
            for i, l in enumerate(lam):
                p = nbinom.pmf(D, size, size / (size + l)); self.assertAlmostEqual(float(p.sum()), 1., places=9)
                for q in (0, 5, 17, 60, 200): self.assertAlmostEqual(L[i, q], float(np.sum(p * (4. * np.maximum(D - q, 0) + np.maximum(q - D, 0)))), places=5)
            self.assertTrue(np.all(np.argmin(L, 1) >= np.argmin(LP, 1)))  # a more diffuse target never lowers the critical-fractile order
        np.testing.assert_allclose(v5.newsvendor_loss(lam, 4., 1., size=1e9), LP, atol=1e-5)
        self.assertEqual(np.argmin(v5.newsvendor_loss(lam, 4., 1., size=1e9), 1).tolist(), np.argmin(LP, 1).tolist())

    def test_target_size_reaches_the_primary_belief_only_and_class_arms_are_unchanged(self):
        p = real.retail_problem(C, NBTGT, 9); q = real.retail_problem(C, BASE, 9)
        self.assertEqual((p['belief'].size, p['belief'].target_size), (10, 10)); self.assertEqual([m.target_size for m in p['robust']], [None] * 6)
        for a, b in zip(p['robust'], q['robust']): np.testing.assert_array_equal(a.loss, b.loss)
        self.assertEqual(real.retail_problem(C, PTGT, 9)['belief'].size, None); self.assertEqual(real.retail_problem(C, PTGT, 9)['belief'].target_size, 10)
        for task, inst in (('retail', 1234), ('stw', 500)):
            ref = evaluate(task, inst, BASE)
            for cond in (NBTGT, PTGT, QGRID):
                rows = evaluate(task, inst, cond)
                for arm in CLASS_ARMS: self.assertEqual(tup(rows[arm]), tup(ref[arm]), (task, inst, cond['name'], arm))
                for arm in CLASS_ARMS: self.assertNotIn('order_by_quantile', rows[arm])

    def test_smaller_target_size_never_lowers_the_no_measurement_order(self):
        for task, inst in (('retail', 100), ('retail', 3000), ('stw', 300)):
            q = [evaluate(task, inst, dict(BASE, target_size=s))['none']['action'] for s in (None, 50, 20, 10, 5, 2)]
            self.assertEqual(q, sorted(q), (task, inst, q))

class OrderQuantile(unittest.TestCase):
    def test_recorded_orders_are_the_predictive_quantiles_and_the_critical_fractile_entry_is_the_standard_order(self):
        for task, insts in (('retail', RETAIL), ('stw', STW)):
            for n, inst in enumerate(insts):
                p = v5.PROBLEMS[task](C, QGRID, inst); b = p['belief']; rows = by_method(v5.evaluate_instance(task, inst, p, QGRID))
                std = archived(task, 'poisson', inst) if all(h.is_dir() for h in HOMES.values()) else (evaluate(task, inst, BASE) if n < 3 else None)
                for arm in v5.PRIMARY_ACT_ARMS:
                    o = rows[arm]['order_by_quantile']; l = rows[arm]['loss_by_quantile']; self.assertEqual(list(o), [str(q) for q in GRID])
                    self.assertEqual(o['0.8'], rows[arm]['action']); self.assertEqual(l['0.8'], rows[arm]['regret'])
                    self.assertEqual([o[k] for k in o], sorted(o[k] for k in o))  # monotone in q
                    for k in o: self.assertEqual(l[k], float(p['truth_loss'][o[k]] - p['truth_loss'].min()))
                    if std is not None: self.assertEqual((o['0.8'], l['0.8'], rows[arm]['design_index']), (std[arm]['action'], std[arm]['regret'], std[arm]['design_index']), (task, inst, arm))
                for arm in ('bma_evsi', 'robust_evsi', 'full_information', 'random'): self.assertNotIn('order_by_quantile', rows[arm])
                # independent recomputation of the predictive quantiles (brute-force mixture CDF, no bisection) for the none and evsi arms
                grid, _ = v5.inventory_grid(center=float(np.log(np.mean(real.load(task)['instances'][inst]['d0']) + 1.)))
                lam1 = v5.inventory_rate(grid, 1., 0.); ys = np.arange(0, 4001)
                for arm in ('none', 'evsi'):
                    w = b.posterior_d0(p['d0'])[0]
                    if arm == 'evsi':
                        j = rows['evsi']['design_index']; w = w * b.density_at(j, p['y'][j]); w = w / w.sum()
                    F = (w[:, None] * poisson.cdf(ys[None, :], lam1[:, None])).sum(0)
                    for q in GRID: self.assertEqual(rows[arm]['order_by_quantile'][str(q)], int(min(np.argmax(F >= q), 200)), (task, inst, arm, q))

    def test_run_records_the_target_size_and_the_fractile_orders_only_for_the_new_keys(self):
        import tempfile
        c = dict(C, seeds=[99001, 99002], real_block_base=99001, real_instances_per_seed=2, tasks=['retail', 'stw'], split='test',
                 conditions=dict(retail=[dict(NBTGT, name='retail_nbtgt10'), dict(QGRID, name='retail_qgrid')], stw=[dict(PTGT, name='stw_ptgt10'), dict(BASE, name='stw_ps1')]))
        with tempfile.TemporaryDirectory() as d: rows = list(v5.run(c, Path(d)))
        ok = [r for r in rows if r.get('status') == 'OK']; self.assertEqual(len(ok), len(rows))
        self.assertEqual({(r['task'], r['condition']) for r in ok}, {('retail', 'retail_nbtgt10'), ('retail', 'retail_qgrid'), ('stw', 'stw_ptgt10'), ('stw', 'stw_ps1')})
        for r in ok:
            if r['condition'] in ('retail_nbtgt10', 'stw_ptgt10'): self.assertEqual(r['target_size'], 10)
            else: self.assertNotIn('target_size', r)
            has = 'order_by_quantile' in r; self.assertEqual(has, r['condition'] == 'retail_qgrid' and r['method'] in v5.PRIMARY_ACT_ARMS, (r['condition'], r['method']))
            if has: self.assertEqual(len(r['order_by_quantile']), 28); self.assertEqual(len(r['loss_by_quantile']), 28)
        self.assertEqual({r['instance'] for r in ok if r['seed'] == 99001}, {0, 1}); self.assertEqual({r['instance'] for r in ok if r['seed'] == 99002}, {2, 3})

@unittest.skipUnless(all(h.is_dir() for h in HOMES.values()), 'per-instance rows of the per-instance row archive (ROWS_ARCHIVE) not available')
class ArchivedRows(unittest.TestCase):
    def test_new_conditions_reproduce_the_archived_rows(self):
        for task, insts in (('retail', (0, 1234, 3000)), ('stw', (17, 500))):
            for inst in insts:
                P = archived(task, 'poisson', inst); N = archived(task, 'nb10', inst)
                a = evaluate(task, inst, NBTGT)
                for arm in CLASS_ARMS: self.assertEqual(tup(a[arm]), tup(P[arm]), (task, inst, 'nbtgt10', arm))
                a0 = evaluate(task, inst, dict(NBTGT, target_size=None))  # variant A without the NB target = the archived NB(10) nominal belief
                for arm in N: self.assertEqual(tup(a0[arm]), tup(N[arm]), (task, inst, 'nb10', arm))
                b = evaluate(task, inst, QGRID)  # Poisson belief with the grid = the archived Poisson rows, every arm
                for arm in P:
                    self.assertEqual(tup(b[arm]), tup(P[arm]), (task, inst, 'qgrid', arm))
                    if arm in v5.PRIMARY_ACT_ARMS: self.assertEqual((b[arm]['order_by_quantile']['0.8'], b[arm]['loss_by_quantile']['0.8']), (P[arm]['action'], P[arm]['regret']))
                c = evaluate(task, inst, PTGT)
                for arm in CLASS_ARMS: self.assertEqual(tup(c[arm]), tup(P[arm]), (task, inst, 'ptgt10', arm))

class Config(unittest.TestCase):
    def test_config_validates_and_its_seeds_follow_the_allocation_rules(self):
        c = json.loads((ROOT / 'configs/target_quantile.json').read_text())
        self.assertEqual(c['stage'], 'main'); self.assertEqual(len(c['seeds']), len(set(c['seeds'])))  # runtime.validate_config needs configs/<stage>.json, not shipped here
        self.assertEqual((c['protocol_version'], c['real_block_base'], c['tasks'], c['seeds']), (13, 99001, ['retail', 'stw'], list(range(99001, 99091))))
        for t in ('retail', 'stw'):
            names = [x['name'] for x in c['conditions'][t]]; self.assertEqual(names, [f'{t}_nbtgt10', f'{t}_ptgt10', f'{t}_qgrid'])
            a, a0, b = c['conditions'][t]
            self.assertEqual((a['belief_size'], a['target_size']), (10, 10)); self.assertEqual((a0['belief_size'], a0['target_size']), (None, 10))
            self.assertEqual((b['belief_size'], b['order_quantile_grid']), (None, GRID)); self.assertNotIn('target_size', b); self.assertNotIn('order_quantile_grid', a)
            for x in (a, a0, b): self.assertEqual((x['belief_kappa'], x['prior_scale'], x['cost'], x['primary']), (0., 1., [4., 1.], True))
        others = sorted(p for p in (ROOT / 'configs').glob('*.json') if p.name != 'target_quantile.json')
        self.assertGreaterEqual(len(others), 9)
        for p in others:
            o = json.loads(p.read_text()); self.assertFalse(set(c['seeds']) & set(o.get('validation_seeds', [])), p.name)
            if p.name == SAME_WINDOWS: self.assert_same_window_blocks(c, o)  # the only configuration allowed to share the block labels
            else: self.assertFalse(set(c['seeds']) & set(o.get('seeds', [])), p.name)
        ed = json.loads((ROOT / 'configs/estimated_dispersion.json').read_text()); self.assertEqual(ed['protocol_version'], 11)
        self.assertEqual(sorted(k for k in set(c) | set(ed) if c.get(k) != ed.get(k)), ['conditions', 'protocol_version', 'real_block_base', 'seeds'])
        self.assertEqual({k: v for k, v in c['conditions'].items() if k not in ('retail', 'stw')}, {k: v for k, v in ed['conditions'].items() if k not in ('retail', 'stw')})

    def assert_same_window_blocks(self, c, o):
        """The cost-ratio sensitivity re-evaluates the same recorded windows: on real-data tasks a seed is a block label
        (design.real_indices), not a random draw, so both configurations must cover every window of each source exactly once."""
        keys = sorted(k for k in set(c) | set(o) if c.get(k) != o.get(k)); self.assertEqual(keys, ['conditions', 'protocol_version'])
        self.assertEqual((o['tasks'], o['seeds'], o['real_block_base'], o.get('real_instances_per_seed', 50)), (['retail', 'stw'], list(range(99001, 99091)), 99001, 50))
        self.assertNotIn('validation_seeds', o)
        for cfg in (c, o):
            for t in ('retail', 'stw'):
                covered = [i for s in cfg['seeds'] for i in v5.real_indices(cfg, t, s)]
                self.assertEqual(covered, list(range(len(real.load(t)['instances']))), t)

if __name__ == '__main__':
    unittest.main()
