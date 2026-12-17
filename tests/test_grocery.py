"""Grocery source (configs/grocery.json, configs/grocery_dispersion.json; Supplementary Material, Section C.1).

The grocery windows are not part of the package (DATA_NOTICE.md). These tests use only the package: the task registration,
the configurations, the window builder on a small synthetic file, the shipped aggregates and the value check. The test
that reads the locally built windows is skipped when data/processed/grocery_instances.json is absent."""
import csv
import datetime
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'scripts'))
from acquisition_study import real, design as v5
import prepare_grocery_windows as W

CFG = json.loads((ROOT / 'configs/grocery.json').read_text()); CFG2 = json.loads((ROOT / 'configs/grocery_dispersion.json').read_text())
WINDOWS = ROOT / 'data/processed/grocery_instances.json'
RESULTS = ('grocery.json', 'grocery_dispersion.json', 'quantile_information_curve.json', 'full_record_orders.json')
CMP = ('design_index', 'action', 'regret')


class Registration(unittest.TestCase):
    def test_task_is_a_demand_task(self):
        self.assertIn('grocery', v5.DEMAND_TASKS); self.assertIn('grocery', v5.REAL_TASKS); self.assertIn('grocery', v5.PROBLEMS)

    @unittest.skipIf(WINDOWS.is_file(), 'grocery windows built locally')
    def test_missing_windows_stop_with_instructions(self):
        real._CACHE.pop('grocery', None)
        with self.assertRaises(FileNotFoundError) as e: real.load('grocery')
        self.assertIn('prepare_grocery_windows.py', str(e.exception)); self.assertIn('DATA_NOTICE.md', str(e.exception))

    def test_same_rows_as_the_second_source_for_the_same_window(self):
        """The grocery task is retail_problem with another instance file: fed a window of the second source, it gives that source's rows."""
        saved = real._CACHE.get('grocery'); c = {k: CFG[k] for k in ('robust_kappas', 'robust_sizes')}
        try:
            real._CACHE['grocery'] = dict(instances=real.load('stw')['instances'][:1])
            for cond, other in ((CFG['conditions']['grocery'][0], 'stw_ps1'), (CFG2['conditions']['grocery'][4], 'stw_curv')):
                a = {r['method']: r for r in v5.evaluate_instance('grocery', 0, v5.PROBLEMS['grocery'](c, cond, 0), cond)}
                b = {r['method']: r for r in v5.evaluate_instance('stw', 0, v5.PROBLEMS['stw'](c, dict(cond, name=other), 0), dict(cond, name=other))}
                self.assertEqual(set(a), set(b)); self.assertTrue({'none', 'evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'fixed_8'} <= set(a))
                for m in a: self.assertEqual(tuple(a[m][k] for k in CMP), tuple(b[m][k] for k in CMP), (cond['name'], m))
        finally:
            if saved is None: real._CACHE.pop('grocery', None)
            else: real._CACHE['grocery'] = saved


class Configurations(unittest.TestCase):
    def test_global_keys_are_those_of_the_crossed_arm_configuration(self):
        ref = json.loads((ROOT / 'configs/crossed_arms.json').read_text()); skip = {'tasks', 'conditions', 'seeds', 'real_block_base'}
        for c in (CFG, CFG2):
            self.assertEqual({k: v for k, v in c.items() if k not in skip}, {k: v for k, v in ref.items() if k not in skip})
            self.assertEqual(c['tasks'], ['grocery']); self.assertEqual(c['seeds'], list(range(98001, 98036))); self.assertEqual(c['real_block_base'], 98001)
            self.assertEqual(c['real_instances_per_seed'], 50)  # 35 blocks of 50 cover the 1,722 windows
        self.assertTrue(34 * 50 < 1722 <= 35 * 50)

    def test_conditions(self):
        base = dict(belief_kappa=0.0, cost=[4.0, 1.0], prior_scale=1.0)
        want = {'grocery_ps1': dict(primary=True), 'grocery_nb10': dict(primary=False, belief_size=10)}
        self.assertEqual({c['name']: {k: v for k, v in c.items() if k != 'name'} for c in CFG['conditions']['grocery']}, {k: dict(base, **v) for k, v in want.items()})
        want = {**{f'grocery_nb{s}': dict(belief_size=s) for s in (2, 5, 20, 50)}, 'grocery_curv': dict(robust_sizes=[None]), 'grocery_disp': dict(robust_kappas=[0.0])}
        self.assertEqual({c['name']: {k: v for k, v in c.items() if k != 'name'} for c in CFG2['conditions']['grocery']}, {k: dict(base, primary=False, **v) for k, v in want.items()})

    @unittest.skipUnless(WINDOWS.is_file(), 'grocery windows not built (DATA_NOTICE.md)')
    def test_blocks_cover_the_windows_exactly_once(self):
        seen = []
        for s in CFG['seeds']: seen += v5.real_indices(CFG, 'grocery', s)
        self.assertEqual(seen, list(range(1722)))


class WindowBuilder(unittest.TestCase):
    def table(self, series, first=datetime.date(2014, 1, 2), skip=()):
        """Write daily series {code: weekly level function} to a file in the layout of the raw file and return its weekly table."""
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'x.csv'
            with open(path, 'w', newline='') as f:
                wr = csv.writer(f); wr.writerow(['DATE'] + [f'QTY_{c}' for c in series] + [f'PROMO_{c}' for c in series])
                day = first
                while day <= datetime.date(2018, 12, 31):
                    if day not in skip: wr.writerow([day.isoformat()] + [fn(day) for fn in series.values()] + [1] * len(series))
                    day += datetime.timedelta(days=1)
            return W.weekly_table(path)

    def test_weeks_are_complete_monday_start_weeks_and_absent_days_count_as_zero(self):
        closed = datetime.date(2014, 1, 8)  # a Wednesday of week 0
        t = self.table({'B1_1': lambda day: 1, 'B2_10': lambda day: day.weekday()}, skip={closed})
        self.assertEqual(set(t), {'B1_1', 'B2_10'}); self.assertEqual(len(t['B1_1']), 260)
        self.assertEqual(t['B1_1'].tolist(), [6] + [7] * 259)                      # week 0 lacks the closed day; partial first and last weeks dropped
        self.assertEqual(t['B2_10'].tolist(), [21 - 2] + [21] * 259)               # Monday = 0 ... Sunday = 6

    def test_eligibility_uses_weeks_0_to_14_and_targets_above_the_action_set_are_dropped(self):
        def level(start_inactive=None, target=None, peak=None):
            def fn(day):
                w = (day - W.WEEK0).days // 7
                if w < 0 or w >= 16 or day.weekday(): return 0               # one sale day per week, first window only
                if start_inactive is not None and w >= start_inactive and w < 15: return 0
                if target is not None and w == 15: return target
                if peak is not None and w == 3: return peak
                return 5
            return fn
        t = self.table({'B1_1': level(), 'B1_2': level(start_inactive=11), 'B1_3': level(start_inactive=12), 'B1_4': level(target=201), 'B1_5': level(target=200),
                        'B1_6': level(peak=201), 'B1_7': level(target=0)})
        inst, above, considered = W.windows(t)
        self.assertEqual(considered, 7 * 16); self.assertEqual(above, 1)
        self.assertEqual([i['instance_id'] for i in inst], ['B1_1:0', 'B1_3:0', 'B1_5:0', 'B1_7:0'])  # 11 active weeks, a peak above 200 and a target above 200 are out
        r = inst[0]; self.assertEqual((r['stock_code'], r['start_week'], r['d0'], r['measurements'], r['target']), ('B1_1', 0, [5, 5], [5] * 9, 5))
        self.assertEqual(r['weeks'], [5] * 16); self.assertEqual(inst[2]['target'], 200)

    def test_products_are_ordered_by_brand_and_item(self):
        t = {c: np.full(260, 5) for c in ('B2_1', 'B1_10', 'B1_9')}
        self.assertEqual([i['instance_id'] for i in W.windows(t)[0]][::16], ['B1_9:0', 'B1_10:0', 'B2_1:0'])


class ShippedAggregates(unittest.TestCase):
    def test_no_window_level_record_of_the_grocery_source(self):
        """The grocery results are aggregates: no product code or window identifier of the source appears in them."""
        for name in RESULTS:
            text = (ROOT / 'results' / name).read_text()
            self.assertIsNone(re.search(r'B\d+_\d+', text), name); self.assertNotIn('instance_id', text, name)
        g = json.loads((ROOT / 'results/grocery_dispersion.json').read_text())
        self.assertEqual((g['n'], g['clusters']), (1722, 117)); self.assertTrue(g['checks']['passed'])
        self.assertTrue(all(v['n'] >= 100 for v in json.loads((ROOT / 'results/grocery.json').read_text())['descriptive']['by_start_week'].values()))

    def test_identity_and_reading_rules(self):
        e = json.loads((ROOT / 'results/grocery.json').read_text()); f = e['effects']
        self.assertAlmostEqual(f['D1']['mean'] + f['G1']['mean'], f['total']['mean'], places=12); self.assertAlmostEqual(f['G2']['mean'] + f['D2']['mean'], f['total']['mean'], places=12)
        self.assertAlmostEqual(f['A1']['mean'] + f['A2']['mean'], f['total']['mean'], places=12)
        meets = lambda x: x['mean'] <= -.05 and x['interval'][1] < 0
        self.assertEqual(e['rules']['R1_total_meets'], meets(f['total'])); self.assertEqual(e['rules']['R2_D1_meets'], meets(f['D1'])); self.assertEqual(e['rules']['R3_A1_meets'], meets(f['A1']))
        self.assertEqual(e['rules']['R4_A2_within_5pct'], abs(f['A2']['mean']) < .05 and -.05 < f['A2']['interval'][0] and f['A2']['interval'][1] < .05)
        self.assertEqual(e['overall'], 'partial')

    def test_value_check_passes(self):
        run = subprocess.run([sys.executable, str(ROOT / 'scripts/verify_three_source_values.py')], capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout[-2000:]); self.assertIn('PASS', run.stdout)


if __name__ == '__main__':
    unittest.main()
