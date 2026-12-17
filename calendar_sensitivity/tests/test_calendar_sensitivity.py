"""Synthetic records only; never read raw data or historical experiment outputs."""
import copy
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

import os
if 'CALENDAR_OUTPUT_ROOT' not in os.environ:  # isolate test outputs in a fresh temporary root
    _ROOT = tempfile.TemporaryDirectory()
    os.environ['CALENDAR_OUTPUT_ROOT'] = _ROOT.name

from calendar_sensitivity import analysis as cal
from calendar_sensitivity.safety import OUTPUT_ROOT, REPOSITORY, checked_output, canonical_hash


def codes_for(role, count=3):
    found = []
    i = 0
    while len(found) < count:
        code = str(10000 + i)
        if cal.frozen_data.product_split('retail', code) == role:
            found.append(code)
        i += 1
    return found


def row(code, week):
    return {'source': 'retail', 'stock_code': code, 'instance_id': f'{code}:{week}',
            'start_week': week, 'split': 'unused', 'weeks': [5] * 16}


def fixture():
    return [row(code, week) for role in ('train', 'calibration', 'test')
            for code in codes_for(role) for week in range(0, 96, 16)]


def evaluations(rows, diff=None):
    out = []
    for r in cal.evaluated_union(rows):
        d = (r['start_week'] / 16 - 2) if diff is None else diff(r)
        out.append({**r, 'arms': {'P': {'loss': 20., 'none_loss': 10.},
                                 'N': {'loss': 20. + d, 'none_loss': 11.}}})
    return out


class Panels(unittest.TestCase):
    def test_intersection_and_differences(self):
        rows = fixture()
        manifest = cal.build_manifest(rows)
        tests = codes_for('test')
        for p in tests:
            self.assertIn([p, 64], manifest['intersection'])
            self.assertIn([p, 80], manifest['original_only'])
            self.assertIn([p, 48], manifest['alternative_only'])
        self.assertEqual(manifest['complete_48_64_80_products'], sorted(tests))
        self.assertEqual(len(manifest['panels']['original']['calibration']['windows']), 6)
        self.assertEqual(len(manifest['panels']['alternative']['calibration']['windows']), 3)
        self.assertFalse(manifest['policy_evaluated'])
        self.assertNotIn('"weeks":', json.dumps(manifest))

    def test_missing_week_excludes_comparison_only(self):
        code = codes_for('test')[0]
        rows = [r for r in fixture() if cal.key(r) != (code, 80)]
        manifest = cal.build_manifest(rows)
        self.assertIn(code, manifest['common_test_products'])
        self.assertNotIn(code, manifest['complete_48_64_80_products'])
        self.assertIn(code, manifest['pairwise_products']['48_64'])
        self.assertNotIn(code, manifest['pairwise_products']['64_80'])
        self.assertIn(code, manifest['calendar_products']['48'])

    def test_caps_and_hash_order_and_no_mutation(self):
        before_calendar = copy.deepcopy(cal.frozen_data.CALENDARS)
        before_caps = copy.deepcopy(cal.frozen_data.CAPS)
        codes = codes_for('test', 245)
        rows = [row(p, w) for p in codes for w in (48, 64, 80)]
        before_rows = copy.deepcopy(rows)
        panel = cal.select_panel(rows, 'alternative')
        got = {r['stock_code'] for r in panel}
        want = set(sorted(codes, key=lambda c: (cal.frozen_data.product_hash('retail', c), c))[:240])
        self.assertEqual(got, want)
        self.assertEqual(rows, before_rows)
        self.assertEqual(cal.frozen_data.CALENDARS, before_calendar)
        self.assertEqual(cal.frozen_data.CAPS, before_caps)
        self.assertEqual(hashlib.sha256(cal.frozen_data.PREFIX.encode()).hexdigest(), '7e237feca2bad4b3b265c0c4f04e5645b878e677cb019073cd0e6c832ddaae70')  # split salt unchanged

    def test_validation_rejects_bad_and_duplicate(self):
        rr = fixture()
        with self.assertRaises(ValueError):
            cal.build_manifest(rr + rr[:1])
        rr[0]['weeks'] = [0] * 16
        with self.assertRaises(ValueError):
            cal.build_manifest(rr)

    def test_union_evaluates_shared_record_once(self):
        rows = fixture()
        union = cal.evaluated_union(rows)
        self.assertEqual(len(union), len({cal.key(r) for r in union}))
        expected = set()
        for name in cal.CALENDARS:
            expected.update(cal.key(r) for r in cal.select_panel(rows, name))
        self.assertEqual({cal.key(r) for r in union}, expected)


class Inference(unittest.TestCase):
    def test_bootstrap_pairs_calendar_columns(self):
        x = np.array([[1, 11, 2], [4, 14, 8], [9, 19, 18]], float)
        samples = cal.paired_bootstrap_means(x, 101, 990001)
        np.testing.assert_allclose(samples[:, 1] - samples[:, 0], 10)
        np.testing.assert_allclose(samples[:, 2], 2 * samples[:, 0])
        rng = np.random.default_rng(990001)
        expected = x[rng.integers(3, size=(101, 3))].mean(axis=1)
        np.testing.assert_array_equal(samples, expected)

    def test_denominators_absolute_and_invalid_scale(self):
        x = np.array([[2.], [4.]])
        s = cal.summarize_values(x, 10, 20, 20, 990001)
        self.assertEqual(s['absolute_mean'], [3])
        self.assertEqual(s['normalized']['common_original_S_train']['mean'], [.3])
        self.assertEqual(s['normalized']['procedure_S_train']['mean'], [.15])
        s = cal.summarize_values(x, 0, 20, 20, 990001)
        self.assertIsNone(s['normalized']['common_original_S_train']['mean'])
        self.assertEqual(s['absolute_mean'], [3])

    def test_constant_separate_and_train_calibration_conditional(self):
        rows = fixture()
        # Original calibration combines weeks 32 (positive) and 48 (more negative).
        def diff(r):
            if cal.frozen_data.product_split('retail', r['stock_code']) == 'calibration':
                return {32: 1, 48: -3}[r['start_week']]
            return r['start_week'] / 16
        manifest = cal.build_manifest(rows)
        result = cal.summarize(evaluations(rows, diff), manifest, 20, 990001)
        self.assertEqual(result['S_train'], {'original': 10., 'alternative': 10.})
        self.assertTrue(result['train_calibration_conditional'])
        self.assertFalse(result['refit_in_bootstrap'])
        constant = result['calibration_selected_constant']
        self.assertEqual(constant['original']['chosen_arm'], 'N')
        self.assertEqual(constant['alternative']['chosen_arm'], 'P')
        self.assertEqual(constant['original']['common_complete_own_test_calendar_constant_minus_P']['columns'],
                         ['64_constant_minus_P', '80_constant_minus_P'])
        self.assertEqual(constant['alternative']['common_complete_own_test_calendar_constant_minus_P']['columns'],
                         ['48_constant_minus_P', '64_constant_minus_P'])
        self.assertEqual(result['primary_common_complete_panel']['absolute_mean'][:3], [3, 4, 5])
        self.assertIsNone(result['reading'])

    def test_constant_tie_selects_P(self):
        rows = fixture()
        result = cal.summarize(evaluations(rows, lambda r: 0), cal.build_manifest(rows), 5, 990001)
        self.assertTrue(all(c['chosen_arm'] == 'P' for c in result['calibration_selected_constant'].values()))

    def test_incomplete_grid_rejected(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            cal.summarize(evaluations(rows)[:-1], cal.build_manifest(rows), 10, 990001)

    def test_equal_product_weights_with_unequal_windows(self):
        tests = codes_for('test')[:2]
        rows = [r for r in fixture() if cal.frozen_data.product_split('retail', r['stock_code']) != 'test']
        rows += [row(tests[0], 64), row(tests[0], 80), row(tests[1], 64), row(tests[1], 48)]
        result = cal.summarize(evaluations(rows, lambda r: 4 if r['stock_code'] == tests[0] else 0),
                               cal.build_manifest(rows), 5, 990001)
        # Original: product A has two windows, B one; mean is (4+0)/2, not 8/3.
        self.assertEqual(result['full_panel_procedure_sensitivity']['original']['absolute_mean'], [2.])
        self.assertEqual(result['primary_common_complete_panel']['status'], 'not_evaluable')


class OutputSafety(unittest.TestCase):
    def test_benchmark_failure_suppresses_scientific_payload(self):
        import contextlib
        import io
        import sys
        from calendar_sensitivity import cli as cal_cli
        root = OUTPUT_ROOT
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as name:
            out = Path(name) / 'benchmark'
            def noisy_failure(*args, **kwargs):
                print('SENSITIVE_FIXTURE_BOUND')
                print('SENSITIVE_FIXTURE_BOUND', file=sys.stderr)
                raise RuntimeError('SENSITIVE_FIXTURE_BOUND')
            stdout, stderr = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                with patch.object(cal_cli, 'evaluate_record', side_effect=noisy_failure):
                    with self.assertRaises(RuntimeError) as caught:
                        cal_cli.main(['benchmark', '--out', str(out)])
            self.assertNotIn('SENSITIVE_FIXTURE_BOUND', stdout.getvalue() + stderr.getvalue())
            self.assertNotIn('SENSITIVE_FIXTURE_BOUND', str(caught.exception))
            persisted = ''.join(p.read_text() for p in out.glob('*.json'))
            self.assertNotIn('SENSITIVE_FIXTURE_BOUND', persisted)
            self.assertEqual(json.loads((out / 'status.json').read_text())['status'], 'failed')

    def test_relative_repository_and_wrong_root_rejected(self):
        for path in ('relative', str(REPOSITORY / 'results' / 'bad'), str(OUTPUT_ROOT.parent / 'outside-output-root')):
            with self.assertRaises(ValueError):
                checked_output(path, create=False)

    def test_nonempty_and_symlink_repository_rejected(self):
        root = OUTPUT_ROOT
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as name:
            target = Path(name)
            (target / 'file').write_text('fixture')
            with self.assertRaises(ValueError):
                checked_output(target)
            link = target / 'repo-link'
            link.symlink_to(REPOSITORY, target_is_directory=True)
            with self.assertRaises(ValueError):
                checked_output(link / 'results' / 'escape', create=False)

    def test_manifest_hash_is_serialization_stable(self):
        manifest = cal.build_manifest(fixture())
        self.assertEqual(canonical_hash(manifest), canonical_hash(json.loads(json.dumps(manifest))))


if __name__ == '__main__':
    unittest.main()
