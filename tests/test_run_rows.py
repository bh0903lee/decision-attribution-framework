"""Input checks of the per-instance row loader (analysis/run_rows.py) and the value verifiers in scripts/."""
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis'))
import run_rows  # noqa: E402


def attempt(home, job, n=1, config='abc123', status='PASS', rows=None, smoke=None, stage=None, bad_hash=False, manifest=True):
    d = Path(home) / 'runs/main' / config / job / f'attempt_{n:02d}'; d.mkdir(parents=True)
    data = json.dumps(rows if rows is not None else [{'job': job, 'attempt': n}]).encode(); (d / 'rows.json').write_bytes(data)
    man = dict(status=status, output_hashes={'rows.json': '0' * 64 if bad_hash else hashlib.sha256(data).hexdigest()})
    if smoke is not None: man['smoke'] = smoke
    if stage is not None: man['stage'] = stage
    if manifest: (d / 'manifest.json').write_text(json.dumps(man))
    return d


class Loader(unittest.TestCase):
    def test_valid_home_in_job_order(self):
        with tempfile.TemporaryDirectory() as home:
            attempt(home, 'job-001'); attempt(home, 'job-000')
            self.assertEqual([r['job'] for r in run_rows.load(home)], ['job-000', 'job-001'])

    def test_last_attempt_by_number(self):
        with tempfile.TemporaryDirectory() as home:
            attempt(home, 'job-000', 2, status='FAIL'); attempt(home, 'job-000', 10)
            self.assertEqual(run_rows.load(home), [{'job': 'job-000', 'attempt': 10}])

    def test_rejected_inputs(self):
        cases = {'not PASS': dict(status='FAIL'), 'RUNNING': dict(status='RUNNING'), 'smoke run': dict(smoke=True),
                 'smoke stage': dict(stage='smoke'), 'hash': dict(bad_hash=True), 'manifest': dict(manifest=False)}
        for name, kw in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as home:
                attempt(home, 'job-000'); attempt(home, 'job-001', **kw)
                with self.assertRaises(run_rows.RunInputError): run_rows.load(home)

    def test_failed_last_attempt_is_not_replaced_by_an_earlier_one(self):
        with tempfile.TemporaryDirectory() as home:
            attempt(home, 'job-000', 1); attempt(home, 'job-000', 2, status='FAIL')
            with self.assertRaises(run_rows.RunInputError): run_rows.load(home)

    def test_mixed_configurations_rejected(self):
        with tempfile.TemporaryDirectory() as home:
            attempt(home, 'job-000', config='aaa'); attempt(home, 'job-000', config='bbb')
            with self.assertRaisesRegex(run_rows.RunInputError, 'one configuration folder'): run_rows.load(home)

    def test_empty_home_rejected(self):
        with tempfile.TemporaryDirectory() as home:
            with self.assertRaises(run_rows.RunInputError): run_rows.load(home)

    def test_evaluation_failure_stops_the_analysis(self):
        ok = [dict(task='inventory', condition='inv_k0.0_ps0.5', instance=i, status='OK', method=m, regret=r)
              for i in (1, 2) for m, r in [('none', 10), ('evsi', 8), ('bma_evsi', 6), ('robust_evsi', 7), ('full_eig', 9), ('targeted_eig', 8)]]
        failed = dict(task='inventory', condition='inv_k0.0_ps0.5', instance=3, status='EVALUATION_FAILURE', error='injected')
        real = dict(task='retail', condition='retail_ps1', instance=0, status='EVALUATION_FAILURE', error='injected')
        script = ROOT / 'analysis/analyze_transition_map_and_public_data.py'
        for rows, code in [(ok + [failed], 1), (ok + [real], 0)]:  # a failure in a skipped real-data task does not count
            with self.subTest(code=code), tempfile.TemporaryDirectory() as home:
                attempt(home, 'job-000', rows=rows, smoke=False); out = Path(home) / 'out.json'
                r = subprocess.run([sys.executable, str(script), home, '--synthetic-only', '--out', str(out)], capture_output=True, text=True)
                self.assertEqual(r.returncode, code, r.stderr); self.assertEqual(out.exists(), code == 0)


class HeadlineExtract(unittest.TestCase):
    def test_extract_reproduces_results(self):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/verify_headline_rows.py')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(result.stdout.rstrip().endswith('PASS'))


class ReportedValues(unittest.TestCase):
    def run_check(self, results=None):
        cmd = [sys.executable, str(ROOT / 'scripts/verify_reported_values.py')] + (['--results', str(results)] if results else [])
        return subprocess.run(cmd, capture_output=True, text=True)

    def test_synthetic_comparison_and_cross_file_values_match_results(self):
        result = self.run_check()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(result.stdout.rstrip().endswith('PASS'))

    def test_changed_expected_value_is_reported(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ('synthetic_comparison_test_regrets.jsonl.gz', 'crossed_arms.json', 'component_analysis.json',
                         'dispersion_analysis.json', 'estimated_dispersion.json'):
                shutil.copy(ROOT / 'results' / name, d)
            ref = json.loads((ROOT / 'results/synthetic_comparison_summary.json').read_text())
            ref['primary']['inventory/full_eig']['mean'] += 1e-9
            (Path(d) / 'synthetic_comparison_summary.json').write_text(json.dumps(ref))
            result = self.run_check(d)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn('DIFF synthetic_comparison_summary.json primary/inventory/full_eig', result.stdout)


if __name__ == '__main__':
    unittest.main()
