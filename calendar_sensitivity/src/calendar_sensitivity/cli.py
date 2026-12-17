"""Command-line entry points for the calendar sensitivity analysis (panel manifest, full evaluation, benchmark)."""
import argparse
import contextlib
import io
import json
import resource
import sys
import time
from pathlib import Path

from .safety import (FOLLOWUP, OUTPUT_ROOT, REPOSITORY, canonical_hash,
                         checked_output, digest, enforce_cpu, load_config, write_json, ResourceBudget)
from .runtime import silence_numerical_output

enforce_cpu()  # Set before importing NumPy, SciPy or the frozen evaluators.
from . import analysis as cal
from cohort_analysis.data import parse_retail
from cohort_analysis.model import evaluate_record


def code_hashes():
    return {name: digest(Path(__file__).parent / name) for name in ('analysis.py', 'cli.py', 'safety.py')}


def raw_path(value):
    path = Path(value).resolve(strict=True)
    allowed = (FOLLOWUP.parent / 'data' / 'raw').resolve()
    if allowed not in path.parents or path.suffix.lower() != '.xlsx':
        raise ValueError('Retail input must be an XLSX within data/raw of this package')
    return path


def load_frozen_manifest(path):
    path = Path(path).resolve(strict=True)
    if OUTPUT_ROOT not in path.parents or REPOSITORY in path.parents:
        raise ValueError('Read the calendar-sensitivity manifest only from the designated external output root')
    value = json.loads(path.read_text())
    if value['manifest_sha256'] != canonical_hash(value['panel_manifest']):
        raise ValueError('Manifest content hash mismatch')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('manifest', 'full', 'benchmark'))
    parser.add_argument('--config', default=str(FOLLOWUP / 'configs' / 'calendar_sensitivity.json'))
    parser.add_argument('--raw')
    parser.add_argument('--manifest')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.command != 'benchmark' and not args.raw:
        parser.error('--raw is required')
    if args.command == 'full' and not args.manifest:
        parser.error('--manifest from the earlier manifest command is required')
    out = checked_output(args.out)
    start_cpu, start_wall = time.process_time(), time.monotonic()
    status = {'command': args.command, 'status': 'running', 'code_sha256': code_hashes(),
              'config_sha256': digest(args.config), 'output_directory': out.name}
    write_json(out / 'status.json', status)
    quota = None
    try:
        quota = ResourceBudget(config['max_cpu_seconds'], config.get('memory_budget_mib', 8192), start_cpu)
        quota.check()
        if args.command == 'benchmark':
            # No raw files, no evaluation streams, and no retained or printed outcomes.
            fixture = {'source': 'retail', 'stock_code': 'fixture_only', 'instance_id': 'fixture_only:0',
                       'start_week': 0, 'split': 'train', 'weeks': [8, 12, 9, 11, 10, 7] + [10] * 10}
            unit_cpu = time.process_time()
            with silence_numerical_output():
                result = evaluate_record(fixture, production=True)
            del result
            quota.check()
            unit_cpu = time.process_time() - unit_cpu
            # Worst-case union: train 2*400, calibration 2*240, test 2*(2*240)=960.
            max_units = 2240
            import numpy as np
            fixture_values = np.random.default_rng(990001).normal(size=(240, 6))
            boot_cpu = time.process_time()
            with silence_numerical_output():
                result = cal.paired_bootstrap_means(fixture_values, config['resamples'], 990002)
            del result, fixture_values
            quota.check()
            boot_cpu = time.process_time() - boot_cpu
            write_json(out / 'resource_estimate.json', {
                'task': 'calendar sensitivity', 'fixture_only': True, 'production_grid': True,
                'unit_cpu_seconds': unit_cpu, 'units_timed': 1,
                'upper_bound_unique_evaluations': max_units,
                'total_policy_cpu_seconds_upper_count_extrapolation': unit_cpu * max_units,
                'single_240_product_6_column_bootstrap_cpu_seconds': boot_cpu,
                'summary_bootstrap_calls_upper_bound': 18,
                'total_cpu_seconds_estimate': unit_cpu * max_units + 18 * boot_cpu,
                'memory_peak_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                'limitation': 'One synthetic low-count fixture; data-dependent outcome support may cost more. '
                              'Raw parsing, raw hashing and I/O are not benchmarked. No scientific values retained.',
                'full_execution_cpu_limit_seconds': config['max_cpu_seconds'],
                'resource_increase_required_if_estimate_exceeds_limit': unit_cpu * max_units + 18 * boot_cpu > config['max_cpu_seconds'],
            })
        else:
            raw = raw_path(args.raw)
            raw_sha = digest(raw)
            rows = parse_retail(raw)
            manifest = cal.build_manifest(rows)
            quota.check()
            binding = {'protocol_id': config['protocol_id'], 'panel_manifest': manifest,
                       'manifest_sha256': canonical_hash(manifest), 'raw_file': raw.name,
                       'raw_sha256': raw_sha, 'config_sha256': digest(args.config),
                       'code_sha256': code_hashes()}
            if args.command == 'manifest':
                write_json(out / 'manifest.json', binding)
            else:
                previous = load_frozen_manifest(args.manifest)
                if previous != binding:
                    raise ValueError('Raw data, code, config or selected panel changed since manifest freeze')
                write_json(out / 'manifest.json', previous)
                selected = cal.evaluated_union(rows)
                evaluated = []
                with (out / 'evaluated.jsonl').open('x') as stream:
                    for row in selected:
                        quota.check()
                        result = evaluate_record(row, production=True)
                        quota.check()
                        evaluated.append(result)
                        stream.write(json.dumps(result, sort_keys=True, allow_nan=False) + '\n')
                        stream.flush()
                quota.check()
                summary = cal.summarize(evaluated, manifest, config['resamples'], config['bootstrap_seed'])
                quota.check()
                write_json(out / 'summary.json', summary)
                status['evaluated_units'] = len(evaluated)
        quota.check()
        status['status'] = 'complete'
    except Exception as exc:
        # A timeout even during final serialization must never leave a complete
        # looking summary. Raw partial rows remain available for diagnosis.
        for filename in ('summary.json', 'resource_estimate.json'):
            (out / filename).unlink(missing_ok=True)
        if args.command == 'benchmark':
            # Frozen numerical exceptions may carry bounds. Timing outputs must not.
            status.update(status='failed', error_type=type(exc).__name__,
                          error='Benchmark failed; numerical diagnostics suppressed')
            raise RuntimeError('Calendar-sensitivity benchmark failed; numerical diagnostics suppressed') from None
        status.update(status='failed', error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        if quota is not None:
            quota.close()
        status['cpu_seconds'] = time.process_time() - start_cpu
        status['wall_seconds'] = time.monotonic() - start_wall
        status['memory_peak_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        write_json(out / 'status.json', status)


if __name__ == '__main__':
    main()
