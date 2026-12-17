"""Descriptive: window-weighted NB-minus-Poisson loss difference of the calendar sensitivity analysis.

For each calendar (alternative, original) the test windows of the panel manifest are pooled with equal window weights:
  (mean N loss - mean P loss) / S_train(original)
using the per-window evaluations in evaluated.jsonl. The product-weighted results are in summary.json.

Usage: python analysis/calendar_window_weighted.py results/calendar_sensitivity [--out OUT.json]
"""
import argparse
import json
from pathlib import Path


def window_weighted(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'panel_manifest.json').read_text())['panel_manifest']
    summary = json.loads((folder / 'summary.json').read_text())
    rows = {}
    with (folder / 'evaluated.jsonl').open() as stream:
        for line in stream:
            r = json.loads(line); rows[(str(r['stock_code']), int(r['start_week']))] = r
    scale = summary['S_train']['original']; out = {}
    for cal in ('alternative', 'original'):
        windows = [(str(code), int(week)) for code, week in manifest['panels'][cal]['test']['windows']]
        missing = [w for w in windows if w not in rows]
        if missing: raise ValueError(f'{len(missing)} test windows of the {cal} calendar are not in evaluated.jsonl')
        p = sum(rows[w]['arms']['P']['loss'] for w in windows) / len(windows)
        n = sum(rows[w]['arms']['N']['loss'] for w in windows) / len(windows)
        out[cal] = dict(test_windows=len(windows), mean_loss_P=p, mean_loss_N=n, N_minus_P_over_S_train=(n - p) / scale)
    out['S_train_original'] = scale
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('folder', help='folder with summary.json, evaluated.jsonl and panel_manifest.json')
    ap.add_argument('--out', help='optional JSON output (must not exist)')
    a = ap.parse_args()
    res = window_weighted(a.folder)
    if a.out:
        with open(a.out, 'x') as f: json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))
