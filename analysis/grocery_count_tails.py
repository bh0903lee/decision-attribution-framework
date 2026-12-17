"""Grocery: posterior-predictive mass beyond the outcome grid (Supplementary Material, Section A.3, paragraph
"Outcome grids"), the count-tail diagnostic of analysis/check_numerical_diagnostics.py applied to the grocery windows.

For every belief of check_numerical_diagnostics.BELIEFS: the largest mass beyond the grid over the windows, the window where it
occurs and the number of windows above 1e-10 and 1e-6; max_mass and windows_above_1e_10 are the maxima over the beliefs.

Usage: python analysis/grocery_count_tails.py --out OUT/grocery_count_tails.json [--workers 4]
The grocery windows must be in data/processed/ (Grocery source in the README); no rows are read.
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))
import check_numerical_diagnostics as N  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--workers', type=int, default=4); a = ap.parse_args()
    path = N.PKG / 'data/processed/grocery_instances.json'
    if not path.is_file(): raise SystemExit(f'{path} is not included; build it as described in DATA_NOTICE.md')
    ids, d0 = N.load('grocery'); t = N.summarise_tails(ids, N.pmap(N.tail_masses, d0, a.workers))
    out = dict(windows=len(ids), beliefs=t, max_mass=max(x['max_mass'] for x in t), windows_above_1e_10=max(x['windows_above_1e_10'] for x in t))
    with open(a.out, 'w') as f: json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
