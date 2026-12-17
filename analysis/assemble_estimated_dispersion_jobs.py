"""Assemble the estimated-dispersion rows from completed jobs: 82 original jobs plus 8 jobs re-executed after a source-integrity
check failed, and compare the re-executed rows with the invalidated ones.
The combined home holds symlinks only; analyze_estimated_dispersion.py is then run on it unchanged.
Usage: python analysis/assemble_estimated_dispersion_jobs.py ORIGINAL_HOME REEXECUTED_HOME COMBINED_HOME --report OUT.json"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_rows

def pass_jobs(home):
    """{job: (status, last attempt folder, seeds)} of the single configuration folder of the run home."""
    out = {}
    for job, d in run_rows.last_attempts(home).items():
        man = json.load(open(f'{d}/manifest.json')); out[job] = (man.get('status'), d, man['config']['seeds'])
    return out

def key_rows(path):
    rows = json.load(open(path)); return sorted(json.dumps(r, sort_keys=True) for r in rows)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('orig'); ap.add_argument('repair'); ap.add_argument('combined'); ap.add_argument('--report', required=True); a = ap.parse_args()
    orig, rep = pass_jobs(a.orig), pass_jobs(a.repair); report = dict(original={}, repair={}, comparison={})
    by_seed_invalid = {}; by_seed_repair = {}; links = []
    for job, atts in orig.items():
        status, d, seeds = atts; report['original'][job] = status
        if status == 'PASS': links.append((f'orig-{job}', d))
        else: by_seed_invalid[tuple(seeds)] = d
    for job, atts in rep.items():
        status, d, seeds = atts; report['repair'][job] = status
        if status != 'PASS': sys.exit(f'repair job {job} is {status}')
        links.append((f'repair-{job}', d)); by_seed_repair[tuple(seeds)] = d
    if set(by_seed_invalid) != set(by_seed_repair): sys.exit(f'seed sets differ: {sorted(by_seed_invalid)} vs {sorted(by_seed_repair)}')
    for s in sorted(by_seed_invalid):
        x = key_rows(f'{by_seed_invalid[s]}/rows.json'); y = key_rows(f'{by_seed_repair[s]}/rows.json')
        report['comparison'][str(s[0])] = dict(rows_invalidated=len(x), rows_repair=len(y), identical=x == y)
    root = f'{a.combined}/runs/main/combined'; os.makedirs(root, exist_ok=False)
    for name, d in links:
        os.makedirs(f'{root}/{name}'); os.symlink(os.path.abspath(d), f'{root}/{name}/attempt_01')
    report['jobs_in_combined'] = len(links); json.dump(report, open(a.report, 'w'), indent=1)
    print(json.dumps(dict(jobs=len(links), comparison=report['comparison']), indent=1))

if __name__ == '__main__': main()
