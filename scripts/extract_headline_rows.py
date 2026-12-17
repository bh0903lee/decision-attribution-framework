"""Compact per-window extract of the headline real-data contrasts (input of scripts/verify_headline_rows.py).

Usage: python scripts/extract_headline_rows.py --crossed-arms HOME --public-data HOME --components HOME --dispersion HOME
           --estimated COMBINED_HOME --out FILE.json.gz

The homes are the per-instance row homes of the per-instance row archive (COMBINED_HOME as built by
analysis/assemble_estimated_dispersion_jobs.py). The script keeps the per-window realised losses of the arms that enter the
headline contrasts, in the row order each analysis uses, and runs the five analyses once with a recording random generator.
For every headline interval it stores the position of its resampling call in the analysis's random stream and the shapes of
all earlier calls, so that the verifier can replay the stream from the analysis seed and redo the resampling itself.
Every extracted value is checked against results/ before the file is written.
"""
import argparse
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'analysis'))
import analyze_crossed_arms as A7  # noqa: E402
import analyze_transition_map_and_public_data as A6  # noqa: E402
import analyze_components as A9  # noqa: E402
import analyze_dispersion as A10  # noqa: E402
import analyze_estimated_dispersion as A11  # noqa: E402

CROSSED = ('none', 'evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'bma_evsi')
# (result file, path, cohort, row order, analysis seed, contrast (column a, column b)); the scale is the mean 'none' loss
CHECKS = [
    ('crossed_arms.json', ['real', 0, c], 'retail', 'crossed', 131313, ab)
    for c, ab in (('D1', ('evsi_design_bma_act', 'evsi')), ('G1', ('bma_evsi', 'evsi_design_bma_act')), ('G2', ('bma_design_evsi_act', 'evsi')),
                  ('D2', ('bma_evsi', 'bma_design_evsi_act')), ('total', ('bma_evsi', 'evsi')))
] + [
    ('public_data.json', ['real', 1, 'bma_evsi_minus_evsi'], 'retail', 'public', 810810, ('bma_evsi', 'evsi')),
    ('component_analysis.json', ['primary', 'total_reference'], 'retail', 'sorted', 909090, ('bma_evsi', 'evsi')),
    ('component_analysis.json', ['primary', 'A1_dispersed_nominal'], 'retail', 'sorted', 909090, ('evsi_nb10', 'evsi')),
    ('component_analysis.json', ['primary', 'H9_A2_class_beyond_dispersed_nominal'], 'retail', 'sorted', 909090, ('bma_evsi', 'evsi_nb10')),
    ('estimated_dispersion.json', ['retail', 'H20'], 'retail', 'sorted', 111111, ('evsi_hat_w', 'evsi')),
    ('dispersion_analysis.json', ['stw', 'total'], 'stw', 'sorted', 101010, ('bma_evsi', 'evsi')),
    ('dispersion_analysis.json', ['stw', 'H16_A1_dispersed_nominal'], 'stw', 'sorted', 101010, ('evsi_nb10', 'evsi')),
    ('dispersion_analysis.json', ['stw', 'H17_A2_class_beyond_dispersed_nominal'], 'stw', 'sorted', 101010, ('bma_evsi', 'evsi_nb10')),
    ('dispersion_analysis.json', ['stw', 'H18_T_dispersion_only_class'], 'stw', 'sorted', 101010, ('bma_disp', 'evsi')),
    ('dispersion_analysis.json', ['stw', 'H19_T_curvature_only_class'], 'stw', 'sorted', 101010, ('bma_curv', 'evsi')),
    ('estimated_dispersion.json', ['stw', 'H21'], 'stw', 'sorted', 111111, ('evsi_hat_w', 'evsi')),
]


class Recorder:
    """numpy Generator wrapper that logs the arguments of every integers() call."""
    def __init__(self, seed):
        self.seed = seed; self.g = np.random.Generator(np.random.PCG64(seed)); self.calls = []

    def integers(self, high, size):
        self.calls.append([int(high), list(size) if isinstance(size, tuple) else int(size)])
        return self.g.integers(high, size=size)


def recorded(run, seed):
    """Run an analysis with default_rng(seed) recorded and the cluster bootstraps logged; return (result, recorders, log)."""
    recs, log = {}, []
    original_rng, boot7, boot6 = np.random.default_rng, A7.cluster_boot, A6.cluster_boot
    def make(s=None, *args):
        if isinstance(s, Recorder): return s
        if args or type(s) is not int or s != seed or s in recs: return original_rng(s, *args)
        recs[s] = Recorder(s); return recs[s]
    def wrap(fn):
        def boot(values, clusters, level, rng, B=10000):
            index = len(rng.calls); iv = fn(values, clusters, level, rng, B)
            log.append(dict(seed=rng.seed, index=index, mean=float(np.mean(values)), level=level, interval=iv)); return iv
        return boot
    np.random.default_rng = make; A7.cluster_boot = wrap(boot7); A6.cluster_boot = wrap(boot6)
    try:
        return run(), recs, log
    finally:
        np.random.default_rng, A7.cluster_boot, A6.cluster_boot = original_rng, boot7, boot6


def rle(calls):
    out = []
    for c in calls:
        if out and out[-1][:2] == c: out[-1][2] += 1
        else: out.append(c + [1])
    return out


def at(obj, path):
    for k in path: obj = obj[k]
    return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for name in ('crossed-arms', 'public-data', 'components', 'dispersion', 'estimated'): ap.add_argument('--' + name, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(); data_dir = str(PKG / 'data/processed')
    rows7 = A7.load(a.crossed_arms); rows6 = A6.load(a.public_data); rows9 = A7.load(a.components); rows10 = A7.load(a.dispersion); rows11 = A7.load(a.estimated)

    # Retail cohort: crossed-arm row order; the public-data order is stored as a permutation of it.
    cross = A7.index(rows7)[('retail', 'retail_ps1')]; ids = [m['none']['instance_id'] for m in cross]
    col = {k: [m[k]['regret'] for m in cross] for k in CROSSED}
    pub = [m for m in A7.index(rows6)[('retail', 'retail_ps1')]]; pos = {i: n for n, i in enumerate(ids)}
    public_order = [pos[m['none']['instance_id']] for m in pub]
    for m in pub:
        for k in ('none', 'evsi', 'bma_evsi'):
            if m[k]['regret'] != col[k][pos[m['none']['instance_id']]]: raise SystemExit(f'public-data {k} differs from the crossed-arm rows')
    nb10 = A9.index(rows9)[('retail', 'retail_nbnom')]; hw = A11.index_rows(rows11, 'retail', 'retail_hat_w')
    col['evsi_nb10'] = [nb10[i]['evsi']['regret'] for i in ids]; col['evsi_hat_w'] = [hw[i]['evsi']['regret'] for i in ids]
    retail = dict(n=len(ids), instance_id=ids, public_order=public_order, columns=col)

    # Second source: sorted instance order.
    by10 = {}
    for r in rows10:
        if r.get('status') == 'OK' and 'method' in r: by10.setdefault((r['condition'], r['instance_id']), {})[r['method']] = r['regret']
    sids = sorted(i for c, i in by10 if c == 'stw_ps1'); shw = A11.index_rows(rows11, 'stw', 'stw_hat_w')
    scol = {k: [by10[('stw_ps1', i)][k] for i in sids] for k in ('none', 'evsi', 'bma_evsi')}
    scol.update(evsi_nb10=[by10[('stw_nb10', i)]['evsi'] for i in sids], bma_disp=[by10[('stw_disp', i)]['bma_evsi'] for i in sids],
                bma_curv=[by10[('stw_curv', i)]['bma_evsi'] for i in sids], evsi_hat_w=[shw[i]['evsi']['regret'] for i in sids])
    stw = dict(n=len(sids), instance_id=sids, columns=scol)
    del rows6, rows9, rows10, rows11

    runs = {131313: lambda: A7.analyse(rows7), 810810: lambda: A6.analyse(A6.load(a.public_data)),
            909090: lambda: A9.analyse(a.components, a.crossed_arms),
            101010: lambda: A10.analyse(a.dispersion, a.crossed_arms, a.components, data_dir),
            111111: lambda: A11.analyse(a.estimated, a.crossed_arms, a.components, a.dispersion, str(PKG / 'src'), data_dir)}
    shipped = {f: json.loads((PKG / 'results' / f).read_text()) for f in {c[0] for c in CHECKS}}
    streams, checks = {}, []
    for seed, run in runs.items():
        _, recs, log = recorded(run, seed)
        mine = [c for c in CHECKS if c[4] == seed]; last = 0; found = []
        for f, path, cohort, order, _, (ca, cb) in mine:
            e = at(shipped[f], path); iv = e.get('interval', e.get('bonferroni_98_75'))
            hits = [x for x in log if x['seed'] == seed and x['mean'] == e['mean'] and x['interval'] == iv]
            if len(hits) != 1: raise SystemExit(f'{f} {path}: {len(hits)} matching resampling calls')
            found.append(hits[0]['index']); last = max(last, hits[0]['index'])
            checks.append(dict(result=f, path=path, cohort=cohort, order=order, a=ca, b=cb, level=hits[0]['level'], seed=seed, call=hits[0]['index']))
        streams[str(seed)] = rle(recs[seed].calls[:last + 1])
    out = dict(description='Per-window realised losses of the headline real-data arms; see scripts/verify_headline_rows.py.',
               cluster='product code: the part of instance_id before the colon', bootstrap_resamples=10000,
               orders=dict(crossed='file order of the crossed-arm rows', public='file order of the public-data rows (public_order indexes the retail columns)',
                           sorted='instance_id sorted'),
               cohorts=dict(retail=retail, stw=stw), streams=streams, checks=checks,
               descriptive=dict(result='crossed_arms.json', path=['real', 0], keys=['D1_distribution', 'tail_loss']))
    with open(a.out, 'xb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=9, mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding='utf-8', newline='\n') as stream:
        json.dump(out, stream, separators=(',', ':')); stream.write('\n')
    print(len(checks), 'checks,', retail['n'], 'retail and', stw['n'], 'second-source windows ->', a.out)


if __name__ == '__main__':
    main()
