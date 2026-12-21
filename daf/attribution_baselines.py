"""Shapley values and a greedy ablation path on the four crossed systems, against the DAF contrasts (Table 11 and
Section 9.3 of the main text).

Part 1 (Table 11): model family B, 4:1 cost ratio, reference prior; gift retail (98.75% intervals) and M5 store CA_1 (95%).
Same per-window losses, loss scale S, product clusters, resamples (B = 10,000) and seed as the DAF reports
(daf/run_reports.py). Shapley value of a module = mean of its two conditional effects (Shorrocks 2013): decision
(D_N + D_C)/2, measurement (G_N + G_C)/2. Greedy ablation path (Fawcett and Hoos 2016): from N/N, exchange first the module
whose single exchange gives the lower mean loss, then the other; the two steps of the path are the module contributions.

Part 2 (Section 9.3): the interaction I and the Shapley values on gift retail, weekly sales, grocery and M5 CA_1 under model
families B (rows RUNS) and A (rows RUNS_A), 4:1, reference prior; 98.75% intervals for gift retail under family B, 95% otherwise.

Usage: python daf/attribution_baselines.py --runs RUNS [RUNS2 ...] --runs-family-a RUNS_A [...] --out OUT/attribution_baselines.json
The run homes are those of daf/run_reports.py (README, sections Rule table and audit and Two incumbent model families).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import daf_report as DR  # noqa: E402
import rows_loader as RL  # noqa: E402


def table_11():
    out = {}
    for src, level in (('retail', .9875), ('m5', .95)):
        d = RL.load(src, 'ref'); S = d['S']; s = d['systems']
        boot = DR.ClusterBootstrap(d['clusters'], DR.B_DEFAULT, DR.SEED)
        pct = lambda v: 100.0 * np.asarray(v, float) / S

        def e(v):
            m = boot.means(pct(v))
            return dict(est=round(float(pct(v).mean()), 3), ci=[round(x, 3) for x in DR._q(m, level)]), m
        c = dict(total=s['C/C'] - s['N/N'], D_N=s['N/C'] - s['N/N'], G_C=s['C/C'] - s['N/C'], G_N=s['C/N'] - s['N/N'], D_C=s['C/C'] - s['C/N'])
        c['I'] = c['G_C'] - c['G_N']
        c['shapley_decision'] = (c['D_N'] + c['D_C']) / 2
        c['shapley_measurement'] = (c['G_N'] + c['G_C']) / 2
        c['NB10_minus_NN'] = s['NB(10) nominal'] - s['N/N']
        c['NB10_minus_CC'] = s['NB(10) nominal'] - s['C/C']
        res, draws = {}, {}
        for k, v in c.items(): res[k], draws[k] = e(v)
        dec_first = c['D_N'].mean() < c['G_N'].mean()
        res['ablation_path'] = dict(first='decision' if dec_first else 'measurement',
                                    decision=res['D_N'] if dec_first else res['D_C'], measurement=res['G_C'] if dec_first else res['G_N'],
                                    share_resamples_decision_first=round(float(np.mean(draws['D_N'] < draws['G_N'])), 3))
        res.update(S=round(S, 3), windows=len(d['ids']), clusters=int(boot.K), level=level,
                   mean_loss={k: round(float(v.mean()), 2) for k, v in s.items() if k in ('N/N', 'N/C', 'C/N', 'C/C', 'NB(10) nominal')})
        out[RL.NAMES[src]] = res
    return out


def interaction_all_sources(runs_b, runs_a):
    out = {}
    for fam, runs in (('B', runs_b), ('A', runs_a)):
        RL.set_runs(runs)
        for src in ('retail', 'stw', 'grocery', 'm5'):
            d = RL.load(src, 'ref'); S = d['S']; s = d['systems']
            lv = RL.reading_level(src, 'ref' if fam == 'B' else 'nosin')  # family A: 95% on every source
            boot = DR.ClusterBootstrap(d['clusters'], DR.B_DEFAULT, DR.SEED)

            def e(v):
                v = 100 * np.asarray(v, float) / S; q = DR._q(boot.means(v), lv)
                return dict(est=round(float(v.mean()), 2), ci=[round(float(x), 2) for x in q])
            DN, GC, GN, DC = s['N/C'] - s['N/N'], s['C/C'] - s['N/C'], s['C/N'] - s['N/N'], s['C/C'] - s['C/N']
            out[f'{RL.NAMES[src]} | family {fam}'] = dict(
                level=lv, D_N=e(DN), D_C=e(DC), shapley_decision=e((DN + DC) / 2),
                G_N=e(GN), G_C=e(GC), shapley_measurement=e((GN + GC) / 2), I=e(GC - GN))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', nargs='+', required=True, help='run homes of model family B')
    ap.add_argument('--runs-family-a', nargs='+', required=True, help='run homes of model family A (same names)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    RL.set_runs(a.runs)
    res = dict(table_11=table_11(), interaction_all_sources=interaction_all_sources(a.runs, a.runs_family_a))
    Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in res['interaction_all_sources'].items(): print(k, 'I', v['I'])


if __name__ == '__main__':
    main()
