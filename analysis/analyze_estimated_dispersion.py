"""Estimated-dispersion analysis (dispersion rule; Supplementary Material, Tables S9 and S12; Table S24).
Reads per-instance rows from RUN_HOME.

Question: can the dispersion of the nominal belief be set from data observed before the decision, keeping the retail gain
without the harm seen on the near-Poisson second source?
Estimators (src/acquisition_study/real.py): successive-difference dispersion index -> NB size, snapped to {2,5,10,20,50} or Poisson.
  W = weeks 0..5 of the window;  H = W plus every earlier window of the same product.
Contrasts, A1(e) = (evsi_e - evsi_Poisson)/S, S = the source's Poisson no-measurement mean loss (retail S0 = 60.43 from the crossed-arm rows).
  H20: retail A1(W) <= -0.05 and upper < 0        H22: retail A1(H) <= -0.05 and upper < 0
  H21: stw    A1(W) upper limit < +0.02 (no harm)  H23: stw    A1(H) upper limit < +0.02
  Family of four, Bonferroni 98.75% product-cluster bootstrap intervals.
Descriptive (95%): A1(e) - A1(best fixed size in hindsight: retail 10, stw 20), A1(e) - A1(10) on stw, the distribution of the
estimated sizes, A1 by estimated size, loss summaries, crossed effects. Secondary variants assembled from archived rows (no run):
raw variance/mean index (W, H), and two-fold product cross-fitting of one pooled size per source (loss-tuned; pooled index).
Consistency: every estimated-dispersion row must equal the archived row of the fixed-size condition named by its recorded size (Poisson -> ps1),
and the recorded size must equal the estimator recomputed here.
"""
import argparse, hashlib, json, sys
from collections import Counter
import numpy as np
HERE = __file__.rsplit('/', 1)[0]
sys.path.insert(0, HERE)
import analyze_crossed_arms as A7
import analyze_components as A9

SIZES = (2, 5, 10, 20, 50); ARMS = A9.ARMS; CMP = ('design_index', 'action', 'regret')

def index_rows(rows, task, cond):
    out = {}
    for r in rows:
        if r.get('status') != 'OK' or 'method' not in r or r['task'] != task or r['condition'] != cond: continue
        if r['method'] in out.setdefault(r['instance_id'], {}): raise ValueError(f'duplicate row {cond} {r["instance_id"]} {r["method"]}')
        out[r['instance_id']][r['method']] = r
    return out

def contrast(d, cl, level, rng, kind=None):
    lo, hi = A7.cluster_boot(d, cl, level, rng); out = dict(mean=float(d.mean()), interval=[lo, hi], level=level)
    if kind == 'gain': out['criterion_met'] = bool(d.mean() <= -.05 and hi < 0)
    if kind == 'noharm': out['criterion_met'] = bool(hi < .02)
    return out

def summary(x): return dict(mean=float(x.mean()), median=float(np.median(x)), q90=float(np.quantile(x, .9)), cvar=A9.cvar(x))

def raw_index(seqs):
    q = np.concatenate([np.asarray(s, float) for s in seqs]); m = q.mean()
    return (float(q.var(ddof=1) / m), float(m)) if m > 0 and len(q) > 1 else (float('nan'), 0.)

def fold(product): return int(hashlib.sha256(product.encode()).hexdigest(), 16) % 2

def source(name, by11, refs, data, real, S, cl, ids, rng, best, hyp):
    """refs: {None: Poisson cell, s: fixed-size cell} with all arms per window."""
    recs = {r['instance_id']: r for r in data['instances']}; P = refs[None]
    arr = lambda cell, a: np.array([cell[i][a]['regret'] for i in ids])
    out = dict(n=len(ids), clusters=int(len(set(cl))), S=S, checks={}, estimators={})
    for est, cond in (('W', f'{name}_hat_w'), ('H', f'{name}_hat_h')):
        cell = by11[cond]
        if sorted(cell) != ids: raise ValueError(f'{cond}: instance set differs ({len(cell)} vs {len(ids)})')
        used = {i: cell[i]['evsi'].get('belief_size_used', 'missing') for i in ids}
        recompute = {i: real.estimated_size(data, recs[i], 'diff_window' if est == 'W' else 'diff_history') for i in ids}
        bad_size = sum(used[i] != recompute[i] for i in ids); bad_rows = 0; bad_arm = Counter()
        for i in ids:
            ref = refs[used[i]] if used[i] in refs else None
            for a in ARMS:
                if ref is None or tuple(cell[i][a][k] for k in CMP) != tuple(ref[i][a][k] for k in CMP): bad_rows += 1; bad_arm[a] += 1
        out['checks'][est] = dict(size_recomputation_mismatches=bad_size, rows_differing_from_fixed_size_condition=bad_rows, by_arm=dict(bad_arm))
        L = {a: arr(cell, a) for a in ARMS}; d = (L['evsi'] - arr(P, 'evsi')) / S
        sizes = [used[i] for i in ids]; cnt = Counter('Poisson' if s is None else str(s) for s in sizes)
        e = dict(size_distribution={k: cnt.get(k, 0) for k in ['2', '5', '10', '20', '50', 'Poisson']},
                 A1=contrast(d, cl, .9875, rng, 'gain' if name == 'retail' else 'noharm'),
                 A1_95=contrast(d, cl, .95, rng),
                 minus_best_fixed=contrast((L['evsi'] - arr(refs[best], 'evsi')) / S, cl, .95, rng), best_fixed=best,
                 minus_size10=contrast((L['evsi'] - arr(refs[10], 'evsi')) / S, cl, .95, rng),
                 none_minus_poisson_none=contrast((L['none'] - arr(P, 'none')) / S, cl, .95, rng),
                 loss=dict(evsi=summary(L['evsi']), none=summary(L['none']), evsi_poisson=summary(arr(P, 'evsi')), best_fixed=summary(arr(refs[best], 'evsi'))),
                 cross=A9.cross_block(L, S, cl, rng), by_size={})
        for k in e['size_distribution']:
            m = np.array([('Poisson' if s is None else str(s)) == k for s in sizes])
            if m.sum() >= 30: e['by_size'][k] = dict(n=int(m.sum()), mean=float(d[m].mean()), interval=A7.cluster_boot(d[m], cl[m], .95, rng))
        if est == 'H': e['windows_with_history'] = int(sum(bool(real.history_sequences(data, recs[i])) for i in ids))
        out['estimators'][est] = e
        out[hyp[est]] = e['A1']
    # ---- secondary variants assembled from archived rows (descriptive; no run)
    E = {s: arr(refs[s], 'evsi') for s in refs}; sec = {}
    def assembled(choice):
        x = np.array([E[choice[k]][k] for k in range(len(ids))]); return contrast((x - E[None]) / S, cl, .95, rng)
    for est in ('W', 'H'):
        ch = []
        for i in ids:
            seqs = [recs[i]['weeks'][:real.PRE_DECISION_WEEKS]] + (real.history_sequences(data, recs[i]) if est == 'H' else [])
            ch.append(real.snap_size(*raw_index(seqs)))
        sec[f'raw_index_{est}'] = dict(size_distribution=dict(Counter('Poisson' if s is None else str(s) for s in ch)), A1=assembled(ch))
    f = np.array([fold(i.split(':')[0]) for i in ids]); keys = [None] + list(SIZES)
    tuned = [None] * len(ids); pooled = [None] * len(ids); picks = {}
    for k in (0, 1):
        other = f != k
        best_k = min(keys, key=lambda s: E[s][other].mean()); picks[f'loss_tuned_fold{k}'] = 'Poisson' if best_k is None else best_k
        pi = real.snap_size(*real.dispersion_index([recs[ids[j]]['weeks'][:real.PRE_DECISION_WEEKS] for j in np.where(other)[0]])); picks[f'pooled_index_fold{k}'] = 'Poisson' if pi is None else pi
        for j in np.where(~other)[0]: tuned[j] = best_k; pooled[j] = pi
    sec['crossfit_loss_tuned'] = dict(picks={k: v for k, v in picks.items() if 'loss' in k}, A1=assembled(tuned))
    sec['crossfit_pooled_index'] = dict(picks={k: v for k, v in picks.items() if 'pooled' in k}, A1=assembled(pooled))
    out['secondary_assembled'] = sec
    return out

def analyse(home, v7, v9, v10, src, data_dir, seed=111111):
    sys.path.insert(0, src); from acquisition_study import real
    rng = np.random.default_rng(seed); rows11 = A7.load(home); res = dict(failures=dict(A9.failures(rows11)))
    r7, r9, r10 = A7.load(v7), A7.load(v9), A7.load(v10)
    # retail
    refs = {None: index_rows(r7, 'retail', 'retail_ps1'), 10: index_rows(r9, 'retail', 'retail_nbnom')}
    for s in (2, 5, 20, 50): refs[s] = index_rows(r10, 'retail', f'retail_nb{s}')
    ids = sorted(refs[None]); cl = np.array([i.split(':')[0] for i in ids]); S0 = float(np.mean([refs[None][i]['none']['regret'] for i in ids]))
    for s, c in refs.items():
        if sorted(c) != ids: raise ValueError(f'retail reference {s} differs')
    by11 = {c: index_rows(rows11, 'retail', c) for c in ('retail_hat_w', 'retail_hat_h')}
    res['retail'] = source('retail', by11, refs, json.load(open(f'{data_dir}/retail_instances.json')), real, S0, cl, ids, rng, 10, dict(W='H20', H='H22'))
    # second source
    refs = {None: index_rows(r10, 'stw', 'stw_ps1')}
    for s in SIZES: refs[s] = index_rows(r10, 'stw', f'stw_nb{s}')
    ids = sorted(refs[None]); cl = np.array([i.split(':')[0] for i in ids]); S = float(np.mean([refs[None][i]['none']['regret'] for i in ids]))
    by11 = {c: index_rows(rows11, 'stw', c) for c in ('stw_hat_w', 'stw_hat_h')}
    res['stw'] = source('stw', by11, refs, json.load(open(f'{data_dir}/stw_instances.json')), real, S, cl, ids, rng, 20, dict(W='H21', H='H23'))
    return res

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0]); ap.add_argument('home'); ap.add_argument('--out', required=True)
    ap.add_argument('--crossed-arms', dest='v7', required=True, help='RUN_HOME of the crossed-arm configuration'); ap.add_argument('--components', dest='v9', required=True, help='RUN_HOME of the component-analysis configuration')
    ap.add_argument('--dispersion', dest='v10', required=True, help='RUN_HOME of the dispersion-analysis configuration'); ap.add_argument('--src', default=str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'src'))
    ap.add_argument('--data', default=str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'data/processed')); a = ap.parse_args()
    res = analyse(a.home, a.v7, a.v9, a.v10, a.src, a.data); json.dump(res, open(a.out, 'w'), indent=1)
    print(json.dumps(dict(failures=res['failures'], **{k: dict(checks=res[k]['checks'], **{h: res[k][h] for h in ('H20', 'H21', 'H22', 'H23') if h in res[k]}) for k in ('retail', 'stw')}), indent=1))
