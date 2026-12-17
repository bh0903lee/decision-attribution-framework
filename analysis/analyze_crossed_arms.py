"""Analysis of the crossed arms (Supplementary Material, Table S5; Fig. 4). Reads per-instance rows from RUN_HOME.

Design/decision split. Unit S = mean realised 'none' loss of the cell. With regrets r_X per instance:
  D1 = (evsi_design_bma_act - evsi)/S          decision effect, EVSI design held fixed
  G1 = (bma_evsi - evsi_design_bma_act)/S      design effect, enlarged-class decision held fixed
  G2 = (bma_design_evsi_act - evsi)/S          design effect, primary-belief decision held fixed
  D2 = (bma_evsi - bma_design_evsi_act)/S      decision effect, enlarged-class design held fixed
  total = D1 + G1 = G2 + D2 = (bma_evsi - evsi)/S
Retail ps1 (primary): Bonferroni 98.75% StockCode cluster bootstrap over the four contrasts, effect threshold 5% of S,
upper limit < 0. H5: D1 meets the threshold. H6 ("robust design"): G1 AND G2 both meet it. Turbofan pc0: descriptive.
Descriptive extras (episode-wise class weighting motivates them, target = large-loss avoidance): instance distribution
of D1, share of the total decision gain carried by the top-10% instances, tail (worst-10%) mean loss per arm, design agreement.
Consistency checks against the public-data comparison rows (same instances, common random numbers): evsi / bma_evsi / none regrets identical,
bma_design_evsi_act == public-data fixed_{j_bma}.
"""
import argparse, json, pathlib, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import run_rows

CONTRASTS = {'D1': ('evsi_design_bma_act', 'evsi'), 'G1': ('bma_evsi', 'evsi_design_bma_act'),
             'G2': ('bma_design_evsi_act', 'evsi'), 'D2': ('bma_evsi', 'bma_design_evsi_act'), 'total': ('bma_evsi', 'evsi')}
PRIMARY = ('D1', 'G1', 'G2', 'D2')

def load(home):
    """Rows of the last attempt of every job, validated against its manifest (run_rows.py)."""
    return run_rows.load(home)

def cluster_boot(values, clusters, level, rng, B=10000):
    values = np.asarray(values); clusters = np.asarray(clusters); ids = np.unique(clusters)
    S = np.array([values[clusters == c].sum() for c in ids]); N = np.array([(clusters == c).sum() for c in ids])
    idx = rng.integers(len(ids), size=(B, len(ids))); means = S[idx].sum(1) / N[idx].sum(1); a = (1 - level) / 2
    return [float(np.quantile(means, a)), float(np.quantile(means, 1 - a))]

def index(rows):
    """(task, condition) -> list of {method: row} per real-data instance; one evaluation per instance (guard)."""
    run_rows.require_ok(rows, lambda r: r.get('task') in ('retail', 'turbofan'))
    by = defaultdict(dict); seen = set()
    for r in rows:
        if r.get('status') != 'OK' or 'method' not in r or r['task'] not in ('retail', 'turbofan'): continue
        key = (r['task'], r['condition'], r['instance_id'], r['method'])
        if key in seen: raise ValueError(f'duplicate real-data row {key}')
        seen.add(key); by[(r['task'], r['condition'], r['instance_id'])][r['method']] = r
    cells = defaultdict(list)
    for (task, cond, iid), m in by.items(): cells[(task, cond)].append(m)
    return cells

def hindsight_minimum():
    rec = json.load(open(pathlib.Path(__file__).resolve().parents[1] / 'data/processed/turbofan_instances.json'))['instances']
    return {i['instance_id']: min(i['realised_loss'].values()) for i in rec}

def analyse(rows, reference=None):
    rng = np.random.default_rng(131313); out = dict(real=[], checks=None); cells = index(rows); hmin = hindsight_minimum()
    for (task, cond), ms in sorted(cells.items()):
        h = hmin if task == 'turbofan' else {}
        S = float(np.mean([m['none']['regret'] + h.get(m['none']['instance_id'], 0.) for m in ms]))
        clusters = [m['none']['instance_id'].split(':')[0] if task == 'retail' else m['none']['instance_id'] for m in ms]
        primary = bool(ms[0]['none'].get('primary'))
        e = dict(task=task, condition=cond, primary=primary, n=len(ms), clusters=len(set(clusters)), S=S,
                 mean_regret={k: float(np.mean([m[k]['regret'] for m in ms])) for k in ms[0] if not k.startswith('fixed') and k not in ('true_model_bayes', 'full_eig_correct')})
        for name, (a, b) in CONTRASTS.items():
            d = [(m[a]['regret'] - m[b]['regret']) / max(S, 1e-9) for m in ms]
            ci = cluster_boot(d, clusters, .9875, rng) if task == 'retail' else cluster_boot(d, clusters, .95, rng)
            e[name] = dict(a=a, b=b, mean=float(np.mean(d)), interval=ci, level=.9875 if task == 'retail' else .95,
                           positive=bool(np.mean(d) <= -.05 and ci[1] < 0))
        e['identity_D1_plus_G1_minus_total'] = e['D1']['mean'] + e['G1']['mean'] - e['total']['mean']
        # Design agreement and the design each parent chose.
        e['design_agreement'] = float(np.mean([m['evsi']['design_index'] == m['bma_evsi']['design_index'] for m in ms]))
        e['design_choice'] = {k: dict(sorted(Counter(m[k]['design'] for m in ms).items())) for k in ('evsi', 'bma_evsi')}
        # Decision-effect distribution (raw loss units) and tail structure.
        g = np.array([m['evsi']['regret'] - m['evsi_design_bma_act']['regret'] for m in ms])  # gain of the enlarged-class decision at the EVSI design
        order = np.argsort(-g); top = max(1, int(np.ceil(.1 * len(g))))
        e['D1_distribution'] = dict(better=float(np.mean(g > 1e-12)), same=float(np.mean(np.abs(g) <= 1e-12)), worse=float(np.mean(g < -1e-12)),
                                    median_gain=float(np.median(g)), mean_gain=float(g.mean()),
                                    top10pct_share_of_total_gain=float(g[order[:top]].sum() / g.sum()) if abs(g.sum()) > 1e-12 else None)
        tail = {}
        for k in ('none', 'evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'bma_evsi'):
            loss = np.sort(np.array([m[k]['regret'] + h.get(m[k]['instance_id'], 0.) for m in ms]))[::-1]
            tail[k] = dict(worst10pct_mean=float(loss[:top].mean()), q90=float(np.quantile(loss, .9)), q99=float(np.quantile(loss, .99)))
        e['tail_loss'] = tail
        if task == 'retail':
            e['by_start_week'] = {}
            for sw in sorted({m['none']['instance_id'].split(':')[1] for m in ms}):
                sub = [m for m in ms if m['none']['instance_id'].split(':')[1] == sw]
                e['by_start_week'][sw] = dict(n=len(sub), **{name: float(np.mean([(m[a]['regret'] - m[b]['regret']) / max(S, 1e-9) for m in sub])) for name, (a, b) in CONTRASTS.items()})
            if primary:
                e['H5_decision_effect'] = e['D1']['positive']
                e['H6_robust_design'] = bool(e['G1']['positive'] and e['G2']['positive'])
                e['design_effect_sign_consistent'] = bool(np.sign(e['G1']['mean']) == np.sign(e['G2']['mean']))
                e['design_smaller_than_decision'] = bool(max(abs(e['G1']['mean']), abs(e['G2']['mean'])) < abs(e['D1']['mean']))
        out['real'].append(e)
    if reference is not None:
        ref = index(reference); checks = []
        for (task, cond), ms in sorted(cells.items()):
            rm = {m['none']['instance_id']: m for m in ref.get((task, cond), [])}
            common = [m for m in ms if m['none']['instance_id'] in rm]
            diff = {k: float(max((abs(m[k]['regret'] - rm[m['none']['instance_id']][k]['regret']) for m in common), default=0.)) for k in ('none', 'evsi', 'bma_evsi')}
            fixed = float(max((abs(m['bma_design_evsi_act']['regret'] - rm[m['none']['instance_id']][f"fixed_{m['bma_evsi']['design_index']}"]['regret']) for m in common), default=0.))
            checks.append(dict(task=task, condition=cond, n=len(ms), in_reference=len(common), max_abs_regret_diff=diff, max_abs_diff_bma_design_vs_ref_fixed=fixed,
                               identical=bool(len(common) == len(ms) and max(diff.values()) < 1e-9 and fixed < 1e-9)))
        out['checks'] = checks
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('home'); ap.add_argument('--out', required=True); ap.add_argument('--reference', help='public-data comparison RUN_HOME for the common-random-number checks'); a = ap.parse_args()
    res = analyse(load(a.home), load(a.reference) if a.reference else None)
    failed = [f"{c['task']}/{c['condition']}" for c in res['checks'] or [] if not c['identical']]
    if failed: raise SystemExit(f'consistency check against the reference failed for {failed}; no output written')
    json.dump(res, open(a.out, 'x'), indent=1)
