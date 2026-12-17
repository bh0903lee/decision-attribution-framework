"""Common-grid check of the curvature-only class: reference invariance, changes vs archived retail_curv rows, H10 and the other retail_curv outputs of
analyze_components.analyse with the retail_curv rows replaced by the common-grid rows.

Usage: python analysis/curvature_common_grid_analyze.py --common FILE.jsonl --own FILE.jsonl --crossed-arms RUN_HOME --components RUN_HOME --out FILE.json
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import argparse, copy, json, sys
from collections import Counter
from pathlib import Path
import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'analysis'))
import run_rows  # noqa: E402
import analyze_crossed_arms as A7  # noqa: E402
import analyze_components as AC  # noqa: E402

FIELDS = ('design_index', 'action', 'regret')


def jsonl(path):
    out = {}
    for line in open(path):
        rec = json.loads(line)
        for r in rec['rows']:
            key = (r['instance_id'], r['method']); assert key not in out; out[key] = r
    return out


def cond_rows(rows, task, cond):
    out = {}
    for r in rows:
        if r.get('task') == task and r.get('condition') == cond and 'method' in r:
            key = (r['instance_id'], r['method']); assert key not in out; out[key] = r
    return out


def compare(a, b, ids, methods, fields=FIELDS):
    res = {}
    for m in methods:
        diff = [i for i in ids if any(a[i, m].get(f) != b[i, m].get(f) for f in fields)]
        res[m] = dict(windows_differing=len(diff), design_differing=sum(a[i, m]['design_index'] != b[i, m]['design_index'] for i in ids),
                      action_differing=sum(a[i, m]['action'] != b[i, m]['action'] for i in ids),
                      loss_differing=sum(a[i, m]['regret'] != b[i, m]['regret'] for i in ids), examples=diff[:10])
    return res


def boot_sens(x, ids, S):
    """Bootstrap of analysis/curvature_grid_sensitivity.py (seed 20261014, 40 x 250, 98.75%)."""
    clusters = sorted({i.rsplit(':', 1)[0] for i in ids}); cpos = {c: k for k, c in enumerate(clusters)}
    ind = np.array([cpos[i.rsplit(':', 1)[0]] for i in ids]); ns = np.bincount(ind); sums = np.bincount(ind, weights=x)
    rng = np.random.default_rng(20261014); vals = []
    for _ in range(40):
        k = rng.integers(0, len(clusters), size=(250, len(clusters))); vals.extend((sums[k].sum(1) / ns[k].sum(1) / S).tolist())
    ci = np.quantile(vals, [.00625, .99375]).tolist(); e = float(np.mean(x) / S)
    return dict(effect=e, interval_98_75=ci, criterion=bool(e <= -.05 and ci[1] < 0))


def diff_json(a, b, path=''):
    """Paths where two JSON-like trees differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += diff_json(a.get(k), b.get(k), f'{path}.{k}' if path else str(k))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        out = []
        for k, (x, y) in enumerate(zip(a, b)): out += diff_json(x, y, f'{path}[{k}]')
        return out
    return [] if a == b else [path]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--common', required=True); ap.add_argument('--own', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--crossed-arms', required=True, help='run home of the crossed-arm analysis'); ap.add_argument('--components', required=True, help='run home of the component analysis')
    a = ap.parse_args(); V7, V9 = a.crossed_arms, a.components
    new = jsonl(a.common); own = jsonl(a.own)
    v7_all = A7.load(V7); v9_all = A7.load(V9)
    xa = cond_rows(v7_all, 'retail', 'retail_ps1'); old = cond_rows(v9_all, 'retail', 'retail_curv')
    ids = sorted(i for i, m in xa if m == 'evsi'); assert len(ids) == 4489
    assert {i for i, m in new} == set(ids) == {i for i, m in old} == {i for i, m in own}
    methods = sorted({m for _, m in old}); assert methods == sorted({m for _, m in new})
    out = dict(n_windows=len(ids), n_products=len({i.split(':')[0] for i in ids}))
    # 0. code identity: own grid re-run vs archived retail_curv rows (all fields that the archive stores)
    keys = ('design', 'design_index', 'action', 'regret', 'score', 'no_assay_belief_risk')
    out['code_identity_own_grid_vs_archived'] = {m: sum(any(own[i, m].get(k) != old[i, m].get(k) for k in keys) for i in ids) for m in methods}
    # 1. reference invariance: common-grid primary-belief arms vs crossed-arm reference (same nominal belief, same grid)
    prim = ['none', 'evsi', 'full_eig', 'targeted_eig'] + [f'fixed_{j}' for j in range(9)] + ['true_model_bayes', 'full_eig_correct', 'full_information', 'random']
    prim = [m for m in prim if (ids[0], m) in xa]
    out['reference_invariance_common_vs_crossed_arms'] = compare(new, xa, ids, prim)
    out['reference_invariance_common_vs_crossed_arms_score'] = dict(
        evsi_score_differing=sum(new[i, 'evsi'].get('score') != xa[i, 'evsi'].get('score') for i in ids),
        evsi_score_max_abs_diff=max(abs(new[i, 'evsi']['score'] - xa[i, 'evsi']['score']) for i in ids))
    out['reference_invariance_archived_curv_vs_crossed_arms'] = compare(old, xa, ids, prim)
    out['mean_loss_evsi'] = dict(crossed_arms=float(np.mean([xa[i, 'evsi']['regret'] for i in ids])),
                                 curv_archived=float(np.mean([old[i, 'evsi']['regret'] for i in ids])),
                                 curv_common=float(np.mean([new[i, 'evsi']['regret'] for i in ids])))
    # 2. changes vs the archived curvature-only run
    out['changes_common_vs_archived_curv'] = compare(new, old, ids, methods)
    # 58-window consistency with the released local sensitivity rows
    loc = json.loads((PKG / 'results/curvature_grid_sensitivity_rows.json').read_text())
    sel = set(loc['selected_ids']); assert len(sel) == 58
    out['local58_rows_match'] = {m: sum(any(new[x['instance_id'], m][k] != x['common_full_class_grid_rows'][m][k] for k in FIELDS) for x in loc['rows'])
                                 for m in ('evsi', 'evsi_design_bma_act', 'bma_evsi', 'bma_design_evsi_act')}
    ch = out['changes_common_vs_archived_curv']
    out['bma_evsi_changes_inside_outside_58'] = dict(
        design_inside=sum(new[i, 'bma_evsi']['design_index'] != old[i, 'bma_evsi']['design_index'] for i in sel),
        design_outside=sum(new[i, 'bma_evsi']['design_index'] != old[i, 'bma_evsi']['design_index'] for i in ids if i not in sel),
        loss_inside=sum(new[i, 'bma_evsi']['regret'] != old[i, 'bma_evsi']['regret'] for i in sel),
        loss_outside=sum(new[i, 'bma_evsi']['regret'] != old[i, 'bma_evsi']['regret'] for i in ids if i not in sel))
    out['changes_outside_58'] = {m: dict(design=sum(new[i, m]['design_index'] != old[i, m]['design_index'] for i in ids if i not in sel),
                                         loss=sum(new[i, m]['regret'] != old[i, m]['regret'] for i in ids if i not in sel)) for m in methods}
    # 3. analyse() re-run: archived (must equal results/) and with the retail_curv rows replaced
    published = json.loads((PKG / 'results/component_analysis.json').read_text())
    orig_load = A7.load

    def patched(home):
        rows = orig_load(home)
        if os.path.realpath(home) != os.path.realpath(V9): return rows
        rep = []
        for r in rows:
            if r.get('task') == 'retail' and r.get('condition') == 'retail_curv' and 'method' in r:
                q = copy.deepcopy(r); n = new[r['instance_id'], r['method']]
                for k in ('design', 'design_index', 'action', 'regret', 'score', 'no_assay_belief_risk'):
                    if k in r or k in n: q[k] = n.get(k)
                rep.append(q)
            else: rep.append(r)
        return rep
    res_arch = AC.analyse(V9, V7)
    res_arch = json.loads(json.dumps(res_arch))
    out['analyse_archived_equals_published'] = diff_json(res_arch, published) == []
    A7.load = patched; AC.A7.load = patched
    res_new = json.loads(json.dumps(AC.analyse(V9, V7)))
    A7.load = orig_load; AC.A7.load = orig_load
    changed_paths = diff_json(res_arch, res_new)
    out['analyse_changed_paths'] = changed_paths
    out['analyse_changed_paths_not_curv'] = [p for p in changed_paths if 'curv' not in p]
    out['H10_published'] = published['primary']['H10_T_curvature_only_class']
    out['H10_common_grid'] = res_new['primary']['H10_T_curvature_only_class']
    out['curv_minus_full'] = dict(published=published['secondary']['curv_minus_full'], common=res_new['secondary']['curv_minus_full'])
    out['checks_curv_primary_arms'] = dict(published=published['checks']['curv_primary_arms'], common=res_new['checks']['curv_primary_arms'])
    pc, nc = published['conditions']['retail_curv'], res_new['conditions']['retail_curv']
    tab = lambda e: dict(evsi=dict(mean=e['loss']['evsi']['mean'], median=e['loss']['evsi']['median'], cvar=e['loss']['evsi']['cvar']),
                         bma_evsi=dict(mean=e['loss']['bma_evsi']['mean'], median=e['loss']['bma_evsi']['median'], cvar=e['loss']['bma_evsi']['cvar']),
                         same_pct=100 * e['design_agreement'], D1=e['cross_own_scale']['D1'], G1=e['cross_own_scale']['G1'], G2=e['cross_own_scale']['G2'],
                         D2=e['cross_own_scale']['D2'], total=e['cross_own_scale']['total'], interaction=e['cross_own_scale']['interaction_G1_minus_G2'],
                         S_own=e['S_own'], evsi_minus_none_own=e['evsi_minus_none_own'], design_choice=e['design_choice'])
    out['table_S19_curvature_row'] = dict(published=tab(pc), common=tab(nc))
    # 4. bootstrap of the local sensitivity script, for comparison with the 58-window -2.2%
    S = float(np.mean([xa[i, 'none']['regret'] for i in ids])); out['S0'] = S
    ref = np.array([xa[i, 'evsi']['regret'] for i in ids])
    L = lambda d, m: np.array([d[i, m]['regret'] for i in ids])
    out['sensitivity_bootstrap'] = dict(H10_archived=boot_sens(L(old, 'bma_evsi') - ref, ids, S), H10_common=boot_sens(L(new, 'bma_evsi') - ref, ids, S),
                                        D1_archived=boot_sens(L(old, 'evsi_design_bma_act') - L(old, 'evsi'), ids, S),
                                        D1_common=boot_sens(L(new, 'evsi_design_bma_act') - L(new, 'evsi'), ids, S))
    out['mean_losses'] = {m: dict(archived=float(L(old, m).mean()), common=float(L(new, m).mean())) for m in ('none', 'evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'robust_evsi', 'robust_eig')}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ('analyse_changed_paths',)}, indent=1)[:12000])
