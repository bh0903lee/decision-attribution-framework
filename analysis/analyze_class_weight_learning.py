"""Class-weight learning (Supplementary Material, Tables S18 and S19; Fig. S3).

Retail ps1: units = SKUs, split dev/test by SKU hash (rows carry unit_split). eta for the hedge and audit rules is chosen
on DEV windows with episode_index >= 1 by minimum CVaR_0.9 of realised loss (ties -> smallest eta). The contrasts use TEST
windows with episode_index >= 1 only.
  CVaR_0.9(X) = mean of the top-10% realised losses of arm X.  E(X) = [CVaR(X) - CVaR(bma_evsi)] / CVaR(none)
  H7 (primary): E(ep_A{eta*}) <= -0.05 with 95% SKU-cluster-bootstrap upper limit < 0.
  secondary (97.5%): E(ep_L), E(ep_H{eta*}). Non-inferiority (descriptive): mean (X - bma_evsi)/S <= +0.02.
Synthetic inventory (episodic units, 8 episodes): H8 recovery = (bma_evsi - ep_L)/(bma_evsi - true_model_bayes) on episodes
4..7 pooled >= 0.5 for the in-class kappas {0, .25, .5}; unit bootstrap 95%; kappa = .15 descriptive; mean weight on the
true-kappa models per episode.
"""
import argparse, json, re, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0])
import run_rows

ETAS = [.5, 1., 2., 4.]

def load(home):
    return run_rows.load(home)

def cvar(losses, q=.9):
    v = np.sort(np.asarray(losses, float))[::-1]; k = max(1, int(np.ceil((1 - q) * len(v)))); return float(v[:k].mean())

def fmt(eta): return f'{eta:g}'

def cells_of(rows, task):
    run_rows.require_ok(rows, lambda r: r.get('task') == task)
    by = defaultdict(dict); seen = set()
    for r in rows:
        if r.get('status') != 'OK' or 'method' not in r or r['task'] != task: continue
        iid = r.get('instance_id', r['instance']); key = (r['condition'], iid, r['method'])
        if key in seen: raise ValueError(f'duplicate row {key}')
        seen.add(key); by[(r['condition'], iid)][r['method']] = r
    cells = defaultdict(list)
    for (cond, iid), m in by.items(): cells[cond].append(m)
    return cells

def retail(cells, rng):
    out = {}
    for cond, ms in sorted(cells.items()):
        ep = [m for m in ms if 'ep_L' in m]
        first = [m for m in ep if m['ep_L']['episode_index'] == 0]
        out_c = dict(condition=cond, n_windows=len(ms), n_with_history=len(ep) - len(first),
                     episode0_variants_equal_bma=all(m[k]['regret'] == m['bma_evsi']['regret'] for m in first for k in m if k.startswith('ep_')))
        dev = [m for m in ep if m['ep_L']['unit_split'] == 'dev' and m['ep_L']['episode_index'] >= 1]
        test = [m for m in ep if m['ep_L']['unit_split'] == 'test' and m['ep_L']['episode_index'] >= 1]
        out_c.update(n_dev=len(dev), n_test=len(test), dev_skus=len({m['ep_L']['unit'] for m in dev}), test_skus=len({m['ep_L']['unit'] for m in test}))
        def loss(ms_, k): return [m[k]['regret'] for m in ms_]  # retail hindsight loss is 0: regret == realised loss
        sel = {}
        for rule in ('H', 'A'):
            scores = {fmt(e): cvar(loss(dev, f'ep_{rule}{fmt(e)}')) for e in ETAS}
            sel[rule] = min(ETAS, key=lambda e: (scores[fmt(e)], e)); out_c[f'dev_cvar_{rule}'] = scores
        out_c['eta_star'] = {k: fmt(v) for k, v in sel.items()}
        arms = ['none', 'evsi', 'bma_evsi', 'ep_L', f'ep_H{fmt(sel["H"])}', f'ep_A{fmt(sel["A"])}']
        S = float(np.mean(loss(test, 'none'))); C0 = cvar(loss(test, 'none')); out_c.update(S=S, cvar_none=C0, test=dict())
        units = np.array([m['ep_L']['unit'] for m in test]); ids = np.unique(units); idx_by = {u: np.flatnonzero(units == u) for u in ids}
        L = {k: np.array(loss(test, k)) for k in arms}
        B = 10000; draws = rng.integers(len(ids), size=(B, len(ids)))
        boot = {k: np.empty(B) for k in arms}; bootm = {k: np.empty(B) for k in arms}; bootC0 = np.empty(B)
        for b in range(B):
            sel_idx = np.concatenate([idx_by[ids[i]] for i in draws[b]])
            bootC0[b] = cvar(L['none'][sel_idx]); base = cvar(L['bma_evsi'][sel_idx]); basem = L['bma_evsi'][sel_idx].mean()
            for k in arms: boot[k][b] = (cvar(L[k][sel_idx]) - base) / bootC0[b]; bootm[k][b] = (L[k][sel_idx].mean() - basem) / S
        for k in arms:
            e = (cvar(L[k]) - cvar(L['bma_evsi'])) / C0; level = .95 if k.startswith('ep_A') else (.975 if k.startswith('ep_') else .95); a = (1 - level) / 2
            ci = [float(np.quantile(boot[k], a)), float(np.quantile(boot[k], 1 - a))]
            mm = (L[k].mean() - L['bma_evsi'].mean()) / S; cim = [float(np.quantile(bootm[k], .025)), float(np.quantile(bootm[k], .975))]
            out_c['test'][k] = dict(mean_loss=float(L[k].mean()), cvar=cvar(L[k]), effect_cvar=float(e), interval=ci, level=level, positive=bool(e <= -.05 and ci[1] < 0),
                                    mean_effect=float(mm), mean_interval=cim, non_inferior=bool(mm <= .02))
        A, Lk = f'ep_A{fmt(sel["A"])}', 'ep_L'
        out_c['H7_audit_rule'] = out_c['test'][A]['positive']
        out_c['audit_beats_lik_on_cvar'] = bool(out_c['test'][A]['cvar'] < out_c['test'][Lk]['cvar'])
        out_c['by_episode_index'] = {}
        for lab, sub in (('1', [m for m in test if m['ep_L']['episode_index'] == 1]), ('2', [m for m in test if m['ep_L']['episode_index'] == 2]), ('3+', [m for m in test if m['ep_L']['episode_index'] >= 3])):
            if sub: out_c['by_episode_index'][lab] = dict(n=len(sub), **{k: dict(mean=float(np.mean(loss(sub, k))), cvar=cvar(loss(sub, k))) for k in arms})
        out_c['eta_sensitivity_test'] = {f'ep_{r}{fmt(e)}': dict(cvar=cvar(loss(test, f'ep_{r}{fmt(e)}')), mean=float(np.mean(loss(test, f'ep_{r}{fmt(e)}')))) for r in ('H', 'A') for e in ETAS}
        out[cond] = out_c
    return out

def synthetic(cells, rng, eta_star):
    out = {}
    for cond, ms in sorted(cells.items()):
        k_true = float(re.search(r'_k([0-9.]+)_', cond).group(1)); in_class = k_true in (0., .25, .5)
        arms = ['none', 'evsi', 'bma_evsi', 'true_model_bayes', 'ep_L', f'ep_H{eta_star["H"]}', f'ep_A{eta_star["A"]}']
        e = dict(condition=cond, true_kappa=k_true, in_class=in_class, n_units=len({m['ep_L']['unit'] for m in ms}), by_episode={})
        for t in range(8):
            sub = [m for m in ms if m['ep_L']['episode_index'] == t]
            if not sub: continue
            names = sub[0]['model_audit']['audit_models']; w = np.array([m['ep_L']['model_weights'] for m in sub])
            on_true = float(sum(w[:, i].mean() for i, n in enumerate(names) if abs(float(n.split('_k')[1].split('_')[0]) - k_true) < 1e-9))
            e['by_episode'][t] = dict(n=len(sub), mean_regret={k: float(np.mean([m[k]['regret'] for m in sub])) for k in arms}, ep_L_weight_on_true_kappa=on_true)
        late = [m for m in ms if m['ep_L']['episode_index'] >= 4]
        units = np.array([m['ep_L']['unit'] for m in late]); ids = np.unique(units); idx_by = {u: np.flatnonzero(units == u) for u in ids}
        R = {k: np.array([m[k]['regret'] for m in late]) for k in arms}
        def rec(idx, k):
            gap = R['bma_evsi'][idx].mean() - R['true_model_bayes'][idx].mean()
            return float((R['bma_evsi'][idx].mean() - R[k][idx].mean()) / gap) if abs(gap) > 1e-12 else None
        e['recovery_episodes_4_7'] = {}
        draws = rng.integers(len(ids), size=(5000, len(ids)))
        for k in ('ep_L', f'ep_H{eta_star["H"]}', f'ep_A{eta_star["A"]}'):
            boots = [rec(np.concatenate([idx_by[ids[i]] for i in d]), k) for d in draws]; boots = [b for b in boots if b is not None]
            e['recovery_episodes_4_7'][k] = dict(point=rec(np.arange(len(late)), k), interval=[float(np.quantile(boots, .025)), float(np.quantile(boots, .975))] if boots else None)
        e['H8_lik_recovers_half'] = bool(in_class and (e['recovery_episodes_4_7']['ep_L']['point'] or -1) >= .5)
        out[cond] = e
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('home'); ap.add_argument('--out', required=True); a = ap.parse_args()
    rows = load(a.home); rng = np.random.default_rng(808808)
    res = dict(retail=retail(cells_of(rows, 'retail'), rng))
    eta = res['retail']['retail_ps1']['eta_star']
    res['synthetic'] = synthetic(cells_of(rows, 'inventory'), rng, eta)
    json.dump(res, open(a.out, 'x'), indent=1)
