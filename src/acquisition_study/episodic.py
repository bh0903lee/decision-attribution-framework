"""Episode-wise learning of model-class weights from realized outcomes (class-weight learning analysis).

A unit (retail SKU; synthetic inventory unit) is decided repeatedly, one window per episode. Before episode t the enlarged
model class (the robust set) receives a log prior over its members computed ONLY from the unit's earlier episodes:
  lik   : sum_h log p_m(D_h | D0_h)                              predictive evidence of the realised target under the D0 posterior
  hedge : -eta * sum_h loss_m(h) / scale                        realised loss of model m's own single-model policy
  audit : -eta * sum_h max(loss_m(h) - pred_m(h), 0) / scale    overconfidence (overconfidence penalty in the paper): realised loss above the believed posterior risk
The learned variant then designs and decides exactly like `bma_evsi` (Bayes criterion on the enlarged class) with model
weights pi_m ∝ exp(evidence_m(D0) + log prior_m). With an empty history every variant coincides with bma_evsi.
Model m's "own policy" (history material) is its single-model EVSI design, its posterior action at the realised outcome of
that design, the believed posterior risk at that design (pred) and the realised loss of the action (loss).
"""
import hashlib
import numpy as np
from scipy.special import logsumexp
from . import design as v5

def _h(text): return int(hashlib.sha256(text.encode()).hexdigest(), 16)
def sku_shard(stock_code, shards): return _h('shard:' + stock_code) % shards
def unit_split(unit): return 'dev' if _h('split:' + str(unit)) % 2 == 0 else 'test'

def sku_shard_indices(data, seed, c):
    """All windows of the SKUs whose shard is seed - real_block_base (one SKU never straddles two jobs)."""
    k = seed - c.get('real_block_base', c['seeds'][0]); n = c['real_shards']
    if not 0 <= k < n: return []
    return [i for i, rec in enumerate(data['instances']) if sku_shard(rec['stock_code'], n) == k]

def log_priors(history, variants, scale):
    """history: per-episode records {'loglik': [M], 'loss': [M], 'pred': [M]} of the unit's earlier episodes."""
    out = {}
    for name, spec in variants.items():
        lp = None
        for h in history:
            if spec['rule'] == 'lik': step = np.asarray(h['loglik'], float)
            elif spec['rule'] == 'hedge': step = -spec['eta'] * np.asarray(h['loss'], float) / scale
            elif spec['rule'] == 'audit': step = -spec['eta'] * np.maximum(np.asarray(h['loss'], float) - np.asarray(h['pred'], float), 0.) / scale
            else: raise ValueError('unknown rule ' + spec['rule'])
            lp = step if lp is None else lp + step
        out[name] = lp
    return out

def evaluate(problem, posts, priors, base, regret):
    """Rows for every learned variant plus one `model_audit` row; returns (rows, history record for this episode)."""
    designs = problem['designs']; models = problem['robust']; M = len(models); realised = problem['realised_loss']
    ws = [posts[m.name][0] for m in models]; ev = np.array([posts[m.name][1] for m in models]); losses = [m.loss for m in models]
    names = list(priors); K = len(names)
    LP = np.array([np.zeros(M) if priors[n] is None else priors[n] for n in names])  # (K, M); None = empty history
    logit = ev[None, :] + LP; pis = np.exp(logit - logsumexp(logit, axis=1, keepdims=True))
    risk_v = np.zeros((K, len(designs))); risk_m = np.zeros((M, len(designs)))
    for j in range(len(designs)):
        T = []
        for i, m in enumerate(models):
            Tm = (ws[i][:, None] * problem['outcome_mass'](m, j, ws[i])).T @ losses[i]  # (Y, A) expected loss under model i
            T.append(Tm); risk_m[i, j] = float(np.min(Tm, axis=1).sum())
        for k in range(K):
            E = pis[k, 0] * T[0]
            for i in range(1, M): E = E + pis[k, i] * T[i]
            risk_v[k, j] = float(np.min(E, axis=1).sum())
        del T
    def after(i, j):
        m = models[i]; w, e = posts[m.name]; lik = m.density_at(j, problem['y'][j]); p = w * lik; s = p.sum()
        return (p / s if s > 0 else w), e + np.log(max(s, 1e-300))
    rows = []
    for k, name in enumerate(names):
        j = int(np.argmin(risk_v[k])); ps = []; lev = []
        for i in range(M): p, l = after(i, j); ps.append(p); lev.append(l + LP[k, i])
        lev = np.array(lev); a = v5.bma_action(ps, np.exp(lev - logsumexp(lev)), losses)
        rows.append(dict(**base, method=name, design=float(designs[j]), design_index=j, action=int(a), regret=regret(a), realised_loss=float(realised[a]), model_weights=pis[k].tolist()))
    rec = dict(models=[m.name for m in models], design=[], action=[], pred=[], loss=[], loglik=[])
    for i, m in enumerate(models):
        j = int(np.argmin(risk_m[i])); p, _ = after(i, j); a = int(np.argmin(p @ losses[i]))
        rec['design'].append(j); rec['action'].append(a); rec['pred'].append(float(risk_m[i, j])); rec['loss'].append(float(realised[a]))
        rec['loglik'].append(float(logsumexp(np.log(np.maximum(ws[i], 1e-300)) + problem['target_logpmf'](m))))
    rows.append(dict(**base, method='model_audit', design=None, design_index=None, action=-1, regret=0., **{'audit_' + k: v for k, v in rec.items()}))
    return rows, rec
