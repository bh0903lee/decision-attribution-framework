"""Decision-aware single-measurement design across tasks.

Every task is a finite-state Bayesian decision problem: a parameter grid with prior weights, an initial
observation D0, nine candidate designs for ONE extra measurement, and a finite action set. Belief models may be
misspecified relative to the truth. All acquisition scores are computed exactly over the finite grid and a
discretised outcome grid; the realised posterior uses the exact likelihood at the realised outcome.

Random streams are keyed with SeedSequence([5, task, instance, stream]) so that the truth, D0 and every potential
measurement outcome are identical across methods, belief models and numerical settings.
"""
import numpy as np
from scipy.special import expit, gammaln, logsumexp
from scipy.stats import nbinom, norm, poisson

VERSION = 5
TASK_ID = {'gaussian': 1, 'inventory': 2, 'maintenance': 3, 'glv': 4}
STREAM = {'truth': 1, 'd0': 2, 'assay': 3, 'random_policy': 4, 'posterior': 5, 'target': 6}  # 'target': realized demand at t=1

def stream(task, instance, name, *extra):
    return np.random.default_rng(np.random.SeedSequence([VERSION, TASK_ID[task], int(instance), STREAM[name], *[int(e) for e in extra]]))

def entropy_rows(P):
    """Shannon entropy of each row of a (possibly sub-normalised) probability matrix."""
    with np.errstate(divide='ignore', invalid='ignore'):
        return -np.sum(np.where(P > 0, P * np.log(P), 0.), axis=-1)

# --------------------------------------------------------------------------------------------- generic machinery

class Belief:
    """A belief model: prior weights over the task grid, likelihoods, and the believed loss matrix (states x actions)."""
    def __init__(self, name, prior, d0_loglik, outcome_mass, density_at, loss):
        self.name, self.prior, self.d0_loglik, self.outcome_mass, self.density_at, self.loss = name, prior, d0_loglik, outcome_mass, density_at, loss
        self.astar = np.argmin(loss, axis=1)

    def posterior_d0(self, d0):
        lw = np.log(np.maximum(self.prior, 1e-300)) + self.d0_loglik(d0)
        evidence = logsumexp(lw)
        return np.exp(lw - evidence), float(evidence)

def acquisition_scores(w, P, loss, astar):
    """Exact one-step scores for one belief and one design.
    w: posterior weights after D0 (G,); P: outcome masses (G, Y) on a shared outcome grid.
    Returns expected posterior risk (EVSI is no-assay risk minus this), full EIG and decision-targeted EIG."""
    joint = w[:, None] * P
    pred = joint.sum(0)
    risk = float(np.min(joint.T @ loss, axis=1).sum())
    h_pred = float(entropy_rows(pred[None, :])[0])
    rows = P / np.maximum(P.sum(1, keepdims=True), 1e-300)
    full_eig = h_pred - float(w @ entropy_rows(rows))
    targeted = h_pred
    for a in np.unique(astar[w > 0]):
        mask = astar == a; Wa = w[mask].sum()
        if Wa <= 0: continue
        pa = joint[mask].sum(0) / Wa
        targeted -= Wa * float(entropy_rows(pa[None, :])[0])
    return risk, full_eig, targeted

def robust_scores_streaming(ws, pis, P_fns, losses):
    """Same quantities as robust_scores, but each member's outcome matrix is built, used and released in turn (memory)."""
    expected = None; eigs = []; cache = []
    for w, pi, fn, L in zip(ws, pis, P_fns, losses):
        P = fn(); eigs.append(acquisition_scores(w, P, L, np.argmin(L, 1))[1])
        term = pi * (w[:, None] * P).T @ L; expected = term if expected is None else expected + term
        cache.append((w, L, (w[:, None] * P)))
    action = np.argmin(expected, axis=1)
    risks = [float(np.sum(J * L[:, action])) for w, L, J in cache]
    return min(eigs), max(risks), float(np.sum(np.min(expected, axis=1)))

def bma_action(post_by_model, model_weights, losses):
    expected = sum(pi * (post @ L) for pi, post, L in zip(model_weights, post_by_model, losses))
    return int(np.argmin(expected))

def robust_scores(ws, pis, Ps, losses):
    """Robust arms over a finite model set with a common Bayesian-model-averaging terminal rule.
    robust_eig: min over models of the model's full EIG; robust_evsi_risk: max over models of the expected loss
    (under that model) of the common BMA action rule. Returns (robust_eig, robust_risk)."""
    eigs = [acquisition_scores(w, P, L, np.argmin(L, 1))[1] for w, P, L in zip(ws, Ps, losses)]
    joints = [pi * w[:, None] * P for w, pi, P in zip(ws, pis, Ps)]
    expected = sum(J.T @ L for J, L in zip(joints, losses))  # (Y, A) unnormalised BMA expected loss
    action = np.argmin(expected, axis=1)
    risks = [float(np.sum((w[:, None] * P) * L[:, action])) for w, P, L in zip(ws, Ps, losses)]
    bma_risk = float(np.sum(np.min(expected, axis=1)))  # hierarchical-Bayes (model-averaged) expected posterior risk, no maximin
    return min(eigs), max(risks), bma_risk

def evaluate_instance(task, inst, problem, cond, methods_extra=(), episodic=None):
    """Run every method on one instance. problem provides truth, beliefs, designs, outcome grids and realised outcomes."""
    designs = problem['designs']; truth_loss = problem['truth_loss']; best = float(truth_loss.min())
    rows = []; base = dict(task=task, instance=int(inst), condition=cond['name'], status='OK')
    def regret(a): return float(truth_loss[a] - best)
    primary, correct = problem['belief'], problem['correct']
    posts = {}
    for b in {primary.name: primary, correct.name: correct, **{m.name: m for m in problem['robust']}}.values():
        posts[b.name] = b.posterior_d0(problem['d0'])
    def realised_post(b, j):
        w, _ = posts[b.name]; lik = b.density_at(j, problem['y'][j]); p = w * lik; s = p.sum()
        return (p / s) if s > 0 else w
    # Per-design scores for the primary and correct beliefs.
    scores = {}
    for b in (primary, correct):
        w, _ = posts[b.name]; out = []
        for j in range(len(designs)):
            out.append(acquisition_scores(w, problem['outcome_mass'](b, j, w), b.loss, b.astar))
        scores[b.name] = np.array(out)
    # Robust model set with BMA terminal rule.
    rws = [posts[m.name][0] for m in problem['robust']]; ev = np.array([posts[m.name][1] for m in problem['robust']])
    pis = np.exp(ev - logsumexp(ev)); losses = [m.loss for m in problem['robust']]
    rob = np.array([robust_scores_streaming(rws, pis, [(lambda i=i, m=m: problem['outcome_mass'](m, j, rws[i])) for i, m in enumerate(problem['robust'])], losses) for j in range(len(designs))])
    def act(b, j):
        post = posts[b.name][0] if j is None else realised_post(b, j)
        return int(np.argmin(post @ b.loss))
    def act_bma(j):
        posts_m = []; lev = []
        for m in problem['robust']:
            w, e = posts[m.name]; lik = m.density_at(j, problem['y'][j]); p = w * lik; s = p.sum()
            posts_m.append(p / s if s > 0 else w); lev.append(e + np.log(max(s, 1e-300)))
        lev = np.array(lev); return bma_action(posts_m, np.exp(lev - logsumexp(lev)), losses)
    def record(method, j, a, **extra):
        rows.append(dict(**base, method=method, design=None if j is None else float(designs[j]), design_index=j, action=int(a), regret=regret(a), **extra))
    record('none', None, act(primary, None))
    fixed = []
    for j in range(len(designs)):
        a = act(primary, j); fixed.append(regret(a)); record(f'fixed_{j}', j, a)
    rows.append(dict(**base, method='random', design=None, design_index=None, action=-1, regret=float(np.mean(fixed)), note='exact uniform mixture over the nine designs'))
    sp = scores[primary.name]; sc = scores[correct.name]
    j = int(np.argmin(sp[:, 0])); record('evsi', j, act(primary, j), score=float(sp[j, 0]))
    j = int(np.argmax(sp[:, 1])); record('full_eig', j, act(primary, j), score=float(sp[j, 1]))
    j = int(np.argmax(sp[:, 2])); record('targeted_eig', j, act(primary, j), score=float(sp[j, 2]))
    j = int(np.argmax(rob[:, 0])); record('robust_eig', j, act_bma(j))
    j = int(np.argmin(rob[:, 1])); record('robust_evsi', j, act_bma(j))
    j = int(np.argmin(rob[:, 2])); record('bma_evsi', j, act_bma(j), score=float(rob[j, 2]))  # enlarged class, Bayes criterion
    # Crossed arms: each parent's design is kept and combined with the other terminal rule, so
    # bma_evsi - evsi = (evsi_design_bma_act - evsi) [decision effect] + (bma_evsi - evsi_design_bma_act) [design effect].
    je = int(np.argmin(sp[:, 0])); record('evsi_design_bma_act', je, act_bma(je))        # EVSI picks the design, enlarged class decides
    jb = int(np.argmin(rob[:, 2])); record('bma_design_evsi_act', jb, act(primary, jb))  # enlarged class picks the design, primary belief decides
    j = int(np.argmin(sc[:, 0])); record('true_model_bayes', j, act(correct, j))
    j = int(np.argmax(sc[:, 1])); record('full_eig_correct', j, act(correct, j))
    record('full_information', None, int(np.argmin(truth_loss)))
    if episodic is not None:  # Class weights learned from the unit's earlier episodes (rows + history record)
        from . import episodic as ep
        extra, problem['episode_record'] = ep.evaluate(problem, posts, episodic['log_priors'], base, regret)
        for r in extra: r.update(unit=episodic['unit'], episode_index=episodic['index'], unit_split=episodic['split'])
        rows += extra
    w0 = posts[primary.name][0]
    for r in rows: r['no_assay_belief_risk'] = float(np.min(w0 @ primary.loss))
    return rows

# --------------------------------------------------------------------------------------------- task G: linear Gaussian

def gaussian_designs(n=9):
    angles = np.linspace(0, np.pi / 2, n); return np.c_[np.cos(angles), np.sin(angles)]

def gaussian_exact(Sigma, h, sigma2, c):
    """Exact posterior covariance, EVSI for squared loss on c'theta, and EIG for one linear Gaussian measurement."""
    Sh = Sigma @ h; s = float(h @ Sh + sigma2)
    post = Sigma - np.outer(Sh, Sh) / s
    evsi = float(c @ (Sigma - post) @ c)
    eig = .5 * np.log(1 + float(h @ Sh) / sigma2)
    return post, evsi, eig

def gaussian_rows(c):
    """Analytic check: rankings of EVSI and EIG under correct and misspecified beliefs (no Monte Carlo)."""
    rows = []; Sigma = np.diag([1., 4.]); cvec = np.array([1., 0.]); H = gaussian_designs()
    for sigma in c.get('gaussian_sigma', [.1, .5, 1.]):
        for rot in c.get('gaussian_rotation_deg', [0, 15, 30]):
            for scale in c.get('gaussian_noise_belief_scale', [.5, 1., 2.]):
                r = np.deg2rad(rot); R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]]); Sb = R @ Sigma @ R.T
                true_risk = [];
                for h in H:
                    # Believed posterior gain picks the design; true risk of the posterior-mean action under the truth.
                    Sh = Sb @ h; k = Sh / float(h @ Sh + (sigma * scale) ** 2)  # believed Kalman gain
                    # a = c'(mu_b + k (y - h'mu_b)), mu_b=0 -> error c'theta - (c'k)(h'theta + eps)
                    g = cvec - (cvec @ k) * h; true_risk.append(float(g @ Sigma @ g + (cvec @ k) ** 2 * sigma ** 2))
                evsi_b = [gaussian_exact(Sb, h, (sigma * scale) ** 2, cvec)[1] for h in H]
                eig_b = [gaussian_exact(Sb, h, (sigma * scale) ** 2, cvec)[2] for h in H]
                prior_risk = float(cvec @ Sigma @ cvec)
                for method, j in [('evsi', int(np.argmax(evsi_b))), ('full_eig', int(np.argmax(eig_b))), ('true_model_bayes', int(np.argmin(true_risk)))]:
                    rows.append(dict(task='gaussian', instance=0, condition=f'sigma{sigma}_rot{rot}_scale{scale}', status='OK', method=method, design_index=j,
                                     design=float(j), action=-1, regret=true_risk[j] - min(true_risk), true_risk=true_risk[j], prior_risk=prior_risk))
    return rows

# --------------------------------------------------------------------------------------------- task I: inventory

def inventory_grid(center=np.log(20), scale=1.):
    """Midpoint grid over +-3 SD of the prior; `scale` multiplies every prior SD (prior-concentration axis)."""
    sa, sb, sg = .35 * scale, .4 * scale, .6 * scale
    a = center + np.linspace(-3, 3, 13 + 1)[:-1] * sa + 6 * sa / 13 / 2
    b = np.linspace(-3, 3, 10)[:-1] * sb + 6 * sb / 9 / 2
    g = np.linspace(-3, 3, 10)[:-1] * sg + 6 * sg / 9 / 2
    A, B, Gm = np.meshgrid(a, b, g, indexing='ij'); A, B, Gm = A.ravel(), B.ravel(), Gm.ravel()
    w = norm.pdf(A, center, sa) * norm.pdf(B, 0, sb) * norm.pdf(Gm, 0, sg)
    return np.c_[A, B, Gm], w / w.sum()

def inventory_rate(theta, t, kappa):
    return np.exp(theta[:, 0] + theta[:, 1] * t + theta[:, 2] * np.sin(2 * np.pi * t) + kappa * t * t)

def count_logpmf(y, mean, size):
    if size is None: return poisson.logpmf(y, mean)
    return nbinom.logpmf(y, size, size / (size + mean))

def count_pmf_matrix(ys, mean, size):
    return np.exp(count_logpmf(ys[None, :], mean[:, None], size))

OUTCOME_CAP = 20000  # count outcome grid upper bound (memory); predictive mass beyond it is reported per instance when non-negligible

def mixture_count_quantile(w, lam, size, level):
    """Smallest y with sum_g w_g F_g(y) >= level for a Poisson/NB mixture over grid states (bisection on y)."""
    def cdf(y): return float(np.sum(w * (poisson.cdf(y, lam) if size is None else nbinom.cdf(y, size, size / (size + lam)))))
    lo, hi = 0, 16
    while cdf(hi) < level: hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cdf(mid) >= level: hi = mid
        else: lo = mid
    return hi

def newsvendor_loss(lam, cu, co, qmax=200):
    """Expected cu*(D-q)^+ + co*(q-D)^+ for D~Poisson(lam), q=0..qmax, via cumulative CDF sums (exact)."""
    j = np.arange(qmax)
    F = poisson.cdf(j[None, :], lam[:, None])
    over = np.c_[np.zeros(len(lam)), np.cumsum(F, axis=1)]  # E(q-D)^+
    under = lam[:, None] - np.arange(qmax + 1)[None, :] + over  # E(D-q)^+
    return cu * under + co * over

INVENTORY_DESIGNS = np.round(np.arange(1, 10) / 10, 1)
D0_TIMES = np.array([-.5, 0.])

def inventory_problem(c, cond, inst):
    tgrid, tprior = inventory_grid(); grid, prior = inventory_grid(scale=cond.get('prior_scale', 1.)); cu, co = cond.get('cost', (4., 1.))
    # The truth is always drawn from the reference prior; `prior_scale` only changes what the agent believes.
    rt = stream('inventory', inst, 'truth'); ti = int(rt.choice(len(tprior), p=tprior)); tkappa = cond['true_kappa']; tsize = cond.get('true_size')
    theta_t = tgrid[ti:ti + 1]
    def draw(t, key, rng):
        mean = float(inventory_rate(theta_t, np.array([t]), tkappa)[0])
        return int(rng.poisson(mean)) if tsize is None else int(rng.negative_binomial(tsize, tsize / (tsize + mean)))
    rd = stream('inventory', inst, 'd0'); d0 = np.array([draw(t, 0, rd) for t in D0_TIMES])
    y = [draw(d, j, stream('inventory', inst, 'assay', j)) for j, d in enumerate(INVENTORY_DESIGNS)]
    truth_loss = newsvendor_loss(inventory_rate(theta_t, np.array([1.]), tkappa), cu, co)[0]
    D = draw(1., 0, stream('inventory', inst, 'target')); k = np.arange(len(truth_loss))  # One realized demand at t=1
    realised_loss = cu * np.maximum(D - k, 0) + co * np.maximum(k - D, 0)
    def make(name, kappa, size):
        lam1 = inventory_rate(grid, 1., kappa); loss = newsvendor_loss(lam1, cu, co)
        def d0_loglik(obs): return sum(count_logpmf(obs[i], inventory_rate(grid, t, kappa), size) for i, t in enumerate(D0_TIMES))
        def density_at(j, yy): return np.exp(count_logpmf(yy, inventory_rate(grid, INVENTORY_DESIGNS[j], kappa), size))
        b = Belief(name, prior, d0_loglik, None, density_at, loss); b.kappa = kappa; b.size = size; return b
    primary = make('belief', cond['belief_kappa'], cond.get('belief_size')); correct = make('correct', tkappa, tsize)
    robust = [make(f'robust_k{k}_s{s}', k, s) for k in c.get('robust_kappas', [0., .25, .5]) for s in c.get('robust_sizes', [None, 10])]
    cache = {}
    def outcome_mass(b, j, w):
        # Outcome grid shared across beliefs for a design: covers every belief's predictive mass to 1e-10.
        key = ('grid', j, inst)
        if key not in cache:
            hi = 0
            for m in [primary, correct] + robust:
                wm = m.posterior_d0(d0)[0]; lam = inventory_rate(grid, INVENTORY_DESIGNS[j], m.kappa)
                hi = max(hi, mixture_count_quantile(wm, lam, m.size, 1 - 1e-10))
            hi = min(hi, OUTCOME_CAP)
            cache[key] = np.arange(0, int(hi) + 1)
        ys = cache[key]
        return count_pmf_matrix(ys, inventory_rate(grid, INVENTORY_DESIGNS[j], b.kappa), b.size)
    return dict(designs=INVENTORY_DESIGNS, truth_loss=truth_loss, belief=primary, correct=correct, robust=robust, d0=d0, y=y, outcome_mass=outcome_mass,
                truth_saturated=bool(np.argmin(truth_loss) == len(truth_loss) - 1), target=int(D), realised_loss=realised_loss,
                target_logpmf=lambda b: count_logpmf(D, inventory_rate(grid, 1., b.kappa), b.size))

# --------------------------------------------------------------------------------------------- task M: maintenance

MAINT_DESIGNS = np.round(np.arange(1, 10) / 10, 1)

def maintenance_grid():
    x0 = np.linspace(.1, .5, 15); v = np.linspace(.1, .5, 15); X0, V = np.meshgrid(x0, v, indexing='ij')
    return np.c_[X0.ravel(), V.ravel()]

def degradation(theta, t, kappa): return theta[:, 0] + theta[:, 1] * t + kappa * t * t

def maintenance_loss(theta, kappa):
    x1 = degradation(theta, 1., kappa); x2 = degradation(theta, 2., kappa)
    defer = 5 * expit((x2 - 1.2) / .1)
    repair = .35 + 5 * expit((.5 * x1 + theta[:, 1] + 3 * kappa - 1.2) / .1)
    replace = np.full(len(theta), .95)
    return np.c_[defer, repair, replace]

def maintenance_problem(c, cond, inst):
    grid = maintenance_grid(); G = len(grid); uniform = np.ones(G) / G
    tkappa = cond['true_kappa']; tsig = cond['true_sigma']
    rt = stream('maintenance', inst, 'truth'); ti = int(rt.integers(G)); theta_t = grid[ti:ti + 1]
    d0 = float(theta_t[0, 0] + stream('maintenance', inst, 'd0').normal(0, .2))
    y = [float(degradation(theta_t, d, tkappa)[0] + stream('maintenance', inst, 'assay', j).normal(0, tsig)) for j, d in enumerate(MAINT_DESIGNS)]
    truth_loss = maintenance_loss(theta_t, tkappa)[0]
    refine = c.get('maintenance_grid_refine', 8)
    def make(name, kappa, sigma, prior=uniform):
        def d0_loglik(obs): return norm.logpdf(obs, grid[:, 0], .2)
        def density_at(j, yy): return norm.pdf(yy, degradation(grid, MAINT_DESIGNS[j], kappa), sigma)
        b = Belief(name, prior, d0_loglik, None, density_at, maintenance_loss(grid, kappa)); b.kappa = kappa; b.sigma = sigma; return b
    tilt = np.exp(-3 * (grid[:, 1] - .1) / .4); tilt /= tilt.sum()
    conc = cond.get('prior_concentration', 0.)  # Gaussian concentration of the belief prior around the grid center (0 = uniform)
    concentrated = np.exp(-conc * (((grid[:, 0] - .3) / .4) ** 2 + ((grid[:, 1] - .3) / .4) ** 2)); concentrated /= concentrated.sum()
    bprior = tilt if cond.get('belief_prior') == 'tilted' else (concentrated if conc > 0 else uniform)
    primary = make('belief', cond['belief_kappa'], cond.get('belief_sigma', tsig), bprior)
    correct = make('correct', tkappa, tsig)
    nominal = cond.get('belief_sigma', tsig)  # robust candidates are built around the believed (nominal) sensor noise, not the truth
    robust = [make(f'robust_k{k}_s{s}', k, nominal * s, bprior) for k in c.get('robust_kappas_m', [0., .15, .3]) for s in c.get('robust_sigma_scales', [.5, 1., 2.])]
    allb = [primary, correct] + robust; cache = {}
    def outcome_mass(b, j, w):
        if j not in cache:
            means = np.concatenate([degradation(grid, MAINT_DESIGNS[j], m.kappa) for m in allb]); smax = max(m.sigma for m in allb); smin = min(m.sigma for m in allb)
            cache[j] = np.arange(means.min() - 7 * smax, means.max() + 7 * smax, smin / refine)
        ys = cache[j]; step = ys[1] - ys[0]
        return norm.pdf(ys[None, :], degradation(grid, MAINT_DESIGNS[j], b.kappa)[:, None], b.sigma) * step
    return dict(designs=MAINT_DESIGNS, truth_loss=truth_loss, belief=primary, correct=correct, robust=robust, d0=d0, y=y, outcome_mass=outcome_mass)

def maintenance_refinement_check(c, cond, inst):
    """Outcome-grid refinement (8 -> 16 -> 32 points per smallest sigma): change in expected posterior risk per design."""
    risks = []
    for refine in [8, 16, 32]:
        p = maintenance_problem(dict(c, maintenance_grid_refine=refine), cond, inst); b = p['belief']; w, _ = b.posterior_d0(p['d0'])
        risks.append([acquisition_scores(w, p['outcome_mass'](b, j, w), b.loss, b.astar)[0] for j in range(9)])
    r = np.array(risks)
    return dict(max_abs_risk_diff_8_16=float(np.max(np.abs(r[0] - r[1]))), max_abs_risk_diff_16_32=float(np.max(np.abs(r[1] - r[2]))),
                evsi_choice_agrees=bool(np.argmin(r[0]) == np.argmin(r[2])))

# --------------------------------------------------------------------------------------------- task gLV: controlled numerical convergence

def glv_rows(c, inst):
    """Same community, counts and assay noise for every particle count K and posterior replicate."""
    from . import engine as e
    rows = []; obs_steps = c.get('observation_steps', 20); rec = max(1, obs_steps // 10)
    reward_args = dict(target=c.get('target', .8), cost=c.get('action_cost', .01), amount=c.get('intervention', .4), horizon_steps=c.get('reward_steps', 10))
    for shift in c.get('glv_shifts', [0., .5]):
        rt = stream('glv', inst, 'truth', int(shift * 100)); r, A, x = e.draw_models(rt, 1); r = r * (1 + shift)
        true = e.trajectories(r, A, x, steps=obs_steps, record_every=rec)[0]
        rd = stream('glv', inst, 'd0', int(shift * 100)); counts = np.array([rd.multinomial(c.get('depth', 500), p / p.sum()) for p in true])
        Rtrue = e.rewards(r, A, true[-1:], **reward_args)[0]; true_loads = np.log(true.sum(1))
        sigma = c.get('glv_noise', .1)
        noise = np.array([stream('glv', inst, 'assay', int(shift * 100), t).normal() * sigma for t in range(len(true_loads))])
        tr = int(stream('glv', inst, 'random_policy', int(shift * 100)).integers(len(true_loads)))
        for K in c.get('glv_particles', [512, 2048, 8192]):
            for rep in range(c.get('glv_replicates', 4)):
                rp = stream('glv', inst, 'posterior', int(shift * 100), K, rep)
                try:
                    rr, AA, xx, w, smc = e.posterior(rp, K, counts, observation_steps=obs_steps)
                    traj = e.trajectories(rr, AA, xx, steps=obs_steps, record_every=rec); logw = np.log(w)
                    R = e.rewards(rr, AA, traj[:, -1], **reward_args); loads = np.log(traj.sum(2))
                except (RuntimeError, ValueError, FloatingPointError) as error:
                    rows.append(dict(task='glv', instance=int(inst), condition=f'shift{shift}', K=K, replicate=rep, status='INFERENCE_FAILURE', error=str(error))); continue
                choices = {'none': None, 'random': tr, 'information': int(assay_utility_vec(w, loads, R, sigma, 'information').argmax()),
                           'decision': int(assay_utility_vec(w, loads, R, sigma, 'decision').argmax())}
                for method, t in choices.items():
                    post = w if t is None else e.weights(logw - .5 * ((true_loads[t] + noise[t] - loads[:, t]) / sigma) ** 2)
                    a = int((post @ R).argmax())
                    rows.append(dict(task='glv', instance=int(inst), condition=f'shift{shift}', K=K, replicate=rep, status='OK', method=method, design_index=t,
                                     design=None if t is None else float(t), action=a, regret=float(Rtrue.max() - Rtrue[a]),
                                     smc_min_incremental_ess=min(z['incremental_ess'] for z in smc), smc_stages=len(smc)))
    return rows

def assay_utility_vec(w, logloads, R, sigma, criterion, nodes=5, chunk=256):
    """Vectorised equivalent of engine.assay_utility (same Gauss-Hermite quadrature), chunked over particles."""
    from .common import weights
    x, q = np.polynomial.hermite.hermgauss(nodes); q = q / np.sqrt(np.pi)
    logw = np.log(np.maximum(w, 1e-300)); keep = np.flatnonzero(w >= 1e-10); scores = []
    for t in range(logloads.shape[1]):
        total = 0.; lt = logloads[:, t]
        for start in range(0, len(keep), chunk):
            ks = keep[start:start + chunk]
            z = (lt[ks][:, None] + np.sqrt(2) * sigma * x[None, :]).ravel()  # (chunk*nodes,)
            L = logw[None, :] - .5 * ((z[:, None] - lt[None, :]) / sigma) ** 2
            post = np.exp(L - logsumexp(L, axis=1, keepdims=True))
            if criterion == 'decision': val = np.max(post @ R, axis=1)
            else: val = np.sum(post * np.log(np.maximum(post, 1e-300)), axis=1)
            total += float(np.sum((w[ks][:, None] * q[None, :]).ravel() * val))
        scores.append(total)
    return np.array(scores)

# --------------------------------------------------------------------------------------------- driver

PROBLEMS = {'inventory': inventory_problem, 'maintenance': maintenance_problem}  # real.py registers the real-data tasks
DEMAND_TASKS = ('retail', 'retail_gt200', 'stw')  # real newsvendor windows (stw: second demand source)
REAL_TASKS = DEMAND_TASKS + ('turbofan',)

def conditions(c, task):
    return c['conditions'][task]

def real_indices(c, task, seed):
    """Block of real-data instances evaluated by one seed: the block index is the seed's offset from `real_block_base`
    (the first seed of the full configuration), so that single-seed jobs evaluate disjoint blocks. Configurations without
    `real_block_base` evaluate the first block for every seed and must not be used for real-data tasks."""
    from . import real
    total = len(real.load(task)['instances']); block = c.get('real_instances_per_seed', 50); k = seed - c.get('real_block_base', c['seeds'][0])
    return list(range(k * block, min((k + 1) * block, total)))

def episode_plan(task, indices, seed, ep):
    """unit key per instance. Instances must already be ordered so that a unit's episodes appear in time order
    (retail instance lists are sorted by (stock_code, start_week); synthetic ids are unit-major, episode-minor)."""
    if task == 'retail':
        from . import real
        recs = real.load('retail')['instances']; return {i: recs[i]['stock_code'] for i in indices}
    return {i: f'{seed}:{(i - seed * 10000) // 10}' for i in indices}

def run(c, out):
    from .common import AuditRows
    rows = AuditRows(out); per = c.get('instances_per_seed', 50)
    for seed in c['seeds']:
        split = 'validation' if seed in c.get('validation_seeds', []) else c.get('split', 'development')
        for task in c['tasks']:
            if task == 'gaussian':
                if seed == c['seeds'][0]:
                    for r in gaussian_rows(c): rows.append(dict(seed=seed, split=split, **r))
                continue
            ep = c.get('episodic') if task in (c.get('episodic') or {}).get('tasks', []) else None
            if task in REAL_TASKS:
                from . import real  # registers the real-data problems
                indices = real_indices(c, task, seed) if c.get('real_sharding') != 'sku' else real.sku_indices(c, task, seed)
            elif ep: indices = [seed * 10000 + u * 10 + e for u in range(per) for e in range(ep['episodes'])]  # unit u, episode e
            else: indices = [seed * 10000 + i for i in range(per if task != 'glv' else c.get('glv_instances_per_seed', 5))]
            # Episodic units: retail = SKU in start-week order; synthetic = (seed, u) in episode order. History is per condition.
            if ep: units = episode_plan(task, indices, seed, ep)
            history = {}
            for inst in indices:
                if task == 'glv':
                    for r in glv_rows(c, inst): rows.append(dict(seed=seed, split=split, **r))
                    continue
                for cond in conditions(c, task):
                    try:
                        prob = PROBLEMS[task](c, cond, inst); hook = None
                        if ep:
                            from . import episodic as epm
                            unit = units[inst]; past = history.setdefault((cond['name'], unit), [])
                            hook = dict(unit=unit, index=len(past), split=epm.unit_split(unit) if task == 'retail' else 'synthetic', log_priors=epm.log_priors(past, ep['variants'], ep['loss_scale']))
                        for r in evaluate_instance(task, inst, prob, cond, episodic=hook):
                            r.update(seed=seed, split=split, primary=bool(cond.get('primary', False)), locked=c.get('locked', {}).get(task))
                            if task == 'inventory' or task in DEMAND_TASKS: r['truth_saturated'] = prob['truth_saturated']
                            if task in DEMAND_TASKS: r['target'] = prob['target']  # realized demand (hindsight loss for targets above the action set)
                            if 'instance_id' in prob: r['instance_id'] = prob['instance_id']
                            rows.append(r)
                        if hook is not None: history[(cond['name'], hook['unit'])].append(prob['episode_record'])
                        if split == 'validation' and cond.get('primary') and task == 'maintenance':
                            rows.append(dict(seed=seed, split=split, task=task, instance=inst, condition=cond['name'], status='OK', method='numerical_refine_check', regret=0.,
                                             **maintenance_refinement_check(c, cond, inst)))
                    except (RuntimeError, ValueError, FloatingPointError) as error:
                        rows.append(dict(seed=seed, task=task, instance=inst, condition=cond['name'], status='EVALUATION_FAILURE', error=str(error), split=split))
    return rows

# --------------------------------------------------------------------------------------------- analysis

def summarize(rows):
    """Development: S_d, best fixed design, development-best strong comparator, paired SD and test N.
    Test: four primary contrasts with Bonferroni (98.75%) instance-bootstrap intervals."""
    from collections import defaultdict
    ok = [r for r in rows if r.get('status') == 'OK' and r.get('task') in ('inventory', 'maintenance', 'retail', 'turbofan')]
    by = defaultdict(dict)
    for r in ok: by[(r['task'], r['condition'], r['instance'])][r['method']] = r['regret']
    cells = defaultdict(list)
    for (task, cond, inst), m in by.items(): cells[(task, cond)].append(m)
    out = dict(cells=[], primary=[], numerical=None)
    rng = np.random.default_rng(710071)
    def boot(v, level):
        v = np.asarray(v); idx = rng.integers(len(v), size=(10000, len(v))); mm = v[idx].mean(1); a = (1 - level) / 2
        return [float(np.quantile(mm, a)), float(np.quantile(mm, 1 - a))]
    for (task, cond), ms in sorted(cells.items()):
        methods = sorted(set.intersection(*[set(m) for m in ms]))
        out['cells'].append(dict(task=task, condition=cond, instances=len(ms), mean_regret={k: float(np.mean([m[k] for m in ms])) for k in methods}))
    for task in ('inventory', 'maintenance', 'retail', 'turbofan'):
        prim = sorted({r['condition'] for r in ok if r['task'] == task and r.get('primary')})
        if not prim: continue
        ms = cells.get((task, prim[0]), [])
        if not ms: continue
        locked = next((r.get('locked') for r in ok if r['task'] == task and r.get('locked')), None) or {}
        S = locked.get('scale_S') or float(np.mean([m['none'] for m in ms]))
        fixed = {j: float(np.mean([m[f'fixed_{j}'] for m in ms])) for j in range(9)}
        best_fixed = locked.get('best_fixed_design_index', min(fixed, key=fixed.get))
        for m in ms: m['best_fixed'] = m[f'fixed_{best_fixed}']
        strong = locked.get('strong_comparator') or min(['targeted_eig', 'robust_eig', 'random', 'best_fixed'], key=lambda k: np.mean([m[k] for m in ms]))
        entry = dict(task=task, condition=prim[0], instances=len(ms), scale_S=S, best_fixed_design_index=best_fixed, strong_comparator=strong, decision_room=S > 1e-6, locked=bool(locked))
        for comp in ['full_eig', strong]:
            d = np.array([(m['evsi'] - m[comp]) / S for m in ms]) if S > 1e-6 else np.zeros(len(ms))
            entry[f'evsi_minus_{comp}'] = dict(mean=float(d.mean()), sd=float(d.std(ddof=1)) if len(d) > 1 else None, bonferroni_98_75=boot(d, .9875) if len(d) > 1 else None,
                                               positive=bool(d.mean() <= -.05 and len(d) > 1 and boot(d, .9875)[1] < 0))
            if entry[f'evsi_minus_{comp}']['sd']:
                s = entry[f'evsi_minus_{comp}']['sd']; n = int(np.ceil(((2.4977 + .8416) * s / .05) ** 2)); entry[f'test_n_{comp}'] = int(min(5000, max(1000, n)))
        out['primary'].append(entry)
    return out
