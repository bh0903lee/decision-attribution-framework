"""Real-data tasks. Instances come from data/processed/*.json built by
scripts/prepare_real_data.py. No parametric "truth" is assumed: the loss of every action is the REALISED loss on the
recorded outcome (week-15 demand; failure before the horizon cycle), so misspecification is real rather than injected.
Beliefs reuse the parametric families of design.py (Poisson/NB log-quadratic intensity; linear/quadratic degradation with Gaussian
sensor noise). The only data-dependent prior choice uses D0 (observed before the design is chosen)."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import nbinom, norm, poisson
from . import design as v5

ROOT = Path(__file__).resolve().parents[2]
_CACHE = {}

def load(name):
    if name not in _CACHE:
        path = ROOT / 'data/processed' / f'{name}_instances.json'
        if name == 'turbofan' and not path.is_file():  # not distributed; generated from the NASA files
            raise FileNotFoundError(f'{path} is not included; generate it from the NASA C-MAPSS files as described in DATA_NOTICE.md')
        if name == 'grocery' and not path.is_file():  # not distributed; built from the downloaded file
            raise FileNotFoundError(f'{path} is not included; build it with scripts/fetch_grocery_data.sh and scripts/prepare_grocery_windows.py as described in DATA_NOTICE.md')
        if name == 'm5' and not path.is_file():  # not distributed; built from the downloaded M5 files
            raise FileNotFoundError(f'{path} is not included; build it with scripts/prepare_m5_windows.py from the M5 competition files')
        _CACHE[name] = json.loads(path.read_text())
    return _CACHE[name]

SIZE_GRID = (2, 5, 10, 20, 50)  # Dispersion sizes of the dispersion analysis; an estimate is snapped to this grid or to Poisson (None)
PRE_DECISION_WEEKS = 6           # weeks 0..5 of a window are observed when the measurement is chosen (week 5 = D0 at t=0)

def dispersion_index(sequences):
    """Successive-difference dispersion index of count sequences: sum (q[t+1]-q[t])^2 / sum (q[t+1]+q[t]).
    For independent counts with a locally constant mean, the ratio of the expected numerator to the expected denominator is 1
    under Poisson noise and 1 + mu/size under NB noise; gradual mean changes are reduced but not removed (short-window heuristic).
    Returns (index, pooled mean of the paired terms); (nan, 0) when there is no pair or no count."""
    num = den = 0.; pairs = 0
    for q in sequences:
        q = np.asarray(q, float)
        if len(q) < 2: continue
        num += float(np.sum(np.diff(q) ** 2)); den += float(np.sum(q[1:] + q[:-1])); pairs += len(q) - 1
    if pairs == 0 or den == 0: return float('nan'), 0.
    return num / den, den / (2 * pairs)

def snap_size(index, mean):
    """NB size implied by index = 1 + mean/size, snapped to SIZE_GRID by nearest log value (cut points at geometric midpoints);
    no excess dispersion (index <= 1, undefined index) or an implied size above 100 (= sqrt(50*200)) gives Poisson (None)."""
    if not np.isfinite(index) or index <= 1 or mean <= 0: return None
    raw = mean / (index - 1)
    if raw > 100: return None
    cuts = [np.sqrt(a * b) for a, b in zip(SIZE_GRID[:-1], SIZE_GRID[1:])]
    return SIZE_GRID[int(np.searchsorted(cuts, raw))]

def history_sequences(data, rec):
    """Earlier windows of the same product (all 16 weeks; they end before the current window starts), in time order."""
    return [r['weeks'] for r in data['instances'] if r['stock_code'] == rec['stock_code'] and r['start_week'] + 16 <= rec['start_week']]

def estimated_size(data, rec, estimator):
    """'diff_window': weeks 0..5 of the window only. 'diff_history': those plus every earlier window of the same product.
    Neither uses a candidate week, the target week or another product."""
    seqs = [rec['weeks'][:PRE_DECISION_WEEKS]]
    if estimator == 'diff_history': seqs = history_sequences(data, rec) + seqs
    elif estimator != 'diff_window': raise ValueError(f'unknown dispersion estimator {estimator}')
    return snap_size(*dispersion_index(seqs))

def initial_stock(rec, rule):
    """Initial stock of the order-cost decision structure, a fixed rule of pre-decision data only.
    'round_mean_d0': mean of the two initial weeks (weeks 0 and 5 = rec['d0']) rounded half up; 'round_half_mean_d0': half of
    that mean, rounded half up (configs/order_cost_mean.json, configs/order_cost_half.json)."""
    if rule == 'round_mean_d0': return int(np.floor(np.mean(rec['d0']) + .5))
    if rule == 'round_half_mean_d0': return int(np.floor(.5 * np.mean(rec['d0']) + .5))
    raise ValueError(f'unknown initial_stock_rule {rule}')

def retail_problem(c, cond, inst, dataset='retail'):
    """inst indexes the instance list. Time unit = 10 weeks: D0 at weeks 0,5 (t=-.5,0), or at weeks 0..5 with the
    condition option initial_weeks = 6; designs weeks 6..14 (t=.1..0.9); target week 15 (t=1)."""
    data = load(dataset); rec = data['instances'][int(inst) % len(data['instances'])]
    if isinstance(cond.get('belief_size'), str):  # dispersion of the nominal belief estimated from pre-decision data
        cond = dict(cond, belief_size=estimated_size(data, rec, cond['belief_size']))
    y = [int(v) for v in rec['measurements']]; D = int(rec['target']); cu, co = cond.get('cost', (4., 1.))
    if cond.get('initial_weeks') is None: d0 = np.array(rec['d0']); d0_times = v5.D0_TIMES  # the two initial observations (weeks 0 and 5)
    else:  # six-initial-week variant: the beliefs update on every pre-decision week (weeks 0..5 at t = -.5, -.4, ..., 0)
        if cond['initial_weeks'] != PRE_DECISION_WEEKS: raise ValueError(f'initial_weeks must be {PRE_DECISION_WEEKS} or absent')
        d0 = np.array(rec['weeks'][:PRE_DECISION_WEEKS]); d0_times = (np.arange(PRE_DECISION_WEEKS) - (PRE_DECISION_WEEKS - 1)) / 10.
    center = float(np.log(d0.mean() + 1.))  # empirical-Bayes centre from the initial observations only
    grid, prior = v5.inventory_grid(center=center, scale=cond.get('prior_scale', 1.))
    if cond.get('no_seasonal'):  # family without the sin(2 pi t) term = the gamma = 0 slice of the product prior (its (alpha, beta) marginal)
        keep = np.abs(grid[:, 2]) < 1e-12; grid = grid[keep]; prior = prior[keep] / prior[keep].sum()
    if cond.get('no_trend'):  # structure variant without the trend = the beta = 0 slice of the product prior
        keep = np.abs(grid[:, 1]) < 1e-12; grid = grid[keep]; prior = prior[keep] / prior[keep].sum()
    k = np.arange(v5.newsvendor_loss(np.array([1.]), cu, co).shape[1])
    # Optional second decision structure (condition keys initial_stock_rule and fixed_order_cost, given together): initial stock
    # x0 fixed from the pre-decision data, order q on the same grid 0..200, loss K*1[q>0] + co*(x0+q-D)^+ + cu*(D-x0-q)^+ for the
    # believed loss matrix of every model and for the realized loss. Absent keys = the newsvendor of every other analysis.
    order_cost = 'initial_stock_rule' in cond or 'fixed_order_cost' in cond
    if order_cost:
        if not ('initial_stock_rule' in cond and 'fixed_order_cost' in cond): raise ValueError('initial_stock_rule and fixed_order_cost are given together')
        x0 = initial_stock(rec, cond['initial_stock_rule']); K = float(cond['fixed_order_cost'])
        if cond.get('order_quantile_grid'): raise ValueError('order_quantile_grid is not defined with initial stock / fixed order cost')
        truth_loss = K * (k > 0) + cu * np.maximum(D - x0 - k, 0) + co * np.maximum(x0 + k - D, 0)
    else:
        truth_loss = cu * np.maximum(D - k, 0) + co * np.maximum(k - D, 0)  # realised newsvendor loss for every order quantity
    def believed_loss(lam1, target_size):
        if not order_cost: return v5.newsvendor_loss(lam1, cu, co, size=target_size)
        # stock level x0+q for q = 0..200: columns x0..x0+200 of the newsvendor matrix over levels 0..x0+200, plus K for q > 0
        return v5.newsvendor_loss(lam1, cu, co, qmax=len(k) - 1 + x0, size=target_size)[:, x0:] + K * (k > 0)[None, :]
    def make(name, kappa, size, target_size=None):
        # `size` is the observation likelihood's dispersion (D0 and the chosen measurement); `target_size` is the dispersion of
        # the believed target demand in the terminal loss matrix (None = Poisson, as in every other analysis). Class members keep None.
        lam1 = v5.inventory_rate(grid, 1., kappa); loss = believed_loss(lam1, target_size)
        def d0_loglik(obs): return sum(v5.count_logpmf(obs[i], v5.inventory_rate(grid, t, kappa), size) for i, t in enumerate(d0_times))
        def density_at(j, yy): return np.exp(v5.count_logpmf(yy, v5.inventory_rate(grid, v5.INVENTORY_DESIGNS[j], kappa), size))
        b = v5.Belief(name, prior, d0_loglik, None, density_at, loss); b.kappa = kappa; b.size = size; b.target_size = target_size
        # q-fractile of the posterior predictive of the target demand under the belief's target model, clipped to the action set.
        b.predictive_quantile = lambda post, q: int(min(v5.mixture_count_quantile(post, lam1, target_size, q), len(k) - 1))
        return b
    primary = make('belief', cond.get('belief_kappa', 0.), cond.get('belief_size'), target_size=cond.get('target_size'))
    primary.order_quantile_grid = cond.get('order_quantile_grid')  # fractiles recorded beside the critical-fractile order (primary only)
    # a condition may override the enlarged class (curvature-only / dispersion-only ablations); default = the config's class.
    rk = cond.get('robust_kappas', c.get('robust_kappas', [0., .25, .5])); rs = cond.get('robust_sizes', c.get('robust_sizes', [None, 10]))
    robust = [make(f'robust_k{k_}_s{s}', k_, s) for k_ in rk for s in rs]
    cache = {}
    def shared_grid(j):
        if j not in cache:
            # Posterior-weighted predictive quantiles of every belief (not per-state extremes): keeps the outcome grid
            # proportional to plausible demand, which bounds memory.
            hi = 0
            for m in [primary] + robust:
                wm = m.posterior_d0(d0)[0]; lam = v5.inventory_rate(grid, v5.INVENTORY_DESIGNS[j], m.kappa)
                hi = max(hi, v5.mixture_count_quantile(wm, lam, m.size, 1 - 1e-10))
            hi = min(hi, v5.OUTCOME_CAP)  # cap the outcome grid to bound memory; the predictive mass beyond it is reported in numerical_diagnostics.json
            cache[j] = np.arange(0, int(hi) + 1)
        return cache[j]
    def outcome_mass(b, j, w):
        ys = shared_grid(j)
        return v5.count_pmf_matrix(ys, v5.inventory_rate(grid, v5.INVENTORY_DESIGNS[j], b.kappa), b.size)
    # There is no 'correct' model for real data; the correct-belief arm is set to the primary (recorded as such).
    return dict(designs=v5.INVENTORY_DESIGNS, truth_loss=truth_loss, belief=primary, correct=primary, robust=robust, d0=d0, y=y, outcome_mass=outcome_mass,
                truth_saturated=bool(D >= len(k) - 1) if not order_cost else bool(D - x0 >= len(k) - 1), initial_stock=x0 if order_cost else None, instance_id=rec['instance_id'], target=D, realised_loss=truth_loss, belief_size=primary.size,
                target_logpmf=lambda b: v5.count_logpmf(D, v5.inventory_rate(grid, 1., b.kappa), b.size))  # realized target evidence

def sku_indices(c, task, seed):
    """SKU sharding: every window of a SKU in one job (needed for within-SKU episode histories)."""
    from . import episodic
    if task != 'retail': raise ValueError('SKU sharding is defined for retail only')
    return episodic.sku_shard_indices(load('retail'), seed, c)

def turbofan_problem(c, cond, inst):
    """inst indexes the engine list. Health index HI in task units; designs at cycles 66..114 (t=.1..0.9); decision cycle 120 (t=1); horizon 180 (t=2).
    Actions: defer (realised loss 5 if failure <= horizon else 0), replace (.95). The repair action of the synthetic task is dropped (counterfactual)."""
    data = load('turbofan'); rec = data['instances'][int(inst) % len(data['instances'])]
    grid = v5.maintenance_grid(); G = len(grid); uniform = np.ones(G) / G
    sigma_nom = cond.get('belief_sigma', data['calibration']['measurement_sigma'])
    d0 = float(rec['cheap']); y = [float(v) for v in rec['measurements']]
    truth_loss = np.array([rec['realised_loss']['defer'], rec['realised_loss']['replace']])
    conc = cond.get('prior_concentration', 0.)
    concentrated = np.exp(-conc * (((grid[:, 0] - .3) / .4) ** 2 + ((grid[:, 1] - .3) / .4) ** 2)); concentrated /= concentrated.sum()
    bprior = concentrated if conc > 0 else uniform
    def loss_matrix(kappa):
        L = v5.maintenance_loss(grid, kappa); return L[:, [0, 2]]  # defer, replace
    def make(name, kappa, sigma, prior):
        def d0_loglik(obs): return norm.logpdf(obs, grid[:, 0], .2)
        def density_at(j, yy): return norm.pdf(yy, v5.degradation(grid, v5.MAINT_DESIGNS[j], kappa), sigma)
        b = v5.Belief(name, prior, d0_loglik, None, density_at, loss_matrix(kappa)); b.kappa = kappa; b.sigma = sigma; return b
    primary = make('belief', cond.get('belief_kappa', 0.), sigma_nom, bprior)
    robust = [make(f'robust_k{k_}_s{s}', k_, sigma_nom * s, bprior) for k_ in c.get('robust_kappas_m', [0., .15, .3]) for s in c.get('robust_sigma_scales', [.5, 1., 2.])]
    allb = [primary] + robust; cache = {}; refine = c.get('maintenance_grid_refine', 8)
    def outcome_mass(b, j, w):
        if j not in cache:
            means = np.concatenate([v5.degradation(grid, v5.MAINT_DESIGNS[j], m.kappa) for m in allb]); smax = max(m.sigma for m in allb); smin = min(m.sigma for m in allb)
            cache[j] = np.arange(means.min() - 7 * smax, means.max() + 7 * smax, smin / refine)
        ys = cache[j]; step = ys[1] - ys[0]
        return norm.pdf(ys[None, :], v5.degradation(grid, v5.MAINT_DESIGNS[j], b.kappa)[:, None], b.sigma) * step
    return dict(designs=v5.MAINT_DESIGNS, truth_loss=truth_loss, belief=primary, correct=primary, robust=robust, d0=d0, y=y, outcome_mass=outcome_mass, instance_id=rec['instance_id'])

v5.PROBLEMS['retail'] = retail_problem
v5.PROBLEMS['retail_gt200'] = lambda c, cond, inst: retail_problem(c, cond, inst, dataset='retail_gt200')  # windows excluded because the target exceeds the action set
v5.PROBLEMS['stw'] = lambda c, cond, inst: retail_problem(c, cond, inst, dataset='stw')  # second demand source
v5.PROBLEMS['retail_prelim'] = lambda c, cond, inst: retail_problem(c, cond, inst, dataset='retail_prelim')  # all retail windows admitted by the pre-decision eligibility rule
v5.PROBLEMS['stw_prelim'] = lambda c, cond, inst: retail_problem(c, cond, inst, dataset='stw_prelim')  # second source, same rule
v5.PROBLEMS['m5'] = lambda c, cond, inst: retail_problem(c, cond, inst, dataset='m5')  # M5 source (Walmart unit sales; windows built locally)
v5.PROBLEMS['grocery'] = lambda c, cond, inst: retail_problem(c, cond, inst, dataset='grocery')  # grocery source (windows built locally, see DATA_NOTICE.md)
v5.PROBLEMS['turbofan'] = turbofan_problem
