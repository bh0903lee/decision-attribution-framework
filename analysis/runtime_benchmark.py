"""Computing time per gift retail window of the systems of the audit (Supplementary Material, Section D.6 and Table S37).

Every system is timed on the same 200 gift-retail windows, chosen by a fixed hash rule (the 200 smallest
SHA-256(instance_id) values). Timed per window = model construction (prior grid, believed loss matrices) + measurement
selection (one-step scores over the nine candidate weeks on the outcome grid) + posterior update at the realised
measurement + action. Data loading is excluded (done once). Each process first calls every system once as a warm-up (there is
no per-window cache: every call rebuilds its models), then runs each (window, system) pair three times; the per-window time is
the median of the three, and the summary reports the median and p95 over windows. Windows can be split over processes
(`--shard k --nshards n`, stride split), each pinned to its own idle core (for example with taskset); `summarize` merges the
shards.

Usage: python analysis/runtime_benchmark.py run --raw WORK/shard_0.json [--shard 0 --nshards 1] [--windows 200 --reps 3] [--family A]
       python analysis/runtime_benchmark.py summarize WORK/shard_*.json --out OUT/runtime.json

--family B (default) times model family B; --family A adds "no_seasonal": true to every condition below (model family A,
without the within-window periodic term, as in the configurations of model family A). Each shard records its family, and
`summarize` refuses shards of different families.

Systems (names as in the paper):
  N/N            Poisson nominal model designs (EVSI) and decides
  NB10/NB10      NB(10) nominal model designs and decides
  C/C            enlarged class (6 members), BMA-EVSI design, BMA decision
  fixedlast/N    fixed last candidate week, Poisson nominal decision
  N/C, C/N       the two crossed systems, each run as a stand-alone system
  curv C/C       curvature-only class (3 members), dispersion-only class (2 members) disp C/C
  fixedlast/C    fixed last candidate week, class decision
Audit cost, two accountings:
  audit_sum      sum of the nine stand-alone systems above
  audit_shared   one pass that shares the nominal and class scores across the four crossed cells and the fixed-week arms,
                 plus the NB(10), curvature-only and dispersion-only systems
The stand-alone systems are checked against design.evaluate_instance on the gift retail conditions retail_ps1_fixed8,
retail_nbnom, retail_curv and retail_disp (the study implementation); that call is timed as well but not summarised.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[_k] = '1'
import argparse, hashlib, json, platform, sys, time
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'src'))
from acquisition_study import design as v5, real  # noqa: E402  (real registers the retail task)

CFG = dict(robust_kappas=[0., .25, .5], robust_sizes=[None, 10])
LAST = 8  # index of the last candidate week (week 14)

def family_conditions(family='B'):
    """Conditions of the timed systems; model family A adds no_seasonal to every condition (the family B values are unchanged)."""
    if family not in ('A', 'B'): raise ValueError(f'unknown model family {family}')
    base = dict(belief_kappa=0., cost=(4., 1.), prior_scale=1., **({'no_seasonal': True} if family == 'A' else {}))
    nominal = dict(base, robust_kappas=[], robust_sizes=[])          # nominal-only systems: no class members are built
    conds = dict(N=nominal, NB10=dict(nominal, belief_size=10), C=dict(base),
                 curv=dict(base, robust_sizes=[None]), disp=dict(base, robust_kappas=[0.]))
    engine = [dict(base, primary=False, name='retail_ps1_fixed8', extra_arms=['fixed8_bma_act']),
              dict(base, primary=True, name='retail_nbnom', belief_size=10),
              dict(base, primary=False, name='retail_curv', robust_sizes=[None]),
              dict(base, primary=False, name='retail_disp', robust_kappas=[0.])]
    return base, nominal, conds, engine

FAMILY = 'B'
BASE, NOMINAL, CONDS, ENGINE_CONDS = family_conditions(FAMILY)

def set_family(family):
    global FAMILY, BASE, NOMINAL, CONDS, ENGINE_CONDS
    BASE, NOMINAL, CONDS, ENGINE_CONDS = family_conditions(family); FAMILY = family

def windows(n):
    recs = real.load('retail')['instances']
    key = sorted(range(len(recs)), key=lambda i: hashlib.sha256(recs[i]['instance_id'].encode()).hexdigest())
    return sorted(key[:n])

# ----------------------------------------------------------------------------- building blocks (engine functions)
def nominal_scores(p):
    b = p['belief']; w = b.posterior_d0(p['d0'])[0]
    return w, np.array([v5.acquisition_scores(w, p['outcome_mass'](b, j, w), b.loss, b.astar)[0] for j in range(9)])

def nominal_act(p, w, j):
    b = p['belief']; lik = b.density_at(j, p['y'][j]); q = w * lik; s = q.sum()
    return int(np.argmin(((q / s) if s > 0 else w) @ b.loss))

def class_posts(p):
    return [m.posterior_d0(p['d0']) for m in p['robust']]

def class_scores(p, posts):
    ws = [w for w, _ in posts]; ev = np.array([e for _, e in posts]); pis = np.exp(ev - logsumexp(ev)); L = [m.loss for m in p['robust']]
    return np.array([v5.robust_scores_streaming(ws, pis, [(lambda i=i, m=m, j=j: p['outcome_mass'](m, j, ws[i])) for i, m in enumerate(p['robust'])], L)[2]
                     for j in range(9)])

def class_act(p, posts, j):
    pm = []; lev = []
    for m, (w, e) in zip(p['robust'], posts):
        lik = m.density_at(j, p['y'][j]); q = w * lik; s = q.sum()
        pm.append(q / s if s > 0 else w); lev.append(e + np.log(max(s, 1e-300)))
    lev = np.array(lev); return v5.bma_action(pm, np.exp(lev - logsumexp(lev)), [m.loss for m in p['robust']])

def build(cond, inst): return real.retail_problem(CFG, cond, inst)

# ----------------------------------------------------------------------------- stand-alone systems
def sys_NN(i):
    p = build(CONDS['N'], i); w, r = nominal_scores(p); j = int(np.argmin(r)); return j, nominal_act(p, w, j)
def sys_NB10(i):
    p = build(CONDS['NB10'], i); w, r = nominal_scores(p); j = int(np.argmin(r)); return j, nominal_act(p, w, j)
def _class_cc(cond, i):
    p = build(cond, i); po = class_posts(p); j = int(np.argmin(class_scores(p, po))); return j, class_act(p, po, j)
def sys_CC(i): return _class_cc(CONDS['C'], i)
def sys_curv(i): return _class_cc(CONDS['curv'], i)
def sys_disp(i): return _class_cc(CONDS['disp'], i)
def sys_fixedN(i):
    p = build(CONDS['N'], i); w = p['belief'].posterior_d0(p['d0'])[0]; return LAST, nominal_act(p, w, LAST)
def sys_fixedC(i):
    p = build(CONDS['C'], i); return LAST, class_act(p, class_posts(p), LAST)
def sys_NC(i):  # nominal designs, class decides: nominal scores + class models
    p = build(CONDS['C'], i); w, r = nominal_scores(p); j = int(np.argmin(r)); return j, class_act(p, class_posts(p), j)
def sys_CN(i):  # class designs, nominal decides
    p = build(CONDS['C'], i); po = class_posts(p); j = int(np.argmin(class_scores(p, po)))
    return j, nominal_act(p, p['belief'].posterior_d0(p['d0'])[0], j)

def audit_shared(i):
    p = build(CONDS['C'], i); w, r = nominal_scores(p); po = class_posts(p); rc = class_scores(p, po)
    jn, jc = int(np.argmin(r)), int(np.argmin(rc))
    out = dict(NN=(jn, nominal_act(p, w, jn)), NC=(jn, class_act(p, po, jn)), CN=(jc, nominal_act(p, w, jc)), CC=(jc, class_act(p, po, jc)),
               fixedN=(LAST, nominal_act(p, w, LAST)), fixedC=(LAST, class_act(p, po, LAST)))
    out.update(NB10=sys_NB10(i), curv=sys_curv(i), disp=sys_disp(i)); return out

def audit_engine(i):
    rows = []
    for cond in ENGINE_CONDS: rows += v5.evaluate_instance('retail', i, real.retail_problem(CFG, cond, i), cond)
    return rows

SYSTEMS = {'N/N': (sys_NN, 1), 'NB10/NB10': (sys_NB10, 1), 'C/C': (sys_CC, 6), 'fixedlast/N': (sys_fixedN, 1),
           'N/C': (sys_NC, 6), 'C/N': (sys_CN, 6), 'curv C/C': (sys_curv, 3), 'disp C/C': (sys_disp, 2), 'fixedlast/C': (sys_fixedC, 6),
           'audit_shared': (audit_shared, None), 'audit_engine': (audit_engine, None)}
AUDIT_PARTS = ['N/N', 'N/C', 'C/N', 'C/C', 'NB10/NB10', 'curv C/C', 'disp C/C', 'fixedlast/N', 'fixedlast/C']

# ----------------------------------------------------------------------------- outcome-grid sizes (untimed)
def grid_sizes(cond, i, members):
    p = build(cond, i); b = p['belief']; w = b.posterior_d0(p['d0'])[0]
    m = (p['robust'] if members == 'class' else [b])[0]
    return [int(p['outcome_mass'](m, j, w).shape[1]) for j in range(9)], int(len(b.prior))

def run_shard(idx, reps, raw):
    """Time every system on the windows `idx` (one process, one pinned core); write per-window times and checks."""
    real.load('retail')
    for s, (fn, _) in SYSTEMS.items(): fn(idx[0])  # one warm-up per system (imports, scipy first-call costs); no per-window cache exists
    times = {s: [] for s in SYSTEMS}; checks = []; grids = {k: [] for k in ('N', 'NB10', 'C', 'curv', 'disp')}; states = None
    t_start = time.time()
    for n, i in enumerate(idx):
        res = {}
        for s, (fn, _) in SYSTEMS.items():
            tt = []
            for r in range(reps):
                t0 = time.perf_counter(); res[s] = fn(i); tt.append(time.perf_counter() - t0)
            times[s].append(tt)
        er = {(x['condition'], x['method']): (x['design_index'], x['action']) for x in res['audit_engine']}
        sh = res['audit_shared']
        checks.append(dict(window=i, nn_vs_engine=res['N/N'] == er[('retail_ps1_fixed8', 'evsi')],
                           cc_vs_engine=res['C/C'] == er[('retail_ps1_fixed8', 'bma_evsi')],
                           nc_vs_engine=res['N/C'] == er[('retail_ps1_fixed8', 'evsi_design_bma_act')],
                           cn_vs_engine=res['C/N'] == er[('retail_ps1_fixed8', 'bma_design_evsi_act')],
                           fixedN_vs_engine=res['fixedlast/N'] == er[('retail_ps1_fixed8', 'fixed_8')],
                           fixedC_vs_engine=res['fixedlast/C'] == er[('retail_ps1_fixed8', 'fixed8_bma_act')],
                           nb10_vs_engine=res['NB10/NB10'] == er[('retail_nbnom', 'evsi')],
                           curv_vs_engine=res['curv C/C'] == er[('retail_curv', 'bma_evsi')],
                           disp_vs_engine=res['disp C/C'] == er[('retail_disp', 'bma_evsi')],
                           shared_vs_standalone=all(sh[k] == res[s] for k, s in [('NN', 'N/N'), ('NC', 'N/C'), ('CN', 'C/N'), ('CC', 'C/C'), ('fixedN', 'fixedlast/N'), ('fixedC', 'fixedlast/C'), ('NB10', 'NB10/NB10'), ('curv', 'curv C/C'), ('disp', 'disp C/C')])))
        for k, mem in [('N', 'nominal'), ('NB10', 'nominal'), ('C', 'class'), ('curv', 'class'), ('disp', 'class')]:
            g, states = grid_sizes(CONDS[k], i, mem); grids[k].append(g)
        print(f'{n + 1}/{len(idx)} windows, {time.time() - t_start:.0f} s', flush=True)
    Path(raw).parent.mkdir(parents=True, exist_ok=True)
    Path(raw).write_text(json.dumps(dict(family=FAMILY, windows=idx, times=times, checks=checks, grids=grids, grid_states=states, reps=reps,
                                         affinity=sorted(os.sched_getaffinity(0)), wall_s=time.time() - t_start)) + '\n')

def summarize(raws, out_path):
    R = [json.loads(Path(p).read_text()) for p in raws]
    fams = {r.get('family', 'B') for r in R}
    if len(fams) != 1: raise ValueError(f'shards of different model families: {sorted(fams)}')
    idx = [w for r in R for w in r['windows']]; nw = len(idx)
    times = {s: np.array([t for r in R for t in r['times'][s]]) for s in SYSTEMS}  # (windows, reps)
    per = {s: np.median(t, axis=1) for s, t in times.items()}
    sums = sum(times[s] for s in AUDIT_PARTS); per['audit_sum'] = np.median(sums, axis=1)
    def summ(v, reps):
        m = np.median(reps, axis=0)
        return dict(median_s=float(np.median(v)), p95_s=float(np.quantile(v, .95)), mean_s=float(np.mean(v)),
                    median_by_rep_s=[float(x) for x in m], rep_median_spread=float(m.max() / m.min() - 1))
    models = {s: m for s, (_, m) in SYSTEMS.items()}
    out = dict(systems={}, audit={}, outcome_grid={})
    for s in SYSTEMS:
        if not s.startswith('audit'): out['systems'][s] = dict(models=models[s], **summ(per[s], times[s]))
    out['audit']['audit_sum'] = dict(description='sum of the nine stand-alone systems', model_evaluations=sum(models[s] for s in AUDIT_PARTS), **summ(per['audit_sum'], sums))
    out['audit']['audit_shared'] = dict(description='the four crossed cells and both fixed-week arms share one nominal and one class scoring; plus the NB(10), curvature-only and dispersion-only systems',
                                        model_evaluations=1 + 6 + 1 + 3 + 2, **summ(per['audit_shared'], times['audit_shared']))
    out['audit']['distinct_models'] = ('six distinct model specifications: the class members (kappa in {0, .25, .5} x {Poisson, NB(10)}); '
                                       'the Poisson and NB(10) nominal models and both reduced classes are subsets of them')
    for k in ('audit_sum', 'audit_shared'):
        for ref in ('N/N', 'C/C'):
            out['audit'][k][f'ratio_to_{ref.replace("/", "")}_median'] = out['audit'][k]['median_s'] / out['systems'][ref]['median_s']
            out['audit'][k][f'median_per_window_ratio_to_{ref.replace("/", "")}'] = float(np.median(per[k] / per[ref]))
    for k in R[0]['grids']:
        g = np.array([x for r in R for x in r['grids'][k]]); tot = g.sum(1)
        out['outcome_grid'][k] = dict(members=dict(N=1, NB10=1, C=6, curv=3, disp=2)[k], parameter_grid_states=R[0]['grid_states'],
                                      outcome_points_per_design_median=float(np.median(g)), outcome_points_per_design_max=int(g.max()),
                                      outcome_points_9designs_median=float(np.median(tot)), outcome_points_9designs_p95=float(np.quantile(tot, .95)))
    keys = [k for k in R[0]['checks'][0] if k != 'window']
    out['checks'] = {k: f'{sum(c[k] for r in R for c in r["checks"])}/{nw}' for k in keys}
    out['setup'] = dict(model_family=fams.pop(), task='retail (gift retail, Online Retail II)', windows=nw, window_rule='the 200 smallest SHA-256(instance_id) hex digests',
                        instance_indices=sorted(idx), reps=R[0]['reps'], warmup='one call per system per process before timing',
                        per_window_time='median of the reps', timed='model construction + measurement selection + posterior update + action; data loading excluded',
                        shards=len(R), cores_per_process=1,
                        cpu=next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), platform.processor()),
                        python=sys.version.split()[0], numpy=np.__version__, scipy=__import__('scipy').__version__,
                        threads={k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                        shard_wall_s=[r['wall_s'] for r in R])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True); Path(out_path).write_text(json.dumps(out, indent=2) + '\n')
    for s, d in out['systems'].items(): print(f"{s:12s} models={d['models']} median={d['median_s']:.3f} p95={d['p95_s']:.3f} spread={d['rep_median_spread']:.3f}")
    for k in ('audit_sum', 'audit_shared'):
        d = out['audit'][k]; print(f"{k:12s} median={d['median_s']:.3f} p95={d['p95_s']:.3f} xNN={d['ratio_to_NN_median']:.1f} xCC={d['ratio_to_CC_median']:.2f} spread={d['rep_median_spread']:.3f}")
    print(out['checks'])

def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='mode', required=True)
    r = sub.add_parser('run'); r.add_argument('--windows', type=int, default=200); r.add_argument('--reps', type=int, default=3)
    r.add_argument('--shard', type=int, default=0); r.add_argument('--nshards', type=int, default=1); r.add_argument('--raw', required=True)
    r.add_argument('--family', choices=['A', 'B'], default='B')
    m = sub.add_parser('summarize'); m.add_argument('raws', nargs='+'); m.add_argument('--out', required=True)
    a = ap.parse_args()
    if a.mode == 'run': set_family(a.family); run_shard(windows(a.windows)[a.shard::a.nshards], a.reps, a.raw)
    else: summarize(a.raws, a.out)

if __name__ == '__main__':
    main()
