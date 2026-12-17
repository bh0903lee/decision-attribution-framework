"""Shared pieces of analysis/decision_structure.py and analysis/fixed_last_week.py: validated row loading (analysis/run_rows.py: PASS manifests, rows.json hash,
no smoke runs, no non-OK rows), per-window cells, product-cluster bootstrap (cluster = instance_id.split(':')[0], 10,000
resamples, 95%, S held fixed, one resample matrix per source so every quantity of a source uses the same resamples), and the
reading rule of Table 5b (point estimates; the paper additionally names no module when the 95% interval of the total includes zero)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(PKG, 'src'))
import run_rows  # noqa: E402

# 4:1 reference rows of the Poisson nominal system + enlarged class (ps1) and of the NB(10) nominal system (nbnom), per source:
# the run homes of configs/cost_ratio_sensitivity.json and configs/grocery_cost_ratio.json (set_reference). These cells equal
# the main analyses (checked by cost_ratio_sensitivity.py --reference and analyze_grocery_cost_ratio.py).
REFERENCE = {}


def set_reference(cost_ratio_home, grocery_cost_ratio_home):
    REFERENCE.update(retail=(cost_ratio_home, 'retail', 'retail_c4_ps1', 'retail_c4_nbnom'),
                     stw=(cost_ratio_home, 'stw', 'stw_c4_ps1', 'stw_c4_nbnom'),
                     grocery=(grocery_cost_ratio_home, 'grocery', 'grocery_c4_ps1', 'grocery_c4_nbnom'))


def add_reference_arguments(ap):
    ap.add_argument('--cost-ratio', required=True, help='run home of configs/cost_ratio_sensitivity.json (4:1 reference rows)')
    ap.add_argument('--grocery-cost-ratio', required=True, help='run home of configs/grocery_cost_ratio.json (4:1 reference rows)')


SOURCE_NAME = {'retail': 'gift_retail', 'stw': 'weekly_sales', 'grocery': 'grocery'}
SEED = 20261123
SMOKE = False  # set by --smoke: new-row homes may be smoke runs and cover a subset of windows (analysis test only, never a result)


def _smoke_row_files(home):
    import json
    for job, attempt in run_rows.last_attempts(home).items():
        man = json.load(open(os.path.join(attempt, 'manifest.json')))
        if man.get('status') != 'PASS': raise run_rows.RunInputError(f'{attempt}: not PASS')
        yield job, json.load(open(os.path.join(attempt, 'rows.json')))


def cells(home, wanted, new=False):
    """{(task, condition): {instance_id: {method: row}}} for the (task, condition) pairs in `wanted`, read job by job.
    new=True marks a home of this experiment (smoke homes accepted only with SMOKE)."""
    out = {k: {} for k in wanted}
    for _, rows in (_smoke_row_files(home) if (SMOKE and new) else run_rows.row_files(home)):
        run_rows.require_ok(rows, lambda r: (r.get('task'), r.get('condition')) in out)
        for r in rows:
            key = (r.get('task'), r.get('condition'))
            if key not in out or 'method' not in r: continue
            d = out[key].setdefault(r['instance_id'], {})
            if r['method'] in d: raise ValueError(f'duplicate row {key} {r["instance_id"]} {r["method"]}')
            d[r['method']] = r
    for k, v in out.items():
        if not v: raise ValueError(f'{home}: no rows for {k}')
    return out


def reference(source, home=None):
    h, task, ps1, nb = REFERENCE[source]; c = cells(home or h, [(task, ps1), (task, nb)]); return c[(task, ps1)], c[(task, nb)]


def restrict(ref_cells, new_ids):
    """Smoke only: restrict reference cells to the windows of a smoke run."""
    if not SMOKE: return ref_cells
    return [{i: c[i] for i in new_ids if i in c} for c in ref_cells]


def L(c, ids, m, f='regret'): return np.array([c[i][m][f] for i in ids], float)


class Boot:
    def __init__(self, ids, seed=SEED, B=10000):
        cl = np.array([i.split(':')[0] for i in ids]); u, self.inv = np.unique(cl, return_inverse=True)
        self.clusters = len(u); self.idx = np.random.default_rng(seed).integers(len(u), size=(B, len(u))); self.N = np.bincount(self.inv)

    def eff(self, d, S):
        d = np.asarray(d, float) / S; s = np.bincount(self.inv, weights=d); m = s[self.idx].sum(1) / self.N[self.idx].sum(1)
        return dict(mean=float(d.mean()), interval95=[float(np.quantile(m, .025)), float(np.quantile(m, .975))])

    def ratio(self, num, den):
        """Ratio of means sum(num)/sum(den) with its cluster-bootstrap 95% interval (resamples with |den| ~ 0 dropped)."""
        sn = np.bincount(self.inv, weights=np.asarray(num, float)); sd = np.bincount(self.inv, weights=np.asarray(den, float))
        rn, rd = sn[self.idx].sum(1), sd[self.idx].sum(1); ok = np.abs(rd) > 1e-12
        r = rn[ok] / rd[ok]
        return dict(value=float(np.sum(num) / np.sum(den)) if abs(np.sum(den)) > 1e-12 else None,
                    interval95=[float(np.quantile(r, .025)), float(np.quantile(r, .975))] if ok.any() else None)


def reading(e):
    """Table 5b rule: a module carries the effect when exchanging it alone gives at least half of the total."""
    t = e['total']['mean']
    if t == 0: return 'no effect'
    return ('Gain' if t < 0 else 'Harm') + (': decision model' if e['D_N']['mean'] / t >= .5 else ': measurement rule' if e['G_N']['mean'] / t >= .5 else ': both jointly')


def crossed(L_NN, L_NR, L_RN, L_RR, S, b):
    """Crossed decomposition for nominal N and robust/other system R. L_NR = N measures, R decides; L_RN = R measures, N decides."""
    e = dict(total=b.eff(L_RR - L_NN, S), D_N=b.eff(L_NR - L_NN, S), G_N=b.eff(L_RN - L_NN, S), G_C=b.eff(L_RR - L_NR, S), D_C=b.eff(L_RR - L_RN, S),
             interaction=b.eff((L_RR - L_NR) - (L_RN - L_NN), S))
    e['reading'] = reading(e); return e


def exact_equal(a, b, label):
    if not np.array_equal(a, b): raise SystemExit(f'{label}: {int(np.sum(a != b))} window(s) differ from the reference rows; no output written')


def worst_decile(x):
    x = np.sort(np.asarray(x, float))[::-1]; return float(x[:max(1, int(np.ceil(.1 * len(x))))].mean())
