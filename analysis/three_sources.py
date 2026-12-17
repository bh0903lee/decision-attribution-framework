"""Shared helpers of the three-source analyses (analyze_grocery_dispersion.py, quantile_information_curve.py,
full_record_orders.py): validated rows of one condition, the processed windows of a source, and a product-cluster
bootstrap on one fixed resample matrix per source.

Sources: 'retail' (Online Retail II), 'stw' (Sales Transactions Weekly) and 'grocery' (Hierarchical Sales Data; its
windows are built locally, DATA_NOTICE.md). The run homes a script reads are given on its command line (add_arguments / configure):
  --crossed-arms       rows of configs/crossed_arms.json        retail_ps1 (Poisson nominal belief)
  --components         rows of configs/component_analysis.json  retail_nbnom (NB(10) nominal belief)
  --dispersion         rows of configs/dispersion_analysis.json retail_nb{2,5,20,50}, stw_ps1, stw_nb{2,5,10,20,50}
  --estimated          combined estimated-dispersion run home   retail_hat_w, stw_hat_w (window estimator)
  --grocery            rows of configs/grocery.json             grocery_ps1, grocery_nb10
  --grocery-dispersion rows of configs/grocery_dispersion.json  grocery_nb{2,5,20,50}, grocery_curv, grocery_disp

Conventions. The loss of an arm in a window is the realised newsvendor loss 4(D-q)+ + (q-D)+ on the recorded week 15 (the
archived 'regret'; every target of the three sources is <= 200). S of a source is the mean 'none' loss of its Poisson
condition. Intervals use the arithmetic of analyze_crossed_arms.cluster_boot (clusters = product code = part of
instance_id before the colon; clusters resampled with replacement; ratio-of-sums mean; percentile interval) with 10,000
resamples on one resample matrix per source, the first draw rng.integers(K, size=(10000, K)) of
np.random.default_rng(20261113) (K = number of products), shared by every quantity of that source. Statistics that are not
means are recomputed per resample on the windows of the drawn clusters.
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'analysis')); sys.path.insert(0, str(ROOT / 'src'))
import run_rows  # noqa: E402

BOOT_SEED, B = 20261113, 10000
CU, CO, QMAX = 4.0, 1.0, 200
SOURCES = ('retail', 'stw', 'grocery')
HOMES = {}  # name -> run home (configure)
DATA = {s: ROOT / 'data/processed' / f'{s}_instances.json' for s in SOURCES}
# condition -> (run home, condition name) per source; key None = Poisson nominal belief, integer = NB size, 'hat_w' = window estimator
CONDS = dict(
    retail={None: ('crossed_arms', 'retail_ps1'), 10: ('components', 'retail_nbnom'), **{s: ('dispersion', f'retail_nb{s}') for s in (2, 5, 20, 50)},
            'hat_w': ('estimated', 'retail_hat_w')},
    stw={None: ('dispersion', 'stw_ps1'), **{s: ('dispersion', f'stw_nb{s}') for s in (2, 5, 10, 20, 50)}, 'hat_w': ('estimated', 'stw_hat_w')},
    grocery={None: ('grocery', 'grocery_ps1'), 10: ('grocery', 'grocery_nb10'), **{s: ('grocery_dispersion', f'grocery_nb{s}') for s in (2, 5, 20, 50)}})
_ROWS = {}


ALL_HOMES = ('crossed_arms', 'components', 'dispersion', 'estimated', 'grocery', 'grocery_dispersion')


def add_arguments(ap, names=ALL_HOMES):
    """Add the run-home arguments that the calling script reads (all required)."""
    for n in names: ap.add_argument('--' + n.replace('_', '-'), required=True, metavar='RUN_HOME')
    return names


def configure(args, names):
    for n in names: HOMES[n] = getattr(args, n)
    if not DATA['grocery'].is_file():
        raise SystemExit(f'{DATA["grocery"]} is not included; build it with scripts/fetch_grocery_data.sh and scripts/prepare_grocery_windows.py (DATA_NOTICE.md)')


def home_rows(home):
    if home not in _ROWS: _ROWS[home] = run_rows.load(str(HOMES[home]))
    return _ROWS[home]


def cell(source, key=None, condition=None, home=None):
    """{instance_id: {method: row}} of one condition of one source; every row of the condition must be OK; no duplicates."""
    if condition is None: home, condition = CONDS[source][key]
    out = {}
    for r in home_rows(home):
        if r.get('task') != source or r.get('condition') != condition: continue
        if r.get('status', 'OK') != 'OK': raise ValueError(f'non-OK row in {condition}: {r}')
        if 'method' not in r: continue
        m = out.setdefault(r['instance_id'], {})
        if r['method'] in m: raise ValueError(f'duplicate row {condition} {r["instance_id"]} {r["method"]}')
        m[r['method']] = r
    if not out: raise ValueError(f'no rows for {source}/{condition} in {home}')
    return out


def load_data(source):
    """Processed file, its windows sorted by instance_id, the ids and the (windows, 16) array of weekly counts."""
    d = json.loads(DATA[source].read_text()); recs = sorted(d['instances'], key=lambda r: r['instance_id'])
    ids = [r['instance_id'] for r in recs]; weeks = np.array([r['weeks'] for r in recs], int)
    assert weeks.shape[1] == 16 and all(r['target'] == r['weeks'][15] and list(r['d0']) == [r['weeks'][0], r['weeks'][5]] and list(r['measurements']) == list(r['weeks'][6:15]) for r in recs)
    assert all(r['instance_id'].split(':')[0] == str(r['stock_code']) for r in recs)
    return d, recs, ids, weeks


def arr(c, ids, method, field='regret'):
    if sorted(c) != sorted(ids): raise ValueError(f'instance set differs ({len(c)} vs {len(ids)})')
    return np.array([c[i][method][field] for i in ids])


def realised_loss(q, d):
    return CU * np.maximum(d - q, 0) + CO * np.maximum(q - d, 0)


def cvar(x, q=.1):
    """Mean of the largest ceil(q n) values (worst decile for q = 0.1)."""
    x = np.sort(np.asarray(x, float))[::-1]; k = max(1, int(np.ceil(q * len(x)))); return float(x[:k].mean())


class Boot:
    """Product-cluster bootstrap on one fixed resample matrix per source; arithmetic of analyze_crossed_arms.cluster_boot."""
    def __init__(self, ids):
        self.clusters = np.array([i.split(':')[0] for i in ids]); self.cids, self.inv = np.unique(self.clusters, return_inverse=True)
        K = len(self.cids); self.idx = np.random.default_rng(BOOT_SEED).integers(K, size=(B, K))
        self.N = np.array([(self.clusters == c).sum() for c in self.cids]); self.den = self.N[self.idx].sum(1)
        self.members = None

    def means(self, v):
        v = np.asarray(v, float); S = np.array([v[self.clusters == c].sum() for c in self.cids]); return S[self.idx].sum(1) / self.den

    def ci(self, v, level=.95):
        m = self.means(v); a = (1 - level) / 2; return [float(np.quantile(m, a)), float(np.quantile(m, 1 - a))]

    def contrast(self, v, levels=(.95,)):
        v = np.asarray(v, float); out = dict(mean=float(v.mean()))
        for lv in levels: out['interval95' if lv == .95 else f'interval{lv * 100:g}'.replace('.', '_')] = self.ci(v, lv)
        return out

    def stat(self, fn, arrays, level=.95):
        """Arbitrary statistic recomputed on the windows of the resampled clusters (with multiplicity)."""
        if self.members is None: self.members = [np.flatnonzero(self.inv == k) for k in range(len(self.cids))]
        out = []
        for row in self.idx:
            pick = np.concatenate([self.members[k] for k in row]); out.append(fn(*[a[pick] for a in arrays]))
        a = (1 - level) / 2; return [float(np.quantile(out, a)), float(np.quantile(out, 1 - a))]


def summary(loss, S, boot=None, q=None):
    out = dict(mean=float(np.mean(loss)), mean_over_S=float(np.mean(loss) / S), median=float(np.median(loss)), worst_decile_mean=cvar(loss))
    if q is not None: out['mean_order'] = float(np.mean(q))
    if boot is not None: out['mean_over_S_interval95'] = boot.ci(np.asarray(loss, float) / S)
    return out


def paired(a, b, S, boot, levels=(.95,)):
    """Paired difference (a - b)/S with intervals and the shares of windows in which a is lower, equal or higher."""
    d = (np.asarray(a, float) - np.asarray(b, float)) / S
    return dict(**boot.contrast(d, levels), lower=float(np.mean(d < -1e-12)), equal=float(np.mean(np.abs(d) <= 1e-12)), higher=float(np.mean(d > 1e-12)))
