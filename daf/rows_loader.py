"""Per-window realized losses of the candidate-menu systems of the demand audits, read from the run homes.

Rows are read with analysis/run_rows.py (one configuration folder, last attempt per job, manifest status PASS, non-smoke,
SHA-256 of rows.json checked, no failed row in the conditions read). Loss = the 'regret' field of a row (realized newsvendor
loss on the target week; the best order has loss 0). S = mean loss of the no-measurement arm ('none') of the Poisson nominal
condition of the setting (each setting has its own S); S_reference = the same for the reference setting of the source.

Run homes are named like the configurations in configs/ (for example RUNS/crossed_arms, RUNS/grocery, RUNS/m5_TX_1) and are
looked up in the folders passed to set_runs (first match wins); see README, "Rule table and audit".

Sources: retail (gift retail, 4,489 windows), stw (weekly sales, 1,554), grocery (1,722), m5 (M5 store CA_1, 3,029); the M5
stores TX_1 and WI_1 are read by load_m5_store. Settings: ref (reference prior, 4:1, seasonal term, two initial weeks), c2,
c9 (cost ratio 2:1, 9:1), p0.5, p2 (prior scale; gift retail and weekly sales), nosin (model family without the seasonal
term; gift retail, weekly sales, grocery), w6 (every system updates on the six pre-decision weeks).

Arms: 'evsi' (N/N), 'evsi_design_bma_act' (N/C), 'bma_design_evsi_act' (C/N), 'bma_evsi' (C/C), 'fixed_8' (fixed-time
system of the last candidate week, week 14, nominal model decides), 'fixed8_bma_act' (the same week, class decides;
configurations fixed_last_week, m5_fixed_last_week, m5_TX_1_fixed_last_week and m5_WI_1_fixed_last_week, 4:1 only).
"""
import sys
from pathlib import Path

import numpy as np

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'analysis'))
import run_rows  # noqa: E402

RUNS = []
NAMES = dict(retail='gift retail', stw='weekly sales', grocery='grocery', m5='M5 CA_1')
SETTING_NAMES = dict(ref='reference (prior 1, 4:1, seasonal term, two initial weeks)', c2='cost ratio 2:1', c9='cost ratio 9:1',
                     **{'p0.5': 'prior scale 0.5', 'p2': 'prior scale 2'}, nosin='without the seasonal term', w6='six initial weeks')

# (source, setting) -> {'P': (run home, task, condition), 'NB': ..., 'curv': ..., 'disp': ..., 'fixC': ...}
SPEC = {
    ('retail', 'ref'): dict(P=('crossed_arms', 'retail', 'retail_ps1'), NB=('component_analysis', 'retail', 'retail_nbnom'),
                            curv=('component_analysis', 'retail', 'retail_curv'), disp=('component_analysis', 'retail', 'retail_disp'),
                            fixC=('fixed_last_week', 'retail', 'retail_ps1_fixed8')),
    ('stw', 'ref'): dict(P=('dispersion_analysis', 'stw', 'stw_ps1'), NB=('dispersion_analysis', 'stw', 'stw_nb10'),
                         curv=('dispersion_analysis', 'stw', 'stw_curv'), disp=('dispersion_analysis', 'stw', 'stw_disp'),
                         fixC=('fixed_last_week', 'stw', 'stw_ps1_fixed8')),
    ('grocery', 'ref'): dict(P=('grocery', 'grocery', 'grocery_ps1'), NB=('grocery', 'grocery', 'grocery_nb10'),
                             curv=('grocery_dispersion', 'grocery', 'grocery_curv'), disp=('grocery_dispersion', 'grocery', 'grocery_disp'),
                             fixC=('fixed_last_week', 'grocery', 'grocery_ps1_fixed8')),
    ('m5', 'ref'): dict(P=('m5', 'm5', 'm5_ps1'), NB=('m5', 'm5', 'm5_nb10'), curv=('m5_dispersion', 'm5', 'm5_curv'),
                        disp=('m5_dispersion', 'm5', 'm5_disp')),
    ('retail', 'nosin'): dict(P=('component_analysis', 'retail', 'retail_nosin'), NB=('component_analysis', 'retail', 'retail_nosin_nbnom')),
    ('stw', 'nosin'): dict(P=('weekly_no_seasonal', 'stw', 'stw_nosin'), NB=('weekly_no_seasonal', 'stw', 'stw_nosin_nbnom')),
    ('grocery', 'nosin'): dict(P=('grocery_no_seasonal', 'grocery', 'grocery_nosin'), NB=('grocery_no_seasonal', 'grocery', 'grocery_nosin_nbnom')),
    ('retail', 'w6'): dict(P=('six_initial_weeks', 'retail', 'retail_w6_ps1'), NB=('six_initial_weeks', 'retail', 'retail_w6_nb10')),
    ('stw', 'w6'): dict(P=('six_initial_weeks', 'stw', 'stw_w6_ps1'), NB=('six_initial_weeks', 'stw', 'stw_w6_nb10')),
    ('grocery', 'w6'): dict(P=('grocery_six_initial_weeks', 'grocery', 'grocery_w6_ps1'), NB=('grocery_six_initial_weeks', 'grocery', 'grocery_w6_nb10')),
    ('m5', 'w6'): dict(P=('m5_six_initial_weeks', 'm5', 'm5_w6_ps1'), NB=('m5_six_initial_weeks', 'm5', 'm5_w6_nb10')),
}
for _s in ('retail', 'stw'):
    for _c in ('c2', 'c9'):
        SPEC[(_s, _c)] = dict(P=('cost_ratio_sensitivity', _s, f'{_s}_{_c}_ps1'), NB=('cost_ratio_sensitivity', _s, f'{_s}_{_c}_nbnom'))
    for _p, _q in (('p0.5', '0.5'), ('p2', '2.0')):
        SPEC[(_s, _p)] = dict(P=('prior_scales', _s, f'{_s}_ps{_q}'), NB=('prior_scales', _s, f'{_s}_ps{_q}_nbnom'))
for _c in ('c2', 'c9'):
    SPEC[('grocery', _c)] = dict(P=('grocery_cost_ratio', 'grocery', f'grocery_{_c}_ps1'), NB=('grocery_cost_ratio', 'grocery', f'grocery_{_c}_nbnom'))
    SPEC[('m5', _c)] = dict(P=('m5_cost_ratio', 'm5', f'm5_{_c}_ps1'), NB=('m5_cost_ratio', 'm5', f'm5_{_c}_nbnom'))

# system name -> (spec key, arm)
SYSTEM_METHODS = {'N/N': ('P', 'evsi'), 'N/C': ('P', 'evsi_design_bma_act'), 'C/N': ('P', 'bma_design_evsi_act'), 'C/C': ('P', 'bma_evsi'),
                  'fixed last week x N': ('P', 'fixed_8'), 'NB(10) nominal': ('NB', 'evsi'), 'fixed last week x NB(10)': ('NB', 'fixed_8'),
                  'dispersion-only class': ('disp', 'bma_evsi'), 'curvature-only class': ('curv', 'bma_evsi'),
                  'fixed last week x C': ('fixC', 'fixed8_bma_act')}
FIELDS = ('none', 'evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'bma_evsi', 'fixed_8', 'fixed8_bma_act')
SHARED = ('none', 'evsi', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'fixed_8')  # arms of the reference rows
_MEMO = {}


def set_runs(folders):
    RUNS[:] = [Path(f) for f in folders]
    _MEMO.clear()


VARIANT_RUNS = {}  # structure variant -> run folders with the rows of the nominal model without that term (same home names)
STRUCTURE_VARIANTS = {'nominal without the trend': 'trend', 'nominal without the periodic term': 'periodic'}


def set_variant_runs(trend=None, periodic=None, trend_family_a=None):
    """Folders of the structure-variant rows: trend = copies of the configurations with "no_trend": true added to the
    Poisson nominal conditions; periodic = the rows of model family A ("no_seasonal": true); trend_family_a = the trend
    variant of model family A ("no_trend" and "no_seasonal"), used for the setting nosin of model family B, which is the
    reference setting of model family A. None: variant not evaluated."""
    VARIANT_RUNS.clear()
    for k, v in (('trend', trend), ('periodic', periodic), ('trend_family_a', trend_family_a)):
        if v: VARIANT_RUNS[k] = [Path(f) for f in v]


def poisson_condition(source, setting):
    """(run home, task, condition) of the Poisson nominal condition of a source (M5 stores: 'm5_TX_1', 'm5_WI_1')."""
    if source.startswith('m5_'):
        return (source, 'm5', 'm5_ps1') if setting == 'ref' else (f'{source}_cost_ratio', 'm5', f'm5_{setting}_ps1')
    return SPEC[(source, setting)]['P']


def add_structure_variants(d, source, setting):
    """Adds the structure variants whose rows were given (set_variant_runs) for the cost-ratio settings: the nominal system
    (EVSI measurement, posterior Bayes order) of the nominal model without the trend or without the periodic term, on the
    same windows."""
    if setting not in ('ref', 'c2', 'c9', 'nosin'): return d
    if setting == 'nosin':  # model family A: only the trend can be removed; its rows are those of the family-A reference setting
        name, task, cond = poisson_condition(source, 'ref'); todo = {'nominal without the trend': 'trend_family_a'}
    else:
        name, task, cond = poisson_condition(source, setting); todo = STRUCTURE_VARIANTS
    for variant, key in todo.items():
        folders = [f for f in VARIANT_RUNS.get(key, []) if (f / name).is_dir()]
        if not folders: continue
        got = {}
        for _, rows in run_rows.row_files(str(folders[0] / name)):
            run_rows.require_ok(rows, lambda r: (r.get('task'), r.get('condition')) == (task, cond))
            for r in rows:
                if (r.get('task'), r.get('condition')) == (task, cond) and r.get('method') == 'evsi':
                    if r['instance_id'] in got: raise ValueError(f'duplicate row {variant} {r["instance_id"]}')
                    got[r['instance_id']] = float(r['regret'])
        if sorted(got) != [str(i) for i in d['ids']]: raise ValueError(f'{variant}: rows of {folders[0] / name} cover other windows ({len(got)} of {len(d["ids"])})')
        d['systems'][variant] = np.array([got[i] for i in d['ids']])
    return d


def home(name):
    for f in RUNS:
        if (f / name).is_dir(): return f / name
    raise FileNotFoundError(f'run home {name!r} not found in {[str(f) for f in RUNS]} (run configs/{name}.json, README)')


def has_home(name):
    return any((f / name).is_dir() for f in RUNS)


def available(source, setting):
    return (source, setting) in SPEC


def reading_level(source, setting):
    """98.75% for the gift retail main analysis, 95% otherwise."""
    return .9875 if (source, setting) == ('retail', 'ref') else .95


def label(source, setting):
    return f'{NAMES[source]}, {SETTING_NAMES[setting]}'


def home_conditions(name, wanted):
    """{(task, cond): {instance_id: {arm: regret}}} for the wanted conditions of one run home (validated)."""
    out = {k: {} for k in wanted}
    for _, rows in run_rows.row_files(str(home(name))):
        run_rows.require_ok(rows, lambda r: (r.get('task'), r.get('condition')) in out)
        for r in rows:
            k = (r.get('task'), r.get('condition'))
            if k not in out or 'method' not in r or r['method'] not in FIELDS: continue
            d = out[k].setdefault(r['instance_id'], {})
            if r['method'] in d: raise ValueError(f'duplicate row {k} {r["instance_id"]} {r["method"]}')
            d[r['method']] = float(r['regret'])
    for k, v in out.items():
        if not v: raise ValueError(f'{name}: no rows for {k}')
    return out


def arrays(d, ids):
    """One regret array per arm present in every window."""
    out = dict(ids=np.array(ids))
    for m in FIELDS:
        if all(m in d[i] for i in ids): out[m] = np.array([d[i][m] for i in ids])
        elif any(m in d[i] for i in ids): raise ValueError(f'arm {m} missing in some windows')
    return out


def cond_arrays(name, task, cond):
    """Arrays of one condition (windows sorted by instance_id). A run home is read once for every condition of SPEC in it."""
    key = (name, task, cond)
    if key not in _MEMO:
        wanted = sorted({(t, c) for sp in SPEC.values() for (h, t, c) in sp.values() if h == name} | {(task, cond)})
        for (t, c), d in home_conditions(name, wanted).items():
            _MEMO[(name, t, c)] = arrays(d, sorted(d))
    return _MEMO[key]


def load(source, setting='ref'):
    """{'ids', 'clusters', 'S', 'S_reference', 'systems': {name: losses}, 'none'} for one source and setting."""
    spec = SPEC[(source, setting)]
    arrs = {k: cond_arrays(*v) for k, v in spec.items()}
    ids = arrs['P']['ids']
    for k, a in arrs.items():
        if not np.array_equal(a['ids'], ids): raise ValueError(f'{source}/{setting}/{k}: windows differ from the Poisson nominal condition')
    if 'fixC' in arrs:  # the fixed-last-week rows repeat the reference condition: the shared arms must equal it exactly
        for m in SHARED:
            if not np.array_equal(arrs['fixC'][m], arrs['P'][m]): raise ValueError(f'{source}: fixed-last-week rows differ from the reference rows ({m})')
    systems = {name: arrs[k][m] for name, (k, m) in SYSTEM_METHODS.items() if k in arrs and m in arrs[k]}
    S = float(arrs['P']['none'].mean())
    S_ref = S if setting == 'ref' else float(cond_arrays(*SPEC[(source, 'ref')]['P'])['none'].mean())
    clusters = np.array([i.split(':')[0] for i in ids])
    return add_structure_variants(dict(ids=ids, clusters=clusters, S=S, S_reference=S_ref, systems=systems, none=arrs['P']['none']), source, setting)


def add_m5_fixed_last_week(d):
    """Adds 'fixed last week x C' of M5 CA_1 (run home m5_fixed_last_week) to the reference systems of load('m5')."""
    v = home_conditions('m5_fixed_last_week', [('m5', 'm5_ps1_fixed8')])[('m5', 'm5_ps1_fixed8')]
    if sorted(v) != list(d['ids']): raise ValueError(f'm5_fixed_last_week covers {len(v)} of {len(d["ids"])} windows')
    a = arrays(v, list(d['ids']))
    for m, s in (('evsi', 'N/N'), ('bma_evsi', 'C/C'), ('evsi_design_bma_act', 'N/C'), ('bma_design_evsi_act', 'C/N'), ('fixed_8', 'fixed last week x N')):
        if not np.array_equal(a[m], d['systems'][s]): raise ValueError(f'M5 CA_1 fixed-last-week rows differ from the reference rows ({m})')
    d['systems']['fixed last week x C'] = a['fixed8_bma_act']
    return d


def add_m5_store_fixed_last_week(d, store):
    """Adds 'fixed last week x C' of M5 store TX_1 or WI_1 (run home m5_<store>_fixed_last_week) to the systems of
    load_m5_store(store); the shared arms must equal the rows of m5_<store>."""
    v = home_conditions(f'm5_{store}_fixed_last_week', [('m5', 'm5_ps1_fixed8')])[('m5', 'm5_ps1_fixed8')]
    if sorted(v) != list(d['ids']): raise ValueError(f'm5_{store}_fixed_last_week covers {len(v)} of {len(d["ids"])} windows')
    a = arrays(v, list(d['ids']))
    for m, s in (('evsi', 'N/N'), ('bma_evsi', 'C/C'), ('evsi_design_bma_act', 'N/C'), ('bma_design_evsi_act', 'C/N'), ('fixed_8', 'fixed last week x N')):
        if not np.array_equal(a[m], d['systems'][s]): raise ValueError(f'M5 {store} fixed-last-week rows differ from the reference rows ({m})')
    if not np.array_equal(a['none'], d['none']): raise ValueError(f'M5 {store} fixed-last-week rows differ from the reference rows (none)')
    d['systems']['fixed last week x C'] = a['fixed8_bma_act']
    return d


def load_m5_store(store, setting='ref'):
    """M5 store TX_1 or WI_1 (run home m5_<store>, configs/m5_<store>.json): N/N, N/C, C/N, C/C and fixed last week x N from
    m5_ps1, NB(10) nominal and fixed last week x NB(10) from m5_nb10. setting 'c2' or 'c9': the same systems at the cost
    ratio 2:1 or 9:1 (run home m5_<store>_cost_ratio, conditions m5_c2_ps1 and m5_c2_nbnom, or m5_c9_*)."""
    if setting == 'ref':
        got = home_conditions(f'm5_{store}', [('m5', 'm5_ps1'), ('m5', 'm5_nb10')])
        P, N = got[('m5', 'm5_ps1')], got[('m5', 'm5_nb10')]
    else:
        got = home_conditions(f'm5_{store}_cost_ratio', [('m5', f'm5_{setting}_ps1'), ('m5', f'm5_{setting}_nbnom')])
        P, N = got[('m5', f'm5_{setting}_ps1')], got[('m5', f'm5_{setting}_nbnom')]
    if sorted(P) != sorted(N): raise ValueError('m5_ps1 and m5_nb10 cover different windows')
    ids = sorted(P); a, b = arrays(P, ids), arrays(N, ids)
    systems = {'N/N': a['evsi'], 'N/C': a['evsi_design_bma_act'], 'C/N': a['bma_design_evsi_act'], 'C/C': a['bma_evsi'],
               'fixed last week x N': a['fixed_8'], 'NB(10) nominal': b['evsi'], 'fixed last week x NB(10)': b['fixed_8']}
    ids = np.array(ids)
    return add_structure_variants(dict(ids=ids, clusters=np.array([i.split(':')[0] for i in ids]), S=float(a['none'].mean()), systems=systems,
                                       none=a['none']), f'm5_{store}', setting)
