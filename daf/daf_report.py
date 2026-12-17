"""DAF report: crossed comparison, component variants and the reference measurement rule, read by the rule table.

Library and command line. Input: per-instance realized losses of the four systems of the crossed comparison (N/N, N/C, C/N,
C/C), optional variants from the candidate menu, cluster ids, a positive loss scale S (on the demand sources the
no-measurement loss; on the gas-sensor array 1) and the margin delta as a fraction of S.
Input contract: the caller aligns all loss vectors and the cluster ids by instance ID (position i is the same instance in
every vector), passes only systems that can be evaluated on every instance, and states condition A1 (each decision rule
accepts any candidate measurement) through `accepts_any_measurement`. The generator checks that the four crossed systems
are present, that all vectors have equal length and that every loss is finite; it cannot detect a different instance order. Output: a JSON report with every
contrast (mean and cluster-bootstrap intervals at 95% and 98.75%, in % of S), the readings of the rule table (Table 2 of the
paper; daf/RULE_TABLE.md), the recommended system and the report text. The rule table is implemented only here.

Usage (losses in an .npz file with one array per system, keys as in MENU, plus 'clusters'):
  python daf/daf_report.py npz LOSSES.npz --S 60.43 --out report.json [--level 0.95] [--B 10000] [--seed 20261129]
Recorded demand sources of the paper (per-window rows read from the run homes, see daf/rows_loader.py):
  python daf/daf_report.py demand --runs RUNS --source retail --setting ref --out report.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

SEED = 20261129
B_DEFAULT = 10000
DELTA = 0.02            # margin: 2% of S
LEVELS = (0.95, 0.9875)
CROSSED = ('N/N', 'N/C', 'C/N', 'C/C')

# Candidate menu (RULE_TABLE.md, candidate menu): complexity order, number of models, measurement rule, decision model.
MENU = {
    'fixed last week x N':      dict(order=1, models=1, measurement='fixed (last candidate week)', decision='Poisson nominal'),
    'fixed last week x NB(10)': dict(order=2, models=1, measurement='fixed (last candidate week)', decision='NB(10) nominal'),
    'N/N':                      dict(order=3, models=1, measurement='EVSI (nominal)', decision='Poisson nominal'),
    'NB(10) nominal':           dict(order=4, models=1, measurement='EVSI (NB(10))', decision='NB(10) nominal'),
    'nominal without the trend':         dict(order=5, models=1, measurement='EVSI (nominal without the trend)', decision='nominal without the trend'),
    'nominal without the periodic term': dict(order=6, models=1, measurement='EVSI (nominal without the periodic term)', decision='nominal without the periodic term'),
    'dispersion-only class':    dict(order=7, models=2, measurement='BMA-EVSI', decision='dispersion-only class'),
    'curvature-only class':     dict(order=8, models=3, measurement='BMA-EVSI', decision='curvature-only class'),
    'fixed last week x C':      dict(order=9, models=6, measurement='fixed (last candidate week)', decision='enlarged class'),
    'N/C':                      dict(order=10, models=6, measurement='EVSI (nominal)', decision='enlarged class'),
    'C/N':                      dict(order=11, models=6, measurement='BMA-EVSI', decision='Poisson nominal'),
    'C/C':                      dict(order=12, models=6, measurement='BMA-EVSI', decision='enlarged class'),
}
VARIANTS = ('fixed last week x N', 'fixed last week x NB(10)', 'NB(10) nominal', 'nominal without the trend',
            'nominal without the periodic term', 'dispersion-only class', 'curvature-only class', 'fixed last week x C')
# Reference measurement rule: decision model -> (scored-rule system, fixed-rule system)
REFERENCE_PAIRS = {'N': ('N/N', 'fixed last week x N'), 'NB(10)': ('NB(10) nominal', 'fixed last week x NB(10)'),
                   'C': ('C/C', 'fixed last week x C')}

RECOMMEND_TEXT = {
    ('gain', 'decision model'): 'Validate the decision-rule exchange: the gain enters through the decision model; the measurement effects are not established beyond the margin. The recommended system is chosen from all audited systems.',
    ('gain', 'measurement rule'): 'Validate the measurement-rule exchange: the gain enters through the measurement rule; the decision effects are not established beyond the margin. The recommended system is chosen from all audited systems.',
    ('gain', 'either module alone'): 'Either single exchange establishes the gain beyond the margin; validate the simpler single exchange.',
    ('gain', 'joint replacement'): 'Neither single exchange establishes an effect beyond the margin; validate the combined replacement.',
    ('gain', 'order-dependent'): "One module's effect depends on the other; evaluate both modules together.",
    ('harm', 'decision model'): 'Do not adopt the upgrade. Reject the decision-rule exchange: the harm enters through the decision model; the measurement effects are not established beyond the margin.',
    ('harm', 'measurement rule'): 'Do not adopt the upgrade. Reject the measurement-rule exchange: the harm enters through the measurement rule; the decision effects are not established beyond the margin.',
    ('harm', 'either module alone'): 'Do not adopt the upgrade; either single exchange harms beyond the margin.',
    ('harm', 'joint replacement'): 'Do not adopt the upgrade. Neither single exchange establishes an effect beyond the margin; reject the combined replacement.',
    ('harm', 'order-dependent'): "Do not adopt the upgrade; one module's harm depends on the other.",
    (None, 'offsetting'): 'The total hides opposite module effects; check the component variants.',
    ('equivalent', 'none'): 'The upgrade does not change loss beyond the margin; apply the selection rule.',
    (None, 'none'): 'No detectable total effect; check the crossed effects and the variants before selection.',
}


# ----------------------------------------------------------------------------------------------------------------------
# bootstrap
class ClusterBootstrap:
    """Cluster bootstrap on one fixed resample matrix (B x K multiplicities); means are ratio-of-sums over drawn clusters."""

    def __init__(self, clusters, B=B_DEFAULT, seed=SEED):
        self.cids, self.inv = np.unique(np.asarray(clusters), return_inverse=True)
        self.K, self.B, self.n = len(self.cids), B, len(self.inv)
        idx = np.random.default_rng(seed).integers(self.K, size=(B, self.K))
        self.M = np.zeros((B, self.K))
        for b in range(B):
            self.M[b] = np.bincount(idx[b], minlength=self.K)
        self.den = self.M @ np.bincount(self.inv, minlength=self.K).astype(float)

    def csum(self, v):
        return np.bincount(self.inv, weights=np.asarray(v, float), minlength=self.K)

    def means(self, v):
        return (self.M @ self.csum(v)) / self.den

    def ratio(self, num, den):
        return (self.M @ self.csum(num)) / (self.M @ self.csum(den))


def _q(x, level):
    a = (1 - level) / 2
    return [float(np.quantile(x, a)), float(np.quantile(x, 1 - a))]


def contrast(boot, a, b, S):
    """(mean(a) - mean(b)) / S in % of S with percentile intervals at both levels."""
    d = 100.0 * (np.asarray(a, float) - np.asarray(b, float)) / S
    m = boot.means(d)
    return dict(mean=float(d.mean()), ci95=_q(m, .95), ci98_75=_q(m, .9875), _draws=m)


def ci(e, level):
    return e['ci98_75'] if level == .9875 else e['ci95'] if level == .95 else _q(e['_draws'], level)


# ----------------------------------------------------------------------------------------------------------------------
# rules (RULE_TABLE.md); every threshold in % of S
def total_status(c, d):
    lo, hi = c
    if hi < -d: return 'gain'
    if lo > d: return 'harm'
    if lo >= -d and hi <= d: return 'equivalent'
    if hi < 0: return 'gain within margin'
    if lo > 0: return 'harm within margin'
    return 'not detectable'


def direction(status):
    return 'gain' if status.startswith('gain') else 'harm' if status.startswith('harm') else None


def beyond(c, s, d):
    """M_s(E): interval beyond the margin in direction s."""
    return c[1] < -d if s == 'gain' else c[0] > d


def offsetting(c1, c2, d):
    return (c1[0] > d and c2[1] < -d) or (c2[0] > d and c1[1] < -d)


def module_reading(s, cis, d, flags):
    """Module reading. cis: {name: [L, U]} at the reading level."""
    if s is None:
        return 'offsetting' if (flags['offsetting_decision_first'] or flags['offsetting_measurement_first']) else 'none'
    M = {k: beyond(cis[k], s, d) for k in ('D_N', 'D_C', 'G_N', 'G_C')}
    if M['D_N'] and M['D_C'] and not M['G_N'] and not M['G_C']: return 'decision model'
    if M['G_N'] and M['G_C'] and not M['D_N'] and not M['D_C']: return 'measurement rule'
    if M['D_N'] and M['G_N']: return 'either module alone'
    if not M['D_N'] and not M['G_N']: return 'joint replacement'
    return 'order-dependent'


def vs_class(c, d):
    lo, hi = c
    if hi < -d: return 'better than the class system'
    if lo >= -d and hi <= d: return 'equivalent'
    if hi < d: return 'noninferior'
    if lo > d: return 'worse'
    return 'inconclusive'


def reference_status(c, d):
    lo, hi = c
    if lo > d: return 'measurement rule defect'
    if lo >= -d: return 'reference rule suffices'
    if hi < -d: return 'measurement rule adds value'
    return 'inconclusive'


def applicability(systems, accepts_any_measurement=True):
    """Checks the generator can make: A1 as stated by the caller, the four crossed systems present (A2), equal vector lengths
    and finite losses (A3). Alignment by instance ID is the caller's responsibility (input contract in the module docstring)."""
    reasons = []
    if not accepts_any_measurement: reasons.append('a decision rule does not accept every candidate measurement')
    missing = [k for k in CROSSED if k not in systems]
    if missing: reasons.append(f'outcomes of the measurements chosen by the other rule are not logged (missing {missing})')
    n = {len(np.asarray(v)) for v in systems.values()}
    if len(n) > 1: reasons.append('loss vectors differ in length')
    bad = [k for k, v in systems.items() if not np.all(np.isfinite(np.asarray(v, float)))]
    if bad: reasons.append(f'realized loss not computable for {bad}')
    return dict(identifiable=not reasons, reasons=reasons)


def _strip(e):
    return {k: v for k, v in e.items() if not k.startswith('_')}


# ----------------------------------------------------------------------------------------------------------------------
def audit(systems, clusters, S, *, level=.95, delta=DELTA, B=B_DEFAULT, seed=SEED, boot=None, menu=None,
          accepts_any_measurement=True, S_reference=None, label='', units='loss units', cluster_label='products'):
    """Full DAF report. systems: {name: per-instance realized loss}, aligned by instance ID (see the input contract above);
    names of the four crossed systems are required, others must be in the menu (MENU or `menu`). clusters: per-instance
    cluster id, aligned likewise. S: positive loss scale in the units of the losses. delta: margin as a fraction of S."""
    menu = dict(MENU, **(menu or {}))
    systems = {k: np.asarray(v, float) for k, v in systems.items()}
    unknown = [k for k in systems if k not in menu]
    if unknown: raise ValueError(f'systems not in the candidate menu: {unknown}')
    rep = dict(label=label, n=None, clusters=None, S=float(S), S_reference=None if S_reference is None else float(S_reference),
               units=units, cluster_label=cluster_label, delta_pct_S=100 * delta, reading_level=level,
               bootstrap=dict(resamples=B, seed=seed, cluster=cluster_label),
               applicability=applicability(systems, accepts_any_measurement))
    if not rep['applicability']['identifiable']:
        rep.update(total_status='not identifiable', primary_reading='not identifiable', recommendation_text='Crossed audit not possible: ' + '; '.join(rep['applicability']['reasons']))
        return rep
    n = len(systems['N/N']); rep['n'] = n
    if len(clusters) != n: raise ValueError('clusters and losses differ in length')
    boot = boot or ClusterBootstrap(clusters, B, seed); rep['clusters'] = int(boot.K)
    d = 100 * delta
    L = systems
    C = {'total': contrast(boot, L['C/C'], L['N/N'], S), 'D_N': contrast(boot, L['N/C'], L['N/N'], S),
         'G_C': contrast(boot, L['C/C'], L['N/C'], S), 'G_N': contrast(boot, L['C/N'], L['N/N'], S),
         'D_C': contrast(boot, L['C/C'], L['C/N'], S),
         'I': contrast(boot, (L['C/C'] - L['N/C']) - (L['C/N'] - L['N/N']), np.zeros(n), S)}
    ident = max(abs(C['total']['mean'] - C['D_N']['mean'] - C['G_C']['mean']), abs(C['total']['mean'] - C['G_N']['mean'] - C['D_C']['mean']))
    if ident > 1e-9: raise AssertionError(f'attribution identity violated by {ident}')
    cis = {k: ci(v, level) for k, v in C.items()}
    st = total_status(cis['total'], d); s = direction(st)
    flags = dict(interaction=bool(cis['I'][0] > 0 or cis['I'][1] < 0),
                 offsetting_decision_first=bool(offsetting(cis['D_N'], cis['G_C'], d)),
                 offsetting_measurement_first=bool(offsetting(cis['G_N'], cis['D_C'], d)))
    primary = module_reading(s, cis, d, flags)
    rep.update(mean_loss={k: float(v.mean()) for k, v in L.items()}, mean_loss_over_S={k: float(v.mean() / S) for k, v in L.items()},
               contrasts_pct_S={k: _strip(v) for k, v in C.items()}, identity_max_abs_error=float(ident),
               total_status=st, direction=s, primary_reading=primary, flags=flags)
    # shares, reported only when the total is beyond the margin
    if st in ('gain', 'harm'):
        tot = L['C/C'] - L['N/N']
        rep['shares'] = {k: dict(value=float((L[a] - L['N/N']).sum() / tot.sum()), ci95=_q(boot.ratio(L[a] - L['N/N'], tot), .95))
                         for k, a in (('D_N_over_total', 'N/C'), ('G_N_over_total', 'C/N'))}
    else:
        rep['shares'] = dict(D_N_over_total=None, G_N_over_total=None, reason='total not beyond the margin')
    # variants
    var = {}
    for v in [k for k in systems if k not in CROSSED]:
        a = contrast(boot, L[v], L['N/N'], S); b = contrast(boot, L[v], L['C/C'], S)
        sa, sb = total_status(ci(a, level), d), vs_class(ci(b, level), d)
        fewer = menu[v]['models'] < menu['C/C']['models']
        lab = []
        if sa == 'gain' and st != 'gain': lab.append('hidden component gain')
        if s == 'gain' and fewer:  # only an upgrade gain can be reproduced by a simpler variant
            if sb == 'equivalent': lab.append('equivalent variant')
            elif sb in ('noninferior', 'better than the class system'): lab.append('simpler noninferior variant')
        var[v] = dict(models=menu[v]['models'], minus_nominal=_strip(a), minus_nominal_status=sa, minus_class=_strip(b),
                      minus_class_status=sb, labels=lab)
    rep['variants'] = var
    # reference measurement rule
    ref = {}
    for dm, (scored, fixed) in REFERENCE_PAIRS.items():
        if scored in L and fixed in L:
            e = contrast(boot, L[scored], L[fixed], S)
            ref[dm] = dict(scored=scored, fixed=fixed, scored_minus_fixed=_strip(e), status=reference_status(ci(e, level), d))
    rep['reference_rule'] = ref
    # recommended system: safe set, lowest mean loss in it, then the simplest noninferior safe system
    present = sorted(L, key=lambda k: menu[k]['order'])
    safe = [k for k in present if k == 'N/N' or ci(contrast(boot, L[k], L['N/N'], S), level)[1] < d]
    best = min(safe, key=lambda k: (L[k].mean(), menu[k]['order']))
    rec = None
    for k in safe:
        e = contrast(boot, L[k], L[best], S)
        if k == best or ci(e, level)[1] < d:
            rec = k; rec_e = e; break
    rep['recommended'] = dict(system=rec, models=menu[rec]['models'], safe_set=safe, lowest_mean_loss_safe_system=best,
                              minus_lowest=_strip(rec_e), minus_nominal=_strip(contrast(boot, L[rec], L['N/N'], S)),
                              minus_class=_strip(contrast(boot, L[rec], L['C/C'], S)))
    key = (s, primary) if s else (None, 'offsetting') if primary == 'offsetting' else ('equivalent', 'none') if st == 'equivalent' else (None, 'none')
    text = RECOMMEND_TEXT[key]
    hidden = [k for k, v in var.items() if 'hidden component gain' in v['labels']]
    if hidden: text += ' Hidden component gain: ' + ', '.join(hidden) + '.'
    if rec not in ('C/C', 'N/N') or (rec == 'N/N' and s == 'gain'): text += f' Recommended system: {rec} ({menu[rec]["models"]} model{"s" if menu[rec]["models"] > 1 else ""}).'
    rep['recommendation_text'] = text
    rep['report_text'] = report_text(rep)
    return rep


def _fmt(e, level):
    lo, hi = ci(e, level)
    return f'{e["mean"]:+.1f} [{lo:+.1f}, {hi:+.1f}]'


def report_text(rep):
    """Report text (numbers in % of S at the reading level)."""
    lv = rep['reading_level']; c = rep['contrasts_pct_S']
    lines = [f'{rep["label"]}  (n = {rep["n"]}, {rep["clusters"]} {rep.get("cluster_label", "products")}; % of S, {100 * lv:g}% intervals; margin ±{rep["delta_pct_S"]:g})',
             f'Total effect {_fmt(c["total"], lv)}: {rep["total_status"]}',
             f'Decision-first path: D_N {_fmt(c["D_N"], lv)}, G_C {_fmt(c["G_C"], lv)}',
             f'Measurement-first path: G_N {_fmt(c["G_N"], lv)}, D_C {_fmt(c["D_C"], lv)}',
             f'Reading: {rep["primary_reading"]}' + ''.join(f'; {f.replace("_", " ")}' for f, v in rep['flags'].items() if v)]
    for k, v in rep['variants'].items():
        if k.startswith('fixed'): continue
        lines.append(f'{k} ({v["models"]} model{"s" if v["models"] > 1 else ""}): vs N/N {_fmt(v["minus_nominal"], lv)}, vs C/C {_fmt(v["minus_class"], lv)}'
                     + (f' -> {", ".join(v["labels"])}' if v['labels'] else ''))
    for dm, v in rep['reference_rule'].items():
        lines.append(f'Reference measurement rule under {dm}: scored - fixed {_fmt(v["scored_minus_fixed"], lv)} -> {v["status"]}')
    lines.append('Recommendation: ' + rep['recommendation_text'])
    return '\n'.join(lines)


def to_json(obj):
    def conv(x):
        if isinstance(x, dict): return {k: conv(v) for k, v in x.items() if not str(k).startswith('_')}
        if isinstance(x, (list, tuple)): return [conv(v) for v in x]
        if isinstance(x, (np.floating,)): return float(x)
        if isinstance(x, (np.integer,)): return int(x)
        if isinstance(x, np.bool_): return bool(x)
        return x
    return conv(obj)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='mode', required=True)
    p1 = sub.add_parser('npz'); p1.add_argument('path'); p1.add_argument('--S', type=float, required=True)
    p2 = sub.add_parser('demand'); p2.add_argument('--runs', nargs='+', required=True, help='folders that hold the run homes (README, Rule table and audit)')
    p2.add_argument('--source', required=True); p2.add_argument('--setting', default='ref')
    for p in (p1, p2):
        p.add_argument('--out', required=True); p.add_argument('--level', type=float, default=None)
        p.add_argument('--B', type=int, default=B_DEFAULT); p.add_argument('--seed', type=int, default=SEED); p.add_argument('--label', default='')
    a = ap.parse_args(argv)
    if a.mode == 'npz':
        z = np.load(a.path, allow_pickle=False)
        systems = {k: z[k] for k in z.files if k != 'clusters'}
        rep = audit(systems, z['clusters'], a.S, level=a.level or .95, B=a.B, seed=a.seed, label=a.label or Path(a.path).stem)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import rows_loader
        rows_loader.set_runs(a.runs)
        d = rows_loader.load(a.source, a.setting)
        lv = a.level or rows_loader.reading_level(a.source, a.setting)
        rep = audit(d['systems'], d['clusters'], d['S'], level=lv, B=a.B, seed=a.seed, S_reference=d['S_reference'],
                    label=a.label or rows_loader.label(a.source, a.setting))
    if Path(a.out).exists(): raise SystemExit(f'{a.out} exists')
    Path(a.out).write_text(json.dumps(to_json(rep), indent=1))
    print(rep.get('report_text', rep.get('recommendation_text')))


if __name__ == '__main__':
    main()
