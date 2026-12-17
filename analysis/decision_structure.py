"""Second decision structure, single-period order with initial stock and fixed order cost (descriptive).

Four decision structures: initial-stock rule in {mean: round_mean_d0 = mean of the two
initial weeks, half: round_half_mean_d0 = half of it; both rounded half up} x fixed order cost K in {0.1 S, 0.3 S} (S = 4:1
newsvendor scale of the source, stored main analyses). Rows: configs/order_cost_mean.json and configs/order_cost_half.json
(one run home each); conditions {task}_oc_{mean|half}_k{10,30}_ps1 (Poisson nominal + enlarged class + crossed arms) and
{task}_oc_{mean|half}_k{10,30}_nbnom (NB(10) nominal). Loss of order q in 0..200: K*1[q>0] + 1*(x0+q-D)^+ + 4*(D-x0-q)^+; this
loss enters the believed loss matrix of every model and the realized loss.

Realized loss is recomputed from the row fields (action, initial_stock, target) as K*1[a>0] + (x0+a-D)^+ + 4(D-x0-a)^+;
loss - regret must be constant per window across arms and between ps1 and nbnom (checks K and the loss formula).
Per source and structure, in units of S_oc = mean realized no-measurement LOSS of the Poisson nominal model under that
structure (as the cost-ratio study uses the scale of each ratio); S_oc, K/S_oc and total and nb in units of the newsvendor S
are recorded:
  total, D_N, G_N, G_C, D_C, interaction, reading (Table 5b rule)
  nb = NB(10) nominal - Poisson nominal;  class_minus_nb = class - NB(10) nominal;  nb_no_measurement
  share of windows with no order (q = 0) per system and under full information; mean order; mean and worst-decile loss
  newsvendor_reference: the same effects on the same windows from the 4:1 newsvendor rows (crossed_rows_common.REFERENCE)
95% product-cluster bootstrap (10,000 resamples, one resample matrix per source, S fixed).
Checks (stop, no output): the eight conditions cover identical windows, equal to the reference windows (subset only with
--smoke); condition names of all ps1 and nbnom rows; K = fraction x S_source and equal for ps1/nbnom; initial stock of every
row equals both real.initial_stock and an independent recomputation from rec['weeks'][0] and [5]; loss - regret constant.
Agreement rules:
  per structure vs the newsvendor: the reading agrees when identical (Gain/Harm and module); the sign of nb and of
  class_minus_nb agrees when both 95% intervals exclude 0 on the same side or both include 0;
  across the four structures (per source): 'all four agree' for the reading / nb sign / class_minus_nb sign when the four
  values are identical; otherwise the differing structures are listed.
Usage: python analysis/decision_structure.py --mean RUN/order_cost_mean --half RUN/order_cost_half --cost-ratio RUN/cost_ratio_sensitivity --grocery-cost-ratio RUN/grocery_cost_ratio --out OUT/order_cost.json
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossed_rows_common as e_common
from crossed_rows_common import restrict, cells, reference, L, Boot, crossed, SOURCE_NAME, worst_decile  # noqa: E402
from acquisition_study import real  # noqa: E402

KS = (10, 30)
RULES = {'mean': 'round_mean_d0', 'half': 'round_half_mean_d0'}


def side(e):
    lo, hi = e['interval95']; return -1 if hi < 0 else 1 if lo > 0 else 0


ARMS = ('none', 'evsi', 'evsi_design_bma_act', 'bma_design_evsi_act', 'bma_evsi', 'full_information')


def effects(P, N, ids, S, b, f='regret'):
    e = crossed(L(P, ids, 'evsi', f), L(P, ids, 'evsi_design_bma_act', f), L(P, ids, 'bma_design_evsi_act', f), L(P, ids, 'bma_evsi', f), S, b)
    nb = L(N, ids, 'evsi', f)
    e.update(nb=b.eff(nb - L(P, ids, 'evsi', f), S), class_minus_nb=b.eff(L(P, ids, 'bma_evsi', f) - nb, S), nb_no_measurement=b.eff(L(N, ids, 'none', f) - L(P, ids, 'none', f), S))
    return e


def independent_x0(rec, rule):
    """Initial stock recomputed from the raw weekly record (weeks 0 and 5), independently of real.initial_stock."""
    w0, w5 = rec['weeks'][0], rec['weeks'][5]
    if [w0, w5] != list(rec['d0']): raise SystemExit(f"{rec['instance_id']}: d0 is not weeks 0 and 5")
    return int(np.floor((w0 + w5) / 2 + .5)) if rule == 'round_mean_d0' else int(np.floor((w0 + w5) / 4 + .5))


def add_realized_loss(c, ids, K, x0s):
    """Realized loss K*1[a>0] + (x0+a-D)^+ + 4(D-x0-a)^+ from the row fields (action, initial_stock, target), stored as 'loss';
    loss - regret must be the same for every analysed arm of a window (= the hindsight-best loss of the window)."""
    offs = {}
    for i in ids:
        for m in ARMS:
            r = c[i][m]; a, x0, D = r['action'], r['initial_stock'], r['target']
            if x0 != x0s[i]: raise SystemExit(f'{i} {m}: initial stock {x0} != independent value {x0s[i]}')
            r['loss'] = float(K * (a > 0) + max(x0 + a - D, 0) + 4 * max(D - x0 - a, 0))
            off = r['loss'] - r['regret']; offs.setdefault(i, off)
            if abs(off - offs[i]) > 1e-9: raise SystemExit(f'{i} {m}: loss - regret not constant across arms (K or loss formula mismatch)')
    return offs


def analyse_source(task, homes):
    recs = {r['instance_id']: r for r in real.load(task)['instances']}
    new = {}
    for tag in RULES:
        new.update(cells(homes[tag], [(task, f'{task}_oc_{tag}_k{k}_{kind}') for k in KS for kind in ('ps1', 'nbnom')], new=True))
    Pref, Nref = restrict(reference(task), new[(task, f'{task}_oc_mean_k{KS[0]}_ps1')]); out = dict(source=SOURCE_NAME[task], by_structure={})
    id_sets = {name: sorted(c) for name, c in new.items()}
    if len({tuple(v) for v in id_sets.values()}) != 1: raise SystemExit(f'{task}: the eight conditions cover different windows')
    if not e_common.SMOKE and set(next(iter(id_sets.values()))) != set(Pref): raise SystemExit(f'{task}: decision-structure windows differ from the reference windows')
    for tag, k in [(t, k) for t in RULES for k in KS]:
        P, N = new[(task, f'{task}_oc_{tag}_k{k}_ps1')], new[(task, f'{task}_oc_{tag}_k{k}_nbnom')]; ids = sorted(P)
        if sorted(N) != ids: raise SystemExit(f'{task} K{k}: ps1 and nbnom cover different windows')
        if not set(ids) <= set(Pref): raise SystemExit(f'{task} K{k}: windows outside the reference')
        cfg = {c['name']: c for c in json.load(open(os.path.join(e_common.PKG, 'configs', f'order_cost_{tag}.json')))['conditions'][task]}
        rule = cfg[f'{task}_oc_{tag}_k{k}_ps1']['initial_stock_rule']
        if rule != RULES[tag] or cfg[f'{task}_oc_{tag}_k{k}_nbnom']['initial_stock_rule'] != rule: raise SystemExit(f'{task} {tag}: unexpected initial-stock rule')
        for c, kind in ((P, 'ps1'), (N, 'nbnom')):
            if any(r.get('condition') != f'{task}_oc_{tag}_k{k}_{kind}' for i in ids for r in c[i].values()): raise SystemExit(f'{task} {tag} K{k} {kind}: condition mismatch')
            cc = cfg[f'{task}_oc_{tag}_k{k}_{kind}']
            if abs(cc['fixed_order_cost'] - k / 100 * cc['S_source']) > 1e-9 or cc['fixed_order_cost_fraction_of_S'] != k / 100: raise SystemExit(f'{task} {tag} K{k} {kind}: K mismatch')
        Kval = float(cfg[f'{task}_oc_{tag}_k{k}_ps1']['fixed_order_cost'])
        if cfg[f'{task}_oc_{tag}_k{k}_nbnom']['fixed_order_cost'] != Kval: raise SystemExit('K differs between ps1 and nbnom')
        x0s = {i: independent_x0(recs[i], rule) for i in ids}
        for c in (P, N):
            for i in ids:
                if real.initial_stock(recs[i], rule) != x0s[i] or any(r.get('initial_stock') != x0s[i] for r in c[i].values()): raise SystemExit(f'{task} {i}: initial stock not the fixed rule')
        offP = add_realized_loss(P, ids, Kval, x0s); offN = add_realized_loss(N, ids, Kval, x0s)
        if any(abs(offP[i] - offN[i]) > 1e-9 for i in ids): raise SystemExit(f'{task} {tag} K{k}: hindsight-best loss differs between ps1 and nbnom')
        b = Boot(ids); S_oc = float(L(P, ids, 'none', 'loss').mean()); S_nv = float(L(Pref, sorted(Pref), 'none').mean())
        if S_oc <= 0:
            if not e_common.SMOKE: raise SystemExit(f'{task} K{k}: S_oc = 0')
            S_oc = S_nv  # smoke only (a handful of windows)
        e = effects(P, N, ids, S_oc, b, 'loss')
        systems = dict(none=L(P, ids, 'none', 'loss'), nominal=L(P, ids, 'evsi', 'loss'), class_system=L(P, ids, 'bma_evsi', 'loss'), nb10_nominal=L(N, ids, 'evsi', 'loss'),
                       full_information=L(P, ids, 'full_information', 'loss'))
        orders = dict(none=L(P, ids, 'none', 'action'), nominal=L(P, ids, 'evsi', 'action'), class_system=L(P, ids, 'bma_evsi', 'action'),
                      nb10_nominal=L(N, ids, 'evsi', 'action'), full_information=L(P, ids, 'full_information', 'action'))
        ref = effects(Pref, Nref, ids, float(L(Pref, ids, 'none').mean()), b)
        r = dict(n=len(ids), clusters=b.clusters, subsample=len(ids) < len(Pref), K=Kval, K_over_S_newsvendor=Kval / S_nv, S_oc=S_oc, K_over_S_oc=Kval / S_oc,
                 S_newsvendor_same_windows=float(L(Pref, ids, 'none').mean()), effects=e,
                 effects_in_newsvendor_S={q: b.eff(d, S_nv) for q, d in (('total', L(P, ids, 'bma_evsi', 'loss') - L(P, ids, 'evsi', 'loss')), ('nb', L(N, ids, 'evsi', 'loss') - L(P, ids, 'evsi', 'loss')))},
                 newsvendor_reference=ref,
                 agreement=dict(reading=e['reading'] == ref['reading'], nb_sign=side(e['nb']) == side(ref['nb']), class_minus_nb_sign=side(e['class_minus_nb']) == side(ref['class_minus_nb'])),
                 no_order_share={q: float(np.mean(v == 0)) for q, v in orders.items()}, mean_order={q: float(v.mean()) for q, v in orders.items()},
                 mean_loss_over_S_oc={q: float(v.mean() / S_oc) for q, v in systems.items()}, worst_decile_over_S_oc={q: worst_decile(v) / S_oc for q, v in systems.items()},
                 initial_stock_rule=rule, mean_initial_stock=float(np.mean([real.initial_stock(recs[i], rule) for i in ids])))
        out['by_structure'][f'{tag}|{k / 100:.1f}S'] = r
    st = out['by_structure']
    def across(f):
        vals = {name: f(r) for name, r in st.items()}; first = next(iter(vals.values()))
        return dict(values=vals, all_four_agree=all(v == first for v in vals.values()))
    out['across_structures'] = dict(reading=across(lambda r: r['effects']['reading']), nb_sign=across(lambda r: side(r['effects']['nb'])),
                                    class_minus_nb_sign=across(lambda r: side(r['effects']['class_minus_nb'])),
                                    newsvendor_reading=next(iter(st.values()))['newsvendor_reference']['reading'])
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--mean', required=True, help='run home of configs/order_cost_mean.json')
    ap.add_argument('--half', required=True, help='run home of configs/order_cost_half.json'); ap.add_argument('--out', required=True); ap.add_argument('--sources', default='retail,stw,grocery')
    ap.add_argument('--smoke', action='store_true', help='analysis test on a smoke run (subset of windows); never a result')
    e_common.add_reference_arguments(ap); a = ap.parse_args(); e_common.SMOKE = a.smoke; e_common.set_reference(a.cost_ratio, a.grocery_cost_ratio)
    json.dump(dict(experiment='initial stock and fixed order cost', cells=[analyse_source(s, dict(mean=a.mean, half=a.half)) for s in a.sources.split(',')]), open(a.out, 'w' if a.smoke else 'x'), indent=1)
