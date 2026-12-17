"""Crossed comparison with the measurement rule 'always the last candidate week' (j = 8, week 14), descriptive.

Rows: configs/fixed_last_week.json (conditions {task}_ps1_fixed8 = Poisson nominal + enlarged class, standard arms plus
fixed8_bma_act); NB(10) nominal rows from the 4:1 reference (crossed_rows_common.REFERENCE). Checks (stop, no output): the new rows
reproduce the reference ps1 rows exactly for none, evsi, fixed_8, bma_evsi, evsi_design_bma_act, bma_design_evsi_act.

Decision model x measurement rule (realized loss / S, S = mean no-measurement loss of the Poisson nominal model, 4:1):
                      own-model EVSI week                   fixed week 14
  nominal decides     NE = evsi                             NF = fixed_8
  class decides       CE = bma_evsi                         CF = fixed8_bma_act
  NB(10) decides      BE = evsi (NB(10) rows)               BF = fixed_8 (NB(10) rows)
  (also: class decides at the nominal EVSI week = evsi_design_bma_act; nominal decides at the class week = bma_design_evsi_act)
Contrasts (95% product-cluster bootstrap, 10,000 resamples, one resample matrix per source, S fixed):
  total = CE - NE;  decision_at_fixed = CF - NF;  share_decision_at_fixed = (CF - NF) / (CE - NE) (ratio of means)
  evsi_value_nominal = NE - NF;  evsi_value_class = CE - CF;  evsi_value_nb10 = BE - BF;  interaction_2x2 = (CE - CF) - (NE - NF)
  nb10_decision_at_fixed = BF - NF;  class_minus_nb10_at_fixed = CF - BF;  fixed_class_minus_evsi_nominal = CF - NE
Reading rules:
  decision effect at the fixed rule: 'carries the class gain' if total is a gain (interval below 0) and share >= 0.5;
  'part of the class gain' if total is a gain and share in (0, 0.5); 'none' otherwise; if total is not a gain the share is
  reported without a reading.
  EVSI selection under a decision model: 'adds' if the interval of (EVSI - fixed) lies below 0, 'costs' if above 0, else
  'no detectable difference'.
Usage: python analysis/fixed_last_week.py RUN/fixed_last_week --cost-ratio RUN/cost_ratio_sensitivity --grocery-cost-ratio RUN/grocery_cost_ratio --out OUT/fixed_last_week.json
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crossed_rows_common as e_common
from crossed_rows_common import restrict, cells, reference, L, Boot, exact_equal, SOURCE_NAME  # noqa: E402

CHECK = ('none', 'evsi', 'fixed_8', 'bma_evsi', 'evsi_design_bma_act', 'bma_design_evsi_act')


def evsi_reading(e):
    lo, hi = e['interval95']; return 'adds' if hi < 0 else 'costs' if lo > 0 else 'no detectable difference'


def analyse_source(task, home):
    new = cells(home, [(task, f'{task}_ps1_fixed8')], new=True)[(task, f'{task}_ps1_fixed8')]
    P, N = restrict(reference(task), new); ids = sorted(P)
    if sorted(new) != ids or sorted(N) != ids: raise SystemExit(f'{task}: windows differ')
    for arm in CHECK:
        exact_equal(L(new, ids, arm), L(P, ids, arm), f'{task} {arm}'); exact_equal(L(new, ids, arm, 'action'), L(P, ids, arm, 'action'), f'{task} {arm} action')
    S = float(L(P, ids, 'none').mean()); b = Boot(ids)
    NE, NF, CE, CF = (L(new, ids, m) for m in ('evsi', 'fixed_8', 'bma_evsi', 'fixed8_bma_act')); BE, BF = L(N, ids, 'evsi'), L(N, ids, 'fixed_8')
    CN, NC = L(new, ids, 'evsi_design_bma_act'), L(new, ids, 'bma_design_evsi_act')
    e = dict(source=SOURCE_NAME[task], n=len(ids), clusters=b.clusters, S=S,
             cells_over_S=dict(NE=NE.mean() / S, NF=NF.mean() / S, CE=CE.mean() / S, CF=CF.mean() / S, BE=BE.mean() / S, BF=BF.mean() / S,
                               class_decides_at_nominal_week=CN.mean() / S, nominal_decides_at_class_week=NC.mean() / S),
             total=b.eff(CE - NE, S), decision_at_fixed=b.eff(CF - NF, S), share_decision_at_fixed=b.ratio(CF - NF, CE - NE),
             evsi_value_nominal=b.eff(NE - NF, S), evsi_value_class=b.eff(CE - CF, S), evsi_value_nb10=b.eff(BE - BF, S),
             interaction_2x2=b.eff((CE - CF) - (NE - NF), S), nb10_decision_at_fixed=b.eff(BF - NF, S), class_minus_nb10_at_fixed=b.eff(CF - BF, S),
             fixed_class_minus_evsi_nominal=b.eff(CF - NE, S), D_N=b.eff(CN - NE, S))
    e['cells_over_S'] = {k: float(v) for k, v in e['cells_over_S'].items()}
    gain = e['total']['interval95'][1] < 0; sh = e['share_decision_at_fixed']['value']
    if not gain: e['reading_decision_at_fixed'] = 'total is not a gain (share reported only)'
    elif sh is None: e['reading_decision_at_fixed'] = 'share undefined (total sums to 0)'
    else: e['reading_decision_at_fixed'] = 'carries the class gain' if sh >= .5 else 'part of the class gain' if sh > 0 else 'none'
    e['reading_evsi'] = {k: evsi_reading(e[f'evsi_value_{k}']) for k in ('nominal', 'class', 'nb10')}
    e['share_evsi_at_week14'] = dict(nominal=float(np.mean(L(new, ids, 'evsi', 'design_index') == 8)), class_system=float(np.mean(L(new, ids, 'bma_evsi', 'design_index') == 8)),
                                     nb10=float(np.mean(L(N, ids, 'evsi', 'design_index') == 8)))
    return e


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('home'); ap.add_argument('--out', required=True); ap.add_argument('--sources', default='retail,stw,grocery')
    ap.add_argument('--smoke', action='store_true', help='analysis test on a smoke run (subset of windows); never a result')
    e_common.add_reference_arguments(ap); a = ap.parse_args(); e_common.SMOKE = a.smoke; e_common.set_reference(a.cost_ratio, a.grocery_cost_ratio)
    json.dump(dict(experiment='fixed last week', cells=[analyse_source(s, a.home) for s in a.sources.split(',')]), open(a.out, 'w' if a.smoke else 'x'), indent=1)
