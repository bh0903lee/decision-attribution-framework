"""Check the printed values of the demand-source tables and of the grocery and distribution-free analyses against results/.

Usage: python scripts/verify_three_source_values.py [--results results]

The printed values below are transcribed from the paper (rounded as printed). Each is compared with the value stored in
results/, formatted with the same number of decimals:
(1) Table S32 of the Supplementary Material (total effect and its decomposition; gift retail, weekly sales, turbofan):
    crossed_arms.json, dispersion_analysis.json.
(2) Table S35 of the Supplementary Material (component variants on gift retail and weekly sales): crossed_arms.json, component_analysis.json,
    dispersion_analysis.json, public_data.json.
(3) Table S24 of the Supplementary Material (observation likelihood of the nominal model: fixed NB sizes and the dispersion rule; gift retail and weekly
    sales): dispersion_analysis.json, estimated_dispersion.json.
(4) Table S20 (grocery: mean realized loss of the systems) and Table S21 (grocery: total, decision and measurement
    effects, component controls, NB sizes and dispersion rule): grocery_dispersion.json.
(5) Table S27 (distribution-free order by the number of weeks it is given; three demand sources):
    quantile_information_curve.json.
(6) Table S28 (orders from all fifteen pre-target weeks; three demand sources): full_record_orders.json.
(7) The statements of Part C of the Supplementary Material on the grocery source, the distribution-free order and the
    nominal models given the full record, and the statements of Section 9.1 of the main text on the distribution-free
    order (gift retail and weekly sales): grocery.json, grocery_dispersion.json, quantile_information_curve.json,
    full_record_orders.json.
(8) Table S22 and Section C.2 (crossed comparison and NB(10) nominal system at cost ratios 2:1, 4:1 and 9:1; gift retail
    and weekly sales), which the row 'Cost ratio' of Table S42 of the Supplementary Material summarises: cost_ratio_sensitivity.json.
It also checks that the values stored in two result files agree (S, the effect means and the readings of the grocery
source; the reference systems of Table S27 against the per-source result files).

The gift retail, weekly sales and turbofan values are recomputed from per-instance data by the scripts named in the
README; the grocery values are checked against the stored aggregates only, because the per-window rows of the grocery
source are not part of the package (README, "Grocery source"). Exit status 1 if any value differs. Needs only the
standard library; under a second.
"""
import argparse
import json
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
SRC = ('retail', 'weekly')  # column order of the main-text tables: gift retail, weekly sales

# ------------------------------------------------------------------------------------------------ printed values
# Table S32: rows total, D_N, D_C, G_N, G_C; columns gift retail, weekly sales, turbofan (percent of S, 98.75% interval)
TABLE6 = {
    'total': ['-8.2 [-11.4, -5.2]', '+21.3 [+16.6, +26.0]', '-20 [-43, +2]'],
    'D1': ['-5.0 [-7.1, -2.9]', '+28.2 [+23.5, +32.9]', '-20 [-43, +2]'],      # D_N
    'D2': ['-8.6 [-10.7, -6.4]', '+22.6 [+18.6, +26.7]', '-20 [-43, +2]'],     # D_C
    'G2': ['+0.4 [-2.2, +3.0]', '-1.3 [-3.8, +1.2]', '0'],                     # G_N
    'G1': ['-3.2 [-5.7, -0.7]', '-6.9 [-8.9, -4.8]', '0'],                     # G_C
}
TABLE6_LOSS = {'NN': ['49.39', '7.64'], 'NC': ['46.36', '10.46'], 'CN': ['49.61', '7.51'], 'CC': ['44.42', '9.78']}
TABLE6_S = ['60.43', '10.01', '0.77']
# Table S35: effect [interval] for gift retail, weekly sales
TABLE7 = {
    'total': ['-8.2 [-11.4, -5.2]', '+21.3 [+16.6, +26.0]'],
    'A1': ['-8.6 [-11.7, -5.6]', '+1.2 [-3.8, +6.0]'],
    'A2': ['+0.3 [-1.1, +1.9]', '+20.1 [+16.4, +24.2]'],
    'T_disp': ['-6.9 [-9.3, -4.6]', '-3.1 [-6.0, -0.5]'],
    'T_curv': ['-1.5 [-3.0, +0.0]', '+17.5 [+12.4, +22.5]'],
    'nominal_minus_none': ['-18.3 [-22.0, -14.5]', '-23.7 [-28.8, -18.6]'],
}
# Table S24: gift retail (effect, mean, median, worst decile), weekly sales (effect, mean)
TABLE9 = {
    'Poisson': ['', '49.4', '17', '255', '', '7.64'],
    '2': ['-5.6 [-8.4, -2.9]', '46.0', '23', '212', '+16.6 [+12.2, +21.1]', '9.31'],
    '5': ['-8.3 [-11.4, -5.3]', '44.4', '20', '217', '+6.5 [+2.4, +10.5]', '8.29'],
    '10': ['-8.6 [-10.9, -6.2]', '44.2', '19', '224', '+1.2 [-2.7, +5.0]', '7.76'],
    '20': ['-4.8 [-6.1, -3.5]', '46.5', '17', '241', '-3.1 [-5.8, -0.5]', '7.33'],
    '50': ['-2.3 [-2.8, -1.7]', '48.0', '17', '249', '-2.6 [-3.9, -1.3]', '7.38'],
    'rule': ['-6.4 [-9.7, -3.1]', '45.5', '', '', '-0.4 [-2.5, +1.6]', '7.60'],
}
# Table S21 (grocery): contrast -> effect [interval]; 98.75% intervals except the NB sizes (95%)
TABLE_S27 = {
    'total': '-13.7 [-21.9, -6.4]', 'D1': '+4.1 [-0.6, +8.7]', 'D2': '-1.3 [-5.2, +2.4]',
    'G2': '-12.3 [-18.2, -7.4]', 'G1': '-17.7 [-23.6, -12.7]',
    'A1': '-18.2 [-24.6, -12.4]', 'A2': '+4.6 [-0.4, +9.1]', 'T_disp': '-13.2 [-17.9, -9.1]',
    'T_curv': '+1.9 [-2.3, +6.0]', 'nominal_minus_none': '-8.9 [-15.1, -2.9]',
    'NB(2)': '-13.8 [-19.7, -8.5]', 'NB(5)': '-18.5 [-24.4, -13.2]', 'NB(10)': '-18.2 [-23.2, -13.8]',
    'NB(20)': '-8.9 [-11.4, -6.7]', 'NB(50)': '-4.4 [-5.7, -3.3]', 'rule': '-12.9 [-18.6, -7.8]',
}
# Table S20: system -> (mean loss, % of S [95% interval], median, worst-decile loss)
TABLE_S26 = {
    'none': ['30.54', '100.0 [86.6, 114.3]', '12', '163.8'],
    'poisson_evsi': ['27.82', '91.1 [77.2, 106.5]', '11', '156.4'],
    'fixed_t09_poisson': ['23.10', '75.6 [64.4, 88.0]', '9', '129.8'],
    'nb10_evsi': ['22.25', '72.8 [61.3, 85.8]', '11', '120.3'],
    'window_estimator_evsi': ['23.87', '78.2 [67.1, 90.5]', '12', '124.0'],
    'bma_evsi': ['23.65', '77.4 [67.1, 88.7]', '13', '115.6'],
    'E_B': ['29.06', '95.2 [82.5, 109.0]', '15', '141.5'],
    'B_E': ['24.06', '78.8 [67.3, 91.5]', '10', '136.9'],
}
# Table S27: n -> n most recent weeks (gift retail, grocery, weekly sales), first n weeks (gift retail, grocery, weekly sales)
TABLE_S28 = {
    1: ['86.7', '84.6', '101.7', '--', '--', '--'], 2: ['75.0', '72.6', '75.1', '88.6', '90.9', '88.0'], 3: ['71.0', '71.6', '67.3', '87.4', '90.0', '79.7'],
    4: ['72.2', '76.2', '64.8', '87.4', '92.6', '76.8'], 5: ['64.7', '83.4', '70.1', '80.8', '86.7', '78.6'], 6: ['63.8', '82.2', '64.7', '77.9', '85.2', '74.5'],
    7: ['63.8', '79.9', '63.5', '76.2', '81.3', '71.8'], 8: ['63.7', '76.7', '63.1', '75.4', '79.8', '69.8'], 9: ['64.1', '78.2', '63.1', '74.6', '77.1', '68.3'],
    10: ['63.8', '72.4', '63.9', '72.4', '75.4', '69.2'], 11: ['63.1', '72.3', '62.3', '70.5', '77.1', '66.9'], 12: ['63.4', '73.0', '62.0', '69.3', '78.3', '66.0'],
    13: ['63.7', '74.7', '62.3', '67.8', '77.5', '65.0'], 14: ['64.2', '74.5', '63.2', '66.5', '76.7', '64.3'], 15: ['64.4', '74.0', '63.8', '64.4', '74.0', '63.8'],
}
TABLE_S28_SYSTEMS = {'poisson_evsi': ['81.7', '91.1', '76.3'], 'nb10_evsi': ['73.2', '72.8', '77.6'], 'window_estimator_evsi': ['75.4', '78.2', '75.9'],
                     'bma_evsi': ['73.5', '77.4', '97.7']}
# Table S28: belief -> (% of S, minus distribution-free order [95% interval]) for gift retail, grocery, weekly sales
TABLE_S29 = {
    'poisson': ['68.5', '+4.1 [+2.1, +6.1]', '74.1', '+0.1 [-2.0, +2.1]', '61.3', '-2.6 [-5.3, +0.2]'],
    'nb2': ['63.3', '-1.1 [-2.4, +0.2]', '71.3', '-2.8 [-5.1, -0.6]', '67.2', '+3.3 [+0.0, +6.6]'],
    'nb5': ['65.4', '+0.9 [-0.7, +2.5]', '70.6', '-3.4 [-5.4, -1.5]', '60.8', '-3.1 [-6.0, -0.3]'],
    'nb10': ['66.7', '+2.3 [+0.5, +4.0]', '71.4', '-2.6 [-4.5, -0.8]', '59.9', '-3.9 [-6.7, -1.2]'],
    'nb20': ['67.6', '+3.2 [+1.3, +5.0]', '72.3', '-1.8 [-3.7, +0.1]', '60.2', '-3.6 [-6.4, -0.9]'],
    'nb50': ['68.2', '+3.8 [+1.8, +5.7]', '73.0', '-1.0 [-3.0, +0.9]', '60.7', '-3.1 [-5.9, -0.4]'],
}
TABLE_S29_ORDER = ['64.4', '74.0', '63.8']  # distribution-free order, weeks 0-14


# Table S22: S; windows in which the class system is better / worse (%); total, D_N, G_C, G_N, D_C, NB(10) nominal minus
# Poisson nominal system, class system minus NB(10) nominal system (percent of S at that ratio, 95% interval)
TABLE_S30 = {
    ('gift_retail', '2:1'): ('42.69', '42 / 53', ('-4.7 [-6.9, -2.5]', '+0.2 [-0.9, +1.4]', '-5.0 [-6.8, -3.1]', '+0.6 [-1.5, +2.6]', '-5.3 [-6.7, -3.9]', '-7.3 [-9.4, -5.1]', '+2.6 [+1.4, +3.7]')),
    ('gift_retail', '4:1'): ('60.43', '40 / 57', ('-8.2 [-10.7, -5.8]', '-5.0 [-6.7, -3.4]', '-3.2 [-5.2, -1.2]', '+0.4 [-1.7, +2.5]', '-8.6 [-10.3, -6.9]', '-8.6 [-11.0, -6.2]', '+0.3 [-0.8, +1.5]')),
    ('gift_retail', '9:1'): ('95.96', '38 / 60', ('-16.9 [-20.2, -13.6]', '-15.8 [-18.4, -13.3]', '-1.1 [-3.5, +1.3]', '-1.4 [-4.1, +1.3]', '-15.5 [-17.8, -13.3]', '-13.6 [-16.8, -10.4]', '-3.3 [-4.6, -2.0]')),
    ('weekly_sales', '2:1'): ('7.14', '27 / 62', ('+14.5 [+10.3, +19.0]', '+22.3 [+18.0, +26.8]', '-7.8 [-10.5, -5.2]', '-2.6 [-5.2, -0.0]', '+17.2 [+13.1, +21.3]', '-3.7 [-7.5, -0.0]', '+18.2 [+14.8, +21.8]')),
    ('weekly_sales', '4:1'): ('10.01', '19 / 74', ('+21.3 [+16.6, +25.9]', '+28.2 [+23.4, +33.0]', '-6.9 [-8.9, -4.8]', '-1.3 [-4.0, +1.2]', '+22.6 [+18.5, +26.8]', '+1.2 [-2.7, +5.0]', '+20.1 [+17.2, +23.2]')),
    ('weekly_sales', '9:1'): ('13.87', '12 / 85', ('+29.2 [+24.2, +34.0]', '+35.5 [+30.1, +40.5]', '-6.3 [-8.0, -4.6]', '-0.3 [-3.0, +2.1]', '+29.5 [+25.2, +33.8]', '+9.3 [+5.2, +13.5]', '+19.8 [+17.6, +22.3]')),
}

# ------------------------------------------------------------------------------------------------ formatting
def sp(x, d=1):
    """Proportion of S as a signed percentage with d decimals (a rounded zero is printed as +0.0)."""
    t = f'{100 * x:+.{d}f}'
    return t.replace('-', '+') if float(t) == 0 else t


def pc(x, d=1):
    return f'{100 * x:.{d}f}'


def eff(e, key='interval', d=1):
    """'mean [lower, upper]' in percent."""
    return f'{sp(e["mean"], d)} [{sp(e[key][0], d)}, {sp(e[key][1], d)}]'


def collect(J):
    """The quantities of the three demand sources (and the turbofan decomposition) from the result files; effects are proportions of S."""
    CA = {r['condition']: r for r in J('crossed_arms.json')['real']}
    CO, DI, ES = J('component_analysis.json'), J('dispersion_analysis.json'), J('estimated_dispersion.json')
    PD = {r['condition']: r for r in J('public_data.json')['real']}
    G = J('grocery_dispersion.json')
    r, t, w = CA['retail_ps1'], CA['turbofan_pc0'], DI['stw']
    g = lambda e, key='interval98_75': dict(mean=e['mean'], interval=e[key])
    gc, ga = G['crossed_effects'], G['d_arms']['summary']
    stat = lambda a: dict(mean=a['mean'], median=a['median'], cvar=a['worst_decile_mean'])
    X = {}
    X['retail'] = dict(
        S=r['S'], cross={k: r[k] for k in ('total', 'D1', 'G1', 'G2', 'D2')},
        cells=dict(NN=r['mean_regret']['evsi'], NC=r['mean_regret']['evsi_design_bma_act'], CN=r['mean_regret']['bma_design_evsi_act'], CC=r['mean_regret']['bma_evsi']),
        nominal_minus_none=dict(mean=PD['retail_ps1']['evsi_minus_none']['mean'], interval=PD['retail_ps1']['evsi_minus_none']['bonferroni_98_75']),
        total=r['total'], A1=CO['primary']['A1_dispersed_nominal'], A2=CO['primary']['H9_A2_class_beyond_dispersed_nominal'],
        T_disp=CO['primary']['H11_T_dispersion_only_class'], T_curv=CO['primary']['H10_T_curvature_only_class'],
        sizes={k: dict(A1=(DI['retail']['H14a_A1_size5'] if k == '5' else DI['retail']['H14b_A1_size20'] if k == '20' else DI['retail']['A1_by_size'][k]),
                       loss=DI['retail']['evsi_loss_by_size'][k]) for k in ('2', '5', '10', '20', '50')},
        poisson_loss=DI['retail']['evsi_poisson'], rule=dict(A1=ES['retail']['H20'], loss=ES['retail']['estimators']['W']['loss']))
    X['grocery'] = dict(
        S=G['S'], cross={k: g(gc[k]) for k in ('total', 'D1', 'G1', 'G2', 'D2')},
        cells=dict(NN=ga['poisson_evsi']['mean'], NC=ga['E_B']['mean'], CN=ga['B_E']['mean'], CC=ga['bma_evsi']['mean']),
        nominal_minus_none=g(G['d_arms']['evsi_minus_none']), total=g(gc['total']), A1=g(gc['A1']), A2=g(gc['A2']),
        T_disp=g(G['b_component_classes']['dispersion_only']['T_disp']), T_curv=g(G['b_component_classes']['curvature_only']['T_curv']),
        sizes={k: dict(A1=g(G['a_nb_nominal'][k]['A1_evsi_minus_poisson_evsi'], 'interval95'), loss=stat(G['a_nb_nominal'][k]['evsi'])) for k in ('2', '5', '10', '20', '50')},
        poisson_loss=stat(ga['poisson_evsi']),
        rule=dict(A1=g(G['c_estimated_dispersion']['window_W']['A1_evsi_minus_poisson_evsi']), loss=dict(mean=G['c_estimated_dispersion']['window_W']['evsi']['mean'])))
    X['weekly'] = dict(
        S=w['S'], cross={k: w['cross'][k] for k in ('total', 'D1', 'G1', 'G2', 'D2')},
        cells=dict(NN=w['loss']['evsi']['mean'], NC=w['loss']['evsi_design_bma_act']['mean'], CN=w['loss']['bma_design_evsi_act']['mean'], CC=w['loss']['bma_evsi']['mean']),
        nominal_minus_none=w['evsi_minus_none'], total=w['cross']['total'], A1=w['H16_A1_dispersed_nominal'], A2=w['H17_A2_class_beyond_dispersed_nominal'],
        T_disp=w['H18_T_dispersion_only_class'], T_curv=w['H19_T_curvature_only_class'],
        sizes={k: dict(A1=w['A1_by_size'][k], loss=w['conditions']['stw_nb' + k]['loss']['evsi']) for k in ('2', '5', '10', '20', '50')},
        poisson_loss=w['loss']['evsi'], rule=dict(A1=ES['stw']['H21'], loss=ES['stw']['estimators']['W']['loss']))
    X['turbofan'] = dict(S=t['S'], cross={k: t[k] for k in ('total', 'D1', 'G1', 'G2', 'D2')})
    return X


def mean_loss(l):
    return l['mean'] if 'mean' in l else l['evsi']['mean']


def tables_6_7_9(X):
    out = []
    for k, printed in TABLE6.items():
        for s, want in zip(SRC + ('turbofan',), printed):
            e = X[s]['cross'][k]
            got = '0' if e['mean'] == 0 and list(e['interval']) == [0, 0] else eff(e, d=0 if s == 'turbofan' else 1)
            out.append((f'Table S32 {k}, {s}', got, want))
    for c, printed in TABLE6_LOSS.items():
        for s, want in zip(SRC, printed): out.append((f'Table S32 mean loss {c}, {s}', f'{X[s]["cells"][c]:.2f}', want))
    for s, want in zip(SRC + ('turbofan',), TABLE6_S): out.append((f'Table S32 S, {s}', f'{X[s]["S"]:.2f}', want))
    for s in SRC + ('grocery',):  # attribution identity behind Tables S21 and S32
        c = X[s]['cross']; ok = abs(c['D1']['mean'] + c['G1']['mean'] - c['total']['mean']) < 1e-9 and abs(c['G2']['mean'] + c['D2']['mean'] - c['total']['mean']) < 1e-9
        out.append((f'Identity D1 + G1 = total = G2 + D2, {s}', str(ok), 'True'))
    for k, printed in TABLE7.items():
        for s, want in zip(SRC, printed):
            out.append((f'Table S35 {k}, {s}', eff(X[s][k]), want))
    for k, printed in TABLE9.items():
        r, w = X['retail'], X['weekly']
        if k == 'Poisson':
            got = ['', f'{r["poisson_loss"]["mean"]:.1f}', f'{r["poisson_loss"]["median"]:.0f}', f'{r["poisson_loss"]["cvar"]:.0f}', '', f'{w["poisson_loss"]["mean"]:.2f}']
        elif k == 'rule':
            got = [eff(r['rule']['A1']), f'{mean_loss(r["rule"]["loss"]):.1f}', '', '', eff(w['rule']['A1']), f'{mean_loss(w["rule"]["loss"]):.2f}']
        else:
            a, c = r['sizes'][k], w['sizes'][k]
            got = [eff(a['A1']), f'{a["loss"]["mean"]:.1f}', f'{a["loss"]["median"]:.0f}', f'{a["loss"]["cvar"]:.0f}', eff(c['A1']), f'{c["loss"]["mean"]:.2f}']
        cols = ('gift retail effect', 'gift retail mean', 'gift retail median', 'gift retail worst decile', 'weekly sales effect', 'weekly sales mean')
        for name, x, want in zip(cols, got, printed):
            if want or x: out.append((f'Table S24 {"NB(" + k + ")" if k.isdigit() else "dispersion rule" if k == "rule" else k}, {name}', x, want))
    g = X['grocery']  # Table S21
    for k, want in TABLE_S27.items():
        e = g['cross'][k] if k in g['cross'] else g['sizes'][k[3:-1]]['A1'] if k.startswith('NB(') else g['rule']['A1'] if k == 'rule' else g[k]
        name = 'dispersion rule' if k == 'rule' else k
        out.append((f'Table S21 {name}, grocery', eff(e), want))
    return out


def supplement_tables(G, B, F):
    out = []
    for k, printed in TABLE_S26.items():
        a = G['d_arms']['summary'][k]
        got = [f'{a["mean"]:.2f}', f'{pc(a["mean_over_S"])} [{pc(a["mean_over_S_interval95"][0])}, {pc(a["mean_over_S_interval95"][1])}]', f'{a["median"]:.0f}', f'{a["worst_decile_mean"]:.1f}']
        for name, x, want in zip(('mean loss', '% of S [95%]', 'median', 'worst-decile loss'), got, printed): out.append((f'Table S20 {k}, {name}', x, want))
    keys = ('retail', 'grocery', 'stw')
    for n, printed in TABLE_S28.items():
        got = []
        for curve in ('most_recent', 'initial_history'):
            for s in keys:
                pt = B[s]['curves'][curve]['points'].get(str(n)); got.append(pc(pt['mean_over_S']) if pt else '--')
        for (curve, s), x, want in zip([(c, s) for c in ('most recent', 'first') for s in keys], got, printed): out.append((f'Table S27 n = {n}, {curve} weeks, {s}', x, want))
    for arm, printed in TABLE_S28_SYSTEMS.items():
        for s, want in zip(keys, printed): out.append((f'Table S27 reference system {arm}, {s}', pc(B[s]['reference_arms'][arm]['mean_over_S']), want))
    for b, printed in TABLE_S29.items():
        got = []
        for s in keys:
            a = F[s]['beliefs']['w0_14']['arms'][b + '|poisson_target']; got += [pc(a['mean_over_S']), eff(a['minus_saa_w0_14'], 'interval95')]
        for (s, name), x, want in zip([(s, c) for s in keys for c in ('% of S', 'minus distribution-free order')], got, printed): out.append((f'Table S28 {b}, {s}, {name}', x, want))
    for s, want in zip(keys, TABLE_S29_ORDER): out.append((f'Table S28 distribution-free order, {s}', pc(F[s]['saa']['w0_14']['mean_over_S']), want))
    return out


def statements(G, E, B, F):
    """Statements of the main text and of Part C of the Supplementary Material (label, value from results/, printed value)."""
    c, d, b = G['crossed_effects'], G['d_arms'], G['b_component_classes']; est = G['c_estimated_dispersion']; n = G['n']
    wk = d['measurement_week_counts']; share = lambda arm, week: pc(wk[arm].get(week, 0) / n)
    fixed = d['fixed_time_poisson_mean_over_S']; early = [fixed[f'week{j}'] for j in range(6, 14)]
    sw = E['descriptive']['by_start_week']; W = est['window_W']; H = est['history_H_secondary']; vm = G['e_variance_to_mean_weeks0_14']
    out = [
        ('A.1 / Table S20: windows', str(n), '1722'), ('A.1 / Table S20: products', str(G['clusters']), '117'), ('C.1: S', f'{G["S"]:.2f}', '30.54'),
        ('A.1: variance-to-mean ratio, median', f'{vm["median"]:.2f}', '2.87'), ('A.1: variance-to-mean ratio, quartiles', f'{vm["q25"]:.2f}-{vm["q75"]:.2f}', '1.68-7.99'),
        ('C.1 (i), total effect', eff(c["total"], "interval98_75"), '-13.7 [-21.9, -6.4]'),
        ('C.1 (ii), decision effect D_N; interval includes zero', f'{eff(c["D1"], "interval98_75")}, {c["D1"]["interval98_75"][0] < 0 < c["D1"]["interval98_75"][1]}', '+4.1 [-0.6, +8.7], True'),
        ('C.1 (iii), NB(10) nominal system minus Poisson nominal system', eff(c["A1"], "interval98_75"), '-18.2 [-24.6, -12.4]'),
        ('C.1 (iv), class system minus NB(10) nominal system; interval includes zero and extends beyond +5%',
         f'{eff(c["A2"], "interval98_75")}, {c["A2"]["interval98_75"][0] < 0 < c["A2"]["interval98_75"][1] and c["A2"]["interval98_75"][1] > .05}', '+4.6 [-0.4, +9.1], True'),
        ('C.1: class system minus Poisson nominal system', sp(c['total']['mean']), '-13.7'), ('C.1: NB(10) nominal system minus Poisson nominal system', sp(c['A1']['mean']), '-18.2'),
        ('C.1: ratio A1 / total', f'{E["share_A1_of_total"]["point"]:.2f}', '1.34'),
        ('C.1: ratio A1 / total, 95% interval', f'{E["share_A1_of_total"]["interval"][0]:.2f}-{E["share_A1_of_total"]["interval"][1]:.2f}', '1.04-1.89'),
        ('C.1: dispersion-only class system', sp(b['dispersion_only']['T_disp']['mean']), '-13.2'),
        ('C.1: dispersion-only class minus class system', eff(b['dispersion_only']['minus_full_class'], 'interval95'), '+0.4 [-3.6, +4.5]'),
        ('C.1: dispersion-only class minus NB(10) nominal system', eff(b['dispersion_only']['minus_nb10_evsi'], 'interval95'), '+5.0 [+2.3, +8.0]'),
        ('C.1: curvature-only class system', sp(b['curvature_only']['T_curv']['mean']), '+1.9'),
        ('C.1: curvature-only class minus class system', eff(b['curvature_only']['minus_full_class'], 'interval95'), '+15.6 [+10.9, +20.7]'),
        ('C.1: windows with numerically zero value of measurement', str(G['checks']['evsi_arm_differences']['curv']['windows']), '3'),
        ('C.1: of these, windows whose loss differs', str(G['checks']['evsi_arm_differences']['curv']['windows_with_different_loss']), '1'),
        ('C.1: Poisson nominal system measures in week 10', share('poisson_evsi', '10'), '83.2'), ('C.1: Poisson nominal system measures in week 14', share('poisson_evsi', '14'), '16.8'),
        ('C.1: class system measures in week 14', share('bma_evsi', '14'), '89.3'), ('C.1: NB(10) nominal system measures in week 14', share('nb10_evsi', '14'), '98.8'),
        ('C.1: no system selects a week other than 10 and 14', str(all(set(v) <= {'10', '14'} for v in wk.values())), 'True'),
        ('C.1: Poisson nominal and class system select the same week', pc(d['week_agreement']['poisson_evsi_vs_bma_evsi']), '27.5'),
        ('C.1: fixed-time systems, weeks 6-13, lowest and highest', f'{pc(min(early))}-{pc(max(early))}', '88.4-97.3'), ('C.1: fixed-time system, week 14', pc(fixed['week14']), '75.6'),
        ('C.1: Poisson nominal system', pc(d['summary']['poisson_evsi']['mean_over_S']), '91.1'),
        ('C.1: Poisson nominal system minus fixed-time system of week 14, 95%', eff(d['poisson_evsi_minus_fixed_t09'], 'interval95'), '+15.5 [+10.9, +20.5]'),
        ('C.1: the same, 98.75% interval', f'[{sp(d["poisson_evsi_minus_fixed_t09"]["interval98_75"][0])}, {sp(d["poisson_evsi_minus_fixed_t09"]["interval98_75"][1])}]', '[+9.7, +21.9]'),
        ('C.1: nominal system lower / higher than the fixed-time system', f'{pc(d["poisson_evsi_minus_fixed_t09"]["evsi_lower"])} / {pc(d["poisson_evsi_minus_fixed_t09"]["evsi_higher"])}', '36.5 / 42.3'),
        ('C.1: fixed-time system of week 14 under NB(10)', pc(d['nb10_fixed_t09']['mean_over_S']), '70.8'),
        ('C.1: NB(10) nominal system minus that system', eff(d['nb10_evsi_minus_nb10_fixed_t09'], 'interval95'), '+2.0 [+0.4, +4.2]'),
        ('C.1: crossed system N/C lower / same / higher than the Poisson nominal system',
         ' / '.join(pc(d['E_B_vs_poisson_evsi_windows'][k]) for k in ('better', 'same', 'worse')), '25.3 / 1.8 / 72.9'),
    ]
    for arm, want in (('E_B_vs_poisson_evsi', '-9.5 [-12.8, -5.8]'), ('nb10_evsi_vs_poisson_evsi', '-23.1 [-29.0, -18.0]'), ('bma_evsi_vs_poisson_evsi', '-26.1 [-31.3, -20.9]')):
        e = d['worst_decile_relative_change'][arm]; out.append((f'C.1: worst-decile loss, {arm}', f'{sp(e["point"])} [{sp(e["interval95"][0])}, {sp(e["interval95"][1])}]', want))
    out += [
        ('C.1: dispersion rule, shares of sizes 2, 5, 10, 20, 50 and Poisson', ' / '.join(pc(W['size_shares'][k]) for k in ('2', '5', '10', '20', '50', 'Poisson')), '16.6 / 13.7 / 14.2 / 13.1 / 10.6 / 31.9'),
        ('C.1: dispersion rule minus Poisson nominal system, 98.75%', eff(W['A1_evsi_minus_poisson_evsi'], 'interval98_75'), '-12.9 [-18.6, -7.8]'),
        ('C.1: dispersion rule minus NB(10) nominal system, 95%', eff(W['minus_nb10_evsi'], 'interval95'), '+5.3 [+2.4, +8.3]'),
        ('C.1: dispersion rule minus best fixed size in hindsight', f'{sp(W["minus_best_fixed"]["mean"])}, size {W["best_fixed_in_hindsight"]}', '+5.6, size 5'),
        ('C.1: dispersion rule with product history, 98.75%', eff(H['A1_evsi_minus_poisson_evsi'], 'interval98_75'), '-16.3 [-23.3, -10.2]'),
        ('C.1: number of start weeks', str(len(sw)), '16'), ('C.1: windows per start week', f'{min(v["n"] for v in sw.values())}-{max(v["n"] for v in sw.values())}', '102-112'),
        ('C.1: start weeks with a negative total effect', str(sum(v['total'] < 0 for v in sw.values())), '12'),
        ('C.1: range of the total effect over start weeks', f'{sp(max(v["total"] for v in sw.values()), 0)} to {sp(min(v["total"] for v in sw.values()), 0)}', '+16 to -96'),
        ('C.1: start weeks with negative A1', str(sum(v['A1'] < 0 for v in sw.values())), '14'), ('C.1: start weeks with negative D_N', str(sum(v['D1'] < 0 for v in sw.values())), '4'),
    ]
    # C.2: distribution-free order under different amounts of information
    th = lambda s, curve, arm, key: B[s]['curves'][curve]['thresholds'][arm][key]
    gp = B['grocery']['curves']['most_recent']['points']; gref = B['grocery']['reference_arms']['nb10_evsi']['mean']
    out += [
        ('C.2: at or below the Poisson nominal system from n (gift retail, grocery, weekly sales)', str([th(s, 'most_recent', 'poisson_evsi', 'stable_n') for s in ('retail', 'grocery', 'stw')]), '[2, 1, 2]'),
        ('C.2: at or below the NB(10) nominal system from n (gift retail, weekly sales)', str([th(s, 'most_recent', 'nb10_evsi', 'stable_n') for s in ('retail', 'stw')]), '[3, 2]'),
        ('C.2: at or below the class system from n (gift retail, weekly sales)', str([th(s, 'most_recent', 'bma_evsi', 'stable_n') for s in ('retail', 'stw')]), '[3, 2]'),
        ('C.2: grocery, n at or below the NB(10) nominal system among n = 1..9', str([k for k in range(1, 10) if gp[str(k)]['mean'] <= gref]), '[2, 3]'),
        ('C.2: grocery, n >= 10 within two points of the NB(10) nominal system', str(all(abs(100 * (gp[str(k)]['mean'] - gref) / B['grocery']['S']) <= 2 for k in range(10, 16))), 'True'),
        ('Section 9.1: recent weeks needed to reach the NB(10) nominal system (gift retail, weekly sales)', str([th(s, 'most_recent', 'nb10_evsi', 'first_n') for s in ('retail', 'stw')]), '[3, 2]'),
        ('Section 9.1: first weeks needed to reach the NB(10) nominal system (gift retail, weekly sales)', str([th(s, 'initial_history', 'nb10_evsi', 'first_n') for s in ('retail', 'stw')]), '[10, 4]'),
        ('C.2: first n weeks reach the NB(10) nominal system at n (gift retail, grocery, weekly sales)', str([th(s, 'initial_history', 'nb10_evsi', 'first_n') for s in ('retail', 'grocery', 'stw')]), '[10, None, 4]'),
    ]
    for s, want in (('retail', '-2.2 [-4.9, +0.5]'), ('grocery', '-1.2 [-5.0, +2.5]'), ('stw', '-10.2 [-14.6, -5.8]')):
        out.append((f'C.2: three recent weeks minus NB(10) nominal system, {s}', eff(B[s]['paired_n3_most_recent']['nb10_evsi'], 'interval95'), want))
    for s, want, nb in (('retail', '78.3', '73.2'), ('stw', '72.1', '77.6')):
        out.append((f'Section 9.1: order from weeks 0, 5 and 14, {s}', pc(B[s]['reported_sets']['initial_latest']['mean_over_S']), want))
        out.append((f'Section 9.1: NB(10) nominal system, {s}', pc(B[s]['reference_arms']['nb10_evsi']['mean_over_S']), nb))
    out.append(('C.2 (grocery, not printed in the main text): order from weeks 0, 5 and 14', pc(B['grocery']['reported_sets']['initial_latest']['mean_over_S']), '77.6'))
    # C.3: nominal models given the full record
    arm = lambda s, setname, belief: F[s]['beliefs'][setname]['arms'][belief + '|poisson_target']
    for s, want in (('retail', '+2.3'), ('grocery', '-2.6'), ('stw', '-3.9')):
        out.append((f'C.3: NB(10) nominal model minus distribution-free order, weeks 0-14, {s}', sp(arm(s, 'w0_14', 'nb10')['minus_saa_w0_14']['mean']), want))
    for s, nb, order, diff in (('retail', '66.7', '64.4', '+2.3 [+0.5, +4.0]'), ('stw', '59.9', '63.8', '-3.9 [-6.7, -1.2]')):
        e = arm(s, 'w0_14', 'nb10'); iv = e['minus_saa_w0_14']['interval95']
        out.append((f'Section 9.1: NB(10) nominal model and distribution-free order, fifteen weeks, {s}', f'{pc(e["mean_over_S"])}, {pc(F[s]["saa"]["w0_14"]["mean_over_S"])}', f'{nb}, {order}'))
        out.append((f'Section 9.1: their difference, 95% interval excludes zero, {s}', f'{eff(e["minus_saa_w0_14"], "interval95")}, {iv[0] * iv[1] > 0}', f'{diff}, True'))
    for s, full, one in (('retail', '1.8', '8.6'), ('grocery', '2.7', '18.2'), ('stw', '1.4', '-1.2')):
        out.append((f'C.3: Poisson minus NB(10) nominal model, weeks 0-14, {s}', pc(arm(s, 'w0_14', 'poisson')['mean_over_S'] - arm(s, 'w0_14', 'nb10')['mean_over_S']), full))
        ra = B[s]['reference_arms']; out.append((f'C.3: Poisson minus NB(10) nominal system, {s}', pc(ra['poisson_evsi']['mean_over_S'] - ra['nb10_evsi']['mean_over_S']), one))
    for setname, label, rows in (('w0_5', 'weeks 0-5', (('poisson', ('98.7', '105.0', '95.9')), ('nb10', ('81.7', '90.0', '96.1')))),
                                 ('w0_5_14', 'weeks 0-5 and 14', (('poisson', ('80.5', '73.0', '73.5')), ('nb10', ('73.1', '69.5', '75.5'))))):
        for belief, printed in rows:
            for s, want in zip(('retail', 'grocery', 'stw'), printed): out.append((f'C.3: {belief} nominal model, {label}, {s}', pc(arm(s, setname, belief)['mean_over_S']), want))
    return out


def consistency(J, G, E, B, F):
    """Values stored in two result files must agree; the validity checks recorded by the analyses must have passed."""
    close = lambda x, y: abs(x - y) < 1e-9
    DI, ES = J('dispersion_analysis.json'), J('estimated_dispersion.json'); CA = {r['condition']: r for r in J('crossed_arms.json')['real']}
    out = [('grocery.json and grocery_dispersion.json: S, windows, products', close(E['S'], G['S']) and E['n'] == G['n'] and E['clusters'] == G['clusters']),
           ('grocery.json and grocery_dispersion.json: means of total, D1, G1, G2, D2, A1, A2', all(close(E['effects'][k]['mean'], G['crossed_effects'][k]['mean']) for k in E['effects'])),
           ('grocery.json and grocery_dispersion.json: same readings of the seven effects; intervals differ by at most 0.3 points',
            all(E['effects'][k]['reading'].split()[0] == G['crossed_effects'][k]['reading'] for k in E['effects'])
            and max(abs(a - b) for k in E['effects'] for a, b in zip(E['effects'][k]['interval'], G['crossed_effects'][k]['interval98_75'])) <= 0.003
            and E['rules']['R4_A2_within_5pct'] == (abs(G['crossed_effects']['A2']['mean']) < .05 and -.05 < G['crossed_effects']['A2']['interval98_75'][0] and G['crossed_effects']['A2']['interval98_75'][1] < .05)),
           ('grocery_dispersion.json: recorded consistency checks passed', G['checks']['passed'] is True),
           ('quantile_information_curve.json: S of gift retail and weekly sales equals crossed_arms.json and dispersion_analysis.json',
            close(B['retail']['S'], CA['retail_ps1']['S']) and close(B['stw']['S'], DI['stw']['S'])),
           ('quantile_information_curve.json: S of grocery equals grocery_dispersion.json', close(B['grocery']['S'], G['S'])),
           ('quantile_information_curve.json: reported information sets reproduce (gift retail, weekly sales)', all(B[s]['reported_check']['passed'] for s in ('retail', 'stw'))),
           ('quantile_information_curve.json: reference systems of gift retail equal crossed_arms.json',
            all(close(B['retail']['reference_arms'][a]['mean'], CA['retail_ps1']['mean_regret'][m]) for a, m in (('poisson_evsi', 'evsi'), ('bma_evsi', 'bma_evsi')))),
           ('quantile_information_curve.json: reference systems of weekly sales equal dispersion_analysis.json',
            all(close(B['stw']['reference_arms'][a]['mean'], DI['stw']['loss'][m]['mean']) for a, m in (('poisson_evsi', 'evsi'), ('bma_evsi', 'bma_evsi')))
            and close(B['stw']['reference_arms']['nb10_evsi']['mean'], DI['stw']['conditions']['stw_nb10']['loss']['evsi']['mean'])),
           ('quantile_information_curve.json: reference systems of grocery equal grocery_dispersion.json',
            all(close(B['grocery']['reference_arms'][a]['mean'], G['d_arms']['summary'][a]['mean']) for a in ('poisson_evsi', 'nb10_evsi', 'bma_evsi', 'window_estimator_evsi'))),
           ('quantile_information_curve.json: window-estimator system equals estimated_dispersion.json (gift retail, weekly sales)',
            all(close(B[s]['reference_arms']['window_estimator_evsi']['mean'], mean_loss(ES[s]['estimators']['W']['loss'])) for s in ('retail', 'stw'))),
           ('full_record_orders.json: order checks passed in every window (4,489 + 1,722 + 1,554)',
            all(F[s]['checks']['passed'] for s in ('retail', 'grocery', 'stw')) and [F[s]['checks']['windows'] for s in ('retail', 'grocery', 'stw')] == [4489, 1722, 1554]),
           ('full_record_orders.json: S and the fifteen-week order equal quantile_information_curve.json',
            all(close(F[s]['S'], B[s]['S']) and close(F[s]['saa']['w0_14']['mean'], B[s]['curves']['most_recent']['points']['15']['mean']) for s in ('retail', 'grocery', 'stw')))]
    return [(name, str(bool(ok)), 'True') for name, ok in out]


def cost_ratios(C, J):
    """Table S22 and Section C.2 of the Supplementary Material; row 'Cost ratio' of Table S42 of the Supplementary Material."""
    f = lambda e: '{:+.1f} [{:+.1f}, {:+.1f}]'.format(100 * e['mean'], *(100 * v for v in e['interval']))  # signs as stored
    cell = {(c['source'], c['cost_ratio']): c for c in C['cells']}
    keys = ('total', 'D_N', 'G_C', 'G_N', 'D_C', 'nb', 'class_minus_nb')
    out = []
    for (source, ratio), (S, shares, printed) in TABLE_S30.items():
        c = cell[source, ratio]; v = c['class_vs_nominal']
        out.append((f'Table S22: S, {source}, {ratio}', f'{c["S"]:.2f}', S))
        out.append((f'Table S22: windows better / worse, {source}, {ratio}', f'{100 * v["better"]:.0f} / {100 * v["worse"]:.0f}', shares))
        out += [(f'Table S22: {k}, {source}, {ratio}', f(c[k]), want) for k, want in zip(keys, printed)]
    g = lambda ratio: cell['gift_retail', ratio]
    out.append(('C.4 and Table 9: the class system and the NB(10) nominal system lower loss at every ratio (upper limits below zero)',
                str(all(g(r)[k]['interval'][1] < 0 for r in ('2:1', '4:1', '9:1') for k in ('total', 'nb'))), 'True'))
    out.append(('C.4: NB(10) gain as a share of the class gain is at least four fifths at each ratio',
                str(all(g(r)['nb']['mean'] / g(r)['total']['mean'] >= .8 for r in ('2:1', '4:1', '9:1'))), 'True'))
    out.append(('C.4: largest share of orders at the largest quantity among systems with a measurement (%)',
                pc(max(x for c in C['cells'] for k, x in c['share_orders_at_largest_order'].items() if k != 'none')), '2.7'))
    w = cell['weekly_sales', '9:1']['mean_order']; out.append(('C.4: mean orders on weekly sales at 9:1, NB(10) and Poisson nominal system', f'{w["nb10_nominal"]:.1f}, {w["evsi"]:.1f}', '24.1, 20.8'))
    close = lambda x, y: abs(x - y) < 1e-9
    CA = {r['condition']: r for r in J('crossed_arms.json')['real']}; DI = J('dispersion_analysis.json')
    out.append(('cost_ratio_sensitivity.json: 4:1 cells equal crossed_arms.json and dispersion_analysis.json (S, total)',
                str(close(g('4:1')['S'], CA['retail_ps1']['S']) and close(g('4:1')['total']['mean'], CA['retail_ps1']['total']['mean'])
                    and close(cell['weekly_sales', '4:1']['S'], DI['stw']['S']) and close(cell['weekly_sales', '4:1']['total']['mean'], DI['stw']['cross']['total']['mean'])
                    and all(c['abs_diff'] <= 1e-9 for c in C['checks_against_main_analysis'])), 'True'))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default=str(PKG / 'results'))
    a = ap.parse_args()
    J = lambda name: json.loads((Path(a.results) / name).read_text())
    G, E, B, F = J('grocery_dispersion.json'), J('grocery.json'), J('quantile_information_curve.json'), J('full_record_orders.json')
    checks = tables_6_7_9(collect(J)) + supplement_tables(G, B, F) + statements(G, E, B, F) + consistency(J, G, E, B, F) + cost_ratios(J('cost_ratio_sensitivity.json'), J)
    failures = 0
    for name, got, want in checks:
        ok = got == want; failures += not ok
        print(f"{'OK  ' if ok else 'DIFF'} {name}: {got}" + ('' if ok else f' (printed: {want})'))
    print(f'{len(checks) - failures} of {len(checks)} values agree')
    print('PASS' if not failures else f'FAIL: {failures} value(s) differ')
    sys.exit(1 if failures else 0)


if __name__ == '__main__':
    main()
