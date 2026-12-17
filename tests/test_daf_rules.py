"""Tests of the rule table of the DAF report (daf/daf_report.py; daf/RULE_TABLE.md).

Synthetic controls with binary sensors: context c and target z independent and uniform; two sensors y1, y2 report z with a
context-dependent accuracy; the measurement rule g picks a sensor from c; the decision rule h maps the chosen sensor bit (and
c) to a prediction; 0-1 loss; the no-measurement loss S = 0.5. The expected errors of the four systems are stated in each
test, and the expected reading follows from them.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'daf'))
import daf_report as D  # noqa: E402

N, CL, B = 20000, 10, 2000      # instances, instances per cluster, resamples (tests only)


def sensors(rng, n, acc1, acc2):
    """acc1, acc2: (accuracy at c=0, accuracy at c=1). Returns c, z, y1, y2 (independent sensor noise)."""
    c = rng.integers(2, size=n); z = rng.integers(2, size=n)
    a1 = np.where(c == 0, acc1[0], acc1[1]); a2 = np.where(c == 0, acc2[0], acc2[1])
    y1 = np.where(rng.random(n) < a1, z, 1 - z); y2 = np.where(rng.random(n) < a2, z, 1 - z)
    return c, z, y1, y2


def crossed(c, z, y1, y2, g0, g1, h0, h1):
    """Losses of N/N, N/C, C/N, C/C. g: c -> sensor index (1 or 2); h: (bit, sensor, c) -> prediction."""
    out = {}
    for name, g, h in (('N/N', g0, h0), ('N/C', g0, h1), ('C/N', g1, h0), ('C/C', g1, h1)):
        s = g(c); bit = np.where(s == 1, y1, y2); out[name] = (h(bit, s, c) != z).astype(float)
    return out


def clusters(n): return np.repeat(np.arange(n // CL), CL).astype(str)


def run(systems, level=.95, **kw):
    return D.audit(systems, clusters(len(systems['N/N'])), 0.5, level=level, B=B, seed=1, **kw)


always1 = lambda c: np.ones_like(c)
context = lambda c: np.where(c == 0, 1, 2)
read = lambda bit, s, c: bit


def test_identity_random():
    rng = np.random.default_rng(0)
    L = {k: rng.gamma(2., 5., 3000) for k in D.CROSSED}
    r = D.audit(L, np.repeat(np.arange(300), 10).astype(str), 12.3, B=500)
    c = r['contrasts_pct_S']
    assert abs(c['total']['mean'] - c['D_N']['mean'] - c['G_C']['mean']) < 1e-9
    assert abs(c['total']['mean'] - c['G_N']['mean'] - c['D_C']['mean']) < 1e-9
    assert abs(c['I']['mean'] - (c['G_C']['mean'] - c['G_N']['mean'])) < 1e-9
    assert r['identity_max_abs_error'] < 1e-9


def test_positive_measurement_control():
    # y1: .9 at c=0, .55 at c=1; y2 reversed. g0 = y1, g1 = by context, h0 = h1 = read the bit.
    # Expected errors: N/N = N/C = .5*.1 + .5*.45 = .275; C/N = C/C = .1 -> G_N = G_C = -35% of S, D_N = D_C = 0.
    rng = np.random.default_rng(11)
    L = crossed(*sensors(rng, N, (.9, .55), (.55, .9)), always1, context, read, read)
    r = run(L)
    assert r['total_status'] == 'gain' and r['primary_reading'] == 'measurement rule', r['primary_reading']
    assert abs(r['contrasts_pct_S']['G_N']['mean'] + 35) < 2.5
    assert not r['flags']['interaction'] or abs(r['contrasts_pct_S']['I']['mean']) < 2


def test_negative_measurement_control():
    # Both sensors .9 everywhere; only g changes. Expected: every effect 0 -> total equivalent, reading none.
    rng = np.random.default_rng(12)
    L = crossed(*sensors(rng, N, (.9, .9), (.9, .9)), always1, context, read, read)
    r = run(L)
    assert r['total_status'] == 'equivalent', r['total_status']
    assert r['primary_reading'] == 'none'
    assert not any(r['flags'].values())


def test_positive_decision_control():
    # y1 = y2 = .8; g0 = g1 = y1; h0 flips the bit at c=1 (error .5*.2 + .5*.8 = .5), h1 reads it (.2).
    # Expected: D_N = D_C = -60% of S, G = 0 -> decision model.
    rng = np.random.default_rng(13)
    flip_c1 = lambda bit, s, c: np.where(c == 1, 1 - bit, bit)
    L = crossed(*sensors(rng, N, (.8, .8), (.8, .8)), always1, always1, flip_c1, read)
    r = run(L)
    assert r['total_status'] == 'gain' and r['primary_reading'] == 'decision model', r['primary_reading']


def test_offsetting_control():
    # y1: .9 / .7, y2: .9 / .7; g1 uses y2 at c=1. h1 flips y1 at c=1, reads otherwise; h0 reads.
    # Expected errors: N/N .2, N/C .5*.1 + .5*.7 = .4, C/N .2, C/C .2 -> total 0, D_N +40%, G_C -40%, G_N = D_C = 0.
    rng = np.random.default_rng(14)
    h1 = lambda bit, s, c: np.where((c == 1) & (s == 1), 1 - bit, bit)
    L = crossed(*sensors(rng, N, (.9, .7), (.9, .7)), always1, context, read, h1)
    r = run(L)
    assert r['total_status'] == 'equivalent', r['total_status']
    assert r['primary_reading'] == 'offsetting'
    assert r['flags']['offsetting_decision_first'] and not r['flags']['offsetting_measurement_first']
    assert r['flags']['interaction']
    assert r['shares']['D_N_over_total'] is None  # denominator guard


def test_interaction_joint_control():
    # y1: .9 / .7; y2: .9 at c=0, inverted at c=1 (raw accuracy .1). g1 uses y2 at c=1.
    # h0 reads raw bits; h1 knows that y2 is inverted at c=1. Expected errors: N/N .2, N/C .2, C/N .5*.1 + .5*.9 = .5,
    # C/C .1 -> total -20%, D_N 0, G_N +60%, G_C -20%, D_C -80% -> joint replacement, interaction, offsetting (measurement-first).
    rng = np.random.default_rng(15)
    h1 = lambda bit, s, c: np.where((c == 1) & (s == 2), 1 - bit, bit)
    L = crossed(*sensors(rng, N, (.9, .7), (.9, .1)), always1, context, read, h1)
    r = run(L)
    assert r['total_status'] == 'gain' and r['primary_reading'] == 'joint replacement', r['primary_reading']
    assert r['flags']['interaction'] and r['flags']['offsetting_measurement_first']


def test_denominator_guard_near_zero_total():
    rng = np.random.default_rng(16)
    base = rng.gamma(2., 5., 4000)
    L = {'N/N': base, 'N/C': base + rng.normal(0, .01, 4000), 'C/N': base + rng.normal(0, .01, 4000)}
    L['C/C'] = base.copy(); L['C/C'][0] += 1e-9
    r = D.audit(L, np.repeat(np.arange(400), 10).astype(str), 50., B=500)
    assert r['total_status'] == 'equivalent'
    assert r['shares']['D_N_over_total'] is None and r['shares']['reason'] == 'total not beyond the margin'


def test_hidden_component_gain_and_reference_rule():
    # Total not detectable, an NB(10)-like variant gains 8% of S on its own; fixed rule better than the scored rule under N.
    rng = np.random.default_rng(17); n = 5000; S = 20.
    nn = rng.gamma(2., 5., n)
    L = {'N/N': nn, 'N/C': nn + 2.4 + rng.normal(0, 1, n), 'C/C': nn + rng.normal(0, 1, n)}
    L['C/N'] = nn + rng.normal(0, 1, n)
    L['NB(10) nominal'] = nn - 1.6 + rng.normal(0, 1, n)
    L['fixed last week x N'] = nn - 1.0 + rng.normal(0, .5, n)
    L['fixed last week x NB(10)'] = L['NB(10) nominal'] + rng.normal(0, .2, n)
    r = D.audit(L, np.repeat(np.arange(500), 10).astype(str), S, B=1000)
    assert r['total_status'] in ('equivalent', 'not detectable')
    assert r['primary_reading'] == 'offsetting'
    assert 'hidden component gain' in r['variants']['NB(10) nominal']['labels']
    assert r['variants']['NB(10) nominal']['minus_class_status'] == 'better than the class system'
    assert r['reference_rule']['N']['status'] == 'measurement rule defect'
    assert r['reference_rule']['NB(10)']['status'] == 'reference rule suffices'
    assert r['recommended']['system'] == 'fixed last week x NB(10)' and r['recommended']['models'] == 1


def test_equivalent_variant():
    rng = np.random.default_rng(18); n = 8000; S = 50.
    nn = rng.gamma(2., 10., n); cc = nn - 4 + rng.normal(0, 1, n)
    L = {'N/N': nn, 'N/C': nn - 3 + rng.normal(0, 1, n), 'C/N': nn + rng.normal(0, 1, n), 'C/C': cc,
         'NB(10) nominal': cc + rng.normal(0, 2, n)}
    r = D.audit(L, np.repeat(np.arange(800), 10).astype(str), S, B=1000)
    assert r['total_status'] == 'gain'
    assert r['variants']['NB(10) nominal']['minus_class_status'] == 'equivalent'
    assert r['variants']['NB(10) nominal']['labels'] == ['equivalent variant']
    assert r['recommended']['system'] == 'NB(10) nominal'


def test_not_identifiable():
    rng = np.random.default_rng(19)
    L = {k: rng.gamma(2., 5., 100) for k in ('N/N', 'C/C', 'N/C')}
    r = D.audit(L, np.arange(100).astype(str), 10.)
    assert r['primary_reading'] == 'not identifiable' and 'missing' in r['applicability']['reasons'][0]
    L['C/N'] = rng.gamma(2., 5., 100); L['C/N'][3] = np.nan
    assert D.audit(L, np.arange(100).astype(str), 10.)['primary_reading'] == 'not identifiable'
    L['C/N'][3] = 1.
    assert D.audit(L, np.arange(100).astype(str), 10., accepts_any_measurement=False)['primary_reading'] == 'not identifiable'


def test_total_status_table():
    d = 2.
    assert D.total_status([-5, -2.5], d) == 'gain'
    assert D.total_status([2.5, 5], d) == 'harm'
    assert D.total_status([-1.9, 1.9], d) == 'equivalent'
    assert D.total_status([-1.5, -0.2], d) == 'equivalent'
    assert D.total_status([-3, -0.5], d) == 'gain within margin'
    assert D.total_status([0.5, 3], d) == 'harm within margin'
    assert D.total_status([-3, 3], d) == 'not detectable'
    assert D.reference_status([2.1, 5], d) == 'measurement rule defect'
    assert D.reference_status([-1.9, 5], d) == 'reference rule suffices'
    assert D.reference_status([-5, -2.1], d) == 'measurement rule adds value'
    assert D.reference_status([-5, 1], d) == 'inconclusive'



class RuleTable(unittest.TestCase):
    pass


for _name in ['test_identity_random', 'test_positive_measurement_control', 'test_negative_measurement_control', 'test_positive_decision_control', 'test_offsetting_control', 'test_interaction_joint_control', 'test_denominator_guard_near_zero_total', 'test_hidden_component_gain_and_reference_rule', 'test_equivalent_variant', 'test_not_identifiable', 'test_total_status_table']:
    setattr(RuleTable, _name, (lambda f: lambda self: f())(globals()[_name]))


if __name__ == '__main__':
    unittest.main()
