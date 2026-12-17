"""Crossed arms on all windows admitted by the pre-decision eligibility rule (configs/prelim_crossed.json;
Table S15). Includes regression checks for shared-window outputs.

The archived-row check needs the per-instance rows of the per-instance row archive: set ROWS_ARCHIVE to the archive folder (one run home
per experiment, see README); without it that check is skipped. The other tests use only the package."""
import hashlib
import itertools
import json
import os
import sys
import unittest
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src')); sys.path.insert(0, str(ROOT / 'analysis'))
from acquisition_study import real, design as v5
import analyze_prelim_crossed as V
from run_rows import last_attempts

CFG = json.loads((ROOT / 'configs/prelim_crossed.json').read_text())
C = {k: CFG[k] for k in ('robust_kappas', 'robust_sizes')}
RCOND = CFG['conditions']['retail_prelim'][0]; WCOND = CFG['conditions']['stw_prelim'][0]
DATA = {s: json.loads((ROOT / f'data/processed/{s}_prelim_instances.json').read_text()) for s in ('retail', 'stw')}
CMP = ('design_index', 'action', 'regret')
DEP = Path(os.environ.get('ROWS_ARCHIVE', '/nonexistent'))


def idx(task, iid): return next(i for i, r in enumerate(real.load(task)['instances']) if r['instance_id'] == iid)
def evaluate(task, iid, cond):
    i = idx(task, iid); return {r['method']: r for r in v5.evaluate_instance(task, i, v5.PROBLEMS[task](C, cond, i), cond)}
def tup(r): return tuple(r[k] for k in CMP)


class Inputs(unittest.TestCase):
    def test_processed_files_counts_and_rule(self):
        for s, n, new in (('retail', 8296, 3834), ('stw', 1617, 69)):
            raw = (ROOT / f'data/processed/{s}_prelim_instances.json').read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), V.INPUT_SHA256[s])
            recs = DATA[s]['instances']; self.assertEqual(len(recs), n); self.assertEqual(sum(not (r['in_main'] or r['in_gt200']) for r in recs), new)
            self.assertEqual(recs, sorted(recs, key=lambda r: (r['stock_code'], r['start_week'])))
            for r in recs:  # the rule uses weeks 0..5 only; targets above 200 are kept
                w = r['weeks']; self.assertTrue(sum(x > 0 for x in w[:6]) >= 4 and max(w[:6]) <= 200)
                self.assertEqual((r['d0'], r['measurements'], r['target']), ([w[0], w[5]], w[6:15], w[15]))
        self.assertEqual(sum(r['target'] > 200 for r in DATA['retail']['instances']), 135)
        self.assertEqual(Counter(r['cohort_split'] for r in DATA['retail']['instances'] if r['in_cohort'])['test'], 352)

    def test_config(self):
        self.assertEqual((CFG['protocol_version'], CFG['real_block_base'], CFG['tasks'], CFG['seeds']), (14, 99101, ['retail_prelim', 'stw_prelim'], list(range(99101, 99267))))
        tq = json.loads((ROOT / 'configs/target_quantile.json').read_text())
        self.assertEqual(sorted(k for k in set(CFG) | set(tq) if CFG.get(k) != tq.get(k)), ['conditions', 'protocol_version', 'real_block_base', 'seeds', 'tasks'])
        ca = json.loads((ROOT / 'configs/crossed_arms.json').read_text()); da = json.loads((ROOT / 'configs/dispersion_analysis.json').read_text())
        self.assertEqual(RCOND, dict(next(x for x in ca['conditions']['retail'] if x['name'] == 'retail_ps1'), name='retail_prelim_ps1'))
        self.assertEqual(WCOND, dict(next(x for x in da['conditions']['stw'] if x['name'] == 'stw_ps1'), name='stw_prelim_ps1'))
        for k in C: self.assertEqual(CFG[k], ca[k])
        for p in (ROOT / 'configs').glob('*.json'):
            if p.name == 'prelim_crossed.json': continue
            o = json.loads(p.read_text()); self.assertFalse(set(CFG['seeds']) & (set(o.get('seeds', [])) | set(o.get('validation_seeds', []))), p.name)

    def test_blocks_cover_each_source_exactly_once(self):
        for t, n, last in (('retail_prelim', 8296, 99266), ('stw_prelim', 1617, 99133)):
            seen = []; nonempty = []
            for s in CFG['seeds']:
                ix = v5.real_indices(CFG, t, s); seen += ix
                if ix: nonempty.append(s)
            self.assertEqual(seen, list(range(n))); self.assertEqual(max(nonempty), last)


class Engine(unittest.TestCase):
    def test_tasks_registered_and_old_registrations_unchanged(self):
        self.assertEqual(v5.DEMAND_TASKS, ('retail', 'retail_gt200', 'stw', 'retail_prelim', 'stw_prelim', 'grocery', 'm5')); self.assertEqual(v5.REAL_TASKS[-1], 'turbofan')
        self.assertIs(v5.PROBLEMS['retail'], real.retail_problem)

    def test_overlap_windows_give_the_rows_of_the_earlier_files(self):
        """A window shared with the earlier processed files gives the same design, action and regret for every arm."""
        for new, old, cond, ocond in (('retail_prelim', 'retail', RCOND, dict(RCOND, name='retail_ps1')), ('stw_prelim', 'stw', WCOND, dict(WCOND, name='stw_ps1'))):
            iid = next(r['instance_id'] for r in DATA[new.split('_')[0]]['instances'] if r['in_main'])
            a, b = evaluate(new, iid, cond), evaluate(old, iid, ocond); self.assertEqual(set(a), set(b)); self.assertTrue(set(V.ARMS) <= set(a))
            for m in a: self.assertEqual(tup(a[m]), tup(b[m]), (new, iid, m))

    @unittest.skipUnless((DEP / 'crossed_arms').is_dir() and (DEP / 'dispersion_analysis').is_dir(), 'needs the per-instance row archive (ROWS_ARCHIVE)')
    def test_reproduces_archived_rows(self):
        for home, task, cond, new, ncond in (('crossed_arms', 'retail', 'retail_ps1', 'retail_prelim', RCOND), ('dispersion_analysis', 'stw', 'stw_ps1', 'stw_prelim', WCOND)):
            iid = [r['instance_id'] for r in DATA[task]['instances'] if r['in_main']][-1]; k = idx(task, iid)
            f = Path(list(last_attempts(str(DEP / home)).values())[k // 50]) / 'rows.json'
            ref = {r['method']: r for r in json.loads(f.read_text()) if r['task'] == task and r['condition'] == cond and r.get('instance_id') == iid and r.get('status') == 'OK'}
            rows = evaluate(new, iid, ncond); self.assertGreaterEqual(len(ref), 20)
            for m in ref: self.assertEqual(tup(rows[m]), tup(ref[m]), (home, iid, m))


class Rules(unittest.TestCase):
    VAL = (-.2, -.05 - 1e-9, -.05, -.05 + 1e-9, -.01, 0., .01, .2)
    def base(self, **k):
        s = dict(D1=-.1, l1=-.15, u1=-.05, D2=-.1, l2=-.15, u2=-.05, G1=0., lG1=-.02, uG1=.02, G2=0., lG2=-.02, uG2=.02, total=-.1, I=0., lI=-.03, uI=.03, share=1.); s.update(k); return s

    def test_exactly_one_label_on_a_grid(self):
        V_ = self.VAL; seen = Counter()
        for D1, (l1, u1), D2, u2, sh in itertools.product(V_, [(l, u) for l in V_ for u in V_ if l <= u], (-.2, -.05, .2), (-.01, 0.), (float('nan'), .49, .5, 1.)):
            s = self.base(D1=D1, l1=l1, u1=u1, D2=D2, l2=u2 - .1, u2=u2, share=sh); v = V.decision_label(s); seen[v] += 1
            c = V.rule_conditions(s); rest = [k for k in ('R3', 'R3b', 'R4', 'R5', 'R6') if c[k]]
            self.assertEqual(len(rest), 1); self.assertEqual(v, 'R1' if c['R1'] else rest[0])
        self.assertEqual(set(seen), set(V.RULES))

    def test_boundaries_and_non_finite(self):
        b = self.base
        self.assertEqual(V.decision_label(b()), 'R3'); self.assertEqual(V.decision_label(b(D1=-.05)), 'R3'); self.assertEqual(V.decision_label(b(D1=-.05 + 1e-9)), 'R4')
        self.assertEqual(V.decision_label(b(share=.5)), 'R3'); self.assertEqual(V.decision_label(b(share=.5 - 1e-9)), 'R3b'); self.assertEqual(V.decision_label(b(total=0.)), 'R3b')
        self.assertEqual(V.decision_label(b(u1=0., l1=-.04, D1=-.02)), 'R5'); self.assertEqual(V.decision_label(b(u1=0., l1=-.05, D1=-.02)), 'R6')
        self.assertEqual(V.decision_label(b(l1=1e-12, u1=.1, D1=.05)), 'R1')
        s = b(D1=-.03, u1=-.01, l1=-.06); self.assertEqual((V.decision_label(s), V.r4_sublabel(s)), ('R4', 'R4a')); self.assertEqual(V.r4_sublabel(b(D1=-.03, u1=-.01, u2=0.)), 'R4b')
        for k in V.NEEDED: self.assertEqual(V.decision_label(b(**{k: float('nan')})), 'R6')
        d = V.design_axis(b(uG1=-.01, uI=-.01)); self.assertEqual(d['kind'], 'class_only'); self.assertTrue(d['conditional_pattern_replicated'])

    def test_basis_b_is_basis_a_rescaled(self):
        n = 200; cl = np.array(['p%03d' % (k % 100) for k in range(n)]); alt = np.array([1., -1.] * 100)
        L = dict(none=np.full(n, 100.), evsi=np.full(n, 100.), evsi_design_bma_act=95 + 3 * alt, bma_design_evsi_act=np.full(n, 98.), bma_evsi=92 + np.linspace(-2, 2, n))
        D = np.r_[np.full(190, 50.), np.full(10, 400.)]; B0 = V.B; V.B = 500
        try: P = V.bases(L, D, cl, np.random.default_rng(3))
        finally: V.B = B0
        f = P['a']['S'] / P['b']['S']
        for k in V.ESTIMANDS: self.assertEqual(P['b'][k]['mean'], P['a'][k]['mean'] * f); self.assertEqual(P['b'][k]['interval'], [x * f for x in P['a'][k]['interval']])


class Result(unittest.TestCase):
    def test_shipped_result_is_valid_and_its_readings_follow_from_its_estimates(self):
        res = json.loads((ROOT / 'results/prelim_crossed.json').read_text())
        self.assertEqual(V.validate(res), ('PASS', [])); self.assertTrue(res['publishable'])
        self.assertEqual(json.dumps(V.readings(res['retail']), sort_keys=True), json.dumps(res['readings'], sort_keys=True))
        self.assertEqual([res['readings']['bases'][b]['label'] for b in 'abc'], ['R3', 'R4', 'R4'])


if __name__ == '__main__':
    unittest.main()
