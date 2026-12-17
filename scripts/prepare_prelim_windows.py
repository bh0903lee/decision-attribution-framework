"""Build the window populations of the crossed-arm analysis on all admitted windows (Supplementary Material, Table S15).

Population: every non-overlapping 16-week window (starts 0, 16, ..., 80 retail; 0, 16, 32 second source) of every product that
passes the pre-decision cohort's weeks 0-5 rule (>= 4 of weeks 0..5 positive, max(weeks 0..5) <= 200; no later week is looked
at; targets above 200 are kept). All admitted products and start weeks: no split, no cap, no calendar block. The rule and the
raw-file parsers are the cohort's own eligibility code (cohort/src/cohort_analysis/data.py). The builder reads those bytes ONCE,
checks their SHA-256 against the pinned value and executes exactly the bytes it hashed, so the hash cannot be detached from the
code that ran.

Verification (a failure aborts and nothing is written):
  (c) the cohort's own sampler (`sampled_splits`, unchanged) applied to the same rows reproduces the rows of the cohort's real-data
      run exactly: the (instance_id, split) set per source (1,242 retail + 537 second source; SHA-256 of that file pinned), and
      weeks[:6] == i0, weeks[15] == target on every row of that run;
  (d) on every window shared with the main processed files (data/processed/retail_instances.json,
      retail_gt200_instances.json, stw_instances.json) the 16 weekly counts, D0, candidates and target are identical (stdlib-XML
      parser here vs the openpyxl parser of scripts/prepare_real_data.py);
  (b) the population counts in EXPECTED hold.

Outputs OUT/retail_prelim_instances.json and OUT/stw_prelim_instances.json (the record schema of the other processed files plus
the flags in_cohort, cohort_split, in_main, in_gt200; sorted by (stock_code, start_week)); they equal the files in
data/processed/ byte for byte. Headers carry the rule text, the raw-file, eligibility-code and cohort-row SHA-256 and the counts.

Inputs: the raw files in RAW (layout of scripts/prepare_real_data.py) and the row file of the cohort's real-data run
(OUT_REAL/rows.partial.jsonl of the pre-decision cohort command in the README, dataset both-real).

Run (CPU, about 5 minutes for the stdlib XLSX parse):
  python scripts/prepare_prelim_windows.py --raw-dir RAW --cohort-rows OUT_REAL/rows.partial.jsonl --out OUT [--check-only]
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / 'data/processed'  # main processed files (check (d))
COHORT_CODE = ROOT / 'cohort/src/cohort_analysis/data.py'
COHORT_CODE_SHA256 = '83064de6f9b68d44596f0f5c76bbf584bbafaf31ddbfdef15bb6a7865577c849'
COHORT_EXPORT_SHA256 = 'a7d8fa5c4ae7b31f197535e314671551c0b3e7858dd7d33dd77eadf31b7c9567'  # rows of the cohort's real-data run
RAW_FILES = dict(retail=('online_retail_ii/online_retail_II.xlsx', 'bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980'),
                 stw=('sales_transactions_weekly/Sales_Transactions_Dataset_Weekly.csv', '6f939a928c04820bc291a6184f4f1d0be694b8de58d949e808852804f25969c3'))
MIN_ACTIVE = 4; MAXQ = 200
# Population counts of Table S15.
EXPECTED = dict(
    retail=dict(n_instances=8296, n_products=3027, windows_per_product={1: 966, 2: 598, 3: 501, 4: 402, 5: 337, 6: 223},
                by_start_week={0: 1151, 16: 1280, 32: 1279, 48: 1760, 64: 1341, 80: 1485}, target_gt200=135,
                overlap=dict(main=4413, gt200=49, total=4462), main_not_admitted=dict(main=76, gt200=1), new=3834,
                cohort=dict(n=1242, products=880, target_gt200=23, overlap=658, new=584, test=352, test_products=240)),
    stw=dict(n_instances=1617, n_products=571, windows_per_product={1: 34, 2: 28, 3: 509}, by_start_week={0: 529, 16: 534, 32: 554}, target_gt200=0,
             overlap=dict(main=1548, gt200=0, total=1548), main_not_admitted=dict(main=6, gt200=0), new=69,
             cohort=dict(n=537, test=131)))
RULE = ('Pre-decision eligibility (the cohort rule, min_active = 4): one product x one non-overlapping 16-week window, week counts q[0..15]; '
        'windows start at weeks 0, 16, ..., 80 (Online Retail II, 106 weeks) or 0, 16, 32 (second source, 52 weeks). A window is admitted when the '
        'product sells in >= 4 of weeks 0..5 and max(q[0..5]) <= 200; no later week is looked at and targets above 200 are kept. Every admitted '
        'product and start week is included (no split, no cap). D0 = (q[0], q[5]) at t = -.5, 0; measurement candidates q[6..14]; target D = q[15]. '
        'Retail parsing: positive-quantity, non-cancelled product lines of both yearly sheets (the overlap 2010-12-01..09 kept from the first sheet only), '
        'non-product codes removed, Monday-start weeks from 2009-11-30. Flags: in_cohort / cohort_split = window of the evaluated cohort sample '
        '(the cohort sampler with its product caps and calendar blocks); in_main / in_gt200 = window of the earlier main-analysis files '
        '(retrospective weeks-0..14 eligibility; target <= 200 / > 200).')
SOURCE_META = dict(retail=('UCI Online Retail II (Chen, 2019), https://archive.ics.uci.edu/dataset/502/online+retail+ii', 'CC BY 4.0', 106),
                   stw=('UCI Sales Transactions Dataset Weekly (Tan & San Lau, 2014), https://archive.ics.uci.edu/dataset/396/sales+transactions+dataset+weekly', 'CC BY 4.0', 52))

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def load_cohort_code(path=COHORT_CODE, expected=COHORT_CODE_SHA256):
    """Read the file once, hash those bytes, and execute exactly those bytes. Returns the module namespace."""
    src = Path(path).read_bytes(); got = hashlib.sha256(src).hexdigest()
    if got != expected: raise ValueError(f'cohort eligibility code hash mismatch: {got} != {expected}')
    ns = {'__name__': 'cohort_data', '__builtins__': __builtins__}
    exec(compile(src, '<cohort data.py>', 'exec'), ns)
    ns['__sha256__'] = got
    return ns

def population(ns, source, path):
    rows = ns['parse_retail'](path, min_active=MIN_ACTIVE) if source == 'retail' else ns['parse_stw'](path, min_active=MIN_ACTIVE)
    for r in rows:  # the rule must hold on weeks 0..5 of every row (recomputed independently of the cohort code)
        w = r['weeks']
        if len(w) != 16 or sum(1 for x in w[:6] if x > 0) < MIN_ACTIVE or max(w[:6]) > MAXQ: raise ValueError(f'row violates the rule: {r["instance_id"]}')
    return rows

def load_export(path, expected=COHORT_EXPORT_SHA256):
    if sha(path) != expected: raise ValueError('the cohort row file differs from the rows of the cohort run (SHA-256)')
    with open(path) as fh: return [json.loads(line) for line in fh]

def verify_cohort(ns, rows_by_source, export):
    """(c): the unchanged cohort sampler on the full population reproduces the export (ids, splits, i0, target)."""
    sampled = ns['sampled_splits'](rows_by_source['retail'] + rows_by_source['stw'])
    out = {}
    for source in ('retail', 'stw'):
        mine = {(r['instance_id'], r['split']) for r in sampled if r['source'] == source}
        theirs = {(r['instance_id'], r['split']) for r in export if r['source'] == source}
        if mine != theirs: raise ValueError(f'{source}: sampled cohort differs from the export ({len(mine ^ theirs)} differing pairs)')
        weeks = {r['instance_id']: r['weeks'] for r in rows_by_source[source]}
        for r in export:
            if r['source'] != source: continue
            if weeks[r['instance_id']][:6] != r['i0'] or weeks[r['instance_id']][15] != r['target']: raise ValueError(f'{source}: i0/target differ at {r["instance_id"]}')
        out[source] = dict(mine)
    return out

def main_track(source):
    if source == 'retail':
        main = json.loads((PROCESSED / 'retail_instances.json').read_text())['instances']; gt = json.loads((PROCESSED / 'retail_gt200_instances.json').read_text())['instances']
    else:
        main = json.loads((PROCESSED / 'stw_instances.json').read_text())['instances']; gt = []
    return {r['instance_id']: r for r in main}, {r['instance_id']: r for r in gt}

def record(r, cohort, main, gt):
    w = [int(x) for x in r['weeks']]; iid = r['instance_id']
    return dict(instance_id=iid, stock_code=r['stock_code'], start_week=int(r['start_week']), weeks=w, d0=[w[0], w[5]], measurements=w[6:15], target=w[15],
                in_cohort=iid in cohort, cohort_split=cohort.get(iid), in_main=iid in main, in_gt200=iid in gt)

def verify_main_track(recs, main, gt):
    """(d): identical weekly counts (and D0, candidates, target) on every overlap window."""
    n = dict(main=0, gt200=0)
    for rec in recs:
        for key, ref in (('main', main), ('gt200', gt)):
            m = ref.get(rec['instance_id'])
            if m is None: continue
            n[key] += 1
            if any(m[k] != rec[k] for k in ('stock_code', 'start_week', 'weeks', 'd0', 'measurements', 'target')): raise ValueError(f'main-track record differs at {rec["instance_id"]}')
    return n

def counts(recs, main, gt):
    prod = Counter(r['stock_code'] for r in recs); coh = [r for r in recs if r['in_cohort']]; test = [r for r in coh if r['cohort_split'] == 'test']
    ids = {r['instance_id'] for r in recs}
    return dict(n_instances=len(recs), n_products=len(prod), windows_per_product={k: v for k, v in sorted(Counter(prod.values()).items())},
                by_start_week={k: v for k, v in sorted(Counter(r['start_week'] for r in recs).items())}, target_gt200=sum(r['target'] > MAXQ for r in recs),
                overlap=dict(main=sum(r['in_main'] for r in recs), gt200=sum(r['in_gt200'] for r in recs), total=sum(r['in_main'] or r['in_gt200'] for r in recs)),
                main_not_admitted=dict(main=len(set(main) - ids), gt200=len(set(gt) - ids)), new=sum(not (r['in_main'] or r['in_gt200']) for r in recs),
                d0_zero=sum(r['d0'] == [0, 0] for r in recs), max_candidate_count=max(max(r['measurements']) for r in recs), candidate_count_gt200=sum(max(r['measurements']) > MAXQ for r in recs),
                cohort=dict(n=len(coh), products=len({r['stock_code'] for r in coh}), target_gt200=sum(r['target'] > MAXQ for r in coh),
                            overlap=sum(r['in_main'] or r['in_gt200'] for r in coh), new=sum(not (r['in_main'] or r['in_gt200']) for r in coh),
                            by_split={k: v for k, v in sorted(Counter(r['cohort_split'] for r in coh).items())}, test=len(test), test_products=len({r['stock_code'] for r in test}),
                            d0_zero=sum(r['d0'] == [0, 0] for r in coh)))

def check_expected(source, c):
    e = EXPECTED[source]
    for k, v in e.items():
        if k == 'cohort':
            for kk, vv in v.items():
                if c['cohort'][kk] != vv: raise ValueError(f'{source}: cohort {kk} = {c["cohort"][kk]}, expected {vv}')
        elif c[k] != v: raise ValueError(f'{source}: {k} = {c[k]}, expected {v}')

def header(source, c, code_sha, raw_sha):
    name, lic, nweeks = SOURCE_META[source]
    h = dict(source=name, license=lic, raw_sha256=raw_sha, n_weeks=nweeks, rule=RULE,
             eligibility_code='the cohort eligibility code (cohort data.py; executed from the hashed bytes, min_active = 4)', eligibility_code_sha256=code_sha,
             cohort_export='the cohort run output (rows of the evaluated cohort sample), referred to by SHA-256 only', cohort_export_sha256=COHORT_EXPORT_SHA256,
             verification='cohort sampler reproduces the export ids, splits, initial weeks and targets exactly; weekly counts identical to the main-track files on every overlap window',
             counts={k: v for k, v in c.items() if k != 'n_instances'}, n_instances=c['n_instances'])
    return h

def build(raw_dir, export_path, out=None, check_only=False):
    ns = load_cohort_code()
    raw = {s: Path(raw_dir) / rel for s, (rel, _) in RAW_FILES.items()}; raw_sha = {}
    for source, (_, expected) in RAW_FILES.items():
        raw_sha[source] = sha(raw[source])
        if raw_sha[source] != expected: raise ValueError(f'{source}: raw file hash mismatch')
    rows = {s: population(ns, s, raw[s]) for s in ('retail', 'stw')}
    cohort = verify_cohort(ns, rows, load_export(export_path))
    report = dict(eligibility_code_sha256=ns['__sha256__'], raw_sha256=raw_sha, cohort_export_sha256=COHORT_EXPORT_SHA256, sources={}, outputs={})
    docs = {}
    for source in ('retail', 'stw'):
        main, gt = main_track(source)
        recs = sorted((record(r, cohort[source], main, gt) for r in rows[source]), key=lambda r: (r['stock_code'], r['start_week']))
        if len({r['instance_id'] for r in recs}) != len(recs): raise ValueError(f'{source}: duplicate instance ids')
        verified = verify_main_track(recs, main, gt); c = counts(recs, main, gt)
        if verified != dict(main=c['overlap']['main'], gt200=c['overlap']['gt200']): raise ValueError('overlap count mismatch')
        check_expected(source, c)
        docs[source] = dict(**header(source, c, ns['__sha256__'], raw_sha[source]), instances=recs); report['sources'][source] = c
    if not check_only:
        out = Path(out); out.mkdir(parents=True, exist_ok=False)
        for source, d in docs.items():
            p = out / f'{source}_prelim_instances.json'; p.write_text(json.dumps(d, indent=1) + '\n'); report['outputs'][p.name] = sha(p)
    return report

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--raw-dir', default=str(ROOT / 'data/raw'), help='folder holding the raw downloads (layout of scripts/prepare_real_data.py)')
    ap.add_argument('--cohort-rows', required=True, help='rows.partial.jsonl of the cohort real-data run (dataset both-real)')
    ap.add_argument('--out', help='output folder; must not exist (required unless --check-only)')
    ap.add_argument('--check-only', action='store_true', help='verify and report; write nothing'); a = ap.parse_args()
    if not a.check_only and not a.out: ap.error('--out is required unless --check-only')
    print(json.dumps(build(a.raw_dir, Path(a.cohort_rows), a.out, a.check_only), indent=1))
