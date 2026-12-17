"""Build the real-data decision instances (rules below).

Sources (downloaded by the user into RAW, default data/raw/; not distributed; SHA-256 recorded in the output; citations in
DATA_NOTICE.md):
  * UCI Online Retail II (CC BY 4.0; D. Chen 2012, doi:10.24432/C5CG6D): RAW/online_retail_ii/online_retail_II.xlsx
  * NASA C-MAPSS turbofan degradation: the downloaded archive as RAW/cmapss/cmapss.zip (hashed only) and the text files of its
    inner CMAPSSData.zip extracted to RAW/cmapss/CMAPSSData/{train,test}_FD00{1,3}.txt, RUL_FD00{1,3}.txt
  * UCI Sales Transactions Dataset Weekly (CC BY 4.0; J. Tan 2014, doi:10.24432/C5XS4Q): RAW/sales_transactions_weekly/Sales_Transactions_Dataset_Weekly.csv
The `source` strings written into the output files are kept unchanged for compatibility with the archived inputs, whose
SHA-256 the run manifests record; their author-year part is not the dataset citation, which is given above and in
DATA_NOTICE.md. Locally generated C-MAPSS instances can differ at rounding level from the archived input (DATA_NOTICE.md).

Outputs OUT/retail_instances.json, retail_gt200_instances.json, stw_instances.json and turbofan_instances.json. All are deterministic
functions of the raw files and the rules below; no model is fitted here except the fixed health-index calibration
on FD001 train, which is therefore excluded from the evaluation instances.

Retail instance (newsvendor): one StockCode x one non-overlapping 16-week window. Week w0..w15 quantities q[0..15].
  D0 = (q[0], q[5]) at task times t=-.5, 0; measurement candidates q[6..14] at t=.1..0.9; target demand D = q[15] at t=1.
  Eligibility (evaluated on weeks 0..14 only, never on the target week): positive-quantity, non-cancelled product lines; the SKU sells
  in >= 12 of weeks 0..14; max weekly quantity in weeks 0..14 <= 200 (the action set is q = 0..200); targets above 200 are dropped
  (count reported). The two yearly sheets overlap on 2010-12-01..09 and are de-duplicated. Weeks are Monday-start weeks of the invoice date.

Second demand source: 811 products x 52 weekly purchase quantities (columns W0..W51). Windows start at weeks 0, 16, 32; the
  slicing and the eligibility rule are exactly those of the retail instance. No target exceeds 200 in this source.

Turbofan instance (defer vs replace): one engine from FD003-train, FD001-test, FD003-test (FD001-train is calibration only).
  Health index HI(c) = mean of sensors 11 and 15 (columns 15, 19 of the file; both rise with wear), each z-scored with
  FD001-train statistics, then affinely mapped so that on FD001-train the median HI at cycle 60 is .3 and the median HI
  at failure is 1.2 (the synthetic task's threshold). Task time unit = 60 cycles: cheap observation at cycle 60 (t=0),
  precise measurement candidates at cycles 66..114 (t=.1..0.9), decision at cycle 120 (t=1), horizon cycle 180 (t=2).
  Realised loss: defer = 5 if failure cycle <= 180 else 0; replace = .95. Engines failing before cycle 120 are excluded
  (none in these subsets); test-set engines use last cycle + RUL as the failure cycle.
Run: python scripts/prepare_real_data.py --raw-dir RAW --out OUT   (requires openpyxl==3.1.5)
The rule texts stored in the outputs are the constants RETAIL_RULE and TURBOFAN_RULE below.
"""
import datetime, hashlib, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
WINDOW = 16; MAXQ = 200; MIN_ACTIVE_WEEKS = 12
UNIT = 60; CHEAP_CYCLE = 60; DESIGN_CYCLES = [66, 72, 78, 84, 90, 96, 102, 108, 114]; DECISION_CYCLE = 120; HORIZON_CYCLE = 180
# Rule texts stored verbatim in retail_instances.json and turbofan_instances.json ('rule' field).
RETAIL_RULE = (
    '(newsvendor): one StockCode x one non-overlapping 16-week window. Week w0..w15 quantities q[0..15].\n'
    '  D0 = (q[0], q[5]) at task times t=-.5, 0; measurement candidates q[6..14] at t=.1..0.9; target demand D = q[15] at t=1.\n'
    '  Eligibility (evaluated on weeks 0..14 only, never on the target week): positive-quantity, non-cancelled product lines; the SKU sells\n'
    '  in >= 12 of weeks 0..14; max weekly quantity in weeks 0..14 <= 200 (the action set is q = 0..200); targets above 200 are dropped\n'
    '  (count reported). The two yearly sheets overlap on 2010-12-01..09 and are de-duplicated. Weeks are Monday-start weeks of the invoice date.')
TURBOFAN_RULE = (
    '(defer vs replace): one engine from FD003-train, FD001-test, FD003-test (FD001-train is calibration only).\n'
    '  Health index HI(c) = mean of sensors 11 and 15 (columns 15, 19 of the file; both rise with wear), each z-scored with\n'
    '  FD001-train statistics, then affinely mapped so that on FD001-train the median HI at cycle 60 is .3 and the median HI\n'
    "  at failure is 1.2 (the synthetic task's threshold). Task time unit = 60 cycles: cheap observation at cycle 60 (t=0),\n"
    '  precise measurement candidates at cycles 66..114 (t=.1..0.9), decision at cycle 120 (t=1), horizon cycle 180 (t=2).\n'
    '  Realised loss: defer = 5 if failure cycle <= 180 else 0; replace = .95. Engines failing before cycle 120 are excluded\n'
    '  (none in these subsets); test-set engines use last cycle + RUL as the failure cycle.')
NON_PRODUCT = {'POST', 'D', 'M', 'C2', 'DOT', 'BANK CHARGES', 'S', 'AMAZONFEE', 'ADJUST', 'ADJUST2', 'PADS', 'TEST001', 'TEST002', 'CRUK', 'B', 'gift_0001_10', 'gift_0001_20', 'gift_0001_30', 'gift_0001_40', 'gift_0001_50', 'SP1002', 'DCGSSBOY', 'DCGSSGIRL'}

def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def retail():
    import openpyxl
    path = RAW / 'online_retail_ii/online_retail_II.xlsx'
    wb = openpyxl.load_workbook(path, read_only=True)
    weekly = defaultdict(lambda: defaultdict(int)); origin = datetime.date(2009, 11, 30)  # Monday of the first week
    # The two yearly sheets overlap on 2010-12-01..2010-12-09 (22,202 identical lines); keep those days from the first sheet only.
    cutoff = datetime.datetime(2010, 12, 10)
    for si, name in enumerate(wb.sheetnames):
        rows = wb[name].iter_rows(values_only=True); next(rows)
        for inv, code, desc, qty, when, price, cust, country in rows:
            if qty is None or qty <= 0 or when is None or str(inv).startswith('C'): continue
            if si > 0 and when < cutoff: continue
            code = str(code).strip()
            if code in NON_PRODUCT or not code[:1].isdigit(): continue
            week = (when.date() - origin).days // 7
            weekly[code][week] += int(qty)
    nweeks = max(w for s in weekly.values() for w in s) + 1
    instances = []; excluded = []
    for code in sorted(weekly):
        series = np.zeros(nweeks, int)
        for w, q in weekly[code].items(): series[w] = q
        for start in range(0, nweeks - WINDOW + 1, WINDOW):
            q = series[start:start + WINDOW]; hist = q[:15]  # eligibility must not look at the target week 15
            if int((hist > 0).sum()) < MIN_ACTIVE_WEEKS or int(hist.max()) > MAXQ: continue
            rec = dict(instance_id=f'{code}:{start}', stock_code=code, start_week=int(start), weeks=q.tolist(),
                       d0=[int(q[0]), int(q[5])], measurements=[int(x) for x in q[6:15]], target=int(q[15]))
            # Outcome-based exclusion: no order in the action set 0..200 can meet a target above 200, so these windows are left out of
            # the main list. This rule looks at the target week; the excluded windows are kept in a
            # separate file for the sensitivity analysis instead of being discarded.
            if int(q[15]) > MAXQ: excluded.append(rec); continue
            instances.append(rec)
    dropped_target_gt200 = sum(1 for code in weekly for start in range(0, nweeks - WINDOW + 1, WINDOW) if (lambda q: int((q[:15] > 0).sum()) >= MIN_ACTIVE_WEEKS and int(q[:15].max()) <= MAXQ and int(q[15]) > MAXQ)(np.array([weekly[code].get(w, 0) for w in range(start, start + WINDOW)])))
    return dict(dropped_target_gt200=dropped_target_gt200, source='UCI Online Retail II (Chen, 2019), https://archive.ics.uci.edu/dataset/502/online+retail+ii', license='CC BY 4.0',
                raw_sha256=sha(path), rule=RETAIL_RULE, n_instances=len(instances),
                n_weeks=int(nweeks), instances=instances), excluded

def retail_gt200(main, excluded):
    """The windows that pass the weeks-0..14 eligibility rule but whose target exceeds the action set."""
    assert len(excluded) == main['dropped_target_gt200']
    return dict(source=main['source'], license=main['license'], raw_sha256=main['raw_sha256'], n_weeks=main['n_weeks'], n_instances=len(excluded),
                rule='Windows eligible on weeks 0..14 (same rule as retail_instances.json) whose week-15 target exceeds 200. Realised loss of order q in 0..200 is '
                     '4(D-q)+ + (q-D)+; the smallest attainable loss is 4(D-200) at q=200.', instances=excluded)

def stw():
    """UCI Sales Transactions Dataset Weekly -> the same 16-week newsvendor windows as retail()."""
    import csv
    path = RAW / 'sales_transactions_weekly/Sales_Transactions_Dataset_Weekly.csv'
    with open(path, newline='') as f:
        rd = csv.reader(f); head = next(rd); cols = [head.index(f'W{w}') for w in range(52)]
        table = {r[0]: np.array([int(r[c]) for c in cols]) for r in rd}
    instances = []; above = 0
    for code in sorted(table):
        series = table[code]
        for start in range(0, len(series) - WINDOW + 1, WINDOW):
            q = series[start:start + WINDOW]; hist = q[:15]
            if int((hist > 0).sum()) < MIN_ACTIVE_WEEKS or int(hist.max()) > MAXQ: continue
            if int(q[15]) > MAXQ: above += 1; continue
            instances.append(dict(instance_id=f'{code}:{start}', stock_code=code, start_week=int(start), weeks=q.tolist(),
                                  d0=[int(q[0]), int(q[5])], measurements=[int(x) for x in q[6:15]], target=int(q[15])))
    return dict(dropped_target_gt200=above, source='UCI Sales Transactions Dataset Weekly (Tan & San Lau, 2014), https://archive.ics.uci.edu/dataset/396/sales+transactions+dataset+weekly',
                license='CC BY 4.0', raw_sha256=sha(path), n_products=len(table), n_weeks=52, n_instances=len(instances),
                rule='Same window slicing and weeks-0..14 eligibility rule as retail_instances.json; windows start at weeks 0, 16, 32 of the 52 recorded weeks.', instances=instances)

def load_cmapss(name):
    a = np.loadtxt(RAW / 'cmapss/CMAPSSData' / f'{name}.txt'); return {int(u): a[a[:, 0] == u] for u in np.unique(a[:, 0])}

def turbofan():
    cal = load_cmapss('train_FD001'); cols = [15, 19]
    allcal = np.vstack(list(cal.values())); mu = allcal[:, cols].mean(0); sd = allcal[:, cols].std(0)
    def raw_hi(x): return float(np.mean((x[cols] - mu) / sd))
    at60 = [raw_hi(e[CHEAP_CYCLE - 1]) for e in cal.values()]; atend = [raw_hi(e[-1]) for e in cal.values()]
    m60, mend = float(np.median(at60)), float(np.median(atend)); b = (1.2 - .3) / (mend - m60); a = .3 - b * m60
    def hi(row): return a + b * raw_hi(row)
    # Measurement noise: residual SD of HI around a per-engine 9-cycle moving average, FD001-train.
    res = []
    for e in cal.values():
        h = np.array([hi(r) for r in e]); k = 9; sm = np.convolve(h, np.ones(k) / k, mode='valid'); res.extend((h[k // 2:k // 2 + len(sm)] - sm).tolist())
    sigma = float(np.std(res))
    instances = []
    for subset in ['train_FD003', 'test_FD001', 'test_FD003']:
        eng = load_cmapss(subset); rul = None
        if subset.startswith('test'): rul = np.loadtxt(RAW / 'cmapss/CMAPSSData' / f'RUL_{subset[5:]}.txt')
        for u, e in eng.items():
            last = int(e[-1, 1]); fail = last if rul is None else last + int(rul[u - 1])
            if last < DECISION_CYCLE or fail <= DECISION_CYCLE: continue  # need observations up to the decision and survival to it
            if last < DESIGN_CYCLES[-1]: continue
            rows = {int(r[1]): r for r in e}
            instances.append(dict(instance_id=f'{subset}:{u}', subset=subset, unit=int(u), failure_cycle=int(fail), last_observed_cycle=last,
                                  cheap=float(hi(rows[CHEAP_CYCLE])), measurements=[float(hi(rows[c])) for c in DESIGN_CYCLES],
                                  hi_at_decision=float(hi(rows[DECISION_CYCLE])) if DECISION_CYCLE in rows else None,
                                  failed_by_horizon=bool(fail <= HORIZON_CYCLE), realised_loss=dict(defer=5. if fail <= HORIZON_CYCLE else 0., replace=.95)))
    return dict(source='NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set (Saxena & Goebel 2008), NASA Prognostics Data Repository mirror https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip',
                license='NASA open data (public, no restrictions stated in readme)', raw_sha256=sha(RAW / 'cmapss/cmapss.zip'),
                calibration=dict(subset='train_FD001', sensor_columns=cols, zscore_mean=mu.tolist(), zscore_sd=sd.tolist(), affine_a=a, affine_b=b, median_hi_cycle60_raw=m60, median_hi_failure_raw=mend, measurement_sigma=sigma),
                rule=TURBOFAN_RULE, unit_cycles=UNIT, cheap_cycle=CHEAP_CYCLE, design_cycles=DESIGN_CYCLES, decision_cycle=DECISION_CYCLE, horizon_cycle=HORIZON_CYCLE,
                n_instances=len(instances), failed_by_horizon_fraction=float(np.mean([i['failed_by_horizon'] for i in instances])), instances=instances)

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Build the processed real-data instance files from the raw downloads.')
    ap.add_argument('--raw-dir', default=str(ROOT / 'data/raw'), help='folder holding the raw downloads (layout in the module docstring)')
    ap.add_argument('--out', required=True, help='output folder; must not exist')
    ap.add_argument('--only', nargs='*', choices=['retail', 'stw', 'turbofan'], help='rebuild only these sources (retail also writes retail_gt200)')
    args = ap.parse_args()
    RAW = Path(args.raw_dir).resolve(); OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=False); only = set(args.only or ()) or {'retail', 'stw', 'turbofan'}
    if 'retail' in only:
        r, ex = retail(); (OUT / 'retail_instances.json').write_text(json.dumps(r, indent=1) + '\n'); print('retail', r['n_instances'], 'weeks', r['n_weeks'])
        g = retail_gt200(r, ex); (OUT / 'retail_gt200_instances.json').write_text(json.dumps(g, indent=1) + '\n'); print('retail_gt200', g['n_instances'])
    if 'stw' in only:
        w = stw(); (OUT / 'stw_instances.json').write_text(json.dumps(w, indent=1) + '\n'); print('stw', w['n_instances'], 'dropped', w['dropped_target_gt200'])
    if 'turbofan' in only:
        t = turbofan(); (OUT / 'turbofan_instances.json').write_text(json.dumps(t, indent=1) + '\n'); print('turbofan', t['n_instances'], 'failed-by-horizon %.3f sigma %.4f' % (t['failed_by_horizon_fraction'], t['calibration']['measurement_sigma']))
