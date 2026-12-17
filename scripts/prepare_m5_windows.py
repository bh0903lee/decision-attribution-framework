"""Build the decision instances of the M5 source (Walmart unit sales) from the downloaded raw files.

Source (downloaded locally, not distributed): M5 Forecasting - Accuracy competition data (Makridakis, Spiliotis and
Assimakopoulos, International Journal of Forecasting 38(4), 2022; data by Walmart). The files are available on the Kaggle
competition page "M5 Forecasting - Accuracy" after accepting the competition rules, which allow non-commercial use including
academic research and do not allow redistribution. Neither the raw files nor the output of this script are distributed.
The script checks the SHA-256 of the two files it reads (RAW_SHA256 below).
Files read: RAW/sales_train_evaluation.csv (daily unit sales d_1..d_1941 of 30,490 item x store series) and RAW/calendar.csv
(date and Walmart week of every d_k). sell_prices.csv and the event / SNAP columns are not used.

Rules (those of the grocery source, scripts/prepare_grocery_windows.py, applied to the M5 daily series):
  * Weekly quantity = sum over Walmart weeks (Saturday to Friday; calendar column wm_yr_wk). d_1 = 2011-01-29 is a Saturday,
    so week 0 = 2011-01-29..2011-02-04. Only complete weeks: 277 weeks (d_1..d_1939, up to 2016-05-20); the partial last week
    (d_1940, d_1941 = 2016-05-21/22) is dropped. A zero in the file (also on the Christmas closure days) counts as zero sales.
  * Non-overlapping 16-week windows starting at weeks 0, 16, ..., 256 (17 per series; weeks 272..276 unused).
  * Window = weeks q[0..15]; D0 = (q[0], q[5]); measurement candidates q[6..14]; target q[15].
  * Eligibility on weeks 0..14 only, never on the target week: at least 12 weeks with positive sales and max <= 200 (the
    action set is q = 0..200). Windows whose target exceeds 200 are dropped (count reported).
  * Subset (to keep the cost close to that of the grocery source): store CA_1 (the first
    store of the file; --store selects another store, TX_1 and WI_1 in the paper) and the items whose SHA-256(item_id) hex digest, read as an integer, is 0 modulo 10. The rule uses
    only the item identifier; it does not look at sales.
Product code (bootstrap cluster) = '<item_id>_<store_id>' (one series per item, since one store); instance_id =
'<code>:<start week>'. Windows ordered by (code, start week). The output is a deterministic function of the raw files.

Run: python scripts/prepare_m5_windows.py --raw-dir RAW --out OUT [--store TX_1]     (writes OUT/m5_instances.json)
     cp OUT/m5_instances.json data/processed/
"""
import csv, datetime, hashlib, json
from pathlib import Path
import numpy as np

WINDOW = 16; MAXQ = 200; MIN_ACTIVE_WEEKS = 12
N_DAYS = 1941; N_WEEKS = 277; DAY0 = datetime.date(2011, 1, 29)
STORE = 'CA_1'; HASH_MOD = 10
RAW_SHA256 = {'sales_train_evaluation.csv': '4b4a47c44c38380d2a9168216fea8c9ff2f31b1ddb772f8a0995952a038b8aa0',
              'calendar.csv': 'd12b5914ef03e66649adf5dd9e996e6602251c22b7a6af8f1f7e3aa12f8860f5'}
RULE = ('(newsvendor, M5 source): one item of store CA_1 x one non-overlapping 16-week window of complete Walmart weeks '
        '(Saturday-Friday; week 0 = 2011-01-29; 277 weeks). Items: SHA-256(item_id) as integer = 0 mod 10. Daily units summed per week. '
        'D0 = (q[0], q[5]); candidates q[6..14]; target q[15]. Eligibility on weeks 0..14 only: >= 12 active weeks and max <= 200; '
        'targets above 200 are dropped (count reported). Prices, events and SNAP columns unused.')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def selected_item(item_id):
    return int(hashlib.sha256(item_id.encode()).hexdigest(), 16) % HASH_MOD == 0


def check_calendar(path):
    """d_k = DAY0 + k - 1, and the Walmart week changes exactly every 7 days starting at d_1 (Saturday)."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for k, r in enumerate(rows[:N_DAYS]):
        if r['d'] != f'd_{k + 1}' or datetime.date.fromisoformat(r['date']) != DAY0 + datetime.timedelta(days=k): raise SystemExit(f'calendar row {k} unexpected: {r}')
        if k % 7 == 0 and r['weekday'] != 'Saturday': raise SystemExit(f'week {k // 7} does not start on a Saturday')
        if k > 0 and (rows[k - 1]['wm_yr_wk'] != r['wm_yr_wk']) != (k % 7 == 0): raise SystemExit(f'Walmart week boundary not at a Saturday (row {k})')


def weekly_table(path):
    """{code: weekly quantities of the 277 complete weeks} for the selected series; also the number of series of the store."""
    table = {}; n_store = 0
    with open(path, newline='') as f:
        rd = csv.reader(f); head = next(rd)
        if head[:6] != ['id', 'item_id', 'dept_id', 'cat_id', 'store_id', 'state_id'] or head[6] != 'd_1' or head[-1] != f'd_{N_DAYS}': raise SystemExit('unexpected header')
        for row in rd:
            if row[4] != STORE: continue
            n_store += 1
            if not selected_item(row[1]): continue
            x = np.array(row[6:6 + N_WEEKS * 7], int).reshape(N_WEEKS, 7).sum(1)
            table[f'{row[1]}_{row[4]}'] = dict(weeks=x, cat=row[3], dept=row[2])
    return table, n_store


def windows(table):
    instances = []; above = 0; considered = 0
    for code in sorted(table):
        series = table[code]['weeks']
        for start in range(0, N_WEEKS - WINDOW + 1, WINDOW):
            considered += 1
            q = series[start:start + WINDOW]; hist = q[:15]
            if int((hist > 0).sum()) < MIN_ACTIVE_WEEKS or int(hist.max()) > MAXQ: continue
            if int(q[15]) > MAXQ: above += 1; continue
            instances.append(dict(instance_id=f'{code}:{start}', stock_code=code, start_week=int(start), category=table[code]['cat'], weeks=q.tolist(),
                                  d0=[int(q[0]), int(q[5])], measurements=[int(x) for x in q[6:15]], target=int(q[15])))
    return instances, above, considered


def build(raw):
    for name, h in RAW_SHA256.items():
        if sha(raw / name) != h: raise SystemExit(f'{raw / name}: SHA-256 differs from the recorded raw file')
    check_calendar(raw / 'calendar.csv')
    table, n_store = weekly_table(raw / 'sales_train_evaluation.csv'); instances, above, considered = windows(table)
    return dict(dropped_target_gt200=above, source='M5 Forecasting - Accuracy (Walmart; Kaggle 2020), copy: Zenodo doi:10.5281/zenodo.12636070',
                license='Kaggle M5 competition rules (non-commercial use incl. academic research); Zenodo copy labelled CC BY 4.0 - not redistributed',
                raw_sha256=RAW_SHA256, rule=RULE, store=STORE, hash_mod=HASH_MOD, n_series_in_store=n_store, n_products=len(table), n_weeks=N_WEEKS,
                windows_considered=considered, n_instances=len(instances), products_with_windows=len({r['stock_code'] for r in instances}), instances=instances)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--raw-dir', required=True, help='folder that holds sales_train_evaluation.csv and calendar.csv'); ap.add_argument('--out', required=True, help='new or empty output folder')
    ap.add_argument('--store', default='CA_1', help='store_id (default CA_1)')
    a = ap.parse_args()
    STORE = a.store; RULE = RULE.replace('store CA_1', f'store {STORE}')
    out = Path(a.out) / 'm5_instances.json'
    if out.exists(): raise SystemExit(f'{out} exists')
    d = build(Path(a.raw_dir)); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(d, indent=1) + '\n')
    print('m5', d['n_instances'], 'windows of', d['products_with_windows'], 'products;', 'selected series', d['n_products'], 'of', d['n_series_in_store'],
          'dropped_target_gt200', d['dropped_target_gt200'], 'considered', d['windows_considered'], 'sha256', sha(out))
