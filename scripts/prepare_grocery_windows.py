"""Build the decision instances of the grocery source (Hierarchical Sales Data) from the downloaded raw file.

Source (downloaded by the user, not distributed; terms of use and citation in DATA_NOTICE.md): P. Mancuso, V. Piccialli and
A. M. Sudoso, "Data for: A machine learning approach for forecasting hierarchical time series", Mendeley Data, V1,
doi:10.17632/njdkntcpc9.1 (also UCI Machine Learning Repository, "Hierarchical Sales Data"):
RAW/hierarchical_sales_data/hierarchical_sales_data.csv, fetched by scripts/fetch_grocery_data.sh. Neither the raw file nor
the output of this script is part of the package.

Rules (those of the retail instance of scripts/prepare_real_data.py, applied to daily series):
  * 118 series QTY_B<brand>_<item> (daily units sold, 2014-01-02..2018-12-31); the PROMO_* columns are not used.
  * Days absent from the file (27 store-closure days) count as zero sales.
  * Weekly quantity = sum over Monday-start weeks. Only complete weeks are used: week 0 = 2014-01-06..2014-01-12; the
    partial first (2014-01-02..05) and last (2018-12-31) weeks are dropped, which leaves 260 weeks.
  * Non-overlapping 16-week windows starting at weeks 0, 16, ..., 240 (16 per series; weeks 256..259 unused).
  * Window = weeks q[0..15]; D0 = (q[0], q[5]); measurement candidates q[6..14]; target q[15].
  * Eligibility on weeks 0..14 only, never on the target week: at least 12 weeks with positive sales and max <= 200 (the
    action set is q = 0..200). Windows whose target exceeds 200 are dropped (count reported).
Product code (bootstrap cluster) = 'B<brand>_<item>'; instance_id = '<code>:<start week>'. The output is a deterministic
function of the raw file: 1,722 windows of 117 products, 3 windows dropped for a target above 200.

Run: python scripts/prepare_grocery_windows.py --raw-dir RAW --out OUT     (writes OUT/grocery_instances.json)
     cp OUT/grocery_instances.json data/processed/
"""
import csv, datetime, hashlib, json
from pathlib import Path
import numpy as np

WINDOW = 16; MAXQ = 200; MIN_ACTIVE_WEEKS = 12
WEEK0 = datetime.date(2014, 1, 6); N_WEEKS = 260
RAW_NAME = 'hierarchical_sales_data/hierarchical_sales_data.csv'
RAW_SHA256 = '0dfd4a5bf801bf79ddb5fb1f6bc8d023487c36dd6a2a70b312cdfa9fa6568d83'
# Rule text stored verbatim in grocery_instances.json ('rule' field).
RULE = ('(newsvendor, grocery source): one product x one non-overlapping 16-week window of Monday-start complete weeks '
        '(week 0 = 2014-01-06; 260 weeks). Daily units summed per week; days absent from the file count as zero. '
        'D0 = (q[0], q[5]); candidates q[6..14]; target q[15]. Eligibility on weeks 0..14 only: >= 12 active weeks and max <= 200; '
        'targets above 200 are dropped (count reported). PROMO columns unused.')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def weekly_table(path):
    """{product code: weekly quantities of the 260 complete weeks} from the daily QTY_* columns."""
    with open(path, newline='') as f:
        rd = csv.reader(f); head = next(rd)
        cols = [(i, h[len('QTY_'):]) for i, h in enumerate(head) if h.startswith('QTY_')]
        table = {code: np.zeros(N_WEEKS, int) for _, code in cols}
        for row in rd:
            day = datetime.date.fromisoformat(row[0]); w = (day - WEEK0).days // 7
            if w < 0 or w >= N_WEEKS: continue
            for i, code in cols: table[code][w] += int(row[i])
    return table


def windows(table):
    """Eligible windows in the order (brand, item, start week); returns (instances, dropped for target > 200, windows considered)."""
    instances = []; above = 0; considered = 0
    for code in sorted(table, key=lambda c: (int(c.split('_')[0][1:]), int(c.split('_')[1]))):
        series = table[code]
        for start in range(0, N_WEEKS - WINDOW + 1, WINDOW):
            considered += 1
            q = series[start:start + WINDOW]; hist = q[:15]
            if int((hist > 0).sum()) < MIN_ACTIVE_WEEKS or int(hist.max()) > MAXQ: continue
            if int(q[15]) > MAXQ: above += 1; continue
            instances.append(dict(instance_id=f'{code}:{start}', stock_code=code, start_week=int(start), weeks=q.tolist(),
                                  d0=[int(q[0]), int(q[5])], measurements=[int(x) for x in q[6:15]], target=int(q[15])))
    return instances, above, considered


def build(path):
    if sha(path) != RAW_SHA256: raise SystemExit(f'{path}: SHA-256 differs from the recorded raw file')
    table = weekly_table(path); instances, above, considered = windows(table)
    return dict(dropped_target_gt200=above, source='Mancuso, Piccialli & Sudoso, Hierarchical Sales Data, doi:10.17632/njdkntcpc9.1',
                license='CC BY-NC 3.0 (Mendeley Data; UCI lists CC BY 4.0) - not redistributed', raw_sha256=RAW_SHA256, rule=RULE,
                n_products=len(table), n_weeks=N_WEEKS, windows_considered=considered, n_instances=len(instances), instances=instances)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--raw-dir', required=True, help='folder that holds ' + RAW_NAME); ap.add_argument('--out', required=True, help='new or empty output folder')
    a = ap.parse_args(); out = Path(a.out) / 'grocery_instances.json'
    if out.exists(): raise SystemExit(f'{out} exists')
    d = build(Path(a.raw_dir) / RAW_NAME); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(d, indent=1) + '\n')
    print('grocery', d['n_instances'], 'windows;', 'dropped_target_gt200', d['dropped_target_gt200'], 'considered', d['windows_considered'], 'sha256', sha(out))
