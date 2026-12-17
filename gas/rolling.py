"""Gas-sensor array, rolling audits over the calibration draws (Supplementary Material, Section D.5, Rolling audits).

Each of batches 7, 8 and 9 is audited and the system chosen by each policy is deployed on the next batch. The systems, the
DAF report (daf/daf_report.py with the gas menu) and the policies are those of gas/analyze.py: keep N/N; total-loss choice
(the lower audit loss of N/N and C/C); DAF recommendation; lowest audit loss over the menu; best system in hindsight on the
deployment batch. Per draw the deployment losses of the three steps are pooled with weights equal to the batch sizes; the
output gives the mean over draws (loss x 100), the mean difference DAF - total-loss choice and DAF - keep, the number of
draws in which DAF is lower, equal or higher than the total-loss choice, and the mean loss of each policy per step.

Usage: python gas/rolling.py --losses WORK/losses_draws.npz --meta WORK/run_meta_draws.json --out OUT/gas_rolling.json
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A  # noqa: E402

POL = ("keep", "total_loss", "DAF", "same_menu_argmin", "oracle")
STEPS = (7, 8, 9)


def rolling(Z, price, seeds):
    agg = {p: [] for p in POL}; step = {}
    for s in seeds:
        Sy = {t: A.systems(Z, t, price, s)[0] for t in STEPS + (STEPS[-1] + 1,)}
        menu = [k for k in A.GAS_MENU if k in Sy[STEPS[0]]]
        tot = {p: 0.0 for p in POL}; n = 0
        for ta in STEPS:
            r = A.daf_audit({k: Sy[ta][k] for k in menu}, f"b{ta}")
            a = {k: float(Sy[ta][k].mean()) for k in menu}
            ch = dict(keep="N/N", total_loss="C/C" if a["C/C"] < a["N/N"] else "N/N", DAF=r["recommended"]["system"],
                      same_menu_argmin=min(menu, key=lambda k: (a[k], A.GAS_MENU[k]["order"])),
                      oracle=min(menu, key=lambda k: (Sy[ta + 1][k].mean(), A.GAS_MENU[k]["order"])))
            m = len(Sy[ta + 1]["N/N"]); n += m
            for p in POL:
                L = float(Sy[ta + 1][ch[p]].mean()); tot[p] += m * L
                step.setdefault((ta, p), []).append(L)
        for p in POL: agg[p].append(tot[p] / n)
    d = np.array(agg["DAF"]) - np.array(agg["total_loss"]); k = np.array(agg["DAF"]) - np.array(agg["keep"])
    return dict(pooled_x100={p: round(100 * float(np.mean(agg[p])), 3) for p in POL},
                daf_minus_total_x100=round(100 * float(d.mean()), 3), daf_minus_keep_x100=round(100 * float(k.mean()), 3),
                draws_daf_vs_total_lower_equal_higher=[int((d < -1e-9).sum()), int((abs(d) <= 1e-9).sum()), int((d > 1e-9).sum())],
                steps={f"{ta}->{ta + 1}": {p: round(100 * float(np.mean(step[(ta, p)])), 3) for p in POL} for ta in STEPS})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--losses", required=True); ap.add_argument("--meta", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--prices", nargs="+", type=float, default=[0.005, 0.01])
    a = ap.parse_args()
    A.set_meta(a.meta); Z = dict(np.load(a.losses))
    seeds = A.META["seeds"]
    out = dict(description=__doc__.split("\n\n")[1].replace("\n", " "), seeds=seeds,
               by_price={str(p): rolling(Z, p, seeds) for p in a.prices})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for p, r in out["by_price"].items(): print(p, r["pooled_x100"], r["draws_daf_vs_total_lower_equal_higher"])


if __name__ == "__main__":
    main()
