"""Crossed comparison and partial classes in the primary synthetic conditions (descriptive; Supplementary Material, Section B.8).

Rows: configs/synthetic_components_full.json (enlarged class), configs/synthetic_components_curvature.json (curvature-only
class) and configs/synthetic_components_dispersion.json (dispersion-only class: Poisson and NB(10) counts in inventory, sensor
noise 0.5, 1 and 2 times the nominal value in maintenance), one run home each. Conditions: inventory inv_k0.25_pois_c4 (true
curvature 0.25, Poisson counts, 4:1), maintenance m_k0.15_s0.1 (true curvature 0.15, sensor noise 0.1); 5,000 test
instances each. Per task and class: total = bma_evsi - evsi, D_N = evsi_design_bma_act - evsi, G_C = bma_evsi -
evsi_design_bma_act, G_N = bma_design_evsi_act - evsi, D_C = bma_evsi - bma_design_evsi_act, in units of the development
scale S_d of the task (configuration key 'locked' -> scale_S), with 95% instance-bootstrap intervals (10,000 resamples,
seed 20261123); reading of Table 5b (point estimates); share of instances in which the nominal and the class system choose
the same measurement; mean regret of the no-measurement, nominal, class and true-model systems.

Usage: python analysis/synthetic_components.py --full RUN/synthetic_components_full --curvature RUN/synthetic_components_curvature \
         --dispersion RUN/synthetic_components_dispersion --out OUT/synthetic_components.json
"""
import argparse, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); PKG = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import run_rows  # noqa: E402
SEED, B = 20261123, 10000


def rows_by(home):
    out = {}
    for r in run_rows.load(home):
        if 'method' not in r: continue
        if r.get('status', 'OK') != 'OK': raise ValueError(r)
        out.setdefault(r['condition'], {}).setdefault(r.get('instance_id', r.get('instance')), {})[r['method']] = r
    return out


class Boot:
    def __init__(self, ids):
        u, self.inv = np.unique(np.array([str(i) for i in ids]), return_inverse=True); self.N = np.bincount(self.inv)
        self.idx = np.random.default_rng(SEED).integers(len(u), size=(B, len(u)))

    def eff(self, d, S):
        d = np.asarray(d, float) / S; s = np.bincount(self.inv, weights=d); m = s[self.idx].sum(1) / self.N[self.idx].sum(1)
        return dict(mean=float(d.mean()), interval95=[float(np.quantile(m, .025)), float(np.quantile(m, .975))])


def L(c, ids, m, f='regret'): return np.array([c[i][m][f] for i in ids], float)


def crossed(c, ids, S, b):
    E = lambda a, z: b.eff(L(c, ids, a) - L(c, ids, z), S)
    out = dict(total=E('bma_evsi', 'evsi'), D_N=E('evsi_design_bma_act', 'evsi'), G_C=E('bma_evsi', 'evsi_design_bma_act'),
               G_N=E('bma_design_evsi_act', 'evsi'), D_C=E('bma_evsi', 'bma_design_evsi_act'))
    t = out['total']['mean']
    out['reading'] = ('Gain' if t < 0 else 'Harm') + (': decision model' if out['D_N']['mean'] / t >= .5 else ': measurement rule' if out['G_N']['mean'] / t >= .5 else ': both jointly')
    out['same_week'] = float(np.mean(L(c, ids, 'evsi', 'design_index') == L(c, ids, 'bma_evsi', 'design_index')))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for n in ('full', 'curvature', 'dispersion'): ap.add_argument('--' + n, required=True, help=f'run home of configs/synthetic_components_{n}.json')
    ap.add_argument('--out', required=True); a = ap.parse_args()
    dev = json.load(open(os.path.join(PKG, 'configs', 'synthetic_components_full.json')))['locked']
    out = {}
    for tag, home in (('full', a.full), ('curv', a.curvature), ('noise', a.dispersion)):
        R = rows_by(home)
        for task, cond in (('inventory', 'inv_k0.25_pois_c4'), ('maintenance', 'm_k0.15_s0.1')):
            c = R[cond]; ids = sorted(c); Sd = dev[task]['scale_S']; b = Boot(ids)
            e = crossed(c, ids, Sd, b)
            e.update(n=len(ids), S_d=Sd, mean_regret={m: float(L(c, ids, m).mean()) for m in ('none', 'evsi', 'bma_evsi', 'true_model_bayes')},
                     evsi_minus_none=b.eff(L(c, ids, 'evsi') - L(c, ids, 'none'), Sd))
            out[f'{task}_{tag}'] = e
    json.dump(dict(synthetic=out), open(a.out, 'x'), indent=1)


if __name__ == '__main__':
    main()
