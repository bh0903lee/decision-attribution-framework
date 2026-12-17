"""Retail calendar sensitivity analysis; no result or raw-data access at import."""
import itertools
import sys
from pathlib import Path

import numpy as np

from .safety import FROZEN, canonical_hash

if str(FROZEN / 'src') not in sys.path:
    sys.path.insert(0, str(FROZEN / 'src'))
from cohort_analysis import data as frozen_data

CALENDARS = {
    'original': {'train': (0, 16), 'calibration': (32, 48), 'test': (64, 80)},
    'alternative': {'train': (0, 16), 'calibration': (32,), 'test': (48, 64)},
}
WEEKS = (48, 64, 80)


def key(row):
    return (str(row['stock_code']), int(row['start_week']))


def validate_eligible_rows(rows):
    seen = set()
    for row in rows:
        k = key(row)
        if k in seen:
            raise ValueError('Duplicate product/calendar record')
        seen.add(k)
        if row['source'] != 'retail':
            raise ValueError('calendar sensitivity accepts retail only')
        if k[1] < 0 or k[1] % 16:
            raise ValueError('Invalid start week')
        values = np.asarray(row['weeks'], float)
        if values.shape != (16,) or not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.floor(values)):
            raise ValueError('Sixteen finite nonnegative integer weekly quantities required')
        if not frozen_data.eligible(values[:6]):
            raise ValueError('Parser supplied an ineligible window')


def select_panel(rows, calendar):
    """Relabel every eligible window, then reuse the exact frozen CAPS sampler."""
    if calendar not in CALENDARS:
        raise ValueError('Unknown calendar')
    relabeled = []
    for row in rows:
        role = frozen_data.product_split('retail', row['stock_code'])
        split = role if row['start_week'] in CALENDARS[calendar][role] else 'unused'
        relabeled.append({**row, 'split': split})
    return frozen_data.sampled_splits(relabeled)


def panel_description(rows):
    return {
        split: {'products': sorted({r['stock_code'] for r in rows if r['split'] == split}),
                'windows': [list(k) for k in sorted(key(r) for r in rows if r['split'] == split)]}
        for split in frozen_data.CAPS
    }


def build_manifest(rows):
    """No policy evaluation: only eligibility, split membership, and calendar keys."""
    validate_eligible_rows(rows)
    panels = {name: select_panel(rows, name) for name in CALENDARS}
    desc = {name: panel_description(rr) for name, rr in panels.items()}
    original = {key(r) for r in panels['original']}
    alternative = {key(r) for r in panels['alternative']}
    common = sorted(set(desc['original']['test']['products']) & set(desc['alternative']['test']['products']))
    test_keys = {key(r) for rr in panels.values() for r in rr if r['split'] == 'test'}
    def complete(weeks):
        return [p for p in common if all((p, w) in test_keys for w in weeks)]
    complete_all = complete(WEEKS)
    manifest = {
        'protocol_id': 'calendar-sensitivity-v0.3', 'hash_prefix': frozen_data.PREFIX,
        'caps': dict(frozen_data.CAPS), 'calendars': CALENDARS,
        'panels': desc,
        'intersection': [list(k) for k in sorted(original & alternative)],
        'original_only': [list(k) for k in sorted(original - alternative)],
        'alternative_only': [list(k) for k in sorted(alternative - original)],
        'common_test_products': common,
        'complete_48_64_80_products': complete_all,
        'excluded_from_complete_products': sorted(set(common) - set(complete_all)),
        'pairwise_products': {f'{a}_{b}': complete((a, b)) for a, b in itertools.combinations(WEEKS, 2)},
        'calendar_products': {str(w): complete((w,)) for w in WEEKS},
        'eligibility': 'Frozen parser: at least four positive initial weeks and initial maximum <= 200',
        'weighting': 'Equal product weights; paired complete cases for each reported calendar comparison',
        'missing_week_rule': 'Exclude a product from a comparison if any required calendar is ineligible or absent',
        'policy_evaluated': False,
    }
    # Canonicalize tuples so serialization and a later reconstruction compare identically.
    import json
    return json.loads(json.dumps(manifest))


def evaluated_union(rows):
    """One evaluation for each product/start; train/cal memberships stay separate."""
    unique = {}
    for name in CALENDARS:
        for row in select_panel(rows, name):
            k = key(row)
            if k in unique and unique[k]['weeks'] != row['weeks']:
                raise ValueError('Conflicting repeated record')
            unique[k] = row
    return [unique[k] for k in sorted(unique)]


def paired_bootstrap_means(values, resamples=10000, seed=990001):
    """Rows are products; one sampled index vector selects every calendar column."""
    values = np.asarray(values, float)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError('A nonempty finite product by calendar matrix is required')
    if not isinstance(resamples, int) or resamples < 1:
        raise ValueError('Positive integer resamples required')
    rng = np.random.default_rng(seed)
    out = np.empty((resamples, values.shape[1]))
    for start in range(0, resamples, 128):
        ix = rng.integers(len(values), size=(min(128, resamples - start), len(values)))
        out[start:start + len(ix)] = values[ix].mean(axis=1)
    return out


def summarize_values(values, scale, own_scale, resamples, seed, confidence=0.9875):
    values = np.asarray(values, float)
    if not len(values):
        return {'status': 'not_evaluable', 'reason': 'No complete products', 'n_products': 0}
    sampled = paired_bootstrap_means(values, resamples, seed)
    tail = (1 - confidence) / 2
    means = values.mean(axis=0)
    ci = np.quantile(sampled, [tail, 1 - tail], axis=0, method='linear').T
    scales = {'common_original_S_train': scale, 'procedure_S_train': own_scale}
    normalized = {}
    for name, s in scales.items():
        valid = np.isfinite(s) and s > 1e-6
        normalized[name] = {'denominator': float(s), 'status': 'defined' if valid else 'not_evaluable',
                            'mean': (means / s).tolist() if valid else None,
                            'ci': (ci / s).tolist() if valid else None}
    return {'status': 'evaluated', 'n_products': len(values), 'absolute_mean': means.tolist(),
            'absolute_ci': ci.tolist(), 'normalized': normalized, 'confidence_level': confidence,
            'inference': 'Descriptive paired percentile product bootstrap, conditional on train/calibration'}


def summarize(evaluated, manifest, resamples=10000, seed=2026101511):
    """P/N main analysis; selected-constant analyses are explicitly separate."""
    lookup = {}
    for r in evaluated:
        k = key(r)
        if k in lookup:
            raise ValueError('Duplicate evaluated record')
        for arm in ('P', 'N'):
            for name in ('loss', 'none_loss'):
                value = r['arms'][arm][name]
                if not np.isfinite(value) or value < 0:
                    raise ValueError('Invalid loss')
        lookup[k] = r
    expected = {tuple(k) for panel in manifest['panels'].values() for split in panel.values() for k in split['windows']}
    if set(lookup) != expected:
        raise ValueError('Evaluation grid must match the frozen manifest exactly')
    scales, constants = {}, {}
    for name, panel in manifest['panels'].items():
        train = [lookup[tuple(k)] for k in panel['train']['windows']]
        cal = [lookup[tuple(k)] for k in panel['calibration']['windows']]
        if not train or not cal:
            raise ValueError('Training and calibration must both be nonempty')
        scales[name] = float(np.mean([r['arms']['P']['none_loss'] for r in train]))
        constants[name] = 'N' if np.mean([r['arms']['N']['loss'] - r['arms']['P']['loss'] for r in cal]) < 0 else 'P'
    common_scale = scales['original']
    def matrix(products, weeks, arm='N'):
        return np.array([[lookup[(p, w)]['arms'][arm]['loss'] - lookup[(p, w)]['arms']['P']['loss']
                          for w in weeks] for p in products], dtype=float).reshape(len(products), len(weeks))
    def summary(x, own='original', offset=0):
        return summarize_values(x, common_scale, scales[own], resamples, seed + offset)
    complete = manifest['complete_48_64_80_products']
    x = matrix(complete, WEEKS)
    # Same products in all six columns: three levels plus all three later-minus-earlier contrasts.
    joint = np.column_stack([x, x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 2] - x[:, 1]])
    main = summary(joint)
    main['columns'] = ['48_N_minus_P', '64_N_minus_P', '80_N_minus_P',
                       '64_minus_48', '80_minus_48', '80_minus_64']
    pairwise = {}
    for index, (a, b) in enumerate(itertools.combinations(WEEKS, 2)):
        pp = manifest['pairwise_products'][f'{a}_{b}']
        xx = matrix(pp, (a, b))
        pairwise[f'{a}_{b}'] = summary(np.column_stack([xx, xx[:, 1] - xx[:, 0]]), offset=10 + index)
        pairwise[f'{a}_{b}']['columns'] = [str(a), str(b), f'{b}_minus_{a}']
    calendar = {str(w): summary(matrix(manifest['calendar_products'][str(w)], (w,)), offset=20 + i)
                for i, w in enumerate(WEEKS)}
    full, selected = {}, {}
    for i, name in enumerate(CALENDARS):
        panel = manifest['panels'][name]['test']
        products = panel['products']
        by_product = {p: [] for p in products}
        for p, w in panel['windows']:
            by_product[p].append(lookup[(p, w)])
        # A product with two available windows has the same weight as one with a single window.
        values = np.array([[np.mean([r['arms']['N']['loss'] - r['arms']['P']['loss'] for r in by_product[p]])]
                           for p in products]).reshape(len(products), 1)
        full[name] = summary(values, own=name, offset=30 + i)
        full[name]['interpretation'] = 'Procedure sensitivity including changed product composition; equal products'
        arm = constants[name]
        own_test_weeks = CALENDARS[name]['test']
        constant_common = summary(matrix(complete, own_test_weeks, arm), own=name, offset=40 + i)
        constant_common['columns'] = [f'{w}_constant_minus_P' for w in own_test_weeks]
        selected[name] = {'chosen_arm': arm,
                          'selection': 'Calibration window mean N-P < 0 chooses N; ties choose P',
                          'common_complete_own_test_calendar_constant_minus_P': constant_common}
        constant_values = values if arm == 'N' else np.zeros_like(values)
        selected[name]['full_panel_constant_minus_P'] = summary(constant_values, own=name, offset=50 + i)
    return {'protocol_id': 'calendar-sensitivity-v0.3', 'scientific_scope': 'Descriptive calendar sensitivity, not independent replication',
            'manifest_sha256': canonical_hash(manifest), 'S_train': scales,
            'train_calibration_conditional': True, 'refit_in_bootstrap': False,
            'resamples': resamples, 'seed': seed, 'quantile_method': 'linear',
            'primary_common_complete_panel': main, 'pairwise_common_panels': pairwise,
            'calendar_common_panels': calendar, 'full_panel_procedure_sensitivity': full,
            'calibration_selected_constant': selected,
            'reading': None}
