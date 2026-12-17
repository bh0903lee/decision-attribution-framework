"""Summary of experiment rows (synthetic comparison summaries via design.summarize)."""
from collections import Counter


def analyze(topic, rows):
    if topic != 'daf' or not rows or not any('task' in r for r in rows):
        raise ValueError('Only the finite-grid experiments of this package are supported')
    from .design import summarize
    from . import real  # noqa: F401 (registers the real-data tasks)
    fails = [r for r in rows if r.get('status', 'OK') != 'OK']
    return dict(topic=topic,kind='cross_task_summary',v5=summarize(rows),execution_quality=dict(total_rows=len(rows),valid_rows=len(rows)-len(fails),non_success_rows=len(fails),statuses=dict(Counter(r.get('status','OK') for r in rows)),failures=fails[:50],claim_eligible=not fails),claim_status='descriptive')
