"""Host interval unions in one captured step. Coincidence with Free is not causation."""
from collections import defaultdict


def union(intervals):
    spans = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(end, spans[-1][1])
        else:
            spans.append([start, end])
    return spans


def overlap_ns(spans, gaps):
    """Intersect two sorted unions, counting nested APIs and parallel threads once."""
    i = j = elapsed = 0
    while i < len(spans) and j < len(gaps):
        a, b = spans[i]
        c, d = gaps[j]
        elapsed += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return elapsed


def host_memory(db, steps, free):
    if len(steps) != 1:
        return None
    for table, required in (("PYTORCH_API", {"name", "startNs", "endNs"}),
                            ("STRING_IDS", {"id", "value"})):
        if not required <= {r[1] for r in db.execute(f"PRAGMA table_info({table})")}:
            return None
    _, lo, hi = steps[0]
    gaps = union((max(a, lo), min(b, hi)) for a, b in free)
    groups = defaultdict(list)
    for start, end, name in db.execute("""
        SELECT CAST(p.startNs AS INTEGER), CAST(p.endNs AS INTEGER), s.value
        FROM PYTORCH_API p JOIN STRING_IDS s ON p.name=s.id
        WHERE s.value IN ('aten::empty', 'aten::empty_strided', 'aten::empty_like',
                          'aten::new_empty', 'aten::fill_', 'aten::zero_')
           OR s.value GLOB 'Optimizer.step#*'
    """):
        if start is None or end is None:
            continue
        a, b = max(start, lo), min(end, hi)
        if b <= a:
            continue
        kind = ('optimizer' if name.startswith('Optimizer.step#') else
                'fill' if name in ('aten::fill_', 'aten::zero_') else 'allocation')
        groups[kind].append((a, b))
        if kind != 'optimizer':
            groups['allocation_or_fill'].append((a, b))
    result = {}
    for kind, calls in groups.items():
        spans = union(calls)
        result[kind] = dict(calls=len(calls), union_ms=sum(b-a for a, b in spans)/1e6,
                            free_overlap_ms=overlap_ns(spans, gaps)/1e6,
                            max_ms=max(b-a for a, b in calls)/1e6)
    return result or None
