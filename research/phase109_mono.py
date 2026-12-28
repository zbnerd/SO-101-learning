"""Keep all Cross checks and take only the first side depth. Stop if its evidence is insufficient."""
from unittest.mock import patch

import phase109_cross as cross
import phase109_crosshide as probe


class Mono(cross.Cross):
    camera_order = (270,)


def single(jobs):
    with patch.object(cross,'Cross',Mono):
        return cross.worker(jobs)


def negative(cases):
    # Reuse the three-slot observation harness in order Span, Mono, Cross.
    with patch.object(probe,'Lock',Mono):
        rows = probe.job(cases)
    assert len(rows)==3*len(cases)
    for r in rows:
        if r['controller']=='Mono':
            assert int(r.get('cross_views') or 0)<=1 and not r.get('cross_digest_90')
    return rows
