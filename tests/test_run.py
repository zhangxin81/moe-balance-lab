from argparse import Namespace
from collections import deque

from moe_lab.run import initial_layout, update_layout


def test_dynamic_uses_only_past_counts_and_waits_until_interval():
    a = Namespace(experts=8, extra=0, interval=2)
    past = deque([[100, 100, 5, 5, 5, 5, 5, 5]] * 2, maxlen=2)
    layout = initial_layout(a, 2, "dynamic", past)
    # Pick two cold experts sharing a rank: drift can invalidate calibration.
    cold = [e for row in layout for e in row if e not in (0, 1)]
    pair = next(
        (x, y)
        for x in cold
        for y in cold
        if x < y and any(x in row and y in row for row in layout)
    )
    new_counts = [100 if e in pair else 5 for e in range(8)]
    past.extend([new_counts, new_counts])
    assert update_layout(a, 2, "dynamic", past, layout, 1) == layout
    assert update_layout(a, 2, "dynamic", past, layout, 2) != layout
    assert update_layout(a, 2, "static", past, layout, 2) == layout
