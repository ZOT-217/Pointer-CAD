import math

import numpy as np
import pytest

from pcad_extended.representation.normalization import curve_bounds


def arc(start, mid, end):
    def point(degrees):
        angle = math.radians(degrees)
        return dict(x=4 + 2 * math.cos(angle), y=3 + 2 * math.sin(angle), z=0)

    return dict(
        type="Arc3D",
        radius=2,
        center_point=dict(x=4, y=3, z=0),
        start_point=point(start),
        mid_point=point(mid),
        end_point=point(end),
    )


@pytest.mark.parametrize("angles", [(350, 0, 10), (10, 0, 350)])
def test_short_arc_crosses_zero_without_including_circle_center(angles):
    box = np.asarray(curve_bounds(arc(*angles)))
    assert box[:, 0].min() == pytest.approx(4 + 2 * math.cos(math.radians(10)))
    assert box[:, 0].max() == pytest.approx(6)
    assert box[:, 1].min() == pytest.approx(3 - 2 * math.sin(math.radians(10)))


@pytest.mark.parametrize("angles", [(350, 180, 10), (10, 180, 350)])
def test_major_arc_includes_only_swept_cardinal_points(angles):
    box = np.asarray(curve_bounds(arc(*angles)))
    assert box.min(axis=0) == pytest.approx([2, 1])
    assert box.max(axis=0) == pytest.approx([4 + 2 * math.cos(math.radians(10)), 5])
