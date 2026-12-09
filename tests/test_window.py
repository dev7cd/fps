# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Position of the cell window (generation.window): no tube nearly tangent to a face."""

import numpy as np
import pytest

from core.fiber import Fiber
from generation import window
from validation import geometric_audit

L = np.array([1.0, 1.0, 1.0])
R = 0.02
CFG = {'fiber_section_type': 'circular', 'section_parameters': {}}


def fiber(fid, pts):
    return Fiber(fid, np.array(pts, dtype=float), R, dict(CFG))


def grazing_fiber():
    """Along x, its surface 1e-6 from the face y = 1 (axis at y = 1 - r - 1e-6): nearly tangent."""
    y = 1.0 - R - 1e-6
    return fiber(1, [(0.1, y, 0.5), (0.4, y, 0.5), (0.7, y, 0.5), (1.05, y, 0.5)])


def test_a_grazing_tube_has_a_low_score():
    s = window.axis_scores([grazing_fiber()], L)
    assert s[1] == pytest.approx(1e-6 / (window.GRAZE_GAP * R))   # y: 1e-6 from tangency
    assert s[2] >= window.SCORE_TARGET


def test_the_offset_removes_the_tangency_and_keeps_the_geometry():
    fibers = [grazing_fiber(), fiber(2, [(0.2, 0.3, 0.1), (0.35, 0.32, 0.4), (0.5, 0.3, 0.7), (0.62, 0.31, 0.95)])]
    before = [f.control_points.copy() for f in fibers]
    choice = window.choose_offset(fibers, L)
    assert choice["score_after"][1] >= window.SCORE_TARGET
    window.apply_offset(fibers, choice["offset"], L)
    assert window.axis_scores(fibers, L) == pytest.approx(choice["score_after"])
    # a common translation modulo the cell: each fiber moved by the offset plus whole periods
    for f, cp in zip(fibers, before):
        d = f.control_points - cp - np.array(choice["offset"])
        assert np.allclose(d, L * np.round(d / L))
        assert np.allclose(d, d[0])
        assert np.all((np.mean(f.control_points, axis=0) >= 0) & (np.mean(f.control_points, axis=0) <= L))


def test_the_rule_is_deterministic_and_clear_layouts_stay_put():
    fibers = [fiber(2, [(0.2, 0.3, 0.1), (0.35, 0.32, 0.4), (0.5, 0.3, 0.7), (0.62, 0.31, 0.95)])]
    choice = window.choose_offset(fibers, L)
    assert choice["offset"] == [0.0, 0.0, 0.0]
    g = [grazing_fiber()]
    assert window.choose_offset(g, L) == window.choose_offset([grazing_fiber()], L)


def test_free_gaps_cover_the_complement_of_the_forbidden_offsets():
    fibers = [grazing_fiber()]
    lo, hi, level, slope, gap = window._segments(fibers)
    a = 1
    args = (lo[:, a], hi[:, a], level[:, a], slope[:, a], gap, L[a])
    gaps = window._free_gaps(*args, 1.0)
    assert gaps
    rng = np.random.default_rng(0)
    for o in rng.uniform(0, 1, 500):
        free = any((o - s) % 1.0 < w for s, w in gaps)
        assert free == (np.min(window._closeness(*args, o)) >= 1.0)


def test_a_tube_grazing_an_edge_is_moved_away():
    """A fiber along z whose surface passes 1e-6 from the edge x = y = 0: faces alone would accept it."""
    c = (R + 1e-6) / np.sqrt(2)
    f = fiber(1, [(c, c, 0.1), (c, c, 0.4), (c, c, 0.7), (c, c, 1.05)])
    assert window.edge_scores([f], L)[2] < 0.01
    choice = window.choose_offset([f], L)
    assert choice["edge_score_after"][2] >= window.SCORE_TARGET
    assert min(choice["score_after"]) >= window.SCORE_TARGET
    window.apply_offset([f], choice["offset"], L)
    assert min(window.edge_scores([f], L) + window.axis_scores([f], L)) >= window.SCORE_TARGET


def test_a_clean_crossing_of_an_edge_is_not_a_tangency():
    """A fiber crossing the edge line x = y = 0 at a right angle meets it transversally."""
    f = fiber(1, [(-0.3, -0.3, 0.5), (-0.1, -0.1, 0.5), (0.1, 0.1, 0.5), (0.3, 0.3, 0.5)])
    assert window.edge_scores([f], L)[2] >= window.SCORE_TARGET


def test_a_fiber_end_nearly_touching_a_face_is_moved_away():
    """A fiber along z ending 1e-6 below the face z = 1: its flat end disc nearly lies in the face.
    The side of the tube crosses no face, so only the end disc criterion sees it."""
    f = fiber(1, [(0.5, 0.5, 0.4), (0.5, 0.5, 0.6), (0.5, 0.5, 0.8), (0.5, 0.5, 1.0 - 1e-6)])
    lo, hi, level, slope, gap = window._segments([f])
    side = slope[:, 2] > 0                      # entries of the tube side (the end entries have slope 0)
    assert np.min(window._closeness(lo[side, 2], hi[side, 2], level[side, 2], slope[side, 2],
                                    gap[side], 1.0, 0.0)) >= window.SCORE_TARGET
    assert window.axis_scores([f], L)[2] < 0.01
    choice = window.choose_offset([f], L)
    assert choice["score_after"][2] >= window.SCORE_TARGET
