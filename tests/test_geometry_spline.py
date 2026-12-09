# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Exact centerline geometry (geometry/spline.py) and its independent re-implementation used by the
audit (validation/audit_spline.py).

The bounds are checked against a dense evaluation of the spline: the deviation bound must hold
for every dense point and stay tight, the curvature bound must dominate the exact curvature, the
arc length must match a fine polyline, and the Bezier spans given to the CAD kernel must
reproduce the spline exactly.
"""
import numpy as np
import pytest

from geometry import spline as S
from validation import audit_spline as A


def random_walk(seed, n=20, step=0.05, turn=1.2):
    rng = np.random.default_rng(seed)
    pts = [np.zeros(3)]
    d = np.array([1.0, 0.0, 0.0])
    for _ in range(n - 1):
        d = d + turn * rng.normal(size=3) * 0.5
        d /= np.linalg.norm(d)
        pts.append(pts[-1] + step * d)
    return np.array(pts)


def dense_distance_to_polyline(dense, line):
    a = line[:-1]
    ab = line[1:] - a
    ab2 = np.einsum('ij,ij->i', ab, ab)
    best = np.full(len(dense), np.inf)
    for q in range(len(a)):
        t = np.clip((dense - a[q]) @ ab[q] / ab2[q], 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(dense - (a[q] + t[:, None] * ab[q]), axis=1))
    return best


def exact_curvature(cp, n=4001):
    c, b, a = A.coefficients(cp)
    t = np.linspace(0.0, 1.0, n)
    v = c[:, None, :] + 2 * b[:, None, :] * t[None, :, None] + 3 * a[:, None, :] * (t ** 2)[None, :, None]
    w = 2 * b[:, None, :] + 6 * a[:, None, :] * t[None, :, None]
    return np.max(np.linalg.norm(np.cross(v, w), axis=2) / np.linalg.norm(v, axis=2) ** 3)


@pytest.mark.parametrize('seed', range(6))
def test_samples_lie_on_the_spline_and_hit_the_control_points(seed):
    cp = random_walk(seed)
    k = 5
    line = S.sample(cp, k)
    assert line.shape == ((len(cp) - 1) * k + 1, 3)
    np.testing.assert_allclose(line[::k], cp, atol=1e-15)


@pytest.mark.parametrize('seed', range(6))
def test_deviation_bound_holds_and_is_tight(seed):
    cp = random_walk(seed)
    k = S.samples_per_span(cp, 0.02)
    line = S.sample(cp, k)
    bound = S.deviation_bound(cp, k)
    actual = dense_distance_to_polyline(S.sample(cp, 300), line).max()
    assert actual <= bound * (1 + 1e-12)
    assert actual >= 0.5 * bound          # a useful bound, not a loose one


@pytest.mark.parametrize('seed', range(6))
def test_curvature_bound_dominates_the_exact_curvature(seed):
    cp = random_walk(seed)
    exact = exact_curvature(cp)
    bound = np.max(S.curvature_bounds(cp, S.CURVATURE_SUBDIVISIONS))
    assert bound >= exact * (1 - 1e-12)
    # conservative, but not by much even on these very kinked walks (curvature radius down to
    # a few hundredths of the step); at the curvature allowed by FPS the excess is a few percent
    assert bound <= 1.5 * exact
    assert 1.0 / S.min_curvature_radius(cp) == pytest.approx(bound)


def test_straight_spline_has_zero_curvature_and_deviation():
    cp = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]])
    assert S.deviation_bound(cp, 4) < 1e-16
    assert np.max(S.curvature_bounds(cp, 16)) < 1e-12
    assert S.arc_lengths(cp, 4)[-1] == pytest.approx(0.3, abs=1e-15)


@pytest.mark.parametrize('seed', range(4))
def test_arc_length_matches_a_fine_polyline(seed):
    cp = random_walk(seed)
    fine = S.sample(cp, 2000)
    ref = np.sum(np.linalg.norm(np.diff(fine, axis=0), axis=1))
    assert S.arc_lengths(cp, 5)[-1] == pytest.approx(ref, rel=1e-6)
    arc = S.arc_lengths(cp, 5)
    assert np.all(np.diff(arc) > 0)


def test_two_control_points_give_a_segment():
    cp = np.array([[0.0, 0.0, 0.0], [0.3, 0.4, 0.0]])
    line = S.sample(cp, 4)
    np.testing.assert_allclose(line, np.linspace(cp[0], cp[1], 5), atol=1e-15)


def test_samples_per_span_keeps_chords_below_the_ratio():
    cp = random_walk(3, step=0.07)
    r = 0.02
    k = S.samples_per_span(cp, r)
    chords = np.linalg.norm(np.diff(S.sample(cp, k), axis=0), axis=1)
    # chords are about spacing / k; the cubic may bulge a little beyond its control spacing
    assert np.max(chords) <= 1.5 * S.SAMPLING_CHORD_RATIO * r
    assert k >= S.MIN_SAMPLES_PER_SPAN


@pytest.mark.parametrize('seed', range(6))
def test_audit_reimplementation_agrees(seed):
    """The audit recomputes the bounds with separate code: both must agree to rounding."""
    cp = random_walk(seed)
    k = S.samples_per_span(cp, 0.02)
    assert A.deviation(cp, k) == pytest.approx(S.deviation_bound(cp, k), rel=1e-12)
    assert A.curvature_bound(cp) == pytest.approx(np.max(S.curvature_bounds(cp, S.CURVATURE_SUBDIVISIONS)),
                                                  rel=1e-12)
    np.testing.assert_allclose(A.arc_lengths(cp, k), S.arc_lengths(cp, k), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize('seed', range(3))
def test_bezier_spans_reproduce_the_spline(seed):
    """The CAD path is built from these Bezier spans: they must be the spline, span by span."""
    from math import comb
    cp = random_walk(seed)
    spans = S.bezier_spans(cp)
    t = np.linspace(0.0, 1.0, 17)
    basis = np.array([[comb(3, i) * (1 - u) ** (3 - i) * u ** i for i in range(4)] for u in t])
    dense = S.sample(cp, 16)
    for s_idx, bez in enumerate(spans):
        np.testing.assert_allclose(basis @ bez, dense[16 * s_idx:16 * s_idx + 17], atol=1e-14)
