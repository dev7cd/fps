# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

## @file spline.py
#  @brief Exact geometry of a fiber centerline (uniform Catmull-Rom spline) and the bounds that
#  tie it to its sampled polyline.
#  @details The centerline of a fiber with control points P_0 .. P_{n-1} (n >= 2) is the uniform
#  Catmull-Rom spline through them, with the ghost end points P_{-1} = 2 P_0 - P_1 and
#  P_n = 2 P_{n-1} - P_{n-2}. Span s (between P_s and P_{s+1}) is the cubic
#
#      C_s(t) = d + c t + b t^2 + a t^3,  t in [0, 1],
#      d = P_s,  c = (P_{s+1} - P_{s-1}) / 2,
#      b = P_{s-1} - 5/2 P_s + 2 P_{s+1} - 1/2 P_{s+2},
#      a = (-P_{s-1} + 3 P_s - 3 P_{s+1} + P_{s+2}) / 2.
#
#  This curve is the geometry FPS exports: the CAD path is made of its exact cubic Bezier spans
#  (bezier_spans), and the collision tests, the audit and the voxeliser work on its samples at
#  t = j / k of every span (sample), with k = samples_per_span(control points, radius).
#
#  Bounds used to certify the spline from its samples:
#  - Sampling deviation. On a sub-interval of length h = 1/k, the chord differs from the cubic
#    by at most h^2 / 8 * max |C''|, and C'' is affine in t, so its maximum norm is reached at
#    an end of the sub-interval. deviation_bound returns the largest such value over the fiber:
#    every point of the spline lies within it of the polyline, and conversely.
#  - Curvature. On a sub-interval of length h with midpoint t_m, A = max |C''| (ends),
#    |C'(t)| >= |C'(t_m)| - A h / 2 and, as (C' x C'')' = C' x C''' with C''' = 6 a constant,
#    |C' x C''| <= |C'(t_m) x C''(t_m)| + 3 h |a| (|C'(t_m)| + A h / 2). The quotient of the
#    two is an upper bound of the curvature |C' x C''| / |C'|^3 on the sub-interval (infinite
#    when the speed bound reaches zero). It tends to the exact maximum as h decreases.
#  - Arc length: 5-point Gauss-Legendre quadrature of |C'| on each sampling interval.

import math

import numpy as np
from numba import njit

## Sampling density: the chord of a sampling interval stays below this fraction of the radius.
SAMPLING_CHORD_RATIO = 0.45
## Minimum number of samples per span.
MIN_SAMPLES_PER_SPAN = 4
## Sub-intervals per span used by the curvature bound.
CURVATURE_SUBDIVISIONS = 64
## Version of the centerline rule, recorded in the parametric records and validity records.
CENTERLINE_RULE = 'fps-centerline-2'

_GL_X = np.array([-0.9061798459386640, -0.5384693101056831, 0.0,
                  0.5384693101056831, 0.9061798459386640])
_GL_W = np.array([0.2369268850561891, 0.4786286704993665, 0.5688888888888889,
                  0.4786286704993665, 0.2369268850561891])


@njit(cache=True)
def span_coefficients(cp):
    """!
    @brief Cubic coefficients of every span, ghost end points included.
    @param cp Control points (n, 3), n >= 2.
    @return Array (n - 1, 4, 3): [d, c, b, a] of C_s(t) = d + c t + b t^2 + a t^3.
    """
    n = cp.shape[0]
    out = np.empty((n - 1, 4, 3))
    for s in range(n - 1):
        for x in range(3):
            p1 = cp[s, x]
            p2 = cp[s + 1, x]
            p0 = cp[s - 1, x] if s >= 1 else 2.0 * cp[0, x] - cp[1, x]
            p3 = cp[s + 2, x] if s + 2 <= n - 1 else 2.0 * cp[n - 1, x] - cp[n - 2, x]
            out[s, 0, x] = p1
            out[s, 1, x] = 0.5 * (p2 - p0)
            out[s, 2, x] = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
            out[s, 3, x] = 0.5 * (-p0 + 3.0 * p1 - 3.0 * p2 + p3)
    return out


@njit(cache=True)
def _norm3(x, y, z):
    return math.sqrt(x * x + y * y + z * z)


@njit(cache=True)
def sample(cp, k):
    """!
    @brief Samples the spline at t = j / k (j = 0 .. k - 1) of every span, plus its last point.
    @return Array ((n - 1) k + 1, 3) of points lying on the spline.
    """
    co = span_coefficients(cp)
    ns = co.shape[0]
    out = np.empty((ns * k + 1, 3))
    for s in range(ns):
        for j in range(k):
            t = j / k
            for x in range(3):
                out[s * k + j, x] = co[s, 0, x] + t * (co[s, 1, x] + t * (co[s, 2, x] + t * co[s, 3, x]))
    for x in range(3):
        out[ns * k, x] = cp[cp.shape[0] - 1, x]
    return out


@njit(cache=True)
def deviation_bound(cp, k):
    """!
    @brief Largest distance between the spline and its k-per-span polyline (rigorous upper bound).
    """
    co = span_coefficients(cp)
    h = 1.0 / k
    best = 0.0
    for s in range(co.shape[0]):
        bx = co[s, 2, 0]; by = co[s, 2, 1]; bz = co[s, 2, 2]
        ax = co[s, 3, 0]; ay = co[s, 3, 1]; az = co[s, 3, 2]
        prev = _norm3(2 * bx, 2 * by, 2 * bz)
        for j in range(1, k + 1):
            t = j * h
            cur = _norm3(2 * bx + 6 * ax * t, 2 * by + 6 * ay * t, 2 * bz + 6 * az * t)
            v = h * h / 8.0 * max(prev, cur)
            if v > best:
                best = v
            prev = cur
    return best


@njit(cache=True)
def curvature_bounds(cp, m):
    """!
    @brief Certified upper bound of the curvature on every span (m sub-intervals per span).
    @return Array (n - 1,) of curvature bounds (inf where the speed bound reaches zero).
    """
    co = span_coefficients(cp)
    ns = co.shape[0]
    out = np.zeros(ns)
    h = 1.0 / m
    for s in range(ns):
        cx = co[s, 1, 0]; cy = co[s, 1, 1]; cz = co[s, 1, 2]
        bx = co[s, 2, 0]; by = co[s, 2, 1]; bz = co[s, 2, 2]
        ax = co[s, 3, 0]; ay = co[s, 3, 1]; az = co[s, 3, 2]
        a_norm = _norm3(ax, ay, az)
        worst = 0.0
        for j in range(m):
            ta = j * h
            tb = ta + h
            tm = ta + 0.5 * h
            acc_a = _norm3(2 * bx + 6 * ax * ta, 2 * by + 6 * ay * ta, 2 * bz + 6 * az * ta)
            acc_b = _norm3(2 * bx + 6 * ax * tb, 2 * by + 6 * ay * tb, 2 * bz + 6 * az * tb)
            A = max(acc_a, acc_b)
            vx = cx + 2 * bx * tm + 3 * ax * tm * tm
            vy = cy + 2 * by * tm + 3 * ay * tm * tm
            vz = cz + 2 * bz * tm + 3 * az * tm * tm
            wx = 2 * bx + 6 * ax * tm
            wy = 2 * by + 6 * ay * tm
            wz = 2 * bz + 6 * az * tm
            speed = _norm3(vx, vy, vz)
            vmin = speed - 0.5 * A * h
            if vmin <= 0.0:
                worst = math.inf
                break
            vmax = speed + 0.5 * A * h
            cross = _norm3(vy * wz - vz * wy, vz * wx - vx * wz, vx * wy - vy * wx)
            kappa = (cross + 3.0 * h * a_norm * vmax) / (vmin * vmin * vmin)
            if kappa > worst:
                worst = kappa
        out[s] = worst
    return out


@njit(cache=True)
def arc_lengths(cp, k):
    """!
    @brief Cumulative arc length of the spline at its k-per-span samples.
    @return Array ((n - 1) k + 1,), starting at 0; the last value is the fiber length.
    """
    co = span_coefficients(cp)
    ns = co.shape[0]
    out = np.zeros(ns * k + 1)
    h = 1.0 / k
    total = 0.0
    for s in range(ns):
        cx = co[s, 1, 0]; cy = co[s, 1, 1]; cz = co[s, 1, 2]
        bx = co[s, 2, 0]; by = co[s, 2, 1]; bz = co[s, 2, 2]
        ax = co[s, 3, 0]; ay = co[s, 3, 1]; az = co[s, 3, 2]
        for j in range(k):
            t0 = j * h
            seg = 0.0
            for q in range(5):
                t = t0 + 0.5 * h * (_GL_X[q] + 1.0)
                vx = cx + 2 * bx * t + 3 * ax * t * t
                vy = cy + 2 * by * t + 3 * ay * t * t
                vz = cz + 2 * bz * t + 3 * az * t * t
                seg += _GL_W[q] * _norm3(vx, vy, vz)
            total += 0.5 * h * seg
            out[s * k + j + 1] = total
    return out


def samples_per_span(cp, radius):
    """!
    @brief Samples per span: chords below SAMPLING_CHORD_RATIO * radius, at least MIN_SAMPLES_PER_SPAN.
    @details A pure function of the control points and radius, so that the audit, the exports and
    regenerate.py rebuild the same polyline from a record.
    """
    cp = np.asarray(cp, dtype=float)
    spacing = float(np.max(np.linalg.norm(np.diff(cp, axis=0), axis=1))) if len(cp) > 1 else 0.0
    if not math.isfinite(spacing) or radius <= 0:
        return MIN_SAMPLES_PER_SPAN
    return max(MIN_SAMPLES_PER_SPAN, int(math.ceil(spacing / (SAMPLING_CHORD_RATIO * radius))))


def min_curvature_radius(cp):
    """!
    @brief Certified lower bound of the radius of curvature of the whole spline.
    """
    kappa = float(np.max(curvature_bounds(np.ascontiguousarray(cp, dtype=float), CURVATURE_SUBDIVISIONS)))
    return math.inf if kappa == 0.0 else 1.0 / kappa


def bezier_spans(cp):
    """!
    @brief Exact cubic Bezier control points of every span, for the CAD export.
    @return Array (n - 1, 4, 3): [P_s, P_s + c_s / 3, P_{s+1} - C'_s(1) / 3, P_{s+1}] for span s.
    """
    co = span_coefficients(np.ascontiguousarray(cp, dtype=float))
    d, c, b, a = co[:, 0], co[:, 1], co[:, 2], co[:, 3]
    end = d + c + b + a
    return np.stack([d, d + c / 3.0, end - (c + 2 * b + 3 * a) / 3.0, end], axis=1)
