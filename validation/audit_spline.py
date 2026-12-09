# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

## @file audit_spline.py
#  @brief Spline quantities of the final audit, computed without geometry/spline.py.
#  @details The generator and the exports use geometry/spline.py. The audit recomputes the
#  quantities it relies on from the control points alone, with this separate NumPy code, so
#  that an error in one implementation is not silently shared by the other (the tests compare
#  the two). For span s of the uniform Catmull-Rom spline (ghost end points 2 P_0 - P_1 and
#  2 P_{n-1} - P_{n-2}), C(t) = P_s + c t + b t^2 + a t^3 on [0, 1] with
#  c = (P_{s+1} - P_{s-1}) / 2, b = P_{s-1} - 5/2 P_s + 2 P_{s+1} - 1/2 P_{s+2},
#  a = (P_{s+2} - P_{s-1}) / 2 + 3/2 (P_s - P_{s+1}).
#
#  - deviation: on a sampling interval of length h, |C - chord| <= h^2 / 8 max |C''|, with
#    C'' = 2 b + 6 a t affine (maximum norm at an end);
#  - curvature: on a sub-interval of length h, midpoint t_m and A = max |C''|,
#    kappa <= (|C' x C''|(t_m) + 3 h |a| (|C'(t_m)| + A h / 2)) / (|C'(t_m)| - A h / 2)^3;
#  - arc length: 5-point Gauss-Legendre quadrature of |C'| on every sampling interval.

import numpy as np

CURVATURE_SUBDIVISIONS = 64

_X, _W = np.polynomial.legendre.leggauss(5)


def coefficients(cp):
    """!
    @brief Span coefficients (c, b, a), each an array (n - 1, 3), of the spline through cp.
    """
    cp = np.asarray(cp, dtype=float)
    padded = np.vstack([2 * cp[0] - cp[1], cp, 2 * cp[-1] - cp[-2]])
    p0, p1, p2, p3 = padded[:-3], padded[1:-2], padded[2:-1], padded[3:]
    c = 0.5 * (p2 - p0)
    b = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3
    a = 0.5 * (p3 - p0) + 1.5 * (p1 - p2)
    return c, b, a


def deviation(cp, k):
    """!
    @brief Upper bound of the distance between the spline and its k-per-span polyline.
    """
    _c, b, a = coefficients(cp)
    t = np.arange(k + 1) / k
    acc = np.linalg.norm(2 * b[:, None, :] + 6 * a[:, None, :] * t[None, :, None], axis=2)
    return float(np.max(np.maximum(acc[:, :-1], acc[:, 1:])) / (8.0 * k * k))


def curvature_bound(cp, m=CURVATURE_SUBDIVISIONS):
    """!
    @brief Upper bound of the curvature over the whole spline (inf if the speed bound vanishes).
    """
    c, b, a = coefficients(cp)
    h = 1.0 / m
    ta = np.arange(m) * h
    tm = ta + 0.5 * h
    acc_a = np.linalg.norm(2 * b[:, None, :] + 6 * a[:, None, :] * ta[None, :, None], axis=2)
    acc_b = np.linalg.norm(2 * b[:, None, :] + 6 * a[:, None, :] * (ta + h)[None, :, None], axis=2)
    A = np.maximum(acc_a, acc_b)
    v = c[:, None, :] + 2 * b[:, None, :] * tm[None, :, None] + 3 * a[:, None, :] * (tm ** 2)[None, :, None]
    w = 2 * b[:, None, :] + 6 * a[:, None, :] * tm[None, :, None]
    speed = np.linalg.norm(v, axis=2)
    vmin = speed - 0.5 * A * h
    if np.any(vmin <= 0):
        return float('inf')
    cross = np.linalg.norm(np.cross(v, w), axis=2)
    kappa = (cross + 3.0 * h * np.linalg.norm(a, axis=1)[:, None] * (speed + 0.5 * A * h)) / vmin ** 3
    return float(np.max(kappa))


def arc_lengths(cp, k):
    """!
    @brief Cumulative arc length at the k-per-span samples (starts at 0).
    """
    c, b, a = coefficients(cp)
    h = 1.0 / k
    t = (np.arange(k)[:, None] + 0.5 * (_X[None, :] + 1.0)) * h          # (k, 5)
    v = (c[:, None, None, :] + 2 * b[:, None, None, :] * t[None, :, :, None]
         + 3 * a[:, None, None, :] * (t ** 2)[None, :, :, None])          # (n-1, k, 5, 3)
    lengths = 0.5 * h * np.sum(_W[None, None, :] * np.linalg.norm(v, axis=3), axis=2)  # (n-1, k)
    return np.concatenate([[0.0], np.cumsum(lengths.ravel())])
