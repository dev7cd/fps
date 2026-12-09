# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

## @file window.py
#  @brief Position of the periodic cell window, chosen so that no fiber tube nearly touches a cell face.
#  @details A periodic microstructure has no preferred origin. Translating every fiber by the same vector
#  gives the same medium: the distances between fibers, the audit verdict and every statistic stay the
#  same. The position only matters for the CAD export. Where a tube nearly touches a face plane, the
#  Boolean cut leaves a lens or a strip that is much thinner than the mesh size. Gmsh then meshes both
#  sides of that sliver with the same triangles, and the tetrahedral mesher stops ("overlapping
#  facets"). This module picks a translation that keeps the tubes away from such contacts.
#
#  Near-tangency measure. Take a segment of a sampled centerline, its unit tangent t and a face
#  normal e_a. Its tube surface comes closest to the planes x_a = k L_a at the levels x_a = k L_a ± r cos(alpha),
#  where sin(alpha) = |t_a|. Let m be the distance from the segment's range of x_a to that set of
#  levels, so m = 0 when the segment crosses a level. The closeness of the segment to a tangency is
#  max(m / (GRAZE_GAP r), |t_a| / sin(GRAZE_ANGLE)). It is below 1 when the tube passes within
#  GRAZE_GAP radii of tangency while almost parallel to the face. The score of an axis is the
#  smallest closeness over all segments. Every periodic image is covered, because the levels are
#  taken for all k. The score of axis a depends only on the a component of the translation, so each
#  axis is optimised on its own.
#
#  Fiber ends. The flat end disc of a fiber (centre e, unit normal t, radius r) reaches along axis a
#  from e_a - r sqrt(1 - t_a^2) to e_a + r sqrt(1 - t_a^2). When one of these two extreme points comes
#  within GRAZE_GAP radii of a face plane, the cut leaves a tiny corner of the fiber end on one side
#  of the cell and not on the other. Each extreme point enters the face score with closeness
#  (distance to the nearest plane x_a = k L_a) / (GRAZE_GAP r).
#
#  Edges. A tube can also nearly touch an edge of the cell (a line where two faces meet): OCC then cuts
#  the two opposite faces differently, and a periodic mesh cannot pair them. For the edges parallel to
#  axis a, take the distance d from a centerline point to the nearest edge line in the plane normal to
#  a, and its rate of change d' along the fiber. The closeness is max(|d - r| / (GRAZE_GAP r),
#  |d'| / sin(GRAZE_ANGLE)): below 1, the tube surface passes within GRAZE_GAP radii of the edge line
#  while hardly approaching or leaving it. This score depends on the two other components of the
#  translation.
#
#  Rule. When every face and edge score is at least 1 without translation, the cell stays put.
#  Otherwise each axis gets N_CANDIDATES candidate offsets: the best one for its faces (centre of the
#  widest interval left free at the best reachable face score, found exactly by bisection, capped at
#  SCORE_CAP), zero, and the best points of a uniform grid of GRID offsets, kept apart from each
#  other. The combination of one candidate per axis that maximises the smallest face and edge score
#  is kept. The rule is deterministic: it uses no random numbers.

import math

import numpy as np

GRAZE_GAP = 0.05                       # in fiber radii
GRAZE_ANGLE = math.radians(5.0)
SCORE_TARGET = 1.0
SCORE_CAP = 3.0
N_CANDIDATES = 24                      # candidate offsets per axis for the joint face/edge search
GRID = 256                             # grid of offsets per axis from which candidates are drawn
EDGE_SUBSAMPLES = 4                    # points per centerline segment in the edge test
WINDOW_RULE = "fps-window-3"


def _segments(fibers):
    """Per-segment arrays: x range (lo, hi), level r cos(alpha), closeness slope |t_a|/sin(angle), gap."""
    lo, hi, level, slope, gap = [], [], [], [], []
    s_max = math.sin(GRAZE_ANGLE)
    for f in fibers:
        p = np.asarray(f.centerline, dtype=float)
        if len(p) < 2:
            continue
        d = np.diff(p, axis=0)
        t = np.abs(d) / np.maximum(np.linalg.norm(d, axis=1), 1e-300)[:, None]
        r = float(f.radius)
        lo.append(np.minimum(p[:-1], p[1:]))
        hi.append(np.maximum(p[:-1], p[1:]))
        level.append(r * np.sqrt(np.maximum(0.0, 1.0 - t * t)))
        slope.append(t / s_max)
        gap.append(np.full(len(d), GRAZE_GAP * r))
        # extreme points of the two flat end discs, as degenerate entries (level 0, slope 0)
        for e, te in ((p[0], t[0]), (p[-1], t[-1])):
            reach = r * np.sqrt(np.maximum(0.0, 1.0 - te * te))
            for x in (e - reach, e + reach):
                lo.append(x[None, :])
                hi.append(x[None, :])
                level.append(np.zeros((1, 3)))
                slope.append(np.zeros((1, 3)))
                gap.append(np.full(1, GRAZE_GAP * r))
    if not lo:
        z = np.zeros((0, 3))
        return z, z, z, z, np.zeros(0)
    return (np.concatenate(lo), np.concatenate(hi), np.concatenate(level), np.concatenate(slope),
            np.concatenate(gap))


def _closeness(lo, hi, level, slope, gap, L, o):
    """Closeness of every segment to a tangency along one axis, for the offset o."""
    m = np.full(len(lo), np.inf)
    for c in (level, -level):
        y_lo = lo + o - c
        y_hi = hi + o - c
        k = np.floor(y_lo / L)
        crosses = y_hi >= (k + 1.0) * L
        dist = np.minimum(y_lo - k * L, (k + 1.0) * L - y_hi)
        m = np.minimum(m, np.where(crosses, 0.0, dist))
    return np.maximum(m / gap, slope)


def _free_gaps(lo, hi, level, slope, gap, L, target):
    """Gaps of [0, L) left by the offsets for which some segment has a closeness below `target`.

    @return list of (start, length), widest first (empty if every offset is forbidden).
    """
    sel = slope < target
    if not np.any(sel):
        return [(0.0, L)]
    lo, hi, level, g = lo[sel], hi[sel], level[sel], gap[sel] * target
    starts = np.concatenate([level - hi - g, -level - hi - g])
    lengths = np.concatenate([hi - lo + 2 * g, hi - lo + 2 * g])
    if np.any(lengths >= L):
        return []
    starts = np.mod(starts, L)
    order = np.argsort(starts)
    starts, ends = starts[order], starts[order] + lengths[order]
    # Sweep the intervals in order of start; an interval can run past L (circular overlap)
    gaps = []
    reach = ends[0]
    for s, e in zip(starts[1:], ends[1:]):
        if s > reach:
            gaps.append((reach, s - reach))
        reach = max(reach, e)
    wrap = starts[0] + L - reach        # gap between the last end and the first start, across L
    if wrap > 0:
        gaps.append((reach % L, wrap))
    gaps.sort(key=lambda g_: -g_[1])
    return gaps


def axis_scores(fibers, L, offset=(0.0, 0.0, 0.0)):
    """!
    @brief Near-tangency score of each axis (smallest closeness of a segment to a tube-face tangency).
    @param fibers Fibers (centerline and radius are used).
    @param L Cell dimensions.
    @param offset Translation applied to every fiber.
    @return list of 3 floats; a score below 1 means a tube passes within GRAZE_GAP radii of tangency
    with a face while almost parallel to it.
    """
    L = np.asarray(L, dtype=float)
    lo, hi, level, slope, gap = _segments(fibers)
    if len(lo) == 0:
        return [math.inf] * 3
    return [float(np.min(_closeness(lo[:, a], hi[:, a], level[:, a], slope[:, a], gap, L[a], offset[a])))
            for a in range(3)]


def _edge_points(fibers):
    """Points along the centerlines (EDGE_SUBSAMPLES per segment), unit tangents, radii."""
    q, t, r = [], [], []
    u = (np.arange(EDGE_SUBSAMPLES) + 0.5) / EDGE_SUBSAMPLES
    for f in fibers:
        p = np.asarray(f.centerline, dtype=float)
        if len(p) < 2:
            continue
        d = np.diff(p, axis=0)
        n = np.linalg.norm(d, axis=1)
        q.append((p[:-1, None, :] + u[None, :, None] * d[:, None, :]).reshape(-1, 3))
        t.append(np.repeat(d / np.maximum(n, 1e-300)[:, None], EDGE_SUBSAMPLES, axis=0))
        r.append(np.full(len(d) * EDGE_SUBSAMPLES, float(f.radius)))
    if not q:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(q), np.concatenate(t), np.concatenate(r)


def _edge_score(q, t, r, L, a, ob, oc):
    """Smallest closeness of the tubes to the edges parallel to axis a, for offsets ob, oc of the others."""
    b, c = [i for i in range(3) if i != a]
    wb = q[:, b] + ob
    wb -= L[b] * np.round(wb / L[b])
    wc = q[:, c] + oc
    wc -= L[c] * np.round(wc / L[c])
    d = np.hypot(wb, wc)
    dprime = np.abs(t[:, b] * wb + t[:, c] * wc) / np.maximum(d, 1e-300)
    close = np.maximum(np.abs(d - r) / (GRAZE_GAP * r), dprime / math.sin(GRAZE_ANGLE))
    return float(np.min(close))


def edge_scores(fibers, L, offset=(0.0, 0.0, 0.0)):
    """!
    @brief Near-tangency score of the tubes with the cell edges parallel to each axis.
    @return list of 3 floats; a score below 1 means a tube surface passes within GRAZE_GAP radii of an
    edge line while hardly approaching or leaving it.
    """
    L = np.asarray(L, dtype=float)
    q, t, r = _edge_points(fibers)
    if len(q) == 0:
        return [math.inf] * 3
    out = []
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        out.append(_edge_score(q, t, r, L, a, offset[b], offset[c]))
    return out


def _axis_candidates(args, L_a):
    """Candidate offsets of one axis with their face score: the best offset for the faces (centre of the
    widest free interval at the best reachable score), zero, and the best points of a uniform grid,
    kept at least L_a / (4 N_CANDIDATES) apart so that the joint search sees several regions."""
    low, high = 0.0, SCORE_CAP                 # nothing is forbidden at target 0
    if _free_gaps(*args, SCORE_CAP):
        low = SCORE_CAP
    else:
        for _ in range(40):
            mid = 0.5 * (low + high)
            if _free_gaps(*args, mid):
                low = mid
            else:
                high = mid
    gaps = _free_gaps(*args, low)
    pool = [0.0] + ([(gaps[0][0] + 0.5 * gaps[0][1]) % L_a] if gaps else [])
    pool += list((np.arange(GRID) + 0.5) * L_a / GRID)
    scores = [float(np.min(_closeness(*args, o))) for o in pool]
    order = np.argsort(scores)[::-1]
    picked = []
    spacing = L_a / (4 * N_CANDIDATES)
    for i in order:
        o = pool[i]
        if all(min(abs(o - q), L_a - abs(o - q)) >= spacing for q in picked):
            picked.append(o)
        if len(picked) == N_CANDIDATES:
            break
    if 0.0 not in picked:
        picked.append(0.0)
    return picked, [float(np.min(_closeness(*args, o))) for o in picked]


def choose_offset(fibers, L):
    """!
    @brief Translation of the cell window that keeps every tube away from a tangency with a face or an edge.
    @return dict with "offset" (3 floats in [0, L)), the face scores ("score_before", "score_after")
    and the edge scores ("edge_score_before", "edge_score_after") per axis.
    """
    L = np.asarray(L, dtype=float)
    lo, hi, level, slope, gap = _segments(fibers)
    q, t, r = _edge_points(fibers)
    if len(lo) == 0:
        inf = [math.inf] * 3
        return {"offset": [0.0, 0.0, 0.0], "score_before": inf, "score_after": inf,
                "edge_score_before": inf, "edge_score_after": inf}
    args = [(lo[:, a], hi[:, a], level[:, a], slope[:, a], gap, L[a]) for a in range(3)]
    face0 = [float(np.min(_closeness(*args[a], 0.0))) for a in range(3)]
    edge0 = [_edge_score(q, t, r, L, a, 0.0, 0.0) for a in range(3)]
    if min(face0 + edge0) >= SCORE_TARGET:
        return {"offset": [0.0, 0.0, 0.0], "score_before": face0, "score_after": face0,
                "edge_score_before": edge0, "edge_score_after": edge0}

    cand = [_axis_candidates(args[a], L[a]) for a in range(3)]
    # edge tables: edge[a][i_b, i_c] for the candidates of the two other axes
    tables = []
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        tab = np.empty((len(cand[b][0]), len(cand[c][0])))
        for i, ob in enumerate(cand[b][0]):
            for j, oc in enumerate(cand[c][0]):
                tab[i, j] = _edge_score(q, t, r, L, a, ob, oc)
        tables.append(tab)
    fx, fy, fz = (np.asarray(cand[a][1]) for a in range(3))
    total = fx[:, None, None]
    for part in (fy[None, :, None], fz[None, None, :],
                 tables[0][None, :, :],        # edges // x: offsets (y, z)
                 tables[1][:, None, :],        # edges // y: offsets (x, z)
                 tables[2][:, :, None]):       # edges // z: offsets (x, y)
        total = np.minimum(total, part)
    i, j, k = np.unravel_index(np.argmax(total), total.shape)
    offset = [cand[0][0][i], cand[1][0][j], cand[2][0][k]]
    if total[i, j, k] <= min(face0 + edge0):
        offset = [0.0, 0.0, 0.0]
    face1 = [float(np.min(_closeness(*args[a], offset[a]))) for a in range(3)]
    edge1 = edge_scores(fibers, L, offset)
    return {"offset": [float(o) for o in offset], "score_before": face0, "score_after": face1,
            "edge_score_before": edge0, "edge_score_after": edge1}


def apply_offset(fibers, offset, L):
    """!
    @brief Translates every fiber by `offset`, then brings each centroid back into the cell.
    """
    from generation.periodicity import PeriodicManager
    offset = np.asarray(offset, dtype=float)
    if not np.any(offset):
        return
    for f in fibers:
        f.control_points = f.control_points + offset
        PeriodicManager.wrap_fiber(f, L)
        f.refresh_geometry()


def describe():
    """Parameters of the rule, stored in the parametric record."""
    return {"rule": WINDOW_RULE, "graze_gap_over_radius": GRAZE_GAP,
            "graze_angle_deg": math.degrees(GRAZE_ANGLE), "score_target": SCORE_TARGET,
            "score_cap": SCORE_CAP}
