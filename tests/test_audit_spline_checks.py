# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Checks of the audit on the spline tube (FPS 7.1): folds, self-contact at zero shift, and the
spline-to-sample bound subtracted from every clearance.

Each case is built so that the expected verdict is known in closed form or by a dense
evaluation of the spline, independent of the audit's own sampling.
"""
import math

import numpy as np
import pytest

from core.fiber import Fiber
from geometry import spline as S
from validation.geometric_audit import audit

CFG = {'fiber_section_type': 'circular', 'section_parameters': {}}
BOX = (1.0, 1.0, 1.0)

# Fiber 18 of the dilute example record shipped with FPS 7.0.0 (examples/RVE_05_parametric.json,
# seed 42). Its spline folds (radius of curvature about 0.68 r) and two parts of it, 1.2 apart
# along the arc, overlap by about 6e-4. FPS 7.0.0 audited neither.
FIBER_18_V700 = np.array([
    [0.974442038984, 0.039319383033, 0.986892202538],
    [0.922868212454, 0.049848710794, 0.980705630471],
    [0.893187314449, 0.068850662097, 0.941120656803],
    [0.850397996714, 0.083858958472, 0.913682994226],
    [0.810780834278, 0.102456559352, 0.883789689255],
    [0.758601481487, 0.111746115406, 0.883928579793],
    [0.705891828131, 0.116327866483, 0.887043062115],
    [0.671718404754, 0.111346311635, 0.927247057513],
    [0.648245008586, 0.102467179339, 0.973928538660],
    [0.618733200312, 0.092837817307, 1.016885826275],
    [0.569341107275, 0.088115062620, 1.035516895314],
    [0.524059903866, 0.114776954702, 1.042427476222],
    [0.483103695713, 0.147612996304, 1.049733869703],
    [0.440053796011, 0.178506520630, 1.048595322259],
    [0.395833262290, 0.163615271834, 1.023459787516],
    [0.348483446195, 0.142912279737, 1.011696240687],
    [0.300321535353, 0.142150951752, 0.989586271811],
    [0.286522766320, 0.107671663212, 0.951773937383],
    [0.258801595016, 0.114873850651, 0.907179485288],
    [0.238950394010, 0.120183614232, 0.858325250780],
    [0.213069923305, 0.106820752918, 0.814046190564],
    [0.187152751348, 0.072108915516, 0.783511152626],
    [0.143388664129, 0.062072721850, 0.755351261174],
    [0.096057139824, 0.039191453914, 0.748630071951],
    [0.044317217964, 0.028249757285, 0.745128677827],
    [-0.000561341358, 0.056309278806, 0.742375831081],
    [-0.040105612031, 0.072391019334, 0.710965191506],
    [-0.080397312025, 0.095042894420, 0.685033136695],
    [-0.122792634931, 0.126439459585, 0.690121583561],
    [-0.171227692641, 0.147913777236, 0.688743590046]
])


def fiber(fid, cp, r):
    return Fiber(fid, np.asarray(cp, dtype=float), r, dict(CFG))


def helix(turns, radius, pitch, center=(0.5, 0.5, 0.3), per_turn=24):
    t = np.linspace(0.0, 2 * np.pi * turns, int(per_turn * turns) + 1)
    c = np.asarray(center)
    return np.column_stack([c[0] + radius * np.cos(t), c[1] + radius * np.sin(t),
                            c[2] + pitch * t / (2 * np.pi)])


def test_v700_example_fiber_is_refused():
    res = audit([fiber(18, FIBER_18_V700, 0.02)], BOX, 0.0)
    assert res['status'] == 'failed'
    assert res['curvature']['min_radius_of_curvature_over_radius'] < 1.0
    assert 'folds' in res['cause']


def test_sharp_corner_folds_the_tube():
    """90-degree turn at a control point with step 0.1: the spline bends tighter than r = 0.05."""
    cp = [(0.2, 0.5, 0.5), (0.3, 0.5, 0.5), (0.4, 0.5, 0.5), (0.4, 0.6, 0.5), (0.4, 0.7, 0.5)]
    assert S.min_curvature_radius(np.array(cp)) < 0.05
    res = audit([fiber(1, cp, 0.05)], BOX, 0.0)
    assert res['status'] == 'failed' and 'folds' in res['cause']


def test_gentle_bend_passes_and_reports_its_curvature():
    cp = [(0.2, 0.5, 0.5), (0.3, 0.5, 0.5), (0.4, 0.52, 0.5), (0.5, 0.56, 0.5), (0.6, 0.62, 0.5)]
    res = audit([fiber(1, cp, 0.02)], BOX, 0.0)
    assert res['status'] == 'passed', res['cause']
    ratio = res['curvature']['min_radius_of_curvature_over_radius']
    assert ratio == pytest.approx(S.min_curvature_radius(np.array(cp)) / 0.02, rel=1e-9)


@pytest.mark.parametrize('pitch, expected', [(0.05, 'failed'), (0.08, 'passed')])
def test_self_contact_of_a_helix(pitch, expected):
    """Helix of radius 0.15 (curvature radius > 0.15 >> r): consecutive turns are `pitch` apart,
    so the tube of radius 0.03 meets itself exactly when the pitch is below 2 r = 0.06."""
    r = 0.03
    cp = helix(1.6, 0.15, pitch)
    res = audit([fiber(1, cp, r)], BOX, 0.0)
    assert res['status'] == expected, res['cause']
    if expected == 'failed':
        assert res['responsible_pair']['kind'] == 'self (zero shift)'
        assert 'self-intersection' in res['cause']
        assert res['min_clearance'] == pytest.approx(pitch - 2 * r, abs=2e-3)


def test_clearance_is_a_lower_bound_of_the_spline_gap():
    """Two curved fibers bent towards each other: the audited clearance never exceeds the gap
    between the splines measured densely, and is below it by at most the two deviation bounds."""
    r = 0.02
    a = np.array([(0.1, 0.40, 0.5), (0.3, 0.40, 0.5), (0.45, 0.455, 0.5), (0.6, 0.40, 0.5), (0.8, 0.40, 0.5)])
    b = a.copy()
    b[:, 1] = 1.0 - b[:, 1] - 0.08         # mirror image, bumps facing each other
    fa, fb = fiber(1, a, r), fiber(2, b, r)
    res = audit([fa, fb], BOX, 0.0)
    da, db = S.sample(a, 400), S.sample(b, 400)
    true_gap = np.min(np.linalg.norm(da[:, None, :] - db[None, :, :], axis=2)) - 2 * r
    assert res['min_clearance'] <= true_gap + 1e-12
    assert res['min_clearance'] >= true_gap - (fa.sampling_deviation + fb.sampling_deviation) - 1e-6


def test_closest_pairs_are_listed_in_order():
    r = 0.02
    fs = [fiber(i + 1, [(0.1, 0.2 + 0.05 * i, 0.5), (0.5, 0.2 + 0.05 * i, 0.5), (0.9, 0.2 + 0.05 * i, 0.5)], r)
          for i in range(4)]
    res = audit(fs, BOX, 0.0)
    gaps = [c['clearance'] for c in res['closest_pairs']]
    assert gaps == sorted(gaps)
    assert gaps[0] == pytest.approx(0.05 - 2 * r, abs=1e-12)
