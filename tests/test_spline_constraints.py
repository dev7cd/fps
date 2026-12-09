# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
The generation and the densification keep every spline centerline admissible (FPS 7.1): radius
of curvature at least min_bend_ratio * r, no contact of a fiber with its own distant parts, and
an audit that passes on what they produce.
"""
import numpy as np
import pytest

from collision.detector import CollisionDetector
from core.config import FiberPackingConfig
from core.fiber import Fiber
from generation.generator import FiberGenerator
from generation.optimizer_dynamic import DynamicOptimizer
from geometry import spline as S
from validation.geometric_audit import audit

RADIUS = 0.02


def _config(**overrides):
    params = dict(box_dims=(1.0, 1.0, 1.0), target_volume_fraction=0.03, fiber_radius=RADIUS,
                  min_clearance=0.0, seed=5, fiber_section_type='circular',
                  section_parameters={'major_radius': RADIUS, 'minor_radius': RADIUS, 'exponent': 2.0},
                  step_length_mean=0.053, min_control_points=30, max_control_points=30,
                  min_bend_ratio=1.25,
                  generation_parameters={'orientation_bias': 'free', 'bias_vectors': None,
                                         'bias_strength': 0.0, 'max_curvature_angle': np.deg2rad(90.0)})
    params.update(overrides)
    return FiberPackingConfig(**params)


def test_walk_respects_the_curvature_limit_and_avoids_itself():
    """Strongly bent walks (turns up to 90 degrees per step): every accepted fiber keeps its
    radius of curvature above 1.25 r and stays clear of itself."""
    cfg = _config()
    det = CollisionDetector(cfg)
    gen = FiberGenerator(cfg, det)
    made = 0
    for fid in range(12):
        f = gen.generate_fiber(fid, check_collisions=False)
        if f is None:
            continue
        made += 1
        assert S.min_curvature_radius(f.control_points) >= 1.25 * RADIUS * (1 - 1e-12)
        assert not det.self_contact(f)
    assert made >= 8


def test_restore_chain_enforces_the_curvature_limit():
    cfg = _config()
    opt = DynamicOptimizer(cfg, CollisionDetector(cfg))
    pts = np.array([[0.1 + 0.053 * k, 0.5, 0.5] for k in range(10)])
    pts[5] += [0.0, 0.05, 0.0]                          # a kink far tighter than allowed
    f = Fiber(1, pts, RADIUS, vars(cfg))
    assert S.min_curvature_radius(f.control_points) < RADIUS
    assert opt._restore_chain(f) is True
    assert S.min_curvature_radius(f.control_points) >= 1.25 * RADIUS * (1 - 1e-12)


def test_relaxation_separates_a_fiber_from_itself():
    """A hairpin whose two legs overlap is pushed apart until it no longer meets itself."""
    cfg = _config()
    det = CollisionDetector(cfg)
    opt = DynamicOptimizer(cfg, det)
    step = cfg.step_length_mean
    leg = [np.array([0.3 + step * k, 0.5, 0.5]) for k in range(8)]
    # U-turn of radius 0.03 (> 1.25 r), then back along a leg 0.06 - 0.02 = 0.04 away: overlap
    turn = [np.array([0.3 + 7 * step + 0.02 * np.sin(a), 0.52 - 0.02 * np.cos(a), 0.5])
            for a in np.linspace(np.pi / 4, 3 * np.pi / 4, 2)]
    back = [np.array([0.3 + step * (7 - k), 0.54, 0.5]) for k in range(8)]
    pts = np.array(leg + turn + back)
    f = Fiber(1, pts, RADIUS, vars(cfg))
    assert det.self_contact(f)
    resolved, residual = opt._relax([f])
    assert resolved, residual
    assert not det.self_contact(f)
    assert S.min_curvature_radius(f.control_points) >= 1.25 * RADIUS * (1 - 1e-12)


def test_generated_rve_passes_the_audit():
    """Placement plus densification on a small dense cell: the audit, which recomputes every bound
    itself, accepts the result."""
    cfg = _config(box_dims=(0.5, 0.5, 0.5), target_volume_fraction=0.12, min_control_points=12,
                  max_control_points=12, injection_per_iteration=10, seed=3,
                  generation_parameters={'orientation_bias': 'free', 'bias_vectors': None,
                                         'bias_strength': 0.0, 'max_curvature_angle': np.deg2rad(60.0)})
    det = CollisionDetector(cfg)
    gen = FiberGenerator(cfg, det)
    fibers = []
    for fid in range(40):
        f = gen.generate_fiber(fid)
        if f is None:
            continue
        from generation.periodicity import PeriodicManager
        group = [f] + [Fiber(f.id, f.control_points + s, f.radius, vars(cfg), is_ghost=True, parent_id=f.id)
                       for s in PeriodicManager.generate_ghosts(f, cfg.box_dims)]
        if det.is_group_valid(group):
            det.add_fibers_group(group)
            fibers.append(f)
    fibers = DynamicOptimizer(cfg, det).optimize_and_fill(fibers)
    res = audit(fibers, cfg.box_dims, 0.0)
    assert res['status'] == 'passed', res['cause']
    assert res['curvature']['min_radius_of_curvature_over_radius'] >= 1.25 * (1 - 1e-9)
