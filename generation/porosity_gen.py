# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
generation/porosity_gen.py
Optimised porosity generator.
"""

import itertools
import numpy as np
import logging
from typing import List, Tuple, Optional
from core.config import FiberPackingConfig
from core.void import Void
from core.fiber import Fiber

## @var logger
#  @brief Logger for the porosity generation module.
logger = logging.getLogger(__name__)


def _point_polyline_distance(p: np.ndarray, line: np.ndarray) -> float:
    """!
    @brief Exact distance from a point to a polyline (closest point on each segment).
    @param p Point (3,).
    @param line Polyline (n, 3).
    @return float
    """
    a = line[:-1]
    ab = line[1:] - a
    ab2 = np.einsum('ij,ij->i', ab, ab)
    t = np.clip(np.einsum('ij,ij->i', p - a, ab) / np.where(ab2 > 0, ab2, 1.0), 0.0, 1.0)
    q = a + t[:, None] * ab
    return float(np.sqrt(np.min(np.einsum('ij,ij->i', q - p, q - p))))

def void_gap(config) -> float:
    """!
    @brief Smallest gap between a pore and a fiber, another pore or a cell face.
    @details config.void_gap when given, otherwise the cushion the densifier leaves between
    fibers (densifier_margin * fiber_radius). Two surfaces closer than the sag of the surface
    triangles cannot be meshed; the default keeps pores as far apart as the fibers.
    """
    gap = getattr(config, 'void_gap', None)
    if gap is None:
        gap = getattr(config, 'densifier_margin', 0.0) * config.fiber_radius
    return float(gap)


class PorosityGenerator:
    """!
    @class PorosityGenerator
    @brief Generates spherical void inclusions within the RVE.
    @details Implements an optimized RSA (Random Sequential Adsorption) algorithm
    with periodic boundary conditions and collision detection against fibers.
    """

    def __init__(self, config: FiberPackingConfig):
        """!
        @brief Initializes the porosity generator.
        @param config Configuration object containing domain and porosity parameters.
        """
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.box_dims = np.array(config.box_dims)
        self.gap = void_gap(config)

    def generate_voids(self, existing_fibers: List[Fiber]) -> List[Void]:
        """!
        @brief Main generation loop using an optimized RSA algorithm.
        @param existing_fibers List of fibers already present in the domain.
        @return A list of generated Void objects.
        """
        if not self.config.generate_porosity:
            return []

        target_vf = self.config.target_void_fraction
        box_vol = self.config.box_volume
        target_vol = box_vol * target_vf

        current_vol = 0.0
        voids: List[Void] = []
        void_id_counter = 0

        logger.info(f"Porosity generation: target {target_vf*100:.1f}% ({target_vol:.4e} m3), gap {self.gap:.3e}")

        # Configuration
        mean_r = self.config.void_radius_mean
        std_r = self.config.void_radius_std

        # Pre-compute the fiber data for optimisation
        fiber_data = []
        for fib in existing_fibers:
            # Use the fiber centerline directly
            centerline = fib.centerline
            radius = fib.envelope_radius  # spline tube, not only its samples

            # Compute BBox for optimisation
            min_pt = np.min(centerline, axis=0) - radius
            max_pt = np.max(centerline, axis=0) + radius

            fiber_data.append({
                'centerline': centerline,
                'radius': radius,
                'bbox_min': min_pt,
                'bbox_max': max_pt
            })

        # Algorithm parameters
        max_attempts = 30000
        attempts = 0
        consecutive_failures = 0

        while current_vol < target_vol and attempts < max_attempts:
            attempts += 1

            # 1. Adaptive radius generation
            if consecutive_failures > 50:
                # Progressive radius reduction after failures
                radius_factor = max(0.3, 1.0 - consecutive_failures / 200.0)
                radius = self.rng.normal(mean_r * radius_factor, std_r * radius_factor)
            else:
                radius = self.rng.normal(mean_r, std_r)

            radius = max(radius, mean_r * 0.2)  # Lower bound

            # 2. Position generation: the pore stays inside the cell, at least `gap` from every face
            # (a pore nearly tangent to a face leaves a matrix film thinner than any mesh element)
            if np.any(self.box_dims - 2 * (radius + self.gap) <= 0):
                consecutive_failures += 1
                continue
            center = self.rng.uniform(radius + self.gap, self.box_dims - radius - self.gap)

            # 3. Optimised periodicity handling
            candidates = self._create_periodic_images_fast(center, radius, void_id_counter)

            if not candidates:
                consecutive_failures += 1
                continue

            # 4. Optimised collision check
            is_valid = True

            # A. Void-void test (vectorised)
            if voids and not self._check_void_void_collision_fast(candidates, voids):
                is_valid = False

            # B. Void-fiber test (only if void-void is OK)
            if is_valid and fiber_data:
                if not self._check_void_fiber_collision_fast(candidates, fiber_data):
                    is_valid = False

            # 5. Registration
            if is_valid:
                voids.extend(candidates)
                vol_added = (4/3) * np.pi * (radius**3)
                current_vol += vol_added
                void_id_counter += 1
                consecutive_failures = 0

                if len(voids) % 100 == 0:
                    logger.debug(f"Porosity: {current_vol/box_vol:.2%} ({len(voids)} voids)...")
            else:
                consecutive_failures += 1

        if attempts >= max_attempts:
            logger.warning(f"Porosity: attempt limit reached. Final Vf: {current_vol/box_vol:.2%}")

        logger.info(f"Porosity generated: {len(voids)} voids, Vf = {current_vol/box_vol:.2%}")
        return voids

    def _create_periodic_images_fast(self, center: np.ndarray, radius: float, uid: int) -> List[Void]:
        """!
        @brief Creates the primary void and its periodic replicas (ghosts).
        @param center Center coordinates of the primary void.
        @param radius Radius of the void.
        @param uid Unique identifier for the void group.
        @return List of Void objects (primary + periodic images).
        """
        Lx, Ly, Lz = self.box_dims
        images = []

        # Determine which shifts are required
        shifts_x = [0]
        if center[0] - radius < 0: shifts_x.append(1)
        if center[0] + radius > Lx: shifts_x.append(-1)

        shifts_y = [0]
        if center[1] - radius < 0: shifts_y.append(1)
        if center[1] + radius > Ly: shifts_y.append(-1)

        shifts_z = [0]
        if center[2] - radius < 0: shifts_z.append(1)
        if center[2] + radius > Lz: shifts_z.append(-1)

        # Combinatorial generation
        shift_vectors = []
        for dx in shifts_x:
            for dy in shifts_y:
                for dz in shifts_z:
                    shift_vec = np.array([dx*Lx, dy*Ly, dz*Lz])
                    shift_vectors.append(shift_vec)

        # Vectorised overlap check
        for shift_vec in shift_vectors:
            img_center = center + shift_vec

            # Fast overlap check
            min_s = img_center - radius
            max_s = img_center + radius

            # Overlap with the box [0, L]
            overlap = (
                min_s[0] < Lx and max_s[0] > 0 and
                min_s[1] < Ly and max_s[1] > 0 and
                min_s[2] < Lz and max_s[2] > 0
            )

            if overlap:
                v = Void(id=uid, center=img_center, radius=radius)
                images.append(v)

        return images

    def _check_void_void_collision_fast(self, candidates: List[Void], existing_voids: List[Void]) -> bool:
        """!
        @brief Vectorized check for collisions between new candidates and existing voids.
        @param candidates List of new void images to check.
        @param existing_voids List of voids already accepted in the domain.
        @return True if no collision is detected, False otherwise.
        """
        if not existing_voids:
            return True

        # Extract arrays for vectorisation
        cand_centers = np.array([v.center for v in candidates])  # (M, 3)
        cand_radii = np.array([v.radius for v in candidates])    # (M,)

        exist_centers = np.array([v.center for v in existing_voids])  # (N, 3)
        exist_radii = np.array([v.radius for v in existing_voids])    # (N,)

        # Vectorised computation of distances and thresholds
        # (M, 1, 3) - (1, N, 3) -> (M, N, 3)
        diff = cand_centers[:, np.newaxis, :] - exist_centers[np.newaxis, :, :]
        dists_sq = np.sum(diff * diff, axis=2)  # (M, N)

        # Collision thresholds (r1 + r2 + gap)^2
        radii_sum = cand_radii[:, np.newaxis] + exist_radii[np.newaxis, :] + self.gap  # (M, N)
        thresholds = radii_sum * radii_sum  # (M, N)

        # Check: no collision
        return not np.any(dists_sq < thresholds)

    def _check_void_fiber_collision_fast(self, candidates: List[Void], fiber_data: List[dict]) -> bool:
        """!
        @brief Checks that void candidates overlap no fiber, periodic images of the fibers included.
        @details Root fibers extend beyond the cell; a pore near one face can meet the image of a fiber
        that crosses the opposite face. Every shift k (in whole periods) for which the fiber box
        translated by k can reach the pore is tested with the exact point-to-segment distance from the
        pore centre to the sampled centerline; a gap equal to self.gap is allowed.
        @param candidates List of void images to check.
        @param fiber_data Pre-processed fiber geometric data (centerlines and BBoxes).
        @return True if no collision is detected, False otherwise.
        """
        L = np.asarray(self.box_dims, dtype=float)
        for void in candidates:
            c = np.asarray(void.center, dtype=float)
            for fib_data in fiber_data:
                line = fib_data['centerline']
                reach = void.radius + fib_data['radius'] + self.gap
                line_min = fib_data['bbox_min'] + fib_data['radius']
                line_max = fib_data['bbox_max'] - fib_data['radius']
                k_min = np.ceil((c - reach - line_max) / L).astype(int)
                k_max = np.floor((c + reach - line_min) / L).astype(int)
                if np.any(k_max < k_min):
                    continue  # no image of the fiber box reaches the pore
                for k in itertools.product(*(range(a, b + 1) for a, b in zip(k_min, k_max))):
                    if _point_polyline_distance(c - np.array(k) * L, line) < reach:
                        return False  # Collision detected
        return True

    # --- Compatibility methods (kept for the interface) ---

    def _check_void_void_collision(self, candidates: List[Void], existing_voids: List[Void]) -> bool:
        """!
        @brief Compatibility wrapper for void-void collision check.
        @param candidates New void candidates.
        @param existing_voids Existing voids.
        @return Boolean result of the check.
        """
        return self._check_void_void_collision_fast(candidates, existing_voids)

    def _check_void_fiber_collision(self, candidates: List[Void], fibers: List[Fiber]) -> bool:
        """!
        @brief Compatibility wrapper for void-fiber collision check.
        @details Converts Fiber objects to optimized dict format before calling the fast checker.
        @param candidates New void candidates.
        @param fibers List of Fiber objects.
        @return Boolean result of the check.
        """
        # Convert the fibers to the optimised format
        fiber_data = []
        for fib in fibers:
            centerline = fib.centerline
            radius = fib.envelope_radius  # spline tube, not only its samples
            min_pt = np.min(centerline, axis=0) - radius
            max_pt = np.max(centerline, axis=0) + radius
            fiber_data.append({
                'centerline': centerline,
                'radius': radius,
                'bbox_min': min_pt,
                'bbox_max': max_pt
            })
        return self._check_void_fiber_collision_fast(candidates, fiber_data)

    # --- Basic geometric methods ---

    def _sq_dist_point_polyline(self, point: np.ndarray, polyline: np.ndarray) -> float:
        """!
        @brief Calculates the minimum squared distance between a point and a polyline.
        @param point 3D coordinates of the point.
        @param polyline Array of points forming the polyline.
        @return Minimum squared distance.
        """
        # Vectorised computation
        diff = polyline - point
        dists_sq = np.sum(diff * diff, axis=1)
        return np.min(dists_sq)

    def _sq_dist_point_segment(self, p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        """!
        @brief Calculates the squared distance between a point and a line segment.
        @param p The point.
        @param a Start point of the segment.
        @param b End point of the segment.
        @return Squared distance.
        """
        ab = b - a
        ap = p - a

        denom = np.dot(ab, ab)
        if denom < 1e-12:
            return np.dot(ap, ap)

        t = np.dot(ap, ab) / denom
        t_clamped = np.clip(t, 0.0, 1.0)

        closest = a + t_clamped * ab
        dist_vec = p - closest

        return np.dot(dist_vec, dist_vec)
