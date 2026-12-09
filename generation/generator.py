# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
generation/generator.py
Optimised "CSAW" generator v6.1
Critical fix: correct retrieval of the bias vectors from the v6 config.
"""

import numpy as np
import logging
import copy
from typing import Optional, List, Tuple
from core.fiber import Fiber
from geometry import spline as cr_spline
from collision.detector_math import self_closest_approach
from generation.periodicity import PeriodicManager

## @var logger
#  @brief Logger for the generation module.
logger = logging.getLogger(__name__)

class FiberGenerator:
    """!
    @class FiberGenerator
    @brief Optimized fiber generator using the CSAW (Constructive Self-Avoiding Walk) algorithm.
    """
    def __init__(self, config, detector):
        """!
        @brief Initializes the generator with configuration and collision detector.
        @param config FiberPackingConfig Configuration object.
        @param detector CollisionDetector Detector for checking overlaps.
        """
        ## @var config
        #  @brief Global configuration.
        self.config = config
        ## @var detector
        #  @brief Collision detector.
        self.detector = detector
        ## @var rng
        #  @brief Random number generator.
        self.rng = np.random.default_rng(config.seed)

        # --- CRITICAL FIX OF THE BIAS LOADING ---
        gen_params = config.generation_parameters

        # 1. Try to retrieve the explicit vectors (new v6 config convention)
        raw_vectors = gen_params.get('bias_vectors')

        # 2. Fallback: if 'bias_vectors' is empty, look at 'orientation_bias'
        # (supports the legacy 'x', 'y', 'z' shortcuts)
        if raw_vectors is None:
            raw_vectors = gen_params.get('orientation_bias')

        ## @var bias_vectors
        #  @brief List of preferred direction vectors.
        self.bias_vectors = self._initialize_bias(raw_vectors)
        ## @var bias_strength
        #  @brief Strength of the attraction towards the bias vectors (0.0 to 1.0).
        self.bias_strength = gen_params.get('bias_strength', 0.0)
        ## Minimum radius of curvature of the centerline, in fiber radii
        self.min_bend_ratio = float(getattr(config, 'min_bend_ratio', 1.25))

        # Debug log to confirm the bias
        if self.bias_vectors:
            logger.debug(f"Bias enabled. {len(self.bias_vectors)} vectors. Strength={self.bias_strength}")
        else:
            logger.debug("No bias detected (isotropic).")

    def generate_fiber(self, fiber_id: int, check_collisions: bool = True) -> Optional[Fiber]:
        """!
        @brief Main method: Snake Algorithm with Backtracking.
        @param fiber_id int Unique identifier for the new fiber.
        @param check_collisions bool Reject the steps that hit an existing fiber.
               Set to False for the densification phase, which inserts fibers with
               overlaps and resolves them afterwards by collective rearrangement.
        @return Optional[Fiber] A Fiber object if successful, None otherwise.
        @details Uses a stochastic walk with curvature constraints and collision checks.
        """
        radius = self.config.fiber_radius

        if check_collisions:
            p0 = self._find_start_point(radius)
            if p0 is None:
                return None
        else:
            p0 = self.rng.uniform([0, 0, 0], self.config.box_dims)

        control_points = [p0]
        n_retry_max = 50
        n_fail = 0
        # Backtracking alone can cycle: popping a point and re-adding it resets
        # n_fail, so a walk blocked further on retries forever (always the case
        # with max_curvature_angle = 0, where every proposal is identical).
        # The total number of failures per fiber is therefore capped as well.
        n_fail_total = 0
        n_fail_total_max = n_retry_max * self.config.max_control_points
        current_dir = self._initial_direction()

        while len(control_points) < self.config.max_control_points:
            p_cur = control_points[-1]

            p_next, new_dir = self._propose_next_point(p_cur, current_dir)

            # Collision & self-intersection. A proposal that only bends the spline too much
            # is retried with half the turning angle (twice) before it counts as a failure.
            accepted = False
            for _ in range(3):
                if check_collisions and not self.detector.is_segment_free(p_cur, p_next, radius):
                    break
                if self._check_self_collision(p_next, control_points, radius):
                    break
                verdict = self._spline_admissible(control_points, p_next, radius)
                if verdict == 'ok':
                    accepted = True
                    break
                if verdict != 'curvature':
                    break
                new_dir = current_dir + new_dir
                new_dir /= np.linalg.norm(new_dir)
                p_next = p_cur + new_dir * self.config.step_length_mean
            if accepted:
                control_points.append(p_next)
                current_dir = new_dir
                n_fail = 0
                continue

            n_fail += 1
            n_fail_total += 1
            if n_fail_total > n_fail_total_max:
                return None
            if n_fail > n_retry_max:
                if len(control_points) > 1:
                    control_points.pop()
                    n_fail = 0
                    # Recompute direction after backtracking
                    if len(control_points) > 1:
                        v = control_points[-1] - control_points[-2]
                        norm = np.linalg.norm(v)
                        current_dir = v / norm if norm > 1e-9 else self._initial_direction()
                else:
                    return None

        return Fiber(fiber_id, np.array(control_points), radius, vars(self.config))

    def _initialize_bias(self, bias_input):
        """!
        @brief Robust conversion of Config inputs to a list of Numpy Arrays.
        @param bias_input Raw input from configuration (string, list, or array).
        @return List of normalized direction vectors or None.
        """
        if bias_input is None or bias_input == 'free':
            return None

        # String shortcuts (legacy)
        mapping = {'x': [1,0,0], 'y': [0,1,0], 'z': [0,0,1]}
        if isinstance(bias_input, str):
            if bias_input in mapping:
                return [np.array(mapping[bias_input], dtype=float)]
            return None # "uniaxial" alone without a vector is ignored here (handled upstream by the CLI)

        # List/Array conversion
        try:
            data = np.array(bias_input, dtype=float)
        except:
            return None

        # 1D case: [1, 0, 0]
        if data.ndim == 1 and data.size == 3:
            n = np.linalg.norm(data)
            return [data/n] if n > 1e-9 else None

        # 2D case: [[1,0,0]] or [[1,0,0], [0,1,0]]
        if data.ndim == 2 and data.shape[1] == 3:
            vectors = []
            for v in data:
                n = np.linalg.norm(v)
                if n > 1e-9:
                    vectors.append(v/n)

            # Orthogonalisation if planar (for mathematical cleanliness)
            if len(vectors) == 2:
                v1, v2 = vectors
                v2_ortho = v2 - np.dot(v2, v1) * v1
                n_o = np.linalg.norm(v2_ortho)
                if n_o > 1e-9:
                    vectors[1] = v2_ortho / n_o
                else:
                    return [v1] # Fall back to uniaxial if collinear
            return vectors if vectors else None

        return None

    def _get_target_direction(self, current_dir):
        """!
        @brief Calculates the attractor vector based on orientation bias.
        @param current_dir The current movement vector.
        @return Normalized target direction vector.
        """
        if not self.bias_vectors:
            return current_dir

        if len(self.bias_vectors) == 1:
            target = self.bias_vectors[0]
            # Align with the direction of travel
            if np.dot(target, current_dir) < 0:
                target = -target
        else:
            # Planar projection
            v1, v2 = self.bias_vectors
            proj = np.dot(current_dir, v1)*v1 + np.dot(current_dir, v2)*v2
            n_p = np.linalg.norm(proj)
            target = proj/n_p if n_p > 1e-9 else v1

        # Strong blend (v5 style): inertia + bias
        combined = (1.0 - self.bias_strength) * current_dir + self.bias_strength * target
        n_c = np.linalg.norm(combined)
        return combined / n_c if n_c > 1e-9 else current_dir

    def _propose_next_point(self, p_cur, current_dir):
        """!
        @brief Proposes the next control point using inertia, bias, and noise.
        @param p_cur Current last control point.
        @param current_dir Current direction of the fiber.
        @return Tuple of (next_point, next_direction).
        @details Implements Rodrigues' rotation formula for clamping curvature.
        """
        target_dir = self._get_target_direction(current_dir)
        max_angle = self.config.generation_parameters.get('max_curvature_angle', np.pi/6)

        best_dir = target_dir

        # Try to perturb (noise) for tortuosity
        for _ in range(10):
            # The noise is proportional to the maximum allowed angle
            noise = self.rng.normal(0, max_angle * 0.33, 3)
            trial = target_dir + noise
            norm = np.linalg.norm(trial)

            if norm > 1e-9:
                trial /= norm
                # Kinematic constraint (continuity): angle vs PREV_DIR
                if np.dot(trial, current_dir) >= np.cos(max_angle):
                    best_dir = trial
                    break

        # If the noise took us out of the constraint, clamp target_dir cleanly
        if best_dir is target_dir: # Same reference if the loop failed
             cos_theta = np.dot(target_dir, current_dir)
             if cos_theta < np.cos(max_angle):
                 # Rodrigues rotation (clamp) towards the target
                 axis = np.cross(current_dir, target_dir)
                 n_ax = np.linalg.norm(axis)
                 if n_ax > 1e-9:
                     k = axis / n_ax
                     # Rotate by max_angle around k
                     c, s = np.cos(max_angle), np.sin(max_angle)
                     best_dir = current_dir*c + np.cross(k, current_dir)*s + k*np.dot(k, current_dir)*(1-c)

        return p_cur + best_dir * self.config.step_length_mean, best_dir

    def _find_start_point(self, radius, max_attempts=1000):
        """!
        @brief Finds a random collision-free starting point in the domain.
        @param radius Radius of the fiber.
        @param max_attempts Maximum number of random trials.
        """
        for _ in range(max_attempts):
            p = self.rng.uniform([0,0,0], self.config.box_dims)
            if self.detector.is_point_free(p, radius): return p
        return None

    def _initial_direction(self):
        """!
        @brief Generates an initial direction vector.
        @details Forces alignment with bias if bias_strength is high.
        """
        if self.bias_strength > 0.8 and self.bias_vectors:
            # Start slightly in the right direction already (+ noise);
            # otherwise time is wasted turning on the very first segment
            target = self.bias_vectors[0]
            v = target + self.rng.normal(0, 0.2, 3)
        else:
            v = self.rng.normal(0, 1, 3)
        return v / np.linalg.norm(v)

    def _spline_admissible(self, control_points, p_next, radius):
        """!
        @brief Whether appending p_next keeps the spline centerline admissible.
        @details Two conditions on the spans that the new point finalises or creates: their
        radius of curvature (certified bound) stays above min_bend_ratio * radius, and the
        new part of the fiber stays at least 2 * envelope radius (+ clearance) away from
        the distant parts of the same fiber.
        @param control_points list Points accepted so far.
        @param p_next np.ndarray Proposed point.
        @param radius float Fiber radius.
        @return str 'ok', 'curvature' (radius of curvature below the limit) or 'self' (contact
                with a distant part of the fiber).
        """
        n = len(control_points) + 1
        if n < 3:
            return 'ok'
        cp = np.ascontiguousarray(np.vstack(control_points + [p_next]), dtype=np.float64)
        start = max(0, n - 5)
        kappa = cr_spline.curvature_bounds(cp[start:], cr_spline.CURVATURE_SUBDIVISIONS)
        last = kappa[-2:] if start == 0 else kappa[1:][-2:]
        if np.max(last) * radius * self.min_bend_ratio > 1.0:
            return 'curvature'
        k = cr_spline.samples_per_span(cp, radius)
        pts = cr_spline.sample(cp, k)
        arc = cr_spline.arc_lengths(cp, k)
        required = 2.0 * (radius + cr_spline.deviation_bound(cp, k)) + self.detector.min_clearance
        first_seg = max(0, (n - 3) * k)
        d = self_closest_approach(pts, arc, np.pi * radius, first_seg, required)[0]
        return 'ok' if d >= required else 'self'

    def _check_self_collision(self, p_next, control_points, radius):
        """!
        @brief Checks if the new point collides with the fiber's own body.
        @param p_next Proposed point.
        @param control_points Existing points in the fiber.
        @param radius Fiber radius.
        """
        if len(control_points) < 5: return False
        pts = np.array(control_points[:-3])
        dists_sq = np.sum((pts - p_next)**2, axis=1)
        return np.any(dists_sq < (radius * 2.1)**2)

    # --- RSDA: dynamic rearrangement during placement ---

    def attempt_rsda_placement(self, fiber_id: int, fibers: List) -> Optional[Fiber]:
        """!
        @brief RSDA (Randomized Sequential Dynamic Adsorption) placement.
        @param fiber_id int ID for the new fiber.
        @param fibers List List of existing fibers in the domain.
        @return Optional[Fiber] Fiber if placement succeeded after perturbation, None otherwise.
        @details When standard placement fails, this method perturbs neighboring
        fibers to create space. It includes a rollback mechanism if a valid
        configuration isn't found.
        """
        if not getattr(self.config, 'enable_rsda', False):
            return None

        radius = self.config.fiber_radius
        perturb_ratio = getattr(self.config, 'rsda_perturbation_radius', 0.05)
        max_neighbors = getattr(self.config, 'rsda_max_neighbors', 5)

        # Step 1: generate a candidate
        candidate = self.generate_fiber(fiber_id)
        if candidate is None:
            return None

        # Step 2: create the group (candidate + ghosts)
        ghost_shifts = PeriodicManager.generate_ghosts(candidate, self.config.box_dims)
        candidate_group = [candidate]
        for s in ghost_shifts:
            g_pts = candidate.control_points + s
            g = Fiber(candidate.id, g_pts, candidate.radius, vars(self.config),
                      is_ghost=True, parent_id=candidate.id)
            candidate_group.append(g)

        # Step 3: identify the colliding neighbours
        colliders = set()
        for fib in candidate_group:
            neighbors = self.detector.grid.query_neighbors(fib.bbox, fib.parent_id)
            for nb in neighbors:
                if self.detector.check_collision_fine(fib, nb):
                    pid = nb.parent_id
                    # Find the corresponding root fiber
                    for f in fibers:
                        if f.id == pid:
                            colliders.add(id(f))
                            break

        if not colliders or len(colliders) > max_neighbors:
            return None

        # Step 4: save and perturb the neighbours
        collider_fibers = [f for f in fibers if id(f) in colliders]
        saved_states = {}
        for f in collider_fibers:
            saved_states[f.id] = f.control_points.copy()

        perturb_amount = perturb_ratio * radius
        success = False

        for attempt in range(10):
            # Perturb each colliding neighbour
            for f in collider_fibers:
                shift = self.rng.uniform(-perturb_amount, perturb_amount, f.control_points.shape)
                f.control_points = saved_states[f.id] + shift * (attempt + 1)
                f.refresh_geometry()

            # Remove the perturbed neighbours from the grid and re-add them
            for f in collider_fibers:
                self.detector.grid.remove_fiber(f.id)

            # Recreate the ghosts of the perturbed neighbours and re-index
            perturbed_groups = {}
            for f in collider_fibers:
                shifts = PeriodicManager.generate_ghosts(f, self.config.box_dims)
                group = [f]
                for s in shifts:
                    g_pts = f.control_points + s
                    g = Fiber(f.id, g_pts, f.radius, vars(self.config),
                              is_ghost=True, parent_id=f.id)
                    group.append(g)
                perturbed_groups[f.id] = group

            # Re-index the perturbed neighbours
            for fid, group in perturbed_groups.items():
                for fib in group:
                    self.detector.grid.add_fiber(fib)

            # Validate: the perturbed neighbours do not collide with each other
            all_valid = True
            for fid, group in perturbed_groups.items():
                if not self.detector.is_group_valid(group):
                    all_valid = False
                    break

            # Validate: the candidate no longer collides with anyone
            if all_valid and self.detector.is_group_valid(candidate_group):
                success = True
                break

            # Roll back the grid to retry
            for f in collider_fibers:
                self.detector.grid.remove_fiber(f.id)
            for f in collider_fibers:
                f.control_points = saved_states[f.id].copy()
                f.refresh_geometry()
            for fid in saved_states:
                for f in collider_fibers:
                    if f.id == fid:
                        shifts = PeriodicManager.generate_ghosts(f, self.config.box_dims)
                        group = [f]
                        for s in shifts:
                            g_pts = f.control_points + s
                            g = Fiber(f.id, g_pts, f.radius, vars(self.config),
                                      is_ghost=True, parent_id=f.id)
                            group.append(g)
                        for fib in group:
                            self.detector.grid.add_fiber(fib)

        if not success:
            # Full final rollback
            for f in collider_fibers:
                self.detector.grid.remove_fiber(f.id)
                f.control_points = saved_states[f.id]
                f.refresh_geometry()
                shifts = PeriodicManager.generate_ghosts(f, self.config.box_dims)
                group = [f]
                for s in shifts:
                    g_pts = f.control_points + s
                    g = Fiber(f.id, g_pts, f.radius, vars(self.config),
                              is_ghost=True, parent_id=f.id)
                    group.append(g)
                for fib in group:
                    self.detector.grid.add_fiber(fib)
            return None

        return candidate
