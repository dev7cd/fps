# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

## @file topology.py
#  @brief Unified topological validator with periodicity management.
#
#  Merges clearance auditing (Numba segment-segment + MIC) and 
#  gap distribution analysis (cKDTree).

import numpy as np
import logging
from typing import List, Dict
from scipy.spatial import cKDTree

from collision.detector_math import min_dist_periodic_images_numba

## @var logger
#  @brief Logger for the topology module.
logger = logging.getLogger(__name__)


class TopologyValidator:
    """!
    @brief Class for validating the topological integrity of fiber microstructures.
    
    Provides methods to check for intersections and analyze the distribution 
    of distances between fibers.
    """
    def __init__(self, box_dims):
        """!
        @brief Initializes the validator with domain dimensions.
        @param box_dims tuple or np.ndarray (Lx, Ly, Lz) for periodic distance handling.
        """
        self.dims = np.array(box_dims, dtype=float)  ##< Domain dimensions (Lx, Ly, Lz).

    def _periodic_box_gap(self, box_a, box_b) -> float:
        """Lower bound of the distance between two point sets from their boxes, over every whole-period shift."""
        g2 = 0.0
        for a in range(3):
            L = self.dims[a]
            a0, a1 = box_a[0][a], box_a[1][a]
            b0, b1 = box_b[0][a], box_b[1][a]
            k = np.floor((a1 - b0) / L)           # largest shift with b0 + k L <= a1
            gap = max(min(a0 - (b1 + k * L), (b0 + (k + 1) * L) - a1), 0.0)
            g2 += gap * gap
        return float(np.sqrt(g2))

    def check_clearance(self, fibers: List) -> float:
        """!
        @brief Calculates the exact minimum clearance (empty space) between all fiber pairs.
        @details Uses exact segment-to-segment distance, minimised over the periodic
        images (valid even for fibers longer than the domain, unlike the MIC).
        Each fiber is also measured against its own images: under periodic
        boundaries a fiber can cross itself through a face.
        A result > 0 indicates no intersections.
        @param fibers List List of Fiber objects to audit.
        @return float Minimum gap value (negative if fibers intersect).
        """
        min_gap = float('inf')
        
        n_fibers = len(fibers)
        logger.info(f"Gap statistics between sampled centerlines ({n_fibers} fibers; descriptive, the blocking "
                    f"audit is validation/geometric_audit.py)...")

        min_gap_pair = (-1, -1)
        boxes = [(np.min(f.centerline, axis=0), np.max(f.centerline, axis=0)) for f in fibers]

        for i in range(n_fibers):
            pts1 = fibers[i].centerline
            r1 = fibers[i].radius

            # Fiber against its own periodic images
            d_self = min_dist_periodic_images_numba(pts1, pts1, self.dims, True)
            gap_self = d_self - 2 * r1
            if gap_self < min_gap:
                min_gap = gap_self
                min_gap_pair = (fibers[i].id, fibers[i].id)

            for j in range(i + 1, n_fibers):
                pts2 = fibers[j].centerline
                r2 = fibers[j].radius

                # Boxes of the sampled centerlines farther apart (over the periodic shifts) than
                # the best gap so far cannot lower it
                if self._periodic_box_gap(boxes[i], boxes[j]) - (r1 + r2) >= min_gap:
                    continue
                d_center = min_dist_periodic_images_numba(pts1, pts2, self.dims)

                gap = d_center - (r1 + r2)

                if gap < min_gap:
                    min_gap = gap
                    min_gap_pair = (fibers[i].id, fibers[j].id)

        if min_gap < 0:
            logger.warning(f"Sampled centerlines closer than the sum of radii ({min_gap:.6f}).")
        else:
            logger.info(f"Minimum gap between sampled centerlines = {min_gap:.6f} (pair {min_gap_pair}); the audited "
                        f"spline clearance is smaller by the sampling bounds")

        return min_gap

    def compute_gap_distribution(self, fibers: List, sample_points: int = 20) -> Dict:
        """!
        @brief Estimates the distribution of inter-fiber distances (Clearance).
        @details Fast statistical approximation using a cKDTree on the fiber centerlines.
        @param fibers List List of Fiber objects.
        @param sample_points int Number of points to sample (currently uses step slicing).
        @return Dict Dictionary containing min_gap, mean_gap, and histogram data.
        """
        all_pts = []
        all_radii = []
        fiber_ids = []

        for idx, f in enumerate(fibers):
            pts = f.centerline[::2]  # every other point
            all_pts.extend(pts)
            all_radii.extend([f.radius] * len(pts))
            fiber_ids.extend([idx] * len(pts))

        if not all_pts:
            return {}

        data = np.array(all_pts)
        radii = np.array(all_radii)
        ids = np.array(fiber_ids)

        tree = cKDTree(data)
        dists, idxs = tree.query(data, k=10, workers=-1)

        gaps = []

        for i in range(len(data)):
            my_r = radii[i]
            my_id = ids[i]

            for k in range(1, 10):
                neighbor_idx = idxs[i, k]
                if neighbor_idx >= len(ids):
                    break

                neighbor_id = ids[neighbor_idx]
                if neighbor_id != my_id:
                    d_center = dists[i, k]
                    neighbor_r = radii[neighbor_idx]
                    gap = d_center - (my_r + neighbor_r)
                    gaps.append(gap)
                    break

        if not gaps:
            return {}

        return {
            "min_gap": float(np.min(gaps)),
            "mean_gap": float(np.mean(gaps)),
            "gap_histogram": np.histogram(gaps, bins=20)[0].tolist(),
            "gap_bins": np.histogram(gaps, bins=20)[1].tolist()
        }
