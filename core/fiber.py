# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

## @file fiber.py
#  @brief Definition of the Fiber class representing an individual fiber in the RVE.

import numpy as np
from typing import Optional, Dict, Tuple, List
from geometry import spline as cr_spline
from geometry.frames import compute_bishop_frame
from geometry.sections import create_section

class Fiber:
    """!
    @brief Represents a fiber with its trajectory, cross-section and geometric properties.
    @details This class handles trajectory interpolation via splines, the computation
    of local frames (Bishop) and the computation of the spatial extent (BBox).
    """

    def __init__(self, fiber_id: int, control_points: np.ndarray, radius: float, config_params: Dict, **kwargs):
        """!
        @brief Constructor of the Fiber class.
        @param fiber_id int Unique identifier of the fiber.
        @param control_points np.ndarray Control points defining the trajectory.
        @param radius float Radius of the circular envelope (used for collisions).
        @param config_params Dict Configuration dictionary (section type, parameters).
        @param kwargs Optional arguments: is_ghost (bool), parent_id (int).
        """
        self.id = fiber_id  ##< Unique identifier of the fiber
        self.radius = radius  ##< Radius of the circular envelope
        self.control_points = control_points  ##< Control points of the trajectory
        self.is_ghost = kwargs.get('is_ghost', False)  ##< Whether the fiber is a periodic image
        self.parent_id = kwargs.get('parent_id', fiber_id)  ##< ID of the parent fiber (for ghosts)

        # Initialisation of the real section (super-ellipse, etc.)
        self.section_type = config_params.get('fiber_section_type', 'circular')  ##< Section type (e.g. superelliptical)
        self.section_params = config_params.get('section_parameters', {})  ##< Geometric parameters of the section
        # Inject the current radius into the real geometry
        if 'radius' not in self.section_params: self.section_params['radius'] = radius
        self.section_profile = create_section(self.section_type, **self.section_params)  ##< Object representing the section profile

        # Geometric cache
        self.centerline: Optional[np.ndarray] = None  ##< Samples of the spline centerline (N, 3)
        self.samples_per_span: int = 0  ##< Samples per spline span (geometry.spline.samples_per_span)
        self.sampling_deviation: float = 0.0  ##< Bound of the distance between the spline and the sampled centerline
        self.envelope_radius: float = radius  ##< radius + sampling_deviation: radius used by every collision test
        self.arc: Optional[np.ndarray] = None  ##< Arc length of the spline at each centerline sample
        self.bbox: Optional[Tuple[np.ndarray, np.ndarray]] = None  ##< Bounding box (min, max)
        self._frames = None  ##< Bishop frames (T, N, B), computed on first access

        self.refresh_geometry()

    def refresh_geometry(self, with_frames: bool = True):
        """!
        @brief Updates the derived geometric data.
        @details Computes the centerline by interpolation and updates the bounding box. The Bishop
        frames (T, N, B) cost an order of magnitude more than the centerline and only the CAD
        export uses them: they are recomputed on first access after a refresh.
        @param with_frames bool Kept for compatibility; the frames are always computed lazily.
        @return None
        """
        cp = np.ascontiguousarray(self.control_points, dtype=np.float64)
        k = cr_spline.samples_per_span(cp, self.radius)
        self.samples_per_span = k
        self.centerline = cr_spline.sample(cp, k)
        self.sampling_deviation = float(cr_spline.deviation_bound(cp, k))
        self.envelope_radius = float(self.radius) + self.sampling_deviation
        self.arc = cr_spline.arc_lengths(cp, k)
        self._frames = None

        # The box holds the whole spline tube, not only the sampled one.
        p_min = np.min(self.centerline, axis=0) - self.envelope_radius
        p_max = np.max(self.centerline, axis=0) + self.envelope_radius
        self.bbox = (p_min, p_max)

    def _bishop_frames(self):
        if self._frames is None:
            self._frames = compute_bishop_frame(self.centerline)
        return self._frames

    @property
    def T(self) -> np.ndarray:
        """!@brief Unit tangents at the centerline samples (Bishop frame)."""
        return self._bishop_frames()[0]

    @property
    def N(self) -> np.ndarray:
        """!@brief Normals transported along the centerline (Bishop frame)."""
        return self._bishop_frames()[1]

    @property
    def B(self) -> np.ndarray:
        """!@brief Binormals transported along the centerline (Bishop frame)."""
        return self._bishop_frames()[2]

    def centerline_length(self) -> float:
        """!
        @brief Arc length of the spline centerline (Gauss-Legendre quadrature).
        @return float Length in the box length unit.
        """
        return float(self.arc[-1])

    def get_real_volume(self) -> float:
        """!
        @brief Computes the real volume of the fiber without end caps.
        @details The fiber is a tube with flat end sections swept along the spline. When its
                 radius of curvature stays above the radius and it does not meet itself (both
                 checked by the audit), Pappus' theorem gives exactly
                 volume = section area * arc length of the spline.
        @return float Volume based on the real section area and the arc length.
        """
        area = self.section_profile.get_area()
        return area * self.centerline_length()
