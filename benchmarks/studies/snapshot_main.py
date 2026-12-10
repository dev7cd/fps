# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Runs main.py unchanged, and saves the fibers as they leave sequential placement.

The fibers handed to the densifier (end of CSAW placement) are written to the JSON file named
by the environment variable FPS_SNAPSHOT: ids, radii, control points and the volume fraction
reached. The descriptors of this state can then be compared with those of the final record,
to measure what the densification changes (curvature, tortuosity, orientation).

    FPS_SNAPSHOT=out_placement.json python benchmarks/studies/snapshot_main.py <main.py arguments>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from generation.optimizer_dynamic import DynamicOptimizer  # noqa: E402

_densify = DynamicOptimizer.optimize_and_fill


def _optimize_and_fill_with_snapshot(self, fibers):
    path = os.environ.get("FPS_SNAPSHOT")
    if path:
        box_volume = float(np.prod(self.config.box_dims))
        Path(path).write_text(json.dumps({
            "box_dims": [float(x) for x in self.config.box_dims],
            "volume_fraction": sum(f.get_real_volume() for f in fibers) / box_volume,
            "fibers": [{"id": int(f.id), "radius": float(f.radius),
                        "control_points": np.asarray(f.control_points).tolist()} for f in fibers],
        }))
    return _densify(self, fibers)


DynamicOptimizer.optimize_and_fill = _optimize_and_fill_with_snapshot

if __name__ == "__main__":
    import main
    main.main(sys.argv[1:])
