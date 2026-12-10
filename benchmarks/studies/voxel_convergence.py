# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Convergence of the voxel representation of an FPS RVE with the grid resolution N.

For each N, against the exact geometry of the record:
- phase volume fractions (exact: section area x spline arc length per fiber, 4/3 pi R^3 per pore);
- interface areas (exact: 2 pi r x arc length + two end discs per fiber, 4 pi R^2 per pore), estimated
  by counting voxel faces between phases (staircase area, and 2/3 of it, the Cauchy-Crofton
  estimate for isotropic surfaces) and by marching cubes on the periodic indicator of each
  inclusion phase (N <= --mc_max);
- artificial contacts: every fiber and pore is rasterised with its own label, and the pairs of
  distinct inclusions sharing a voxel face (periodic neighbours included) are listed with their
  true gap, although the geometry keeps them apart.

    python benchmarks/studies/voxel_convergence.py examples/RVE_UD_30_parametric.json \
        --res 32 64 128 256 512 --out benchmarks/studies/results/voxels
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cli import config_from_args  # noqa: E402
from export import voxelizer as V  # noqa: E402
from generation.periodicity import PeriodicManager  # noqa: E402
from geometry import spline as cr_spline  # noqa: E402
from regenerate import fibers_from_record, load_record, namespace_from_record, voids_from_record  # noqa: E402
from validation.audit_distance import periodic_polyline_distance  # noqa: E402


def exact_geometry(fibers, pores, L):
    vol = float(np.prod(L))
    lengths = []
    for f in fibers:
        cp = np.ascontiguousarray(f.control_points, dtype=np.float64)
        lengths.append(float(cr_spline.arc_lengths(cp, cr_spline.samples_per_span(cp, float(f.radius)))[-1]))
    r = np.array([f.radius for f in fibers])
    R = np.array([p.radius for p in pores])
    return {'fiber_vf': float(np.sum(np.pi * r ** 2 * lengths)) / vol,
            'pore_vf': float(np.sum(4 / 3 * np.pi * R ** 3)) / vol,
            'fiber_area': float(np.sum(2 * np.pi * r * np.array(lengths) + 2 * np.pi * r ** 2)) / vol,
            'pore_area': float(np.sum(4 * np.pi * R ** 2)) / vol}


def labelled_grid(fibers, pores, L, n):
    """Grid of labels: fiber k -> k + 1, pore k -> n_fibers + k + 1 (the voxeliser kernels, one tag each)."""
    grid = np.zeros((n, n, n), dtype=np.uint16)
    h = np.asarray(L) / n
    for label, f in enumerate(fibers, start=1):
        for s in PeriodicManager.generate_ghosts(f, L) + [np.zeros(3)]:
            lo = (f.bbox[0] + s) / h
            hi = (f.bbox[1] + s) / h
            b = [max(0, int(np.floor(lo[a]) - 1)) for a in range(3)]
            e = [min(n, int(np.ceil(hi[a]) + 1)) for a in range(3)]
            V._raster_fiber_numba(grid, np.ascontiguousarray(f.centerline + s), f.radius ** 2,
                                  b[0], e[0], b[1], e[1], b[2], e[2], h[0], h[1], h[2], label)
    for label, p in enumerate(pores, start=len(fibers) + 1):
        lo = (p.center - p.radius) / h
        hi = (p.center + p.radius) / h
        b = [max(0, int(np.floor(lo[a]) - 1)) for a in range(3)]
        e = [min(n, int(np.ceil(hi[a]) + 1)) for a in range(3)]
        V._raster_sphere_numba(grid, p.center, p.radius ** 2, b[0], e[0], b[1], e[1], b[2], e[2],
                               h[0], h[1], h[2], label)
    return grid


def face_area(indicator, h):
    """Staircase area: number of voxel faces across which the indicator changes, times the face area."""
    return sum(int(np.count_nonzero(indicator != np.roll(indicator, 1, axis=a))) for a in range(3)) * h * h


def marching_cubes_area(indicator, h):
    from skimage.measure import marching_cubes, mesh_surface_area
    field = np.pad(indicator.astype(np.float32), ((0, 1), (0, 1), (0, 1)), mode='wrap')   # exactly one period
    verts, faces, _, _ = marching_cubes(field, level=0.5, spacing=(h, h, h))
    return float(mesh_surface_area(verts, faces))


def contact_pairs(grid):
    pairs = set()
    for a in range(3):
        nb = np.roll(grid, 1, axis=a)
        m = (grid != nb) & (grid > 0) & (nb > 0)
        lo = np.minimum(grid[m], nb[m]).astype(np.int64)
        hi = np.maximum(grid[m], nb[m]).astype(np.int64)
        pairs.update(zip(*np.unique(np.stack([lo, hi]), axis=1)))
    return sorted((int(i), int(j)) for i, j in pairs)


def true_gap(i, j, fibers, pores, L):
    nf = len(fibers)
    Larr = np.asarray(L, dtype=float)

    def pore(k):
        return pores[k - nf - 1]

    if j <= nf:                                            # fiber - fiber
        fi, fj = fibers[i - 1], fibers[j - 1]
        d = periodic_polyline_distance(np.ascontiguousarray(fi.centerline), np.ascontiguousarray(fj.centerline),
                                       Larr[0], Larr[1], Larr[2], False)[0]
        return 'fiber-fiber', d - fi.envelope_radius - fj.envelope_radius
    if i > nf:                                             # pore - pore
        a, b = pore(i), pore(j)
        D = a.center - b.center
        D -= Larr * np.round(D / Larr)
        return 'pore-pore', float(np.linalg.norm(D)) - a.radius - b.radius
    f, p = fibers[i - 1], pore(j)                         # fiber - pore
    best = math.inf
    line = np.asarray(f.centerline)
    for kx in (-1, 0, 1):
        for ky in (-1, 0, 1):
            for kz in (-1, 0, 1):
                c = p.center - np.array([kx, ky, kz]) * Larr
                seg_a, seg_b = line[:-1], line[1:]
                v = seg_b - seg_a
                t = np.clip(np.einsum('ij,ij->i', c - seg_a, v) / np.einsum('ij,ij->i', v, v), 0, 1)
                best = min(best, float(np.min(np.linalg.norm(seg_a + t[:, None] * v - c, axis=1))))
    return 'fiber-pore', best - p.radius - f.envelope_radius


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('records', type=Path, nargs='+')
    ap.add_argument('--res', type=int, nargs='+', default=[32, 64, 128, 256, 512])
    ap.add_argument('--mc_max', type=int, default=256, help='largest N for the marching-cubes area')
    ap.add_argument('--out', type=Path, default=ROOT / 'benchmarks' / 'studies' / 'results' / 'voxels')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, contacts = [], []
    for path in a.records:
        record = load_record(path)
        config = config_from_args(namespace_from_record(record, {}))
        fibers = fibers_from_record(record, config)
        pores = list({v.id: v for v in voids_from_record(record)}.values())
        L = tuple(float(x) for x in config.box_dims)
        exact = exact_geometry(fibers, pores, L)
        name = path.name.replace('_parametric.json', '')
        for n in a.res:
            t0 = time.perf_counter()
            grid = labelled_grid(fibers, pores, L, n)
            h = L[0] / n
            fib = (grid > 0) & (grid <= len(fibers))
            por = grid > len(fibers)
            vol = float(np.prod(L))
            row = {'rve': name, 'N': n, 'voxels_per_diameter': 2 * fibers[0].radius / h,
                   'fiber_vf_exact': exact['fiber_vf'], 'fiber_vf_voxel': float(fib.mean()),
                   'pore_vf_exact': exact['pore_vf'], 'pore_vf_voxel': float(por.mean()),
                   'fiber_area_exact': exact['fiber_area'], 'fiber_area_faces': face_area(fib, h) / vol,
                   'pore_area_exact': exact['pore_area'], 'pore_area_faces': face_area(por, h) / vol if pores else 0.0}
            # Cauchy-Crofton: an isotropic surface crosses 3/2 times its area in voxel faces
            row['fiber_area_crofton'] = 2 / 3 * row['fiber_area_faces']
            row['pore_area_crofton'] = 2 / 3 * row['pore_area_faces']
            if n <= a.mc_max:
                row['fiber_area_mc'] = marching_cubes_area(fib, h) / vol
                row['pore_area_mc'] = marching_cubes_area(por, h) / vol if pores else 0.0
            pairs = contact_pairs(grid)
            kinds = {'fiber-fiber': 0, 'fiber-pore': 0, 'pore-pore': 0}
            worst = 0.0
            for i, j in pairs:
                kind, gap = true_gap(i, j, fibers, pores, L)
                kinds[kind] += 1
                worst = max(worst, gap)
                contacts.append({'rve': name, 'N': n, 'kind': kind, 'labels': [i, j], 'true_gap': gap})
            row.update({f'contacts_{k.replace("-", "_")}': c for k, c in kinds.items()})
            row['largest_true_gap_in_contact'] = worst
            row['seconds'] = time.perf_counter() - t0
            rows.append(row)
            print(f"{name} N={n}: Vf {row['fiber_vf_voxel']:.4f}/{exact['fiber_vf']:.4f}, "
                  f"pores {row['pore_vf_voxel']:.4f}/{exact['pore_vf']:.4f}, fiber area faces "
                  f"{row['fiber_area_faces'] / exact['fiber_area']:.3f}"
                  + (f", mc {row['fiber_area_mc'] / exact['fiber_area']:.3f}" if 'fiber_area_mc' in row else '')
                  + f", contacts {kinds}, largest true gap {worst:.2e} (h = {h:.2e}), {row['seconds']:.0f} s",
                  flush=True)
            with open(a.out / 'voxel_convergence.csv', 'w', newline='') as f:
                keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                              if k in rows[0] else 99)
                w = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
                w.writeheader()
                w.writerows(rows)
            (a.out / 'voxel_contacts.json').write_text(json.dumps(contacts))


if __name__ == '__main__':
    main()
