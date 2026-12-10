# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Pores inserted into stored fiber RVEs: reached fraction, size and position, cost.

For every record and every requested pore volume fraction, the pore generator of FPS is run on
the fibers of the record (seed of the record), as main.py does after the fiber audit. For each
run: number of pores, reached pore fraction and whether the target is met, time, distribution of
the radii against the prescribed normal law (mean, standard deviation, Kolmogorov-Smirnov
distance), and smallest gaps to fibers, other pores and faces given by the pore audit. The
positions are compared with points drawn uniformly in the matrix: distance to the nearest fiber
surface of each pore centre and of the random points.

    python benchmarks/studies/pore_study.py benchmarks/studies/results/size/rves/*_L1_s*_parametric.json \
        --void_vf 0.01 0.02 0.05 --void_mean 0.03 --out benchmarks/studies/results/pores
"""
import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cli import config_from_args  # noqa: E402
from generation.porosity_gen import PorosityGenerator, void_gap  # noqa: E402
from regenerate import fibers_from_record, load_record, namespace_from_record  # noqa: E402
from validation.geometric_audit import audit_pores  # noqa: E402


def surface_distance(points, fibers, L):
    """Distance from each point to the nearest fiber surface (periodic images, sampled centerlines)."""
    Larr = np.asarray(L)
    best = np.full(len(points), np.inf)
    for f in fibers:
        a, b = f.centerline[:-1], f.centerline[1:]
        v = b - a
        vv = np.einsum('ij,ij->i', v, v)
        for shift in np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1])).T.reshape(-1, 3) * Larr:
            lo = a.min(axis=0) + shift - f.envelope_radius - 0.2 * Larr.min()
            hi = a.max(axis=0) + shift + f.envelope_radius + 0.2 * Larr.min()
            near = np.nonzero(np.all((points >= lo) & (points <= hi), axis=1))[0]
            for i in near:
                p = points[i] - shift
                t = np.clip(np.einsum('ij,ij->i', p - a, v) / vv, 0, 1)
                d = np.min(np.linalg.norm(a + t[:, None] * v - p, axis=1)) - f.radius
                best[i] = min(best[i], d)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('records', type=Path, nargs='+')
    ap.add_argument('--void_vf', type=float, nargs='+', default=[0.01, 0.02, 0.05])
    ap.add_argument('--void_mean', type=float, default=0.03)
    ap.add_argument('--void_std', type=float, default=0.002)
    ap.add_argument('--random_points', type=int, default=2000)
    ap.add_argument('--out', type=Path, default=ROOT / 'benchmarks' / 'studies' / 'results' / 'pores')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rows, details = [], {}
    for path in a.records:
        record = load_record(path)
        config = config_from_args(namespace_from_record(record, {}))
        fibers = fibers_from_record(record, config)
        L = tuple(float(x) for x in config.box_dims)
        name = path.name.replace('_parametric.json', '')
        rng = np.random.default_rng(0)
        pts = rng.uniform(0, 1, size=(a.random_points * 3, 3)) * np.asarray(L)
        dist = surface_distance(pts, fibers, L)
        matrix_pts = dist[dist > 0][:a.random_points]
        for vf in a.void_vf:
            config.generate_porosity = True
            config.target_void_fraction = vf
            config.void_radius_mean = a.void_mean
            config.void_radius_std = a.void_std
            t0 = time.perf_counter()
            voids = PorosityGenerator(config).generate_voids(fibers)
            wall = time.perf_counter() - t0
            pores = list({v.id: v for v in voids}.values())
            radii = np.array([p.radius for p in pores])
            reached = float(np.sum(4 / 3 * np.pi * radii ** 3)) / float(np.prod(L))
            audit = audit_pores(fibers, voids, L, required_gap=void_gap(config))
            centres = np.array([p.center for p in pores]) if pores else np.zeros((0, 3))
            pore_dist = surface_distance(centres, fibers, L) if pores else np.zeros(0)
            ks = stats.kstest(radii, 'norm', args=(a.void_mean, a.void_std)).statistic if len(radii) else math.nan
            row = {'rve': name, 'fiber_vf': record['computed_statistics']['volume_fraction_real'],
                   'void_vf_target': vf, 'void_vf_reached': reached, 'met': reached >= vf, 'n_pores': len(pores),
                   'seconds': round(wall, 2), 'radius_mean': float(radii.mean()) if len(radii) else None,
                   'radius_std': float(radii.std()) if len(radii) else None,
                   'radius_min': float(radii.min()) if len(radii) else None, 'ks_vs_prescribed': ks,
                   'fraction_below_mean_minus_3std': float(np.mean(radii < a.void_mean - 3 * a.void_std))
                   if len(radii) else None,
                   'audit': audit['status'], 'min_pore_fiber_gap': audit['min_pore_fiber_gap'],
                   'min_pore_pore_gap': audit['min_pore_pore_gap'], 'min_pore_face_gap': audit['min_pore_face_gap'],
                   'centre_to_fiber_median': float(np.median(pore_dist)) if len(pore_dist) else None,
                   'matrix_point_to_fiber_median': float(np.median(matrix_pts))}
            rows.append(row)
            details[f'{name}_vf{vf:g}'] = {'radii': radii.tolist(), 'centre_to_fiber': pore_dist.tolist(),
                                           'matrix_point_to_fiber': matrix_pts.tolist()}
            print(f"{name} pores {vf:.0%}: {len(pores)} pores, {reached:.4f} reached, mean radius "
                  f"{row['radius_mean']:.4f} (prescribed {a.void_mean}), KS {ks:.3f}, {wall:.1f} s, audit {audit['status']}",
                  flush=True)
            with open(a.out / 'pore_runs.csv', 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
                w.writeheader()
                w.writerows(rows)
            (a.out / 'pore_distributions.json').write_text(json.dumps(details))


if __name__ == '__main__':
    main()
