# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Microstructural descriptors of the RVEs of a study, at the end of placement and at the end.

For every record given (and the fibers saved at the end of sequential placement,
<prefix>_placement.json, when present), per fiber: spline arc length, tortuosity (arc length / chord), largest
and mean curvature times the radius, Hermans factor of the fiber's mean tangent direction with the
bias axis x, and the smallest surface gap to another fiber (periodic images included). Per RVE:
the tangent orientation tensor (segment-length weighted), the AD-PCA axial Hermans factor, and
the two-point correlation function S2 of the fiber phase along x, y and z (voxel grid with about
five voxels per fiber diameter).

Writes <out>/descriptors.csv (one row per RVE and state) and <out>/descriptors.json (the
per-fiber values and the S2 curves).

    python benchmarks/studies/analyze_descriptors.py benchmarks/results/rves/*_parametric.json \
        examples/*_parametric.json --out benchmarks/studies/results/descriptors
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cli import config_from_args  # noqa: E402
from core.fiber import Fiber  # noqa: E402
from export.voxelizer import TAG_FIBER, Voxelizer  # noqa: E402
from generation.periodicity import PeriodicManager  # noqa: E402
from geometry import spline as cr_spline  # noqa: E402
from regenerate import fibers_from_record, load_record, namespace_from_record  # noqa: E402
from validation import audit_spline  # noqa: E402
from validation.audit_distance import periodic_polyline_distance  # noqa: E402
from visualization.descriptors import AD_PCA_Analyzer  # noqa: E402

AXIS = np.array([1.0, 0.0, 0.0])


def per_fiber(f):
    cp = np.ascontiguousarray(f.control_points, dtype=np.float64)
    k = cr_spline.samples_per_span(cp, float(f.radius))
    arc = float(cr_spline.arc_lengths(cp, k)[-1])
    line = np.asarray(f.centerline)
    seg = np.diff(line, axis=0)
    ds = np.linalg.norm(seg, axis=1)
    t = seg / ds[:, None]
    turn = np.arccos(np.clip(np.einsum('ij,ij->i', t[:-1], t[1:]), -1, 1))
    kappa = turn / (0.5 * (ds[:-1] + ds[1:]))
    chord = float(np.linalg.norm(line[-1] - line[0]))
    tensor = (t * ds[:, None]).T @ t / ds.sum()
    return {'arc_length': arc, 'tortuosity': arc / chord if chord > 0 else math.inf,
            'max_kappa_r_bound': float(audit_spline.curvature_bound(cp)) * float(f.radius),
            'mean_kappa_r': float(np.sum(kappa * 0.5 * (ds[:-1] + ds[1:])) / ds.sum()) * float(f.radius),
            'hermans_x': float(1.5 * (AXIS @ tensor @ AXIS) - 0.5), 'tensor': tensor, 'weight': float(ds.sum())}


def nearest_gaps(fibers, L):
    n = len(fibers)
    gaps = np.full(n, np.inf)
    lines = [np.ascontiguousarray(f.centerline) for f in fibers]
    lo = np.array([ln.min(axis=0) - f.envelope_radius for ln, f in zip(lines, fibers)])
    hi = np.array([ln.max(axis=0) + f.envelope_radius for ln, f in zip(lines, fibers)])
    for i in range(n):
        for j in range(i + 1, n):
            d = periodic_polyline_distance(lines[i], lines[j], L[0], L[1], L[2], False)[0]
            g = d - fibers[i].envelope_radius - fibers[j].envelope_radius
            gaps[i] = min(gaps[i], g)
            gaps[j] = min(gaps[j], g)
    return gaps


def two_point(fibers, config, L):
    n = int(round(L[0] / (0.4 * fibers[0].radius)))
    grid = Voxelizer(config).create_grid(fibers, [], res=n) == TAG_FIBER
    F = np.fft.rfftn(grid.astype(np.float64))
    S2 = np.fft.irfftn(F * np.conj(F), s=grid.shape) / grid.size
    half = n // 2 + 1
    h = L[0] / n
    return {'lag': (np.arange(half) * h).tolist(), 'phi': float(grid.mean()),
            'x': S2[:half, 0, 0].tolist(), 'y': S2[0, :half, 0].tolist(), 'z': S2[0, 0, :half].tolist()}


def describe(fibers, config, L, spatial=True):
    rows = [per_fiber(f) for f in fibers]
    w = np.array([r['weight'] for r in rows])
    A = sum(r['tensor'] * r['weight'] for r in rows) / w.sum()
    ad = AD_PCA_Analyzer(fibers)
    ad.compute_all()
    out = {'n_fibers': len(fibers), 'volume_fraction': sum(f.get_real_volume() for f in fibers) / float(np.prod(L)),
           'A_tangent': A.tolist(), 'hermans_x_tangent': float(1.5 * A[0, 0] - 0.5),
           'f_axial_adpca': float(ad.get_spectrum()['f_axial']),
           'fibers': {k: [r[k] for r in rows] for k in ('arc_length', 'tortuosity', 'max_kappa_r_bound',
                                                         'mean_kappa_r', 'hermans_x')},
           'ids': [int(f.id) for f in fibers]}
    if spatial:
        out['fibers']['nearest_gap'] = nearest_gaps(fibers, L).tolist()
        out['S2'] = two_point(fibers, config, L)
    return out


def snapshot_fibers(path, config):
    snap = json.loads(Path(path).read_text())
    fibers = []
    for d in snap['fibers']:
        f = Fiber(d['id'], np.array(d['control_points']), d['radius'], vars(config))
        PeriodicManager.wrap_fiber(f, config.box_dims)
        f.refresh_geometry()
        fibers.append(f)
    return fibers


def summary(name, state, d):
    fb = d['fibers']
    row = {'rve': name, 'state': state, 'n_fibers': d['n_fibers'], 'volume_fraction': d['volume_fraction'],
           'hermans_x_tangent': d['hermans_x_tangent'], 'f_axial_adpca': d['f_axial_adpca']}
    for k, v in fb.items():
        v = np.asarray(v, dtype=float)
        row[f'{k}_mean'] = float(np.mean(v))
        row[f'{k}_std'] = float(np.std(v))
        if k in ('max_kappa_r_bound', 'tortuosity'):
            row[f'{k}_max'] = float(np.max(v))
        if k == 'nearest_gap':
            row['nearest_gap_min'] = float(np.min(v))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('records', type=Path, nargs='+', help='parametric records (placement snapshots read alongside)')
    ap.add_argument('--out', type=Path, required=True, help='folder for descriptors.csv and descriptors.json')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    out_json = a.out / 'descriptors.json'
    done = json.loads(out_json.read_text()) if out_json.exists() else {}
    rows = []
    for rec_path in a.records:
        name = rec_path.name.replace('_parametric.json', '')
        if name not in done:
            record = load_record(rec_path)
            config = config_from_args(namespace_from_record(record, {}))
            L = tuple(float(x) for x in config.box_dims)
            entry = {'final': describe(fibers_from_record(record, config), config, L)}
            snap = rec_path.with_name(f'{name}_placement.json')
            if snap.exists():
                entry['placement'] = describe(snapshot_fibers(snap, config), config, L)
            done[name] = entry
            out_json.write_text(json.dumps(done))
            print(f'{name}: {entry["final"]["n_fibers"]} fibers', flush=True)
        for state, d in done[name].items():
            rows.append(summary(name, state, d))
    with open(a.out / 'descriptors.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
