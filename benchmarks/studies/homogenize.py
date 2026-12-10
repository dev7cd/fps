# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Effective stiffness of an FPS RVE with the FFT solver sg-fft, compared with classical bounds.

The RVE is rebuilt from its parametric record and voxelised at each requested resolution N.
The grid of phase indices (0 matrix, 1 fibers, 2 pores) is solved by the batch executable
homogenize_rh of sg-fft (Lippmann-Schwinger, Eyre-Milton scheme) for the six unit macroscopic
strains. homogenize_rh works in Mandel notation (a homogeneous cell under the unit shear load
returns 2G, and the computed matrix is symmetric), so its matrix is converted to Voigt notation
(engineering shear strains); a homogeneous cell is solved first to check this conversion. The Voigt and Reuss bounds and the Hashin-Shtrikman bounds of an isotropic mixture
with the same volume fractions are written alongside.

Phases (MPa): glass fibers E = 72000, nu = 0.22; epoxy matrix E = 3500, nu = 0.35; pores as a
very soft phase E = soft * 3500 (default 1e-3), nu = 0.35.

    python benchmarks/studies/homogenize.py examples/RVE_05_parametric.json --res 45 90 135 180 \
        --sg_fft ../sg-fft --threads 8 --out benchmarks/studies/results/homogenization
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from cli import config_from_args  # noqa: E402
from export.voxelizer import TAG_FIBER, TAG_VOID, Voxelizer  # noqa: E402
from regenerate import fibers_from_record, load_record, namespace_from_record, voids_from_record  # noqa: E402

MATRIX = (3500.0, 0.35)
FIBER = (72000.0, 0.22)


def kg(E, nu):
    return E / (3 * (1 - 2 * nu)), E / (2 * (1 + nu))


def isotropic_stiffness(K, G):
    C = np.zeros((6, 6))
    C[:3, :3] = K - 2 * G / 3
    C[np.arange(3), np.arange(3)] = K + 4 * G / 3
    C[np.arange(3, 6), np.arange(3, 6)] = G
    return C


def hashin_shtrikman(fractions, phases):
    """Bounds on K and G of an isotropic mixture (Walpole form, valid for any number of phases)."""
    K = np.array([kg(*p)[0] for p in phases])
    G = np.array([kg(*p)[1] for p in phases])
    c = np.asarray(fractions)

    def bound(Kr, Gr):
        k = 1.0 / np.sum(c / (K + 4 * Gr / 3)) - 4 * Gr / 3
        z = Gr / 6 * (9 * Kr + 8 * Gr) / (Kr + 2 * Gr) if Gr > 0 else 0.0
        g = 1.0 / np.sum(c / (G + z)) - z
        return k, g

    lower = bound(K.min(), G.min())
    upper = bound(K.max(), G.max())
    return {'K': (lower[0], upper[0]), 'G': (lower[1], upper[1])}


def engineering_moduli(C):
    S = np.linalg.inv(C)
    return {'E1': 1 / S[0, 0], 'E2': 1 / S[1, 1], 'E3': 1 / S[2, 2],
            'G23': 1 / S[3, 3], 'G13': 1 / S[4, 4], 'G12': 1 / S[5, 5],
            'nu12': -S[0, 1] / S[0, 0], 'nu13': -S[0, 2] / S[0, 0], 'nu23': -S[1, 2] / S[1, 1]}


def isotropic_projection(C):
    """Bulk and shear moduli of the isotropic part of C (Voigt notation)."""
    K = (C[:3, :3].sum()) / 9
    G = (np.trace(C[:3, :3]) - (C[0, 1] + C[0, 2] + C[1, 2]) + 3 * np.trace(C[3:, 3:])) / 15
    return K, G


MANDEL_TO_VOIGT = np.diag([1, 1, 1, 2 ** -0.5, 2 ** -0.5, 2 ** -0.5])


def solve(grid, dims, phases, exe, threads, work, tol, max_iter):
    work.mkdir(parents=True, exist_ok=True)
    idx = np.zeros(grid.shape, dtype=np.uint8)
    idx[grid == TAG_FIBER] = 1
    idx[grid == TAG_VOID] = 2
    raw = work / 'phases.raw'
    idx.tofile(raw)                                  # C order: x slowest, as VoxelGrid reads it
    n = grid.shape[0]
    config = {'grid': {'Nx': n, 'Ny': n, 'Nz': n, 'physical_size': [float(d) for d in dims]},
              'geometry': {'type': 'from_raw_3d', 'filepath': str(raw), 'threshold': -1},
              'materials': [{'id': i, 'E': E, 'nu': nu} for i, (E, nu) in enumerate(phases)],
              'solver': {'max_iter': max_iter, 'tolerance': tol}}
    (work / 'config.json').write_text(json.dumps(config, indent=2))
    loads = work / 'loads.csv'
    loads.write_text('\n'.join(','.join('1' if i == j else '0' for j in range(6)) for i in range(6)) + '\n')
    out = work / 'stresses.csv'
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    t0 = time.perf_counter()
    proc = subprocess.run(['mpirun', '-np', '1', str(exe), str(work / 'config.json'), str(loads), str(out)],
                          capture_output=True, text=True, env=env)
    wall = time.perf_counter() - t0
    (work / 'solver.log').write_text(proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f'homogenize_rh failed ({proc.returncode}), see {work / "solver.log"}')
    rows = [r for r in csv.reader(l for l in out.read_text().splitlines() if l and not l.startswith('#'))]
    header, data = rows[0], np.array([[float(x) for x in r] for r in rows[1:]])
    sig = [header.index(k) for k in header if k.lower().startswith('sig')][:6]
    M = data[:, sig].T                                # column j = stresses under unit strain j
    asym = float(np.abs(M - M.T).max() / np.abs(M).max())
    C = MANDEL_TO_VOIGT @ (0.5 * (M + M.T)) @ MANDEL_TO_VOIGT
    return C, asym, wall


def check_convention(exe, work):
    """A homogeneous cell must give back the isotropic Voigt stiffness of its material."""
    C, _, _ = solve(np.zeros((8, 8, 8), dtype=np.uint8), (1.0, 1.0, 1.0), [MATRIX], exe, 1, work, 1e-10, 50)
    expected = isotropic_stiffness(*kg(*MATRIX))
    err = float(np.abs(C - expected).max() / np.abs(expected).max())
    if err > 1e-8:
        raise RuntimeError(f'stiffness convention check failed: relative error {err:.2e}')
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('record', type=Path)
    ap.add_argument('--res', type=int, nargs='+', default=[45, 90, 135, 180])
    ap.add_argument('--soft', type=float, default=1e-3, help='pore modulus / matrix modulus')
    ap.add_argument('--sg_fft', type=Path, default=ROOT.parent / 'sg-fft')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--tol', type=float, default=1e-6)
    ap.add_argument('--max_iter', type=int, default=3000)
    ap.add_argument('--out', type=Path, default=ROOT / 'benchmarks' / 'studies' / 'results' / 'homogenization')
    a = ap.parse_args()

    record = load_record(a.record)
    config = config_from_args(namespace_from_record(record, {}))
    fibers = fibers_from_record(record, config)
    voids = voids_from_record(record)
    dims = config.box_dims
    vol = float(np.prod(dims))
    vf = sum(f.get_real_volume() for f in fibers) / vol
    vp = sum(4 / 3 * np.pi * v.radius ** 3 for v in {v.id: v for v in voids}.values()) / vol
    pore = (a.soft * MATRIX[0], MATRIX[1])
    phases = [MATRIX, FIBER, pore]
    exe = a.sg_fft / 'build' / 'homogenize_rh'
    print(f'Convention check on a homogeneous cell: relative error {check_convention(exe, a.out / "check"):.1e}')
    name = a.record.name.replace('_parametric.json', '')
    vox = Voxelizer(config)

    fractions = [1 - vf - vp, vf, vp]
    hs = hashin_shtrikman(fractions, phases)
    Cs = [isotropic_stiffness(*kg(*p)) for p in phases]
    voigt = sum(c * C for c, C in zip(fractions, Cs))
    reuss = np.linalg.inv(sum(c * np.linalg.inv(C) for c, C in zip(fractions, Cs)))
    result = {'record': str(a.record), 'fiber_vf': vf, 'pore_vf': vp, 'phases_MPa': {
        'matrix': MATRIX, 'fiber': FIBER, 'pore': pore}, 'bounds': {
        'hashin_shtrikman': hs, 'voigt_KG': isotropic_projection(voigt), 'reuss_KG': isotropic_projection(reuss)},
        'runs': []}
    for n in a.res:
        grid = vox.create_grid(fibers, voids, res=n)
        C, asym, wall = solve(grid, dims, phases, exe, a.threads, a.out / name / f'N{n}_soft{a.soft:g}',
                              a.tol, a.max_iter)
        K, G = isotropic_projection(C)
        run = {'N': n, 'voxel_fiber_vf': float(np.mean(grid == TAG_FIBER)),
               'voxel_pore_vf': float(np.mean(grid == TAG_VOID)), 'C_MPa': C.tolist(), 'asymmetry': asym,
               'moduli': engineering_moduli(C), 'K_iso': K, 'G_iso': G, 'wall_s': wall, 'threads': a.threads}
        result['runs'].append(run)
        m = run['moduli']
        print(f'{name} N={n}: E1 {m["E1"]:.0f} E2 {m["E2"]:.0f} E3 {m["E3"]:.0f} G12 {m["G12"]:.0f} MPa, '
              f'K {K:.0f} in [{hs["K"][0]:.0f}, {hs["K"][1]:.0f}], G {G:.0f} in [{hs["G"][0]:.0f}, {hs["G"][1]:.0f}], '
              f'asym {asym:.1e}, {wall:.0f} s', flush=True)
        (a.out / f'{name}_soft{a.soft:g}.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
