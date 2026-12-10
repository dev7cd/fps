# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Conforming tetrahedral meshes of stored RVEs: success rate, cost and quality.

Each record is regenerated with regenerate.py (no placement) with the Gmsh export, one run at a
time since the mesher uses every core. For each run: status and cause of the export check, time
spent building the tubes, fragmenting and meshing, peak memory of the process, number of
tetrahedra and nodes, element quality (minimum SICN and gamma per group), volume errors and, for
periodic meshes, the face pairing and node matching.

    python benchmarks/studies/mesh_study.py benchmarks/studies/results/size/rves/dense_L1_s*_parametric.json \
        --periodic --res_mesh 20 --out benchmarks/studies/results/mesh
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from benchmarks.machine import machine_record  # noqa: E402

KEYS = ['rve', 'res_mesh', 'periodic', 'status', 'cause', 'wall_s', 'max_rss_mb', 'tubes_s', 'fragmentation_s',
        'meshing_s', 'n_tetrahedra', 'n_nodes', 'minSICN_min', 'minSICN_median', 'fraction_minSICN_below_0.1',
        'gamma_min', 'gamma_median', 'mesh_volume_error', 'inclusion_volume_error', 'n_inclusion_solids',
        'paired_faces', 'unpaired_faces', 'unmatched_nodes']


def run(record, res_mesh, periodic, out, timeout):
    name = record.name.replace('_parametric.json', '')
    prefix = out / 'runs' / f'{name}_res{res_mesh}{"_periodic" if periodic else ""}'
    prefix.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / 'regenerate.py'), str(record), '--mesh', '--res_mesh', str(res_mesh),
           '--res_fft', '32', '--output', str(prefix)] + (['--periodic_mesh'] if periodic else [])
    t0 = time.perf_counter()
    with open(f'{prefix}.log', 'w') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        try:
            _, status, usage = os.wait4(proc.pid, 0)
        except KeyboardInterrupt:
            proc.kill()
            raise
        proc.returncode = os.waitstatus_to_exitcode(status)
    row = {'rve': name, 'res_mesh': res_mesh, 'periodic': periodic, 'wall_s': round(time.perf_counter() - t0, 1),
           'max_rss_mb': round(usage.ru_maxrss / 1024, 1)}
    check = Path(f'{prefix}_export_check.json')
    if not check.exists():
        row.update(status='no export check', cause=f'exit code {proc.returncode}')
        return row
    d = json.loads(check.read_text())
    row.update(status=d['status'], cause=d['cause'], **{k: d.get('timings', {}).get(k) for k in
                                                       ('tubes_s', 'fragmentation_s', 'meshing_s')})
    ms = d.get('mesh_statistics') or {}
    if ms:
        row['n_tetrahedra'] = sum(g['n_tetrahedra'] for g in ms.values())
        row['n_nodes'] = max(g['n_nodes'] for g in ms.values())
        row['minSICN_min'] = min(g['minSICN']['min'] for g in ms.values())
        row['minSICN_median'] = min(g['minSICN']['median'] for g in ms.values())
        row['fraction_minSICN_below_0.1'] = max(g['fraction_minSICN_below_0.1'] for g in ms.values())
        row['gamma_min'] = min(g['gamma']['min'] for g in ms.values())
        row['gamma_median'] = min(g['gamma']['median'] for g in ms.values())
    c = d.get('checks') or {}
    row['mesh_volume_error'] = c.get('mesh_volume_error')
    row['inclusion_volume_error'] = c.get('inclusion_volume_error')
    row['n_inclusion_solids'] = c.get('n_inclusion_solids')
    per = d.get('periodicity') or {}
    row.update(paired_faces=per.get('paired_faces'), unpaired_faces=per.get('unpaired_faces'),
               unmatched_nodes=per.get('unmatched_nodes'))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('records', type=Path, nargs='+')
    ap.add_argument('--res_mesh', type=int, nargs='+', default=[20])
    ap.add_argument('--periodic', action='store_true')
    ap.add_argument('--timeout', type=float, default=3 * 3600.0)
    ap.add_argument('--out', type=Path, default=ROOT / 'benchmarks' / 'studies' / 'results' / 'mesh')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'machine.json').write_text(json.dumps(machine_record(jobs=1, command='python ' + ' '.join(sys.argv)),
                                                   indent=2) + '\n')
    path = a.out / 'mesh_runs.csv'
    for record in a.records:
        for res in a.res_mesh:
            row = run(record, res, a.periodic, a.out, a.timeout)
            new = not path.exists()
            with open(path, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=KEYS, lineterminator='\n')
                if new:
                    w.writeheader()
                w.writerow({k: row.get(k) for k in KEYS})
            print(f"{time.strftime('%H:%M:%S')} {row['rve']} res {res}: {row['status']} in {row['wall_s']:.0f} s, "
                  f"{row.get('n_tetrahedra')} tets, {row['max_rss_mb']:.0f} MB", flush=True)


if __name__ == '__main__':
    main()
