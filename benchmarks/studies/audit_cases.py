# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Verdicts of the geometric audit on constructed configurations (unit cell, fiber radius 0.02).

Each case is built so that its true answer is known: clear and nearly touching pairs, exact
contact, overlaps inside the cell and across a face, an edge or a corner, a fiber meeting its
own periodic image, a self-intersecting loop, a folded tube, inputs the audit cannot conclude
on, and pores against fibers, pores and faces. The table gives the expected and returned
verdicts, the clearance and the cause reported by the audit.

    python benchmarks/studies/audit_cases.py --out benchmarks/studies/results/audit
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core.fiber import Fiber  # noqa: E402
from core.void import Void  # noqa: E402
from validation.geometric_audit import audit, audit_pores  # noqa: E402

R = 0.02
BOX = (1.0, 1.0, 1.0)
PARAMS = {'fiber_section_type': 'circular', 'section_parameters': {}}


def fiber(fid, *pts):
    return Fiber(fid, np.array(pts, dtype=float), R, PARAMS)


def straight_pair(gap, offset=(0.0, 0.0, 0.0)):
    """Two parallel fibers along z whose tubes are `gap` apart."""
    x0 = 0.4
    a = fiber(1, (x0, 0.5, 0.2), (x0, 0.5, 0.5), (x0, 0.5, 0.8))
    x1 = x0 + 2 * R + gap
    b = fiber(2, (x1, 0.5, 0.2), (x1, 0.5, 0.5), (x1, 0.5, 0.8))
    return [a, b]


def loop(dz):
    """Planar circle of radius 6 r run over 1.15 turns, rising by dz per turn: the second pass lies on the first."""
    t = np.linspace(0, 2 * np.pi * 1.15, 22)
    pts = np.stack([0.5 + 6 * R * np.cos(t), 0.5 + 6 * R * np.sin(t), 0.5 + dz * t / (2 * np.pi)], axis=1)
    return [Fiber(1, pts, R, PARAMS)]


def fiber_cases():
    eps = 1e-9
    cases = [
        ('pair, clear (gap 1e-3)', 'passed', 0.0, straight_pair(1e-3)),
        ('pair, nearly touching (gap 1e-9)', 'passed', 0.0, straight_pair(eps)),
        ('pair, nearly touching, clearance 1e-6 requested', 'failed', 1e-6, straight_pair(eps)),
        ('pair, overlap (gap -1e-6)', 'failed', 0.0, straight_pair(-1e-6)),
        ('pair across face x (images, gap -1e-4)', 'failed', 0.0,
         [fiber(1, (0.01, 0.5, 0.2), (0.01, 0.5, 0.5), (0.01, 0.5, 0.8)),
          fiber(2, (1.01 - 2 * R + 1e-4, 0.5, 0.2), (1.01 - 2 * R + 1e-4, 0.5, 0.5), (1.01 - 2 * R + 1e-4, 0.5, 0.8))]),
        ('pair across face x (images, gap +1e-4)', 'passed', 0.0,
         [fiber(1, (0.01, 0.5, 0.2), (0.01, 0.5, 0.5), (0.01, 0.5, 0.8)),
          fiber(2, (1.01 - 2 * R - 1e-4, 0.5, 0.2), (1.01 - 2 * R - 1e-4, 0.5, 0.5), (1.01 - 2 * R - 1e-4, 0.5, 0.8))]),
        ('pair across edge xy (images)', 'failed', 0.0,
         [fiber(1, (0.01, 0.01, 0.2), (0.01, 0.01, 0.5), (0.01, 0.01, 0.8)),
          fiber(2, (0.985, 0.985, 0.2), (0.985, 0.985, 0.5), (0.985, 0.985, 0.8))]),
        ('pair across corner xyz (images)', 'failed', 0.0,
         [fiber(1, (0.01, 0.01, 0.01), (0.1, 0.12, 0.15)),
          fiber(2, (0.99, 0.99, 0.995), (0.9, 0.85, 0.8))]),
        ('fiber longer than the cell meets its own image', 'failed', 0.0,
         [fiber(1, (0.1, 0.5, 0.5), (0.6, 0.51, 0.5), (1.15, 0.52, 0.5))]),
        ('fiber longer than the cell, clear of its images', 'passed', 0.0,
         [fiber(1, (0.1, 0.3, 0.5), (0.6, 0.6, 0.5), (1.05, 0.9, 0.5))]),
        ('self-intersecting loop (zero shift)', 'failed', 0.0, loop(0.01)),
        ('loop whose passes are 0.1 apart', 'passed', 0.0, loop(0.1)),
        ('folded tube (radius of curvature < r)', 'failed', 0.0,
         [fiber(1, (0.3, 0.5, 0.5), (0.5, 0.5, 0.5), (0.51, 0.5, 0.52), (0.31, 0.5, 0.53))]),
    ]
    stale = straight_pair(1e-3)
    stale[0].centerline = stale[0].centerline + 1e-7                  # geometry changed after sampling
    cases.append(('stale centerline (edited after sampling)', 'undetermined', 0.0, stale))
    cases.append(('image needing a shift of 2 periods (fiber longer than 2 cells)', 'undetermined', 0.0,
                  [fiber(1, (0.1, 0.5, 0.5), (1.3, 0.55, 0.5), (2.5, 0.6, 0.5))]))
    cases.append(('non-integer fiber identifier', 'undetermined', 0.0,
                  [Fiber(1.5, np.array([(0.5, 0.5, 0.2), (0.5, 0.5, 0.8)]), R, PARAMS)]))
    return cases


def pore_cases():
    fib = [fiber(1, (0.5, 0.5, 0.2), (0.5, 0.5, 0.5), (0.5, 0.5, 0.8))]
    gap = 4e-4
    return [
        ('pores clear of fibers, pores and faces', 'passed', gap,
         [Void(1, np.array([0.3, 0.3, 0.5]), 0.03), Void(2, np.array([0.7, 0.7, 0.5]), 0.03)]),
        ('pore overlapping a fiber', 'failed', gap, [Void(1, np.array([0.5 + R + 0.02, 0.5, 0.5]), 0.03)]),
        ('pore closer to a fiber than the required gap', 'failed', gap,
         [Void(1, np.array([0.5 + R + 0.03 + gap / 2, 0.5, 0.5]), 0.03)]),
        ('two pores overlapping', 'failed', gap,
         [Void(1, np.array([0.3, 0.3, 0.5]), 0.03), Void(2, np.array([0.35, 0.3, 0.5]), 0.03)]),
        ('pore nearly touching a face', 'failed', gap, [Void(1, np.array([0.03 + 1e-5, 0.3, 0.5]), 0.03)]),
    ], fib


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=ROOT / 'benchmarks' / 'studies' / 'results' / 'audit')
    a = ap.parse_args()
    rows = []
    for name, expected, requested, fibers in fiber_cases():
        res = audit(fibers, BOX, requested)
        pair = res.get('responsible_pair') or {}
        rows.append({'kind': 'fibers', 'case': name, 'expected': expected, 'status': res['status'],
                     'clearance': res['min_clearance'], 'pair_kind': pair.get('kind'),
                     'shift_periods': pair.get('shift_periods'), 'stage': res['stage'], 'cause': res['cause']})
    cases, fib = pore_cases()
    for name, expected, gap, voids in cases:
        res = audit_pores(fib, voids, BOX, required_gap=gap)
        g = [res.get(k) for k in ('min_pore_pore_gap', 'min_pore_fiber_gap', 'min_pore_face_gap')]
        rows.append({'kind': 'pores', 'case': name, 'expected': expected, 'status': res['status'],
                     'clearance': min(x for x in g if x is not None), 'pair_kind': None, 'shift_periods': None,
                     'stage': None, 'cause': res['cause']})
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / 'audit_cases.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in r.items()})
    ok = 0
    for r in rows:
        match = r['status'] == r['expected']
        ok += match
        c = '' if r['clearance'] is None else f"{r['clearance']:+.2e}"
        print(f"{'ok ' if match else 'BAD'} {r['case'][:60]:60s} {r['status']:12s} {c:>10s}  {(r['cause'] or '')[:90]}")
    print(f'{ok}/{len(rows)} verdicts as expected')
    return 0 if ok == len(rows) else 1


if __name__ == '__main__':
    sys.exit(main())
