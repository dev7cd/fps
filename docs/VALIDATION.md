# Validation of FPS 7.1.0

This report collects the checks run for the revision of the SoftwareX article on
FPS. The article gives the main numbers; the complete tables are below, with the
command that produces each of them. All results were obtained with the code of
version 7.1.0 on a laptop with an Intel Core i5-1335U (12 logical cores, 32 GB of RAM,
Linux, Python 3.13); the `machine.json` files and the records give the exact commit
and library versions.

| Study | Script | Results |
|-------|--------|---------|
| Audit verdicts on constructed cases | `benchmarks/studies/audit_cases.py` | `benchmarks/studies/results/audit/` |
| Conforming meshes of the examples | `regenerate.py` (export check) | `examples/`, Table 2 below |
| Voxel convergence and artificial contacts | `benchmarks/studies/voxel_convergence.py` | `benchmarks/studies/results/voxels/` |
| Descriptors (seeds, cell size, densification) | `benchmarks/studies/analyze_descriptors.py` | `benchmarks/studies/results/descriptors/` |
| Cells of side 1.5 | `benchmarks/studies/run_studies.py` | `benchmarks/studies/results/size/` |
| Pores inserted into stored RVEs | `benchmarks/studies/pore_study.py` | `benchmarks/studies/results/pores/` |
| FFT homogenisation | `benchmarks/studies/homogenize.py` | `benchmarks/studies/results/homogenization/` |
| Generation time and voxeliser | `benchmarks/run_generation.py`, `benchmarks/run_voxelizer.py` | `benchmarks/results/` |

The benchmark RVEs (6 volume fractions from 5 to 30 %, 3 seeds each) are described by
their parametric records, written by `benchmarks/run_generation.py` in
`benchmarks/results/rves/`. These records are archived on Zenodo
(https://doi.org/10.5281/zenodo.25052917) rather than in the repository; every export
can be rebuilt from them with `regenerate.py`.

## 1. Geometric audit on constructed configurations

Each configuration is built in a unit cell with fibers of radius 0.02, so that its
true answer is known. The audit must return `passed` when every clearance is at
least the requested one (zero unless stated) and no tube can fold, `failed`
otherwise, and `undetermined` when its inputs do not allow a conclusion.

```bash
python benchmarks/studies/audit_cases.py --out benchmarks/studies/results/audit
```

| Case | Expected | Returned | Clearance |
|------|----------|----------|-----------|
| Pair, clear (gap 1e-3) | passed | passed | 1.0e-3 |
| Pair, nearly touching (gap 1e-9) | passed | passed | 1.0e-9 |
| Same pair, clearance 1e-6 requested | failed | failed | 1.0e-9 |
| Pair, overlap (gap -1e-6) | failed | failed | -1.0e-6 |
| Pair across face x, gap -1e-4 between images | failed | failed | -1.0e-4 |
| Pair across face x, gap +1e-4 between images | passed | passed | 1.0e-4 |
| Pair across the xy edge (images) | failed | failed | -4.6e-3 |
| Pair across the xyz corner (images) | failed | failed | -8.0e-3 |
| Fiber longer than the cell meeting its own image | failed | failed | -2.1e-2 |
| Fiber longer than the cell, clear of its images | passed | passed | 2.3e-2 |
| Self-intersecting loop | failed | failed | -3.0e-2 |
| Loop whose passes are 0.1 apart | passed | passed | 2.5e-2 |
| Folded tube (radius of curvature below r) | failed | failed | -1.9e-2 |
| Centerline edited after sampling | undetermined | undetermined | |
| Image needing a shift of 2 periods | undetermined | undetermined | |
| Non-integer fiber identifier | undetermined | undetermined | |
| Pores clear of fibers, pores and faces | passed | passed | 0.27 |
| Pore overlapping a fiber | failed | failed | -1.0e-2 |
| Pore closer to a fiber than the required gap (0.02 r) | failed | failed | 2.0e-4 |
| Two overlapping pores | failed | failed | -1.0e-2 |
| Pore nearly touching a face | failed | failed | 1.0e-5 |

All 21 verdicts are the expected ones. The CSV file also gives the kind of pair, the
periodic shift and the cause reported by the audit.

## 2. Conforming meshes of the examples

The two example records of `examples/` were exported with the Gmsh path and 20
elements around a fiber (`--res_mesh 20`, the default), the dense one with a periodic
mesh:

```bash
python regenerate.py examples/RVE_05_parametric.json --output RVE_05
python regenerate.py examples/RVE_UD_30_parametric.json --output RVE_UD_30
```

Each export writes `<output>_export_check.json`, from which the table is taken.

| | Dilute RVE | Three-phase RVE, periodic |
|---|---|---|
| Fibers / pores | 26 / 0 | 155 / 236 |
| Solids, fibers / pores | 81 / 0 | 544 / 236 |
| Tetrahedra (10^6), fibers / pores / matrix | 0.72 / 0 / 0.92 | 4.36 / 0.28 / 6.13 |
| Median of the minimum SICN, fibers / pores / matrix | 0.77 / - / 0.69 | 0.78 / 0.78 / 0.77 |
| Elements with a minimum SICN below 0.1 | < 1e-4 | < 1e-4 |
| Face pairs matched / boundary nodes without translate | - | 417 / 0 |
| Tubes / fragmentation / meshing (s) | 12 / 4 / 131 | 78 / 126 / 290 |
| Peak memory of the whole run | 2.1 GB | 12 GB |

The mesh volume equals the cell volume to 1e-15. The fiber and pore volumes of the
three-phase mesh are 1.2 and 1.8 % below the exact ones, since the meshed surfaces are
polygonal; the error decreases when `--res_mesh` increases. Fibers, pores and matrix
are the physical groups `INCLUSIONS` (1), `PORES` (3) and `MATRIX` (2). The STEP file
read back by Gmsh holds the 781 expected solids, and no interior face is unshared.
The narrowest matrix films (about 0.06 r between two fibers and between a fiber and a
pore) are meshed with one or two elements across; `benchmarks/render_cad_mesh.py`
draws the CAD models, the faces of the mesh and these sections (Figure 2 of the
article).

## 3. Voxel representation

For each grid of N^3 voxels, the voxelised phase fractions and interface areas are
compared with the exact values computed from the geometry (section area times arc
length for the fibers, 4/3 pi R^3 for the pores). Every inclusion is also rasterised
with its own label, and the pairs of distinct inclusions sharing a voxel face are
counted although the geometry keeps them apart.

```bash
python benchmarks/studies/voxel_convergence.py examples/RVE_05_parametric.json \
    examples/RVE_UD_30_parametric.json --res 32 64 128 256 512
```

Three-phase RVE (exact fiber fraction 0.30093, pore fraction 0.02013, fiber area
30.48, pore area 2.155):

| N | Voxels per diameter | Fiber fraction | Pore fraction | Fiber area, faces | Fiber area, Crofton | Contacts f-f / f-p / p-p |
|---|---|---|---|---|---|---|
| 32 | 1.3 | 0.30167 | 0.01981 | 34.93 | 23.28 | 1313 / 204 / 26 |
| 64 | 2.6 | 0.30079 | 0.02024 | 41.51 | 27.67 | 1258 / 157 / 24 |
| 128 | 5.1 | 0.30073 | 0.02016 | 44.03 | 29.35 | 1102 / 98 / 14 |
| 256 | 10.2 | 0.30085 | 0.02013 | 44.96 | 29.97 | 899 / 46 / 7 |
| 512 | 20.5 | 0.30082 | 0.02014 | 45.23 | 30.15 | 542 / 15 / 3 |

Dilute RVE (exact fiber fraction 0.05053, fiber area 5.119):

| N | Fiber fraction | Fiber area, faces | Fiber area, Crofton | Fiber-fiber contacts |
|---|---|---|---|---|
| 32 | 0.05084 | 6.92 | 4.61 | 18 |
| 64 | 0.05052 | 7.47 | 4.98 | 14 |
| 128 | 0.05053 | 7.60 | 5.07 | 8 |
| 256 | 0.05050 | 7.63 | 5.09 | 4 |
| 512 | 0.05051 | 7.65 | 5.10 | 2 |

- From 64^3 on, the fiber fraction is within 0.1 % of its exact value. The pore
  fraction is within 0.6 % at 64^3 and 0.2 % from 128^3 on.
- Counting voxel faces overestimates the interface areas by about 3/2, as expected for
  surfaces of random orientation. Two thirds of this count (the Cauchy-Crofton
  estimate) is within 1.1 % of the exact area at 512^3 (0.4 % for the dilute RVE).
  Marching cubes on the binary indicator overestimates the area by about 8 % at 256^3.
- Inclusions closer than about one voxel touch in the voxel field. The largest true
  gap between two inclusions in contact decreases with N (1.5e-3 at 512^3 for the dense
  RVE, that is 0.07 r), but 542 fiber pairs of the dense RVE still touch at 512^3.
  Densified RVEs, whose clearances go down to 0.02 r, cannot avoid this at practical
  resolutions; the list of pairs with their true gaps is in `voxel_contacts.json`.

## 4. Microstructural descriptors

For each record, per fiber: arc length, tortuosity (arc length over chord), largest
and mean of kappa r, Hermans factor of the mean direction with the bias axis x, and the
smallest gap to another fiber. Per RVE: the segment-weighted orientation tensor, the
axial Hermans factor and the two-point correlation function of the fiber phase.

```bash
python benchmarks/studies/analyze_descriptors.py benchmarks/results/rves/*_parametric.json \
    examples/*_parametric.json benchmarks/studies/results/size/rves/*_parametric.json \
    --out benchmarks/studies/results/descriptors
```

### 4.1 Spread between seeds

Benchmark RVEs (default settings: weak uniaxial bias along x of strength 0.22, maximum
turning angle 70 degrees; 3 seeds per volume fraction). Mean and standard deviation
over the seeds:

| V_f | Hermans factor (x) | Axial factor (AD-PCA) | Mean tortuosity | Largest kappa r |
|---|---|---|---|---|
| 5 % | 0.353 +/- 0.019 | 0.724 +/- 0.020 | 1.58 +/- 0.24 | 0.800 |
| 10 % | 0.342 +/- 0.010 | 0.689 +/- 0.016 | 1.75 +/- 0.21 | 0.800 |
| 15 % | 0.319 +/- 0.012 | 0.647 +/- 0.018 | 1.92 +/- 0.21 | 0.800 |
| 20 % | 0.318 +/- 0.012 | 0.643 +/- 0.029 | 1.92 +/- 0.11 | 0.800 |
| 25 % | 0.321 +/- 0.005 | 0.640 +/- 0.006 | 1.85 +/- 0.11 | 0.799 |
| 30 % | 0.321 +/- 0.004 | 0.648 +/- 0.0005 | 1.77 +/- 0.08 | 0.800 |

The largest kappa r is the certified bound of the spline curvature; it stays below
0.8, the value set by `--min_bend_ratio 1.25`. In every RVE the smallest gap between
fibers is the default clearance, 4.0e-4 (0.02 r). Three seeds give the order of the
spread, not a precise estimate of it.

### 4.2 Cell size and densification

Two RVEs with the settings of the dense example (aligned, V_f 30 %, no pores) were
generated in a cell of side 1.5 (522 fibers), with the fibers saved at the end of
sequential placement (`snapshot_main.py`):

```bash
python benchmarks/studies/run_studies.py size --jobs 4
```

Their records are archived on Zenodo with those of the benchmark; the other files of
these runs (logs, placement snapshots) stay in `benchmarks/studies/results/size/rves/`,
which is not versioned.

| RVE | State | Fibers | V_f | Hermans factor | Axial factor | Mean tortuosity | Mean of the largest kappa r per fiber |
|---|---|---|---|---|---|---|---|
| Example, side 1 | final | 155 | 0.301 | 0.496 | 0.826 | 1.34 | 0.710 |
| Side 1.5, seed 1 | placement | 365 | 0.210 | 0.497 | 0.849 | 1.35 | 0.766 |
| Side 1.5, seed 1 | final | 522 | 0.300 | 0.509 | 0.848 | 1.30 | 0.720 |
| Side 1.5, seed 4 | placement | 330 | 0.190 | 0.465 | 0.820 | 1.42 | 0.765 |
| Side 1.5, seed 4 | final | 522 | 0.300 | 0.487 | 0.832 | 1.34 | 0.717 |

- The cell of side 1.5 gives the descriptors of the unit cell within the spread of 4.1.
- Densification preserves the orientation and slightly straightens the fibers: the
  mean tortuosity decreases by 4 to 5 % and the largest curvature by 6 %.
- Each of these RVEs took 45 to 50 min and less than 0.5 GB (placement 7 to 11 min,
  densification 25 to 35 min, audit 8 min). Placement stalls at 19 to 21 %.

The study planned in `run_studies.py` (cells of side 0.75 to 1.5 with 5 seeds, and a
packing study at a target of 50 %) was stopped after these two runs to keep the cost of
the revision reasonable.

## 5. Pores

The pore generator of FPS is run on the fibers of stored RVEs, with radii drawn from a
normal law of mean 0.03 and standard deviation 0.002 and the default gap of 0.02 r.

```bash
python benchmarks/studies/pore_study.py benchmarks/results/rves/vf05_s*_parametric.json \
    benchmarks/results/rves/vf30_s*_parametric.json --void_vf 0.01 0.02 0.05
```

Mean over 3 seeds:

| Fiber V_f | Target | Reached | Pores | Mean radius | KS distance | Time (s) |
|---|---|---|---|---|---|---|
| 5 % | 1 % | 1.01 % | 88 | 0.0300 | 0.08 | 0.1 |
| 5 % | 2 % | 2.01 % | 178 | 0.0299 | 0.07 | 0.2 |
| 5 % | 5 % | 5.00 % | 445 | 0.0298 | 0.06 | 0.4 |
| 30 % | 1 % | 1.01 % | 107 | 0.0277 | 0.27 | 3.5 |
| 30 % | 2 % | 2.01 % | 236 | 0.0265 | 0.36 | 9.2 |
| 30 % | 5 % | 3.75 to 4.16 % | 621 | 0.0236 | 0.59 | 31.6 |

- With 5 % of fibers, the radii follow the prescribed law (mean within 1 %).
- With 30 % of fibers, the mean radius is 8, 11 and 21 % too small for 1, 2 and 5 % of
  pores. When a pore cannot be placed after 50 attempts, the generator reduces its
  radius, so the large pores are under-represented. The 5 % target is not reached
  (3.8 to 4.2 %), and FPS reports it.
- The pore audit passed in every run; the smallest gaps to fibers, other pores and
  faces are all above 0.02 r = 4e-4.
- The pores sit farther from the fibers than random points of the matrix: the median
  distance from a pore centre to the nearest fiber surface is 0.06 (dilute) and 0.03
  (dense), against 0.05 and 0.011 for random points. A pore centre cannot be closer
  than its radius plus the gap.

## 6. FFT homogenisation

The two examples were voxelised and their stiffness computed with the FFT solver
sg-fft (Lippmann-Schwinger equation, Eyre-Milton scheme) for the six unit macroscopic
strains. Phases: glass fibers (E = 72 GPa, nu = 0.22), epoxy matrix (E = 3.5 GPa,
nu = 0.35), pores as a soft phase of modulus 3.5 MPa (1e-3 of the matrix, nu = 0.35).
The executable `homogenize_rh` of sg-fft returns the stiffness in Mandel notation;
the script converts it to Voigt notation and checks the conversion on a homogeneous
cell first.

```bash
python benchmarks/studies/homogenize.py examples/RVE_05_parametric.json --res 90 180 \
    --sg_fft ../sg-fft --threads 8
python benchmarks/studies/homogenize.py examples/RVE_UD_30_parametric.json --res 90 \
    --tol 1e-5 --sg_fft ../sg-fft --threads 8 --out benchmarks/studies/results/homogenization/tol1e-5
```

| RVE | N | E1 | E2 | E3 | G23 | G13 | G12 | K iso | G iso | Time |
|---|---|---|---|---|---|---|---|---|---|---|
| Dilute | 90 | 4301 | 3969 | 3981 | 1481 | 1553 | 1542 | 4303 | 1524 | 6 min |
| Dilute | 180 | 4361 | 3978 | 3993 | 1476 | 1555 | 1544 | 4318 | 1528 | 47 min |
| Three-phase | 90 | 10976 | 7367 | 7342 | 2907 | 3537 | 3522 | 6841 | 3329 | 69 min |

Moduli in MPa, 8 threads. K iso and G iso are the moduli of the isotropic projection
of the stiffness tensor. Hashin-Shtrikman bounds: dilute RVE, 4076 <= K <= 4950 and
1362 <= G <= 2065; three-phase RVE, K <= 10966 and G <= 6468, the lower bounds
vanishing with the soft pores.

- The isotropic moduli lie between the bounds.
- The dilute RVE is nearly isotropic (E1 exceeds E2 and E3 by 8 to 10 %), and its moduli
  change by less than 1.5 % from 90^3 to 180^3.
- The three-phase RVE is nearly transversely isotropic about x (E1/E2 = 1.49,
  G12 close to G13, both above G23). Dividing the pore modulus by ten (3.5 to
  0.35 MPa) changes its moduli by less than 0.1 %.
- At a tolerance of 1e-6 the solver did not converge on the three-phase RVE (the
  residual stalled at 2e-6 after 3000 iterations), so it was solved at 1e-5 (2000 to
  2600 iterations). At 1e-5 the moduli of the dilute RVE differ from those at 1e-6 by
  less than 0.1 %.
- The three-phase RVE was computed at 90^3 only (a 180^3 run was estimated at about
  10 h). At this resolution, fibers closer than a voxel touch in the voxel field
  (section 3), so its moduli are indicative.

## 7. Generation time and voxeliser

The generation benchmark (6 volume fractions, 3 seeds, one thread per RVE) and the
voxeliser benchmark are described in the Performance section of `README.md`, with the
times measured with version 7.1.0. Their raw results are in `benchmarks/results/`:

```bash
python benchmarks/run_generation.py --jobs 3
python benchmarks/run_voxelizer.py benchmarks/results/rves/vf30_s1_parametric.json
```
