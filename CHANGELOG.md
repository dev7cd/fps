# Changelog

## v7.1.0 (2026-12-10)

Geometric fidelity of the exported fibers. The audit of v7.0.0 certified the tubes of the
100-point sampled centerline, whereas the CAD export swept a spline through those points:
on the example records, that spline lay up to 1.2e-3 away from the audited polyline (three
times the reported minimum clearance), the true spline up to 3e-3. The radius of curvature
of the spline could also fall below the fiber radius (0.63 r on the dilute example), so the
swept tube folded, and one fiber of the dilute example overlapped itself. RVEs generated with
v7.0.x are not comparable with RVEs generated with v7.1 (records written by v7.0.x are refused
by `regenerate.py` with an explicit message).

### Correctness

- **One geometry everywhere**: the centerline is the uniform Catmull–Rom spline through the
  control points (`geometry/spline.py`), sampled at k points per span (chords below 0.45 r).
  The CAD path is the spline itself (one exact cubic Bezier edge per span). Collision tests,
  the audit and the pore tests add to the radius a rigorous bound of the spline-to-sample
  distance, so they cover the spline tube and not only its samples.
- **Curvature**: the radius of curvature of the spline (certified bound, 64 sub-intervals per
  span) is kept above `--min_bend_ratio` × r (default 1.25) during the walk and the
  densification; the audit refuses any fiber whose tube would fold (ratio ≤ 1).
- **Self-contact**: a fiber may no longer meet its own distant parts (zero shift). The walk,
  the group validity test and the densification check it; the audit adds it to the clearance.
- Fiber volume = section area × arc length of the spline (Gauss–Legendre quadrature), exact
  for the embedded tube (Pappus' theorem).
- **Pores** keep a gap of at least `--void_gap` (default 0.02 r, the cushion the densifier
  leaves between fibers) from every fiber, every other pore and every cell face. The pore
  audit enforces it. v7.0.0 let pores touch fibers (gaps down to 7e-6 on the dense example),
  which is thinner than the sag of any surface triangle, so those RVEs could not be meshed.
- The pore audit now examines every fiber that could come closer to a pore than the required
  gap. It only looked at fibers within reach of an overlap, so a pore at a positive gap below
  `--void_gap` from a fiber passed. The pore generator already kept the gap, so the RVEs of
  v7.1 were not affected (same audit results on the examples).
- With `--no_optimize`, the fibers are now brought back into the cell before the audit (they
  were left where the walk ended, and the audit could refuse the RVE with F05).

### Meshing (Gmsh)

- The tube of a fiber is swept along a chain of exact Bezier edges, one per span, with
  `Geometry.OCCParallel`. Each tube is cut by the cell as soon as it is built, in small scratch
  models moved to the main model through BREP files, so the global fragmentation only sees the
  pieces inside the cell. On the dilute example, building the tubes and fragmenting now take
  17 s; with v7.0.0 the fragmentation did not finish within 45 min.
- `--res_mesh` had no effect (the size at the interfaces was fixed at r/6). It now sets the number
  of elements around the circumference of a fiber (default 20). `--mesh_threads` sets the
  threads of the 3D mesher (default: every core). On a 12-thread laptop, the whole run of the
  dilute example, mesh included, takes 2 min 45 s. The dense example of the article (155 fibers,
  236 pores) gets its periodic mesh in about 11 min (10.8 million tetrahedra, 12 GB at most).
- Pores form their own physical group, `PORES` (tag 3), next to `INCLUSIONS` (fibers, tag 1) and
  `MATRIX` (tag 2); they were previously meshed in the fiber group. The export check compares
  the meshed pore volume with that of the spheres, as it does for the fibers.
- **Cell window**: a periodic medium has no preferred origin, so FPS translates every fiber by
  the same vector (modulo the cell) to keep the tubes and their flat end discs away from
  tangencies with the faces and edges of the cell (`generation/window.py`). Near such a
  tangency the Boolean cut leaves a sliver that the tetrahedral mesher cannot follow (HXT stops
  on overlapping facets), or cuts two opposite faces differently, so that they cannot be paired
  in a periodic mesh. The translation does not change the distances between fibers, the audit
  verdict or the statistics. It is chosen deterministically and stored under `cad_window` in
  the record.
- Periodic meshes: the constraints are set before a single meshing pass (v7.0.0 meshed
  twice), only between plane faces lying in the cell faces (small pieces of tube surface near a
  face were taken for faces and paired wrongly), and the export check verifies that every node
  of a face has its translate on the opposite face (within 1e-6 of the cell size).
- The global fragmentation runs without OCC parallelism: the parallel version took 22.6 GB on
  the dense example, against 9.3 GB serially (115 s instead of 70 s).
- The export check records the time spent on tubes, fragmentation and meshing, and the
  quality of the tetrahedra (minimum SICN and gamma, per group). If HXT fails, the Delaunay
  mesher of Gmsh is tried once. A volume left without elements fails the check instead of
  stopping the run.

### Performance

- The Bishop frames, used only by the CAD export, are computed on first access. They took
  about 40 % of the generation time.
- The distance kernels skip pairs of segments whose bounding boxes are already farther apart
  than the current best distance. The result is unchanged.
- The dense example of the article is generated in 5.7 min (about 21 min before these two
  changes).
- The voxeliser tests each piece of a tube (the flat-ended cylinder of a segment, the wedge of a
  bend) only on the voxels of its own bounding box, instead of testing every voxel of the
  fiber's box against every piece. The grid is the same, voxel for voxel. On the RVE of the
  benchmark (155 fibers, V_f = 30 %), a 512³ grid takes 2 s instead of 10 min with v7.0.0
  (21 min with the finer centerline sampling of v7.1 and the former kernel).

### Diagnostics

- The validity record lists the ten closest pairs with their kind (pair, self image, self),
  the smallest radius of curvature and the largest sampling bound; the log prints them when
  the audit fails.
- The parametric record states, under `targets`, whether the requested fiber and pore volume
  fractions were reached (FPS still exports the admissible RVE reached, with a warning).
- `--mesh` re-enables the Gmsh export, e.g. when regenerating a record written with
  `--no_mesh`.
- The example records of `examples/` were regenerated with v7.1.

### Documentation and studies

- `docs/VALIDATION.md` gathers the checks made for the revision of the SoftwareX article:
  audit verdicts on 21 constructed configurations, meshes of the examples, convergence of the
  voxel representation, descriptors over seeds, cell sizes and densification, pores inserted
  into stored RVEs, and FFT homogenisation of the examples. The scripts are in
  `benchmarks/studies/` and their results in `benchmarks/studies/results/`.
- `benchmarks/render_cad_mesh.py` draws the CAD models and the mesh of the examples, with
  sections through the thinnest matrix films.
- The README describes the tests by area, the targets that cannot be reached and the
  performance of v7.1.

## v7.0.0 (2026-11)

Version described in the SoftwareX article. It replaces v6.1.0, whose placement
could produce interpenetrating fibers; RVEs generated with v6.x are not comparable
with RVEs generated with v7 (the same seed now yields a different, admissible
microstructure).

### Correctness

- Collision detection: the periodic ghost of a fiber no longer hides its own root
  fiber from the neighbour query; `--clearance` reaches the collision kernel; the
  free-point test checks a real segment; the spatial index is rebuilt after
  densification moves fibers.
- **Blocking geometric audit** (`validation/geometric_audit.py`) with its own
  distance kernel (`validation/audit_distance.py`), qualified against an exact
  rational oracle: no export unless every pair of fibers, and every fiber against
  its own periodic images, is disjoint. Status, scope, measured clearance,
  responsible pair and SHA-256 hashes in `{prefix}_validity.json`.
- **Pores**: the generator tested pores against the root fibers only, so a pore
  near a face could overlap the periodic image of a fiber crossing the opposite
  face; every useful image is now tested with an exact point-to-segment distance,
  and a blocking **pore audit** checks pore–pore and pore–fiber non-overlap before
  any export (`--porosity` was refused altogether by the first version of the audit).
- Voxeliser: flat-ended swept tubes, robust to folded fibers; non-circular
  sections are refused instead of being rasterised as circles.
- CAD export readable by Abaqus (no loose geometry), `MATRIX` and `INCLUSIONS`
  physical groups disjoint (the matrix group covered the whole box), and a
  post-export check (`{prefix}_export_check.json`).

### Densification

- Stage 2 is now a force-biased **collective rearrangement**: batches of fibers
  are inserted with overlaps allowed and relaxed away; fibers bend, their step
  length and turning angles are restored after each sweep; rounds that cannot
  be relaxed are rolled back. CLI: `--dens_sweeps` and `--dens_damping` added,
  `--compression` removed; `--opt_iters`, `--jitter` and `--injection` are now
  honoured (they were ignored in v6.1.0).

### Reproducibility

- The parametric record stores the complete CLI argument set, the software
  versions, the duration of each phase and the pores.
- Without `--seed`, a seed is drawn, logged and recorded.
- `regenerate.py` / `fps-regenerate` rebuilds every export from a parametric
  record without re-running placement (only export options may change).
- PGM slices are prefixed (`{prefix}_slice****.pgm`).

### Exports

- Abaqus voxel mesh (`--abaqus`, C3D8) with periodic equations.

### Packaging

- Console scripts `fps`, `fps-regenerate`, `fps-gui` (`fps` used to point to the
  argument parser and generated nothing).
- NumPy 2 supported; tested on Python 3.9–3.13 (Linux) and 3.12 (macOS, Windows).
- `benchmarks/`: scripts, results and machine description of the article figures.
- License: AGPL-3.0-or-later only (no dual licensing); `Licence.txt`.

## v6.1.0 (2026-07)

Initial public version (MIT, then AGPL-3.0-or-later).
