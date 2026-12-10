# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

import gmsh
import json
import os
import tempfile
import time
import re
import numpy as np
import logging
from generation.periodicity import PeriodicManager
from geometry import spline as cr_spline

## @var logger
#  @brief Logger for the gmsh_exporter module.
logger = logging.getLogger(__name__)

class GmshExporter:
    """!
    @class GmshExporter
    @brief Class responsible for generating .step and .msh files via GMSH.
    """

    def __init__(self, config):
        """!
        @brief Initialises the exporter with the RVE configuration.
        @param config FiberPackingConfig Configuration object holding box_dims and the mesh parameters.
        """
        self.config = config ##< Simulation configuration

    def generate_mesh(self, fibers, voids, output_path) -> dict:
        """!
        @brief Generates the CAD geometry (.step) and the mesh (.msh) robustly, then checks them.

        Performs the following steps:
        1. Creation of the matrix cube.
        2. Creation of the fibers (sweep/pipe) and pores (spheres).
        3. Boolean fragmentation to ensure interface conformity.
        4. Fragment sorting (clipping) and definition of the physical groups MATRIX, INCLUSIONS
           (fibers) and PORES (when there are pores).
        5. Volume meshing with adaptive size fields.
        6. Check of the exports, written to {output_path}_export_check.json (see check_exports).

        @param fibers List[Fiber] List of fibers to mesh.
        @param voids List[Void] List of pores to mesh.
        @param output_path str Path (without extension) for the output files.
        @return dict Export check record; its "status" is "passed" or "failed".
        """
        # Clean initialisation
        try:
            gmsh.finalize()
        except:
            pass

        gmsh.initialize()
        # Multi-threaded Boolean operations of OpenCASCADE for the tube cuts (turned off for the
        # global fragmentation, see below)
        gmsh.option.setNumber("Geometry.OCCParallel", 1)
        gmsh.model.add("RVE_Composite_Final")
        occ = gmsh.model.occ # Shortcut to the kernel
        dims = self.config.box_dims

        logger.info("Starting the geometric construction...")
        timings = {}
        t0 = time.perf_counter()

        # --- 1. CREATION OF THE MATRIX DOMAIN ---
        try:
            matrix_tag = occ.addBox(0, 0, 0, dims[0], dims[1], dims[2])
        except Exception as e:
            logger.error(f"Matrix creation error: {e}")
            gmsh.finalize()
            return self._write_check(output_path, {"status": "failed", "cause": f"matrix creation: {e}"})

        failed_tubes = []  # (fiber id, shift, error): a fiber missing from the exports must be reported

        # --- 2. CREATION OF THE INCLUSIONS (root fibers + ghosts) ---
        # Each tube is cut by the cell as soon as it is built, so that the global fragmentation
        # only sees the pieces inside the cell (fragmenting the whole tubes, most of a periodic
        # image lying outside, exhausted 24 GB on the dense example). Every Gmsh/OCC operation
        # costs time in proportion to the size of the model, so the tubes are built and cut in
        # small scratch models, TUBE_BATCH at a time, and moved to the main model through BREP
        # files (the native, exact format of OpenCASCADE).
        jobs = [(f, s) for f in fibers
                for s in PeriodicManager.generate_ghosts(f, dims) + [np.zeros(3)]]
        main_model = gmsh.model.getCurrent()
        inclusion_volumes = []
        with tempfile.TemporaryDirectory(prefix="fps_tubes_") as tmp:
            files = []
            for b in range(0, len(jobs), self.TUBE_BATCH):
                gmsh.model.add(f"tubes_{b}")
                box_tool = occ.addBox(0, 0, 0, dims[0], dims[1], dims[2])
                for f, s in jobs[b:b + self.TUBE_BATCH]:
                    try:
                        pipe = self._build_tube(occ, f, s)
                        if not self._inside_box(f, s, dims):
                            occ.intersect([pipe], [(3, box_tool)], removeObject=True, removeTool=False)
                    except Exception as e:
                        # Continue with the other tubes; the check marks the export as failed
                        failed_tubes.append((f.id, [float(c) for c in s], str(e)))
                        logger.warning(f"Tube of fiber {f.id} (shift {s}) failed: {e}")
                occ.remove([(3, box_tool)], recursive=True)
                occ.synchronize()
                if gmsh.model.getEntities(3):
                    files.append(os.path.join(tmp, f"tubes_{b}.brep"))
                    gmsh.write(files[-1])
                gmsh.model.remove()
                gmsh.model.setCurrent(main_model)
            for path in files:
                inclusion_volumes.extend(t for d, t in occ.importShapes(path) if d == 3)

        logger.info(f"{len(inclusion_volumes)} fiber pieces inside the cell.")

        # --- 3. CREATION OF THE POROSITY ---
        # The pores follow the fiber pieces in the list of fragmentation tools, so that their
        # children can be told apart in the fragmentation map
        n_fiber_volumes = len(inclusion_volumes)
        for v in voids:
            try:
                inclusion_volumes.append(occ.addSphere(v.center[0], v.center[1], v.center[2], v.radius))
            except Exception as e:
                failed_tubes.append(("void", [float(c) for c in v.center], str(e)))
                logger.warning(f"Pore at {v.center} failed: {e}")

        # --- 4. FRAGMENTATION (boolean) ---
        occ.synchronize()
        timings["tubes_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        logger.info("Boolean fragmentation in progress...")

        try:
            # Serial: the parallel General Fuse of OCC took 22.6 GB on the dense example (9.3 GB
            # serial, 115 s instead of 70 s). The cuts of the small tube batches stay parallel.
            gmsh.option.setNumber("Geometry.OCCParallel", 0)
            # fragment returns (new_objects, mapping parents->children)
            out, out_map = occ.fragment([(3, matrix_tag)], [(3, v) for v in inclusion_volumes])
        except Exception as e:
            logger.error(f"Critical GMSH fragmentation failure: {e}")
            gmsh.finalize()
            return self._write_check(output_path, {"status": "failed", "cause": f"fragmentation: {e}"})

        occ.synchronize()
        timings["fragmentation_s"] = time.perf_counter() - t0
        logger.info(f"Fragmentation finished in {timings['fragmentation_s']:.1f} s.")

        # --- 5. SORTING OF THE FRAGMENTS ---
        # out_map[0]  -> children of the matrix (index 0 of fragment's first argument)
        # out_map[1:1 + n_fiber_volumes] -> children of the fiber pieces
        # out_map[1 + n_fiber_volumes:]  -> children of the pores
        # A piece inside an inclusion is a child of both the box and the inclusion: it belongs to
        # the inclusion only, otherwise MATRIX would cover the whole box.
        eps = 1e-5

        def is_inside(tag):
            # Clipping: is the centre of mass inside the box [0, dims]?
            com = occ.getCenterOfMass(3, tag)
            return all(-eps <= com[i] <= dims[i] + eps for i in range(3))

        fiber_children = list(dict.fromkeys(t for c in out_map[1:1 + n_fiber_volumes] for _, t in c))
        # Pores and fibers are disjoint (pore audit); a shared child would stay with the fibers
        pore_children = list(dict.fromkeys(t for c in out_map[1 + n_fiber_volumes:] for _, t in c
                                           if t not in fiber_children))
        children = fiber_children + pore_children
        matrix_tags = list(dict.fromkeys(t for _, t in out_map[0] if t not in children))
        inclusion_tags = [t for t in fiber_children if is_inside(t)]
        pore_tags = [t for t in pore_children if is_inside(t)]
        # Clean removal of what sticks out
        kept = set(inclusion_tags) | set(pore_tags)
        outside = [(3, t) for t in children if t not in kept]
        if outside:
            occ.remove(outside, recursive=True)
        occ.synchronize()

        # Physical groups
        if matrix_tags:
            gmsh.model.addPhysicalGroup(3, matrix_tags, tag=2, name="MATRIX")
        if inclusion_tags:
            gmsh.model.addPhysicalGroup(3, inclusion_tags, tag=1, name="INCLUSIONS")
        if pore_tags:
            gmsh.model.addPhysicalGroup(3, pore_tags, tag=3, name="PORES")

        # Store the inclusion tags (fibers and pores) for the size fields
        self._inclusion_tags = inclusion_tags + pore_tags

        # --- 6. EXPORTS ---
        logger.info(f"Finalisation: {len(matrix_tags)} matrix fragments, {len(inclusion_tags)} fiber "
                    f"fragments, {len(pore_tags)} pore fragments.")

        # CAD
        gmsh.write(f"{output_path}.step")

        # Mesh
        logger.info("Adaptive meshing...")

        # Base sizes: --res_mesh elements around the circumference of a fiber at the interfaces
        res = self._resolution()
        min_size = 2.0 * np.pi * self.config.fiber_radius / res
        max_size = max(self.config.box_dims) / 8.0
        # Threads of the 3D mesher (HXT is parallel): 0 lets Gmsh use every core
        gmsh.option.setNumber("General.NumThreads", int(getattr(self.config, 'mesh_threads', 0)))

        gmsh.option.setNumber("Mesh.CharacteristicLengthMin", min_size)
        gmsh.option.setNumber("Mesh.CharacteristicLengthMax", max_size)

        # Adaptive size fields (Distance + Threshold around the interfaces)
        if getattr(self.config, 'enable_adaptive_mesh', True):
            self._setup_size_fields(dims, min_size, max_size)
        else:
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", self._resolution())

        # 3D mesh optimiser
        gmsh.option.setNumber("Mesh.Algorithm3D", 10) # 1=Delaunay, 10=HXT (fast/parallel)

        mesh_error = None
        periodic = None
        t0 = time.perf_counter()
        try:
            # Periodic constraints on opposite faces, set before meshing so that a single
            # generation produces matching surface meshes
            if getattr(self.config, 'enable_periodic_mesh', False):
                periodic = self._apply_periodic_constraints(dims)
            try:
                gmsh.model.mesh.generate(3)
                self._require_volume_elements()
            except Exception as e:
                # HXT stops on nearly degenerate facets. The Delaunay mesher of Gmsh is tried once;
                # whatever it produces goes through the same checks below.
                logger.warning(f"HXT 3D meshing failed ({e}); retrying with the Delaunay mesher.")
                timings["hxt_failed"] = True
                gmsh.model.mesh.clear()
                gmsh.option.setNumber("Mesh.Algorithm3D", 1)
                if periodic is not None:
                    periodic = self._apply_periodic_constraints(dims)
                gmsh.model.mesh.generate(3)
                self._require_volume_elements()

            gmsh.write(f"{output_path}.msh")
        except Exception as e:
            mesh_error = str(e)
            logger.error(f"Meshing failed: {e}")
        timings["meshing_s"] = time.perf_counter() - t0

        expected = sum(f.get_real_volume() for f in fibers)
        # Pores are given with their periodic images (same identifier): one sphere per pore
        radii = {v.id: float(v.radius) for v in voids}
        expected_pores = sum(4.0 / 3.0 * np.pi * r ** 3 for r in radii.values()) if radii else None
        record = self.check_exports(output_path, dims, len(matrix_tags), len(inclusion_tags),
                                    failed_tubes, mesh_error, expected, n_pores=len(pore_tags),
                                    expected_pore_volume=expected_pores)
        record["timings"] = timings
        if mesh_error is None:
            record["mesh_statistics"] = self.mesh_statistics()
            if periodic is not None:
                periodic.update(self.check_periodic_nodes(dims))
                record["periodicity"] = periodic
                if periodic["unpaired_faces"] or periodic["unmatched_nodes"]:
                    record["status"] = "failed"
                    record["cause"] = "; ".join(filter(None, [record["cause"],
                        f"periodic mesh: {periodic['unpaired_faces']} unpaired faces, "
                        f"{periodic['unmatched_nodes']} unmatched boundary nodes"]))
        gmsh.finalize()
        return self._write_check(output_path, record)

    def check_exports(self, output_path, dims, n_matrix, n_inclusions, failed_tubes,
                      mesh_error, expected_inclusion_volume, mesh_tolerance=1e-6, inclusion_tolerance=0.05,
                      n_pores=0, expected_pore_volume=None):
        """!
        @brief Checks the exports of the current model: tubes built, STEP read back, mesh volumes.

        Volumes are measured on the tetrahedral mesh, not with occ.getMass: its integration over
        the trimmed swept faces is off by up to a few 1e-3 of the box volume, while the mesh of a
        conforming partition fills the box exactly.
        - every tube was built (no fiber silently missing);
        - every face inside the box bounds two volumes (conforming interfaces);
        - the STEP holds one solid per exported volume and no loose geometry (curve or surface
          sets, which Abaqus imports as empty bodies), and reads back with the same solids;
        - mesh volume of MATRIX + INCLUSIONS + PORES equals the box volume (relative mesh_tolerance);
        - mesh volume of INCLUSIONS (fibers only) matches the real fiber volume, and that of PORES
          the volume of the spheres (relative inclusion_tolerance): a coarse check against a lost
          piece, wide enough for the inscribed polygonal sections (about -3 % without the adaptive
          refinement).

        @param output_path str Path (without extension) of the exports.
        @param dims np.ndarray Box dimensions.
        @param n_matrix int Number of matrix solids written.
        @param n_inclusions int Number of fiber solids written.
        @param failed_tubes list (fiber id, shift, error) of the tubes that could not be built.
        @param mesh_error Optional[str] Meshing error, None if the mesh was written.
        @param expected_inclusion_volume Optional[float] Real fiber volume, None if not checked.
        @param mesh_tolerance float Relative tolerance on the box volume.
        @param inclusion_tolerance float Relative tolerance on the fiber and pore volumes.
        @param n_pores int Number of pore solids written.
        @param expected_pore_volume Optional[float] Volume of the pores, None without pores.
        @return dict Check record with "status", "checks" and "cause".
        """
        box_volume = float(np.prod(dims))
        checks = {"failed_tubes": failed_tubes, "n_matrix_solids": n_matrix,
                  "n_inclusion_solids": n_inclusions, "n_pore_solids": n_pores}
        causes = []
        if failed_tubes:
            causes.append(f"{len(failed_tubes)} tube(s) not built")

        # Mesh volumes per physical group (current model)
        if mesh_error is None and len(gmsh.model.mesh.getNodes()[0]) == 0:
            mesh_error = "empty mesh"
        if mesh_error is None:
            node_tags, coords, _ = gmsh.model.mesh.getNodes()
            X = np.zeros((int(node_tags.max()) + 1, 3))
            X[node_tags.astype(int)] = coords.reshape(-1, 3)
            volumes = {}
            for dim, phys in gmsh.model.getPhysicalGroups(3):
                name = gmsh.model.getPhysicalName(dim, phys)
                volumes[name] = 0.0
                for tag in gmsh.model.getEntitiesForPhysicalGroup(dim, phys):
                    for etype, _, enodes in zip(*gmsh.model.mesh.getElements(3, tag)):
                        if etype != 4:  # linear tetrahedra only
                            causes.append(f"unsupported element type {etype} for the volume check")
                            continue
                        n = enodes.astype(int).reshape(-1, 4)
                        a, b, c, d = (X[n[:, i]] for i in range(4))
                        volumes[name] += float(np.abs(np.einsum('ij,ij->i', np.cross(b - a, c - a), d - a)).sum() / 6)
            checks["mesh_volumes"] = volumes
            total = sum(volumes.values())
            checks["mesh_volume_error"] = total / box_volume - 1
            if abs(checks["mesh_volume_error"]) > mesh_tolerance:
                causes.append(f"mesh volume {total:.9g} differs from the box volume {box_volume:.9g}")
            if expected_inclusion_volume:
                err = volumes.get("INCLUSIONS", 0.0) / expected_inclusion_volume - 1
                checks["inclusion_volume_error"] = err
                if abs(err) > inclusion_tolerance:
                    causes.append(f"inclusion volume off by {err:+.2%} from the real fiber volume")
            if expected_pore_volume:
                err = volumes.get("PORES", 0.0) / expected_pore_volume - 1
                checks["pore_volume_error"] = err
                if abs(err) > inclusion_tolerance:
                    causes.append(f"pore volume off by {err:+.2%} from the volume of the spheres")
        else:
            causes.append(f"meshing failed: {mesh_error}")

        # Conformity: an interface inside the box separates two volumes. A face with a single
        # volume away from the box faces is an interface written twice (non-conforming mesh).
        unshared = 0
        for _, face in gmsh.model.getEntities(2):
            if len(gmsh.model.getAdjacencies(2, face)[0]) == 1:
                com = gmsh.model.occ.getCenterOfMass(2, face)
                if all(1e-6 < com[i] < dims[i] - 1e-6 for i in range(3)):
                    unshared += 1
        checks["unshared_interior_faces"] = unshared
        if unshared:
            causes.append(f"{unshared} interior faces bound a single volume (non-conforming interfaces)")

        # STEP: top-level items as written (Gmsh ignores loose curve sets when reading back)
        with open(f"{output_path}.step") as fh:
            text = fh.read()
        # (a matrix enclosing whole inclusion pieces is written as BREP_WITH_VOIDS)
        solid_kinds = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS")
        items = {k: len(re.findall(rf"=\s*{k}\s*\(", text))
                 for k in solid_kinds + ("GEOMETRIC_CURVE_SET", "GEOMETRIC_SET", "SHELL_BASED_SURFACE_MODEL")}
        checks["step_items"] = items
        n_solids = sum(items[k] for k in solid_kinds)
        n_expected = n_matrix + n_inclusions + n_pores
        if n_solids != n_expected:
            causes.append(f"STEP holds {n_solids} solids instead of {n_expected}")
        loose = sum(v for k, v in items.items() if k not in solid_kinds)
        if loose:
            causes.append(f"STEP holds {loose} loose geometric sets")

        # STEP read back in a separate model
        gmsh.model.add("step_check")
        try:
            gmsh.model.occ.importShapes(f"{output_path}.step")
            gmsh.model.occ.synchronize()
            checks["step_solids_read_back"] = len(gmsh.model.getEntities(3))
            if checks["step_solids_read_back"] != n_expected:
                causes.append(f"STEP reads back as {checks['step_solids_read_back']} solids")
        except Exception as e:
            causes.append(f"STEP read back failed: {e}")
        gmsh.model.remove()

        status = "failed" if causes else "passed"
        return {"status": status, "cause": "; ".join(causes), "checks": checks}

    @staticmethod
    def _require_volume_elements():
        """!
        @brief Raises if a volume of the model received no tetrahedron (a mesher may stop on one
        volume without raising).
        """
        empty = []
        for dim, tag in gmsh.model.getEntities(3):
            types, elems, _ = gmsh.model.mesh.getElements(dim, tag)
            if sum(len(e) for e in elems) == 0:
                empty.append(tag)
        if empty:
            raise RuntimeError(f"{len(empty)} volume(s) without elements: {empty[:10]}")

    @staticmethod
    def check_periodic_nodes(dims, rel_tol=1e-6):
        """!
        @brief Checks that the mesh nodes of opposite box faces correspond by a translation of one period.
        @details Nodes of the volume elements only. For each axis, every node lying on the face x_a = L_a must have a node of the face
        x_a = 0 at the translated position (and conversely), within rel_tol times the largest side. The
        default 1e-6 lies above the geometric tolerance of OpenCASCADE (1e-7): on the dense example,
        two pairs of matched nodes differ by 6e-8, far below the element size.
        Nodes on edges and corners take part in the faces they lie on, so the edge and corner
        correspondences are checked as well.
        @return dict {"unmatched_nodes": int, "boundary_nodes": {axis: [n on 0, n on L]}, "tolerance"}.
        """
        from scipy.spatial import cKDTree
        node_tags, coords, _ = gmsh.model.mesh.getNodes()
        # Only the nodes of the volume elements (what the mesh file holds and a solver sees): the
        # model can also carry nodes on entities that belong to no volume
        used = [np.unique(en) for _, tag in gmsh.model.getEntities(3)
                for en in gmsh.model.mesh.getElements(3, tag)[2]]
        used = np.unique(np.concatenate(used)) if used else np.zeros(0, dtype=node_tags.dtype)
        keep = np.isin(node_tags, used)
        X = coords.reshape(-1, 3)[keep]
        L = np.asarray(dims, dtype=float)
        tol = rel_tol * float(L.max())
        unmatched = 0
        counts = {}
        worst = []
        for a in range(3):
            lo = X[np.abs(X[:, a]) <= tol]
            hi = X[np.abs(X[:, a] - L[a]) <= tol]
            counts["xyz"[a]] = [int(len(lo)), int(len(hi))]
            if len(lo) == 0 and len(hi) == 0:
                continue
            shift = np.zeros(3)
            shift[a] = L[a]
            for src, dst, back in ((hi - shift, lo, shift), (lo + shift, hi, -shift)):
                if len(dst) == 0:
                    unmatched += len(src)
                    continue
                d, _ = cKDTree(dst).query(src)
                bad = np.nonzero(d > tol)[0]
                unmatched += len(bad)
                for b in bad[:10 - len(worst)] if len(worst) < 10 else []:
                    worst.append({"node": [float(x) for x in src[b] + back], "axis": "xyz"[a],
                                  "distance": float(d[b])})
        return {"unmatched_nodes": unmatched, "boundary_nodes": counts, "tolerance": tol,
                "unmatched_examples": worst}

    @staticmethod
    def mesh_statistics():
        """!
        @brief Element counts and quality of the tetrahedra of the current mesh, per physical group.
        @details Quality measures of Gmsh: minSICN (signed inverse condition number, 1 for the regular
        tetrahedron, <= 0 for an inverted one) and gamma (inscribed to circumscribed radius ratio,
        normalised to 1 for the regular tetrahedron).
        @return dict {group: {n_tetrahedra, n_nodes, minSICN: {min, p01, median}, gamma: {...},
                fraction_minSICN_below_0.1}}
        """
        stats = {}
        for dim, phys in gmsh.model.getPhysicalGroups(3):
            name = gmsh.model.getPhysicalName(dim, phys)
            tags = []
            nodes = set()
            for ent in gmsh.model.getEntitiesForPhysicalGroup(dim, phys):
                for etype, etags, enodes in zip(*gmsh.model.mesh.getElements(3, ent)):
                    if etype == 4:
                        tags.append(etags)
                        nodes.update(enodes.tolist())
            if not tags:
                continue
            tags = np.concatenate(tags)
            entry = {"n_tetrahedra": int(len(tags)), "n_nodes": len(nodes)}
            for q in ("minSICN", "gamma"):
                v = np.asarray(gmsh.model.mesh.getElementQualities(tags, q))
                entry[q] = {"min": float(v.min()), "p01": float(np.percentile(v, 1)),
                            "median": float(np.median(v))}
                if q == "minSICN":
                    entry["fraction_minSICN_below_0.1"] = float(np.mean(v < 0.1))
            stats[name] = entry
        return stats

    @staticmethod
    def _write_check(output_path, record):
        """!
        @brief Writes the export check record to {output_path}_export_check.json and logs it.
        @param output_path str Path (without extension) of the exports.
        @param record dict Check record.
        @return dict The same record.
        """
        with open(f"{output_path}_export_check.json", "w") as fh:
            json.dump(record, fh, indent=2)
        if record["status"] == "passed":
            logger.info(f"Export check passed: {output_path}_export_check.json")
        else:
            logger.error(f"Export check failed ({record['cause']}): {output_path}_export_check.json")
        return record

    def _create_section_face(self, fiber, occ, shift):
        """!
        @brief Creates a 2D face representing the fiber cross-section.
        @param fiber Fiber Instance of the fiber.
        @param occ Any Shortcut to gmsh.model.occ.
        @param shift np.ndarray Translation vector (for the ghosts).
        @return int Tag of the created face.
        """
        p0 = fiber.centerline[0] + shift
        # Section plane normal to the exact tangent of the spline at its start, P1 - P0
        t0 = np.asarray(fiber.control_points[1], dtype=float) - np.asarray(fiber.control_points[0], dtype=float)
        t0 /= np.linalg.norm(t0)
        n0 = fiber.N[0] - np.dot(fiber.N[0], t0) * t0
        if np.linalg.norm(n0) < 1e-9:
            n0 = np.cross(t0, [1.0, 0.0, 0.0]) if abs(t0[0]) < 0.9 else np.cross(t0, [0.0, 1.0, 0.0])
        n0 /= np.linalg.norm(n0)
        b0 = np.cross(t0, n0)
        if fiber.section_type == 'circular':
            # Circle made of two half circles, normal T and starting from N. A disk would give a
            # single periodic lateral face; once trimmed by a box face it nearly grazes, Abaqus's
            # STEP reader keeps the wrong side of the seam and loses about half of the piece.
            # Two faces fragment about 3.6 times faster than four (one fiber: 23 s against 84 s).
            # The halves share their end points (separate circles leave copies behind); each one
            # is defined by three points of the circle, through B and through -B.
            r, N, B = fiber.radius, n0, b0
            a, mid_b, b, mid_mb = (occ.addPoint(*(p0 + r * u)) for u in (N, B, -N, -B))
            halves = [occ.addCircleArc(a, mid_b, b, center=False),
                      occ.addCircleArc(b, mid_mb, a, center=False)]
            face = occ.addPlaneSurface([occ.addCurveLoop(halves)])
            occ.remove([(0, mid_b), (0, mid_mb)])  # not on the face boundary
            return face
        else:
            # Complex spline
            pts = fiber.section_profile.generate_points(32)
            pt_tags = []
            for loc in pts:
                # P = P0 + u*N + v*B
                w = p0 + loc[0]*n0 + loc[1]*b0
                pt_tags.append(occ.addPoint(*w))

            spl = occ.addSpline(pt_tags)
            lin = occ.addLine(pt_tags[-1], pt_tags[0])
            wire = occ.addWire([spl, lin])
            face = occ.addPlaneSurface([wire])
            occ.remove([(0, t) for t in pt_tags[1:-1]])  # free interior spline points
            return face

    TUBE_BATCH = 20   ##< Tubes built and cut per scratch model

    def _build_tube(self, occ, f, s):
        """!
        @brief Builds the tube of fiber f translated by s in the current model.
        @details Path: the audited spline itself, one exact cubic Bezier edge per span in a single
        wire (C1 joints). An interpolating spline through the samples would deviate from it, and a
        single B-spline edge makes the swept surface one large face, which OCC fragments about 70
        times more slowly.
        @return (3, tag) of the tube.
        """
        curves, inner = [], []
        prev = None
        for bez in cr_spline.bezier_spans(f.control_points):
            if prev is None:
                prev = occ.addPoint(*(bez[0] + s))
            mid = [occ.addPoint(*(q + s)) for q in bez[1:3]]
            end = occ.addPoint(*(bez[3] + s))
            curves.append(occ.addBezier([prev] + mid + [end]))
            inner.extend(mid)
            prev = end
        path_wire = occ.addWire(curves)
        section_face = self._create_section_face(f, occ, shift=s)
        pipe_out = occ.addPipe([(2, section_face)], path_wire)
        # Cleanup of the temporary tools (path_wire is a wire tag, not a curve tag: remove the
        # curves themselves). The inner Bezier points are not on the wire: without this they stay
        # as free vertices, written to the STEP (Abaqus reads each one as an empty body).
        occ.remove([(2, section_face)] + [(1, c) for c in curves], recursive=True)
        occ.remove([(0, t) for t in inner])
        if not pipe_out:
            raise RuntimeError("addPipe returned no volume")
        return pipe_out[0]

    @staticmethod
    def _inside_box(fiber, shift, dims, margin=1e-9):
        """True when the tube of `fiber` translated by `shift` lies inside the cell (no cut needed)."""
        lo = fiber.bbox[0] + shift
        hi = fiber.bbox[1] + shift
        return bool(np.all(lo > margin) and np.all(hi < np.asarray(dims) - margin))

    def _resolution(self) -> int:
        """Elements around the circumference of a fiber (--res_mesh, at least 4)."""
        return max(4, int(getattr(self.config, 'mesh_curvature_resolution', 20)))

    def _setup_size_fields(self, dims, min_size, max_size):
        """!
        @brief Configures adaptive Distance + Threshold size fields
        around the fiber/matrix interfaces.
        @param dims np.ndarray Box dimensions.
        @param min_size float Minimum mesh size (at the interfaces).
        @param max_size float Maximum mesh size (far from the fibers).
        """
        # Retrieve the inclusion surfaces
        inclusion_surfaces = []
        for tag in self._inclusion_tags:
            try:
                bounds = gmsh.model.getBoundary([(3, tag)], oriented=False)
                inclusion_surfaces.extend([b[1] for b in bounds])
            except:
                continue

        if not inclusion_surfaces:
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", self._resolution())
            return

        # Field 1: distance to the inclusion surfaces
        f_dist = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(f_dist, "SurfacesList", inclusion_surfaces)

        # Field 2: threshold based on the distance
        f_thresh = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(f_thresh, "InField", f_dist)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMin", min_size)
        gmsh.model.mesh.field.setNumber(f_thresh, "SizeMax", max_size)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMin", self.config.fiber_radius * 0.5)
        gmsh.model.mesh.field.setNumber(f_thresh, "DistMax", self.config.fiber_radius * 3.0)

        # Use as the background mesh
        gmsh.model.mesh.field.setAsBackgroundMesh(f_thresh)

        # Disable the default size sources to avoid conflicts
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    def _apply_periodic_constraints(self, dims):
        """!
        @brief Applies the periodic mesh constraints on the 3 pairs of faces.
        Face pairs: (X=0, X=Lx), (Y=0, Y=Ly), (Z=0, Z=Lz)
        @param dims np.ndarray Domain dimensions (Lx, Ly, Lz).
        """
        Lx, Ly, Lz = dims
        surfaces = gmsh.model.getEntities(2)
        stats = {"paired_faces": 0, "unpaired_faces": 0}

        eps = 1e-4

        # For each axis: identify master faces (position ~0) and slave faces (position ~L)
        face_pairs = [
            (0, Lx, [1, 0, 0, Lx,  0, 1, 0, 0,   0, 0, 1, 0,   0, 0, 0, 1]),  # X
            (1, Ly, [1, 0, 0, 0,   0, 1, 0, Ly,   0, 0, 1, 0,   0, 0, 0, 1]),  # Y
            (2, Lz, [1, 0, 0, 0,   0, 1, 0, 0,    0, 0, 1, Lz,  0, 0, 0, 1]),  # Z
        ]

        for axis_idx, length, transform in face_pairs:
            master_tags = []
            slave_tags = []

            for dim, tag in surfaces:
                # Only plane faces lying in a face plane of the cell: a small piece of tube surface
                # can have its centre of mass within eps of the plane without lying in it
                try:
                    if gmsh.model.getType(dim, tag) != "Plane":
                        continue
                    com = gmsh.model.occ.getCenterOfMass(dim, tag)
                    bb = gmsh.model.getBoundingBox(dim, tag)
                except Exception:
                    continue
                if bb[axis_idx + 3] - bb[axis_idx] > eps:
                    continue
                if abs(com[axis_idx]) < eps:
                    master_tags.append(tag)
                elif abs(com[axis_idx] - length) < eps:
                    slave_tags.append(tag)

            # Match each slave face with its corresponding master
            for st in slave_tags:
                try:
                    st_com = gmsh.model.occ.getCenterOfMass(2, st)
                except:
                    continue
                best_master = None
                best_dist = float('inf')

                for mt in master_tags:
                    try:
                        mt_com = gmsh.model.occ.getCenterOfMass(2, mt)
                    except:
                        continue
                    # The master must match geometrically (same position except on the axis)
                    diff = 0.0
                    for k in range(3):
                        if k == axis_idx:
                            continue
                        diff += (st_com[k] - mt_com[k]) ** 2
                    diff = diff ** 0.5
                    if diff < best_dist:
                        best_dist = diff
                        best_master = mt

                if best_master is not None and best_dist < eps * 10:
                    try:
                        gmsh.model.mesh.setPeriodic(2, [st], [best_master], transform)
                        stats["paired_faces"] += 1
                    except Exception as e:
                        stats["unpaired_faces"] += 1
                        logger.warning(f"setPeriodic failed for face {st}->{best_master}: {e}")
                else:
                    stats["unpaired_faces"] += 1
                    logger.warning(f"Face {st} on the side {'xyz'[axis_idx]} = L has no periodic counterpart.")
        return stats
