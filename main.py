# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

## @file main.py
#  @brief Main orchestrator for the Fiber Packing System (FPS).
#  @details Coordinates the multi-phase generation process:
#  1. Constructive placement (CSAW), 2. Dynamic optimization,
#  3. Topological validation, 4. Porosity generation,
#  and 5. Multi-format exports (GMSH, Voxel, CSV, JSON).


import sys
import os
import json
import time
import logging
import numpy as np
import copy

# Internal modules
from cli import parse_args
from core.config import FiberPackingConfig
from collision.detector import CollisionDetector
from generation.generator import FiberGenerator
from generation.optimizer_dynamic import DynamicOptimizer
from generation.periodicity import PeriodicManager
from generation.porosity_gen import PorosityGenerator, void_gap
from generation import window
from core.fiber import Fiber # Needed to instantiate the ghosts

from validation.topology import TopologyValidator
from validation import geometric_audit

from export.gmsh_exporter import GmshExporter
from export.voxelizer import Voxelizer, UnsupportedSectionError, check_voxel_section_type
from export.csv_exporter import CSVFiberExporter
from export.abaqus_exporter import AbaqusVoxelExporter
from visualization.descriptors import AD_PCA_Analyzer, MicroDescriptor

# Logging configuration
## @var level
#  @brief Logging level.
## @var format
#  @brief Logging format string.
## @var datefmt
#  @brief Logging date format string.
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    datefmt='%H:%M:%S'
)
## @var logger
#  @brief Main logger for the RVE orchestrator.
logger = logging.getLogger("RVE_Orchestrator")

def software_record():
    """!
    @brief Versions of FPS and of the numerical stack, stored in the parametric record.
    @return dict
    """
    import platform
    import scipy
    import numba
    from core.version import __version__
    return {"name": "FPS (Fiber Packing System)", "version": __version__,
            "git": geometric_audit.fps_provenance(),
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "numba": numba.__version__,
            "platform": platform.platform()}


def void_records(voids):
    """!
    @brief Entries of `voids` in the parametric record (periodic images included, as exported).
    @param voids List of Void objects.
    @return list of dict
    """
    return [{"id": int(v.id), "center": [float(c) for c in v.center], "radius": float(v.radius)}
            for v in voids]


def save_parametric_record_O1(config: FiberPackingConfig, fibers: list, stats_dict: dict, filename: str,
                              validity: dict = None, args=None, voids=None, timings=None):
    """!
    @brief Saves the RVE geometry and certified analysis results to a JSON file.
    @details This "O1" record contains metadata, simulation parameters,
    computed microstructural statistics, and the raw control points for every fiber.
    @param config The configuration object used for the generation.
    @param fibers List of Fiber objects (roots).
    @param stats_dict Dictionary containing AD-PCA and spatial statistics.
    @param filename Output filename without extension.
    @param validity Validity record of the final geometric audit (F03), stored under "validity".
    @param args Parsed CLI namespace: the complete argument set, stored under "cli_arguments", from
    which regenerate.py rebuilds the configuration.
    @param voids Pores (with their periodic images), stored under "voids".
    @param timings Wall-clock duration of each phase in seconds, stored under "timings_s".
    @return None
    """
    import datetime

    def np_encoder(o):
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(f"Object of type {type(o)} is not JSON serializable")

    record = {
        "metadata": {
            "timestamp": str(datetime.datetime.now()),
            "rve_type": "Periodic High-Density Composite",
            "record_version": 2,
        },
        "software": software_record(),
        "cli_arguments": None if args is None else geometric_audit.json_safe(vars(args)),
        "simulation_parameters": {
            "random_seed": config.seed,
            "box_dims": config.box_dims,
            "target_vf": config.target_volume_fraction,
            "algo_params": config.generation_parameters
        },
        "computed_statistics": stats_dict,
        "microstructure_data": geometric_audit.microstructure_records(fibers),
        "voids": void_records(voids or []),
        "timings_s": timings or {},
    }
    if validity is not None:
        record["validity"] = geometric_audit.json_safe(validity)

    with open(f"{filename}.json", "w") as f:
        json.dump(record, f, default=np_encoder, indent=4)

def main(argv=None):
    """!
    @brief Main execution loop of the RVE generator.
    @details Parses CLI arguments, runs the generation phases, performs
    statistical audits, and triggers all requested exporters.
    @param argv Argument list (None: sys.argv[1:]).
    @return None
    """
    t_start = time.time()

    # --- STEP 0: configuration ---
    config, args = parse_args(argv)
    logger.info(f"Random seed: {config.seed}")

    # The voxel export below is unconditional and the audit only covers circular sections:
    # refuse other sections now, before the costly generation, with the validity diagnostic.
    try:
        check_voxel_section_type(config.fiber_section_type)
    except UnsupportedSectionError as e:
        result = geometric_audit.refusal('input validation (section)',
                                         f"{e} main.py always exports the voxel grid: use --section circular.")
        path = geometric_audit.write_record(f"{config.output_prefix}_validity.json",
                                            geometric_audit.build_record(config, None, result, 1))
        logger.error(f"{result['cause']} Diagnostic: {path}. No generation, no export.")
        sys.exit(1)

    # A radius of curvature at or below the fiber radius makes the swept tube fold on itself,
    # which the audit refuses: refuse such a limit before generating anything.
    if not (np.isfinite(config.min_bend_ratio) and config.min_bend_ratio > 1.0):
        result = geometric_audit.refusal('input validation (curvature)',
                                         f"--min_bend_ratio {config.min_bend_ratio!r}: a value above 1 is "
                                         f"required (the tube of radius r folds where the radius of curvature "
                                         f"of its centerline is r or less).")
        path = geometric_audit.write_record(f"{config.output_prefix}_validity.json",
                                            geometric_audit.build_record(config, None, result, 1))
        logger.error(f"{result['cause']} Diagnostic: {path}. No generation, no export.")
        sys.exit(1)

    logger.info(f"=== INITIALISATION: target Vf={config.target_volume_fraction:.1%} ===")

    detector = CollisionDetector(config)
    generator = FiberGenerator(config, detector)
    fibers = []
    box_vol = config.box_volume

    # --- STEP 1: PHASE 1 (CSAW) ---
    logger.info("--- PHASE 1: Constructive placement (CSAW) ---")
    timings = {}
    t_phase = time.perf_counter()
    attempts = 0
    # Was hardcoded, which made --max_attempts inert. Grinding sequential
    # adsorption to exhaustion is also wasteful when phase 2 is enabled: the
    # collective rearrangement places what phase 1 can no longer fit.
    max_fails = config.generation_parameters.get('max_packing_attempts', 500)
    vf_phase1_limit = config.target_volume_fraction

    while attempts < max_fails:
        new_id = len(fibers) + 1
        fiber = generator.generate_fiber(new_id)

        if fiber:
            ghost_shifts = PeriodicManager.generate_ghosts(fiber, config.box_dims)
            fiber_group = [fiber]

            for s in ghost_shifts:
                g_pts = fiber.control_points + s
                g = Fiber(fiber.id, g_pts, fiber.radius, vars(config), is_ghost=True, parent_id=fiber.id)
                fiber_group.append(g)

            if detector.is_group_valid(fiber_group):
                fibers.append(fiber)
                detector.add_fibers_group(fiber_group)
                attempts = 0

                current_vol = sum(f.get_real_volume() for f in fibers)
                current_vf = current_vol / box_vol

                if len(fibers) % 25 == 0:
                    logger.info(f"Placement: {len(fibers)} fibers | Vf: {current_vf:.3f}")

                if current_vf >= vf_phase1_limit:
                    break
            else:
                # RSDA: attempt a dynamic rearrangement after many failures
                if config.enable_rsda and attempts > 100:
                    rsda_fiber = generator.attempt_rsda_placement(new_id, fibers)
                    if rsda_fiber:
                        rsda_shifts = PeriodicManager.generate_ghosts(rsda_fiber, config.box_dims)
                        rsda_group = [rsda_fiber]
                        for s in rsda_shifts:
                            g_pts = rsda_fiber.control_points + s
                            g = Fiber(rsda_fiber.id, g_pts, rsda_fiber.radius, vars(config),
                                      is_ghost=True, parent_id=rsda_fiber.id)
                            rsda_group.append(g)
                        fibers.append(rsda_fiber)
                        detector.add_fibers_group(rsda_group)
                        attempts = 0

                        current_vol = sum(f.get_real_volume() for f in fibers)
                        current_vf = current_vol / box_vol
                        logger.info(f"[RSDA] Placement succeeded: {len(fibers)} fibers | Vf: {current_vf:.3f}")

                        if current_vf >= vf_phase1_limit:
                            break
                        continue
                attempts += 1
        else:
            attempts += 1

    timings["placement"] = time.perf_counter() - t_phase
    t_phase = time.perf_counter()

    # --- STEP 2: PHASE 2 (densification) ---
    if config.enable_optimizer:
        logger.info("--- PHASE 2: Dynamic optimisation ---")
        optimizer = DynamicOptimizer(config, detector)
        fibers = optimizer.optimize_and_fill(fibers)
    else:
        # The densifier brings every fiber back into the cell; without it, do it here: a fiber
        # whose centroid left the cell may need periodic shifts beyond -1/0/+1 in the exports.
        for fiber in fibers:
            PeriodicManager.wrap_fiber(fiber, config.box_dims)
            fiber.refresh_geometry()

    timings["densification"] = time.perf_counter() - t_phase

    # Position of the cell window: a common translation (which leaves the periodic medium, the
    # audit and the statistics unchanged) keeping every tube away from a tangency with a face or
    # an edge of the cell, where the CAD cut would leave slivers the tetrahedral mesher cannot handle.
    choice = window.choose_offset(fibers, config.box_dims)
    window.apply_offset(fibers, choice["offset"], config.box_dims)
    config.cad_window = dict(window.describe(), **choice)
    if any(o != 0.0 for o in choice["offset"]):
        logger.info("Cell window shifted by (" + ", ".join(f"{o:.4f}" for o in choice["offset"]) +
                    ") to keep the tubes away from tangencies with the cell; near-tangency score per axis, faces "
                    + " / ".join(f"{b:.2f} -> {a:.2f}" for b, a in zip(choice["score_before"], choice["score_after"]))
                    + ", edges "
                    + " / ".join(f"{b:.2f} -> {a:.2f}" for b, a in zip(choice["edge_score_before"], choice["edge_score_after"])))

    finalize(config, fibers, t_start, args=args, timings=timings)


def finalize(config, fibers, t_start, args=None, voids=None, timings=None):
    """!
    @brief Final audit, porosity, statistics and exports of the generated fibers.
    @details The blocking audit (F03) runs on the fibers transmitted to the exports, before any
    other output: on `failed` or `undetermined` it writes `<prefix>_validity.json` and exits
    with code 1, leaving earlier exports of the same prefix untouched.
    @param config The configuration object.
    @param fibers Final fibers (roots), not modified after the audit.
    @param t_start Start time of the run.
    @param timings dict of phase durations (seconds) measured so far, completed here.
    @param args Parsed CLI namespace, stored in the parametric record.
    @param voids Pores to export as they are (regeneration from a record); None generates them
    when porosity is enabled.
    @return None
    """
    # --- STEP 3: AUDIT (blocking, F03) ---
    logger.info("--- PHASE 3: Geometric audit (blocking) ---")
    timings = dict(timings or {})
    t_phase = time.perf_counter()
    requested = getattr(config, 'min_clearance', 0.0)
    result = geometric_audit.audit(fibers, config.box_dims, requested,
                                   section_type=config.fiber_section_type,
                                   generate_porosity=config.generate_porosity)
    validity = geometric_audit.build_record(config, fibers, result, 0 if result['status'] == 'passed' else 1)
    path = geometric_audit.write_record(f"{config.output_prefix}_validity.json", validity)
    # Decision on the final status of the record: a passed audit whose hashes cannot be built is
    # turned into `undetermined` by build_record (no export without its link to the geometry).
    curv = result.get('curvature') or {}
    if curv:
        logger.info(f"Smallest radius of curvature: {curv['min_radius_of_curvature_over_radius']:.3f} radii "
                    f"(fiber {curv['fiber']}; the tube folds at 1 or below).")
    if validity['status'] != 'passed':
        logger.error(f"Geometric audit {validity['status']} ({validity['stage']}): {validity['cause']}. "
                     f"Diagnostic: {path}. No export written.")
        for c in result.get('closest_pairs') or []:
            logger.error(f"  {c['kind']:<18} fibers {c['fibers']} shift {c['shift_periods']} "
                         f"segments {c['segments']}: clearance {c['clearance']:.6e}")
        sys.exit(1)
    logger.info(f"Geometric audit passed: min clearance = {result['min_clearance']:.6e} "
                f"(requested >= {float(requested):.6e}, {result['responsible_pair']['kind']}, "
                f"fibers {result['responsible_pair']['fibers']}).")
    for c in result.get('closest_pairs') or []:
        logger.debug(f"  {c['kind']:<18} fibers {c['fibers']} shift {c['shift_periods']} "
                     f"segments {c['segments']}: clearance {c['clearance']:.6e}")

    # Historical statistic (generation detector kernel), kept as a separate measure.
    validator = TopologyValidator(config.box_dims)
    min_clearance = validator.check_clearance(fibers)

    timings["fiber_audit"] = time.perf_counter() - t_phase
    t_phase = time.perf_counter()

    # --- STEP 4: POROSITY ---
    if voids is not None:
        # Regeneration from a record: the stored pores are exported as they are, never redrawn.
        logger.info(f"--- PHASE 4: Porosity restored from the record ({len(voids)} objects) ---")
    else:
        voids = []
        if config.generate_porosity:
            logger.info("--- PHASE 4: Porosity generation ---")
            p_gen = PorosityGenerator(config)
            voids = p_gen.generate_voids(fibers)

    # Blocking audit of the pores (pore-pore and pore-fiber, periodic), before any export
    pore_result = geometric_audit.audit_pores(fibers, voids, config.box_dims, required_gap=void_gap(config))
    validity = geometric_audit.attach_pore_audit(validity, pore_result)
    path = geometric_audit.write_record(f"{config.output_prefix}_validity.json", validity)
    if validity['status'] != 'passed':
        logger.error(f"Pore audit {validity['status']}: {validity['cause']}. Diagnostic: {path}. "
                     f"No export written.")
        sys.exit(1)
    if pore_result['n_pores']:
        logger.info(f"Pore audit passed: {pore_result['n_pores']} pores, min gap pore-pore = "
                    f"{pore_result['min_pore_pore_gap']}, pore-fiber = {pore_result['min_pore_fiber_gap']}, "
                    f"pore-face = {pore_result['min_pore_face_gap']} (required {pore_result['required_gap']:.3e})")

    timings["porosity_and_pore_audit"] = time.perf_counter() - t_phase
    t_phase = time.perf_counter()

    # --- STEP 5: EXPORTS AND STATS ---
    logger.info("--- PHASE 5: Statistics computation and exports ---")

    # 1. Compute the global statistics
    logger.info("Computing the final descriptors...")
    ad_pca = AD_PCA_Analyzer(fibers)
    ad_pca.compute_all()
    spectrum = ad_pca.get_spectrum()

    descriptor = MicroDescriptor(fibers)
    geo_stats = descriptor.compute_geometric_stats()

    final_stats = {
        "volume_fraction_real": sum(f.get_real_volume() for f in fibers) / config.box_volume,
        "orientation_tensor_axial": spectrum['A_axial'],
        "orientation_tensor_planar": spectrum['A_planar'],
        "hermans_factors": {
            "f_axial": spectrum['f_axial'],
            "f_planar": spectrum['f_planar']
        },
        "tortuosity": geo_stats['tortuosity'],
        "topology_gap_min": min_clearance
    }
    # Targets: FPS stops when the packing saturates or the pore attempts run out, and still exports
    # the admissible RVE it reached; the record states whether each target was met.
    vf_reached = final_stats["volume_fraction_real"]
    void_vol = sum(4.0 / 3.0 * np.pi * v.radius ** 3 for v in {v.id: v for v in (voids or [])}.values())
    final_stats["targets"] = {
        "fiber_volume_fraction": {"requested": config.target_volume_fraction, "reached": vf_reached,
                                  "met": bool(vf_reached >= config.target_volume_fraction)},
    }
    if config.generate_porosity:
        pore_vf = void_vol / config.box_volume
        final_stats["targets"]["pore_volume_fraction"] = {
            "requested": config.target_void_fraction, "reached": pore_vf,
            "met": bool(pore_vf >= config.target_void_fraction)}
    # Near-tangency of the tubes with the faces (generation.window): below 1, a tube passes within
    # 5 % of its radius of a tangency with a face while almost parallel to it, which the CAD cut and
    # the tetrahedral mesher may not handle.
    scores = window.axis_scores(fibers, config.box_dims)
    edges = window.edge_scores(fibers, config.box_dims)
    final_stats["cad_window"] = dict(getattr(config, "cad_window", None) or window.describe(),
                                     score=scores, edge_score=edges)
    if min(scores + edges) < window.SCORE_TARGET and config.export_mesh:
        logger.warning("A tube nearly touches a face or an edge of the cell (near-tangency score, faces "
                       + " / ".join(f"{x:.2f}" for x in scores) + ", edges "
                       + " / ".join(f"{x:.2f}" for x in edges) + "); the tetrahedral mesh may fail.")
    for name, t in final_stats["targets"].items():
        if not t["met"]:
            logger.warning(f"Target not reached: {name} {t['reached']:.4f} < {t['requested']:.4f} requested. "
                           f"The admissible RVE reached is exported; see 'targets' in the parametric record.")

    # 1b. Spatial statistical descriptors
    if config.compute_spatial_stats:
        from validation.statistics import (nearest_neighbor_distance, ripley_k_function,
                                           pair_correlation_function, voronoi_statistics)
        logger.info("Computing the spatial descriptors (NND, Ripley K, g(r), Voronoi)...")
        nnd = nearest_neighbor_distance(fibers, config.box_dims)
        ripley = ripley_k_function(fibers, config.box_dims)
        pcf = pair_correlation_function(fibers, config.box_dims)
        voronoi = voronoi_statistics(fibers, config.box_dims)
        final_stats["spatial"] = {
            "nnd": nnd,
            "ripley_k": ripley,
            "pair_correlation": pcf,
            "voronoi": voronoi
        }
        logger.info(f"  Mean NND = {nnd['nnd_mean']:.6f}, Voronoi CV = {voronoi['areas_cv']:.4f}")

    # 2. O1 save (parametric record)
    timings["statistics"] = time.perf_counter() - t_phase
    save_parametric_record_O1(config, fibers, final_stats, f"{config.output_prefix}_parametric", validity,
                              args=args, voids=voids, timings=timings)

    # 3. CSV saves (DOUBLE EXPORT)

    # A. Roots only (for lightweight analysis)
    logger.info("CSV export: roots only")
    CSVFiberExporter.export(fibers, f"{config.output_prefix}_roots.csv")

    # B. Full periodic configuration (roots + explicit ghosts)
    logger.info("Generating the extended periodic configuration (ghosts)...")
    all_periodic_fibers = []
    # First add all the roots
    all_periodic_fibers.extend(fibers)

    # Generate and add all the ghosts
    for f in fibers:
        shifts = PeriodicManager.generate_ghosts(f, config.box_dims)
        for s in shifts:
            g_pts = f.control_points + s
            # Create a full Fiber object for the exporter
            g_fib = Fiber(
                fiber_id=f.id,
                control_points=g_pts,
                radius=f.radius,
                config_params=vars(config),
                is_ghost=True,
                parent_id=f.id
            )
            all_periodic_fibers.append(g_fib)

    logger.info(f"CSV export: periodic configuration ({len(all_periodic_fibers)} objects)")
    CSVFiberExporter.export(all_periodic_fibers, f"{config.output_prefix}_full_periodic.csv")

    # 4. GMSH & Voxel (handle the ghosts internally, so we pass only the roots)
    logger.info("FFT generation...")
    vox = Voxelizer(config)
    grid = vox.create_grid(fibers, voids, res=config.voxel_resolution)
    np.save(f"{config.output_prefix}_voxelmap.npy", grid)
    vox.save_pgm(grid, config.output_prefix)

    # Abaqus voxel mesh: written before the CAD export, which can take tens of minutes
    if config.export_abaqus:
        res = config.abaqus_resolution or config.voxel_resolution
        abq_grid = grid if res == config.voxel_resolution else vox.create_grid(fibers, voids, res=res)
        AbaqusVoxelExporter(config).write(abq_grid, f"{config.output_prefix}.inp", periodic=config.abaqus_periodic)

    if config.export_mesh:
        exporter = GmshExporter(config)
        export_check = exporter.generate_mesh(fibers, voids, config.output_prefix)

        # Nastran .bdf export if requested
        if config.export_nastran:
            from export.nastran_exporter import NastranExporter
            nastran = NastranExporter(config)
            nastran.convert_msh_to_bdf(
                f"{config.output_prefix}.msh",
                f"{config.output_prefix}.bdf"
            )

        if export_check["status"] != "passed":
            logger.error(f"=== FAILED export check in {time.time() - t_start:.2f}s ===")
            sys.exit(1)



    logger.info(f"=== FINISHED in {time.time() - t_start:.2f}s ===")

if __name__ == "__main__":
    main()
