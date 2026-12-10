# SPDX-FileCopyrightText: 2026 Devine Ngouloubi <exauce-devine.ngouloubi@unicaen.fr>
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Figure of the CAD and finite-element exports of FPS (Figure 2 of the article).

* CAD panels: the STEP file read back by Gmsh and tessellated (surfaces only); fiber pieces take
  the colour of their fiber, so a fiber leaving through one face re-enters through the opposite
  face with the same colour; pores in red; the matrix is not drawn.
* Mesh panel: the conforming tetrahedral mesh (.msh) on the three visible faces of the cell.
* Sections: planar cuts of the tetrahedral mesh through the narrowest matrix film between two
  fibers and between a fiber and a pore, with close-ups of the films.

Inputs are the files written by ``main.py`` / ``regenerate.py`` (STEP, .msh and the parametric
record). Requires PyVista and Gmsh (``pip install pyvista``). The tessellation of a dense STEP
takes a few minutes; intermediate arrays are cached in ``--cache``.

    python benchmarks/render_cad_mesh.py \
        --cad examples/RVE_05_parametric.json RVE_05.step "dilute RVE" \
        --cad examples/RVE_UD_30_parametric.json RVE_UD_30.step "three-phase RVE" \
        --mesh examples/RVE_UD_30_parametric.json RVE_UD_30.msh \
        --pair 31 32 --pore 169 77 --out figures/ --name fig_cad_mesh
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'benchmarks'))
import render_rve as rr  # noqa: E402
from geometry import spline as cr_spline  # noqa: E402

PHASES = {'MATRIX': 0, 'INCLUSIONS': 1, 'PORES': 2}
MATRIX_GREY = (0.88, 0.88, 0.88)
PORE_LIGHT = (0.96, 0.72, 0.71)
CAMERA_DIRECTION = np.array([1.35, -1.1, 0.95])


# ----------------------------------------------------------------------------- inputs
def fiber_colors(n):
    """Same palette as render_rve.py: viridis, shuffled so that neighbours differ."""
    from matplotlib import colormaps
    cmap = colormaps['viridis']
    colors = [np.array(cmap(0.08 + 0.84 * i / max(1, n - 1))[:3]) for i in range(n)]
    np.random.default_rng(0).shuffle(colors)
    return colors


def centerline_tree(fibers, L):
    """KD-tree of the sampled centerlines and of their periodic images, with the fiber index."""
    pts, own = [], []
    for i, (line, _) in enumerate(fibers):
        for k in np.ndindex(3, 3, 3):
            pts.append(line + (np.array(k) - 1) * L)
            own.append(np.full(len(line), i))
    return cKDTree(np.vstack(pts)), np.concatenate(own)


def tessellate_step(step, cache, hmax=0.05):
    """Surface triangles of every face of the STEP, the type of the face and its adjacent solids."""
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return {k: d[k] for k in d.files}
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(str(step))
    gmsh.option.setNumber("Mesh.MeshSizeMax", hmax)
    gmsh.option.setNumber("Mesh.MeshSizeMin", hmax / 20)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 18)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("General.NumThreads", 0)
    gmsh.model.mesh.generate(2)
    ntags, ncoord, _ = gmsh.model.mesh.getNodes()
    xyz = np.zeros((int(ntags.max()) + 1, 3))
    xyz[ntags.astype(int)] = ncoord.reshape(-1, 3)
    tri, types, vols = [], [], []
    for _, s in gmsh.model.getEntities(2):
        etypes, _, conn = gmsh.model.mesh.getElements(2, s)
        t = [c.reshape(-1, 3) for ty, c in zip(etypes, conn) if ty == 2]
        tri.append(np.vstack(t).astype(np.int64) if t else np.zeros((0, 3), np.int64))
        types.append(gmsh.model.getType(2, s))
        vols.append(list(gmsh.model.getAdjacencies(2, s)[0]))
    vol_ids = [t for _, t in gmsh.model.getEntities(3)]
    vol_mass = [gmsh.model.occ.getMass(3, v) for v in vol_ids]
    gmsh.finalize()
    out = dict(xyz=xyz, tri=np.array(tri, dtype=object), types=np.array(types),
               vols=np.array(vols, dtype=object), vol_ids=np.array(vol_ids), vol_mass=np.array(vol_mass))
    np.savez_compressed(cache, **out)
    return out


def load_msh(msh, cache):
    """Nodes, tetrahedra, volume entity and phase (0: MATRIX, 1: INCLUSIONS, 2: PORES) of a FPS mesh."""
    if cache.exists():
        return dict(np.load(cache))
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.open(str(msh))
    phase = {}
    for d, pg in gmsh.model.getPhysicalGroups(3):
        for e in gmsh.model.getEntitiesForPhysicalGroup(d, pg):
            phase[e] = PHASES.get(gmsh.model.getPhysicalName(d, pg), 0)
    ntags, ncoord, _ = gmsh.model.mesh.getNodes()
    ntags = ntags.astype(np.int64)
    inv = np.full(ntags.max() + 1, -1, np.int64)
    inv[ntags] = np.arange(len(ntags))
    tets, ent = [], []
    for _, e in gmsh.model.getEntities(3):
        etypes, _, conn = gmsh.model.mesh.getElements(3, e)
        for ty, c in zip(etypes, conn):
            if ty == 4:
                c = inv[c.astype(np.int64)].reshape(-1, 4)
                tets.append(c.astype(np.int32))
                ent.append(np.full(len(c), e, np.int32))
    gmsh.finalize()
    tets, ent = np.vstack(tets), np.concatenate(ent)
    lookup = np.zeros(int(ent.max()) + 1, np.int8)
    for e, ph in phase.items():
        lookup[e] = ph
    out = dict(xyz=ncoord.reshape(-1, 3), tets=tets, ent=ent, phase=lookup[ent])
    np.savez(cache, **out)
    return out


def classify_mesh_entities(M, fibers, pores, L):
    """Fiber index of every inclusion entity of the mesh, or -1 for a pore. Pores are read from the
    PORES group; meshes written before FPS 7.1 put them in INCLUSIONS, where they are recognised
    by their shape."""
    tree, own = centerline_tree(fibers, L)
    pc = np.array([c for c, _ in pores]) if pores else np.zeros((0, 3))
    pr = np.array([r for _, r in pores])
    order = np.argsort(M['ent'], kind='stable')
    ents, starts = np.unique(M['ent'][order], return_index=True)
    out = {}
    for e, a, b in zip(ents, starts, list(starts[1:]) + [len(order)]):
        sel = order[a:b]
        if M['phase'][sel[0]] == 2:
            out[e] = -1
            continue
        if M['phase'][sel[0]] != 1:
            continue
        x = M['xyz'][np.unique(M['tets'][sel[:4000]])]
        if len(pc):
            cen = x.mean(axis=0)
            j = np.argmin(np.linalg.norm(pc - cen, axis=1))
            if (np.linalg.norm(x - pc[j], axis=1).max() < 1.02 * pr[j]
                    and np.linalg.norm(cen - pc[j]) < 0.5 * pr[j]):
                out[e] = -1
                continue
        _, nn = tree.query(x)
        out[e] = int(np.bincount(own[nn]).argmax())
    return out


# ----------------------------------------------------------------------------- 3D panels
def _camera(p, L):
    centre, extent = L / 2, float(np.linalg.norm(L))
    p.camera.focal_point = centre
    p.camera.position = centre + CAMERA_DIRECTION / np.linalg.norm(CAMERA_DIRECTION) * 3.2 * extent
    p.camera.up = (0.0, 0.0, 1.0)
    p.enable_parallel_projection()
    p.camera.parallel_scale = 0.55 * extent


def render_cad(T, fibers, pores, L, colors, png, window=(2400, 2100)):
    import pyvista as pv
    tree, own = centerline_tree(fibers, L)
    xyz = T['xyz']
    mass = dict(zip(T['vol_ids'].tolist(), T['vol_mass'].tolist()))
    matrix = max(mass, key=mass.get)
    vol_types = {}
    for typ, vols in zip(T['types'], T['vols']):
        for v in vols:
            vol_types.setdefault(v, set()).add(str(typ))
    pore_vols = {v for v, ts in vol_types.items() if v != matrix and ts == {'Sphere'}}
    pieces, pore_tri = {}, []
    for tri, vols in zip(T['tri'], T['vols']):
        incl = [v for v in vols if v != matrix]
        if not incl or not len(tri):
            continue
        (pore_tri if incl[0] in pore_vols else pieces.setdefault(incl[0], [])).append(tri)

    def poly(tris):
        tri = np.vstack(tris)
        return pv.PolyData(xyz, np.hstack([np.full((len(tri), 1), 3), tri]).ravel()).clean()

    p = pv.Plotter(off_screen=True, window_size=window)
    p.set_background('white')
    for tris in pieces.values():
        ids = np.unique(np.vstack(tris))
        fid = np.bincount(own[tree.query(xyz[ids])[1]]).argmax()
        p.add_mesh(poly(tris), color=colors[fid], smooth_shading=True, split_sharp_edges=True,
                   specular=0.25, specular_power=20)
    if pore_tri:
        p.add_mesh(poly(pore_tri), color=rr.PORE_COLOR, smooth_shading=True, specular=0.3)
    p.add_mesh(pv.Box(bounds=(0, L[0], 0, L[1], 0, L[2])).extract_feature_edges(),
               color=rr.CELL_COLOR, line_width=6)
    _camera(p, L)
    p.enable_anti_aliasing('ssaa')
    p.screenshot(str(png))
    p.close()
    return len(pieces), len(pore_vols)


def render_mesh_faces(M, emap, L, colors, png, window=(2400, 2100)):
    """Triangles of the tetrahedral mesh on the faces x = Lx, y = 0 and z = Lz (visible faces)."""
    import pyvista as pv
    from matplotlib.colors import to_rgb
    pore = np.array(to_rgb(rr.PORE_COLOR))
    xyz, tets = M['xyz'], M['tets']
    p = pv.Plotter(off_screen=True, window_size=window)
    p.set_background('white')
    tol = 1e-7 * float(L.max())
    for axis, val in ((0, L[0]), (1, 0.0), (2, L[2])):
        on = np.abs(xyz[:, axis] - val) < tol
        faces, owner = [], []
        for comb in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
            f = tets[:, comb]
            m = on[f].all(axis=1)
            faces.append(f[m])
            owner.append(np.nonzero(m)[0])
        faces, owner = np.vstack(faces), np.concatenate(owner)
        col = np.array([MATRIX_GREY if e not in emap else (pore if emap[e] < 0 else colors[emap[e]])
                        for e in M['ent'][owner].tolist()])
        mesh = pv.PolyData(xyz, np.hstack([np.full((len(faces), 1), 3), faces]).ravel())
        mesh.cell_data['rgb'] = (col * 255).astype(np.uint8)
        p.add_mesh(mesh, scalars='rgb', rgb=True, show_edges=True, edge_color=(0.2, 0.2, 0.2),
                   line_width=0.6, lighting=False)
    p.add_mesh(pv.Box(bounds=(0, L[0], 0, L[1], 0, L[2])).extract_feature_edges(),
               color=rr.CELL_COLOR, line_width=6)
    _camera(p, L)
    p.screenshot(str(png))
    p.close()


# ----------------------------------------------------------------------------- sections
def dense_centerline(fiber, k=60):
    cp = np.asarray(fiber['control_points'], dtype=float)
    return cr_spline.sample(cp, k)


def closest_fiber_fiber(rec, i, j, L):
    """Closest points of two spline centerlines (any periodic shift) and the tangent at the first."""
    a, b = dense_centerline(rec[i]), dense_centerline(rec[j])
    best = (np.inf,)
    for k in np.ndindex(3, 3, 3):
        s = (np.array(k) - 1) * L
        d, jj = cKDTree(b + s).query(a)
        ii = int(d.argmin())
        if d[ii] < best[0]:
            best = (d[ii], ii, int(jj[ii]), s)
    _, ii, jj, s = best
    P, Q = a[ii], b[jj] + s
    t = a[min(ii + 1, len(a) - 1)] - a[max(ii - 1, 0)]
    return P, Q, t / np.linalg.norm(t)


def closest_pore_fiber(fiber, centre, L):
    a = dense_centerline(fiber)
    best = (np.inf,)
    for k in np.ndindex(3, 3, 3):
        s = (np.array(k) - 1) * L
        d = np.linalg.norm(a + s - centre, axis=1)
        ii = int(d.argmin())
        if d[ii] < best[0]:
            best = (d[ii], ii, s)
    _, ii, s = best
    t = a[min(ii + 1, len(a) - 1)] - a[max(ii - 1, 0)]
    return a[ii] + s, t / np.linalg.norm(t)


def section(M, origin, u, v, half):
    """Cut of the tetrahedral mesh by the plane through `origin` spanned by u, v: polygons in
    (u, v) coordinates and the entity of each polygon."""
    import pyvista as pv
    n = np.cross(u, v)
    xyz, tets = M['xyz'], M['tets']
    rel = xyz - origin
    s = rel @ n
    st = s[tets]
    near = ((np.abs((rel @ u)[tets]).min(axis=1) < 1.5 * half)
            & (np.abs((rel @ v)[tets]).min(axis=1) < 1.5 * half))
    sel = np.nonzero((st.min(axis=1) < 0) & (st.max(axis=1) > 0) & near)[0]
    used, local = np.unique(tets[sel], return_inverse=True)
    local = local.reshape(-1, 4)
    grid = pv.UnstructuredGrid(np.hstack([np.full((len(local), 1), 4), local]).ravel(),
                               np.full(len(local), 10, np.uint8), xyz[used])
    grid.cell_data['ent'] = M['ent'][sel]
    cut = grid.slice(normal=n, origin=origin)
    P = cut.points - origin
    pts2 = np.c_[P @ u, P @ v]
    polys, faces, i = [], cut.faces, 0
    while i < len(faces):
        k = faces[i]
        polys.append(pts2[faces[i + 1:i + 1 + k]])
        i += k + 1
    return polys, np.asarray(cut.cell_data['ent'])


def film_gap(polys, ent, emap, a, b):
    """Narrowest in-plane distance between the regions of entities mapped to a and to b."""
    A = np.vstack([p for p, e in zip(polys, ent) if emap.get(e) == a])
    B = np.vstack([p for p, e in zip(polys, ent) if emap.get(e) == b])
    d, j = cKDTree(B).query(A)
    i = int(d.argmin())
    return d[i], (A[i] + B[j[i]]) / 2


# ----------------------------------------------------------------------------- figure
def crop(img, pad=12):
    ink = img[..., :3].min(axis=2) < 0.97
    ys, xs = np.nonzero(ink)
    return img[max(ys.min() - pad, 0):ys.max() + pad, max(xs.min() - pad, 0):xs.max() + pad]


def compose(images, titles, sections, out, name):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(7.2, 5.3))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.92], hspace=0.12, wspace=0.06)
    letters = iter('abcdefgh')
    for k, (img, title) in enumerate(zip(images, titles)):
        ax = fig.add_subplot(gs[0, k])
        ax.imshow(crop(plt.imread(img)))
        ax.set_axis_off()
        ax.set_title(f'({next(letters)}) {title}', fontsize=9)
    sub = gs[1, 2].subgridspec(2, 1, hspace=0.25)
    close_axes = [fig.add_subplot(sub[0]), fig.add_subplot(sub[1])]
    for k, (sec, cax) in enumerate(zip(sections, close_axes)):
        ax = fig.add_subplot(gs[1, k])
        coll = dict(facecolors=sec['colors'], edgecolors='0.25')
        ax.add_collection(PolyCollection(sec['polys'], linewidths=0.15, **coll))
        c, h = sec['centre'], sec['half']
        ax.set_xlim(c[0] - h, c[0] + h)
        ax.set_ylim(c[1] - h, c[1] + h)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.5)
        ax.set_title(f'({next(letters)}) {sec["title"]}', fontsize=9)
        cw, ch = sec['close']
        ax.add_patch(Rectangle((c[0] - cw, c[1] - ch), 2 * cw, 2 * ch, fill=False, ec='k', lw=0.8))
        r = sec['r']
        x0, y0 = c[0] - 0.9 * h, c[1] - 0.88 * h
        ax.plot([x0, x0 + r], [y0, y0], 'k', lw=1.4, solid_capstyle='butt')
        ax.text(x0 + r / 2, y0 + 0.06 * h, '$r$', ha='center', va='bottom', fontsize=8,
                bbox=dict(fc='white', ec='none', pad=0.8))
        cax.add_collection(PolyCollection(sec['polys'], linewidths=0.4, **coll))
        cax.set_xlim(c[0] - cw, c[0] + cw)
        cax.set_ylim(c[1] - ch, c[1] + ch)
        cax.set_aspect('equal')
        cax.set_xticks([])
        cax.set_yticks([])
        for s in cax.spines.values():
            s.set_linewidth(0.8)
        x0, y0 = c[0] - 0.92 * cw, c[1] - 0.8 * ch
        cax.plot([x0, x0 + 0.05 * r], [y0, y0], 'k', lw=1.4, solid_capstyle='butt')
        cax.text(x0 + 0.1 * r, y0, '$0.05\\,r$', ha='left', va='center', fontsize=7.5,
                 bbox=dict(fc='white', ec='none', pad=0.5))
    close_axes[0].set_title(f'({next(letters)}) close-ups of the boxes', fontsize=9)
    for ext in ('pdf', 'png'):
        fig.savefig(Path(out) / f'{name}.{ext}', dpi=400, bbox_inches='tight')
    plt.close(fig)
    print(f'Written {Path(out) / name}.pdf')


def light(c):
    return tuple(0.5 * np.asarray(c) + 0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cad', nargs=3, action='append', metavar=('RECORD', 'STEP', 'LABEL'), required=True)
    ap.add_argument('--mesh', nargs=2, metavar=('RECORD', 'MSH'), required=True)
    ap.add_argument('--pair', nargs=2, type=int, metavar=('ID1', 'ID2'), required=True,
                    help='fiber identifiers of the fiber-fiber section')
    ap.add_argument('--pore', nargs=2, type=int, metavar=('PORE_ID', 'FIBER_ID'), required=True,
                    help='pore and fiber identifiers of the fiber-pore section')
    ap.add_argument('--out', type=Path, default=Path('.'))
    ap.add_argument('--cache', type=Path, help='directory of intermediate arrays (default: --out)')
    ap.add_argument('--name', default='fig_cad_mesh')
    a = ap.parse_args()
    cache = a.cache or a.out
    a.out.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    images, titles = [], []
    for record, step, label in a.cad:
        L, fibers, pores = rr.load(record)
        stem = Path(step).stem
        T = tessellate_step(step, cache / f'{stem}_step_surfaces.npz')
        png = a.out / f'{stem}_cad.png'
        n_pieces, n_pores = render_cad(T, fibers, pores, L, fiber_colors(len(fibers)), png)
        print(f'{png}: {n_pieces} fiber pieces, {n_pores} pores')
        images.append(png)
        titles.append(f'CAD, {label}')

    record, msh = a.mesh
    L, fibers, pores = rr.load(record)
    rec = json.loads(Path(record).read_text())
    data = rec['microstructure_data']
    index = {f['id']: i for i, f in enumerate(data)}
    colors = fiber_colors(len(fibers))
    M = load_msh(msh, cache / f'{Path(msh).stem}_mesh.npz')
    emap = classify_mesh_entities(M, fibers, pores, L)
    png = a.out / f'{Path(msh).stem}_mesh_faces.png'
    render_mesh_faces(M, emap, L, colors, png)
    images.append(png)
    titles.append('periodic mesh')

    def face_colors(ent):
        return [MATRIX_GREY if e not in emap else (PORE_LIGHT if emap[e] < 0 else light(colors[emap[e]]))
                for e in ent.tolist()]

    r = float(data[index[a.pair[0]]]['radius'])
    sections = []
    # Fiber-fiber: plane spanned by the tangent and the line joining the closest points
    i, j = index[a.pair[0]], index[a.pair[1]]
    P, Q, t = closest_fiber_fiber(data, i, j, L)
    v = (Q - P) / np.linalg.norm(Q - P)
    u = t - (t @ v) * v
    u /= np.linalg.norm(u)
    polys, ent = section(M, np.mod((P + Q) / 2, L), u, v, 3.0 * r)
    gap, centre = film_gap(polys, ent, emap, i, j)
    print(f'fiber-fiber film in the section: {gap / r:.3f} r')
    sections.append(dict(polys=polys, colors=face_colors(ent), centre=centre, half=2.5 * r,
                         close=(0.3 * r, 0.12 * r), r=r, title='two fibers', gap=gap))
    # Fiber-pore: plane spanned by the fiber tangent and the line to the pore centre
    pore = {p['id']: p for p in rec['voids']}[a.pore[0]]
    pc = np.mod(np.asarray(pore['center'], dtype=float), L)
    q, t = closest_pore_fiber(data[index[a.pore[1]]], pc, L)
    v = (pc - q) / np.linalg.norm(pc - q)
    u = t - (t @ v) * v
    u /= np.linalg.norm(u)
    polys, ent = section(M, q + v * r, u, v, 3.0 * r)
    gap, centre = film_gap(polys, ent, emap, index[a.pore[1]], -1)
    print(f'fiber-pore film in the section: {gap / r:.3f} r')
    sections.append(dict(polys=polys, colors=face_colors(ent), centre=centre, half=2.5 * r,
                         close=(0.3 * r, 0.12 * r), r=r, title='fiber and pore', gap=gap))
    compose(images, titles, sections, a.out, a.name)


if __name__ == '__main__':
    main()
