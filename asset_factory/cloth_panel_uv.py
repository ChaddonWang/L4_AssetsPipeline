"""Compute UV cuts on the actual Low mesh, including the returned edges."""

from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .base_specs import TOOLS
from .cloth_mesh import edges
from .cloth_ops import _boundary, _boundary_loops, inspect_uv
from .cloth_regions import regions
from .cloth_uv import layout


def material_cuts(mesh, source, returns, fallback_groups=()):
    labels = regions(source)
    samples = defaultdict(list)
    for edge, uses in edges(source).items():
        if len(uses) != 2:
            continue
        i, j = [u[0] for u in uses]
        if labels[i] != labels[j]:
            continue
        a, b = source.faces[i], source.faces[j]
        if any(a.uv[a.points.index(v)] != b.uv[b.points.index(v)] for v in edge):
            samples[f"source_chart_{labels[i]}"].extend(np.linspace(*source.points[list(edge)], 8))
    cuts = set()
    groups = defaultdict(list)
    for i, f in enumerate(mesh.faces):
        groups[f.labels[1]].append(i)
    for edge, uses in edges(mesh).items():
        if len({mesh.faces[u[0]].labels[1] for u in uses}) > 1:
            cuts.add(edge)
    for r in returns["boundaries"]:
        if r["action"] == "build":
            rows = r["rows"]
            j = next(i for i, (a, b) in enumerate(zip(rows[0], rows[-1])) if a != b)
            cuts.update(tuple(sorted((a[j], b[j]))) for a, b in zip(rows, rows[1:]) if a[j] != b[j])
    paths = {}
    for name, ids in groups.items():
        if name.startswith("return_"):
            continue
        sub = type(mesh)(mesh.points, [mesh.faces[i] for i in ids], [], [])
        ee = edges(sub)
        loops, branches = _boundary_loops(_boundary(ee))
        # A chart boundary can meet itself at a pole on an otherwise manifold Low.
        # Its connected boundary vertices are still valid endpoints for a material seam.
        loops.extend(branches)
        loops.sort(key=len, reverse=True)
        if len(loops) < 2 or not (samples[name] or name in fallback_groups):
            continue
        pairs = np.array(list(ee))
        xyz = mesh.points[pairs]
        weights = np.linalg.norm(xyz[:, 0] - xyz[:, 1], axis=1)
        if samples[name]:
            tree = cKDTree(samples[name])
            weights *= 1 + tree.query(xyz.mean(1))[0] ** 2
        else:
            tree = cKDTree(mesh.points[[v for loop in loops[1:] for v in loop]])
        a, b = pairs.T
        graph = coo_matrix(
            (np.tile(weights, 2), (np.r_[a, b], np.r_[b, a])), shape=(len(mesh.points),) * 2
        ).tocsr()
        start = min(loops[0], key=lambda v: tree.query(mesh.points[v])[0])
        dist, pred = dijkstra(graph, indices=start, return_predecessors=True)
        for loop in loops[1:]:
            end = min(loop, key=lambda v: dist[v])
            if not np.isfinite(dist[end]):
                continue
            route = [end]
            while route[-1] != start:
                route.append(int(pred[route[-1]]))
            cuts.update(tuple(sorted(e)) for e in zip(route, route[1:]))
            paths.setdefault(name, []).append(route)
    return cuts, paths


def _unwrap_body(mesh, source, params, apply_layout=None):
    apply_layout = apply_layout or layout
    cuts, paths = material_cuts(mesh, source, {"boundaries": []})
    geometry_paths = {}
    history = []
    for attempt in range(5):
        chosen = {
            **TOOLS["uv_layout"].defaults,
            "seam_edges": [list(map(int, edge)) for edge in sorted(cuts)],
            "allow_natural_boundary": True,
            "method": params["method"],
            "padding": params["padding"],
        }
        apply_layout(mesh, chosen)
        result = mesh
        report = inspect_uv(result, {"area_tolerance": 1e-10})
        history.append({k: len(v) for k, v in report.items() if isinstance(v, list) and v})
        if report["passed"]:
            return result, {
                "passed": True,
                "island_count": report["island_count"],
                "repair_history": history,
                "source_guided_paths": paths,
                "geometry_guided_paths": geometry_paths,
                "seam_edges": sorted(cuts),
            }
        if attempt == 0:
            groups = {mesh.faces[i].labels[1] for i in report["mixed_winding_islands"]}
            groups.update(mesh.faces[i].labels[1] for i, _ in report["overlapping_faces"])
            extra, fallback_paths = material_cuts(mesh, source, {"boundaries": []}, groups)
            if extra - cuts:
                cuts.update(extra)
                geometry_paths = {key: value for key, value in fallback_paths.items() if key not in paths}
                continue
        affected = set(report["invalid_uv_faces"] + report["degenerate_uv_faces"])
        affected.update(i for pair in report["overlapping_faces"] for i in pair)
        if not affected or len(affected) > max(12, len(mesh.faces) * 0.025):
            break
        before = len(cuts)
        for i in affected:
            vs = mesh.faces[i].points
            cuts.update(tuple(sorted(e)) for e in zip(vs, vs[1:] + vs[:1]))
        if len(cuts) == before:
            break
    raise ValueError(f"版片 UV 仍有局部翻转或重叠 {history}")


def unwrap(mesh, source, returns, params, *, folder=None, hython=None):
    """Unwrap material panels, parameterize each returned strip by cloth distance,
    then pack them together without changing the final Low point or polygon IDs."""
    import math
    from .cloth_mesh import Mesh, triangles
    from .uv_packing import enlarge_small_islands

    count = returns["base_faces"]
    body = Mesh(mesh.points, mesh.faces[:count], [], [])
    warnings = []
    apply_layout = layout
    if hython:
        from itertools import count as count_attempts

        from .houdini_tools import uv_layout

        attempts = count_attempts(1)

        def apply_layout(part, options):
            report = uv_layout(part, options, folder / f"uv_{next(attempts)}", hython)
            warnings.extend(report["warnings"])

    body, report = _unwrap_body(body, source, params, apply_layout)
    mesh.uv = list(body.uv)
    for face, original in zip(mesh.faces, body.faces):
        face.uv = original.uv
    if count == len(mesh.faces):
        return mesh, report
    tri, owners = triangles(body)
    xyz = body.points[tri]
    area = 0.5 * np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1).sum()
    coords = np.array(
        [[body.uv[body.faces[i].uv[body.faces[i].points.index(v)]] for v in t] for i, t in zip(owners, tri)]
    )
    e1, e2 = coords[:, 1] - coords[:, 0], coords[:, 2] - coords[:, 0]
    density = math.sqrt(0.5 * abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum() / area)
    shift = 2.0
    for record in returns["boundaries"]:
        if record["action"] != "build":
            continue
        rows = np.asarray(record["rows"])
        positions = mesh.points[rows]
        us = np.r_[0, np.cumsum(np.linalg.norm(np.roll(positions[0], -1, axis=0) - positions[0], axis=1))]
        vs = np.vstack(
            (np.zeros(len(rows[0])), np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=2), axis=0))
        )
        corners = {}
        for row in range(len(rows)):
            for col in range(len(us)):
                j = col % len(rows[0])
                xy = (shift + float(us[col] * density), float(vs[row, j] * density))
                corners[row, col] = len(mesh.uv)
                mesh.uv.append(xy)
        face_id = record["first_face"]
        for i in range(len(rows) - 1):
            for j in range(len(rows[0])):
                corners_ij = [(i, j + 1), (i, j), (i + 1, j), (i + 1, j + 1)]
                ids = [rows[r, c % len(rows[0])] for r, c in corners_ij]
                by_vertex = {v: corners[rc] for v, rc in zip(ids, corners_ij)}
                if len(by_vertex) < 3:
                    continue
                face = mesh.faces[face_id]
                if set(face.points) != set(by_vertex):
                    raise ValueError("内折拓扑变化，须重新映射条带与 UV")
                face.uv = tuple(by_vertex[v] for v in face.points)
                face_id += 1
        shift += us[-1] * density + 1.0
    parameters = {**TOOLS["uv_layout"].defaults, "mode": "pack", "padding": params["padding"]}
    apply_layout(mesh, parameters)
    enlarged = enlarge_small_islands(mesh, 8e-10)
    if enlarged["enlarged_islands"]:
        apply_layout(mesh, parameters)
    result = mesh
    validation = inspect_uv(result, {"area_tolerance": 1e-10})
    if not validation["passed"]:
        raise ValueError(
            "内折条带 UV 复核失败 "
            + str({k: v[:6] for k, v in validation.items() if isinstance(v, list) and v})
        )
    # Concave UV poles can invert bilinear children even when the unsplit polygon passes.
    # Reuse the geometry triangulation so the actual surface and per-corner UVs stay fixed.
    repaired = []
    from .cloth_mesh import Face

    for i, f in enumerate(list(result.faces)):
        if len(f.points) <= 3:
            continue
        uv = np.asarray([result.uv[k] for k in f.uv])
        sides = np.roll(uv, -1, axis=0) - uv
        after = np.roll(sides, -1, axis=0)
        turn = sides[:, 0] * after[:, 1] - sides[:, 1] * after[:, 0]
        if turn.min() * turn.max() >= 0:
            continue
        tri, _ = triangles(result, [i])
        new = []
        for t in tri:
            ids = [f.points.index(v) for v in t]
            new.append(
                Face(
                    tuple(map(int, t)),
                    tuple(f.uv[k] for k in ids),
                    tuple(f.normals[k] for k in ids),
                    f.labels,
                )
            )
        result.faces[i] = new[0]
        result.faces.extend(new[1:])
        repaired.append(i)
    return result, {
        **report,
        "warnings": warnings,
        "triangulated_uv_poles": repaired,
        "island_count": validation["island_count"],
        "strip_uv": "cumulative arc length / material return distance",
    }
