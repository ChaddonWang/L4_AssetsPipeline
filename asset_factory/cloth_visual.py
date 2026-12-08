"""Native construction and section measurements for visual cloth stages."""

from collections import defaultdict
from copy import deepcopy

import numpy as np

from .cloth_mesh import edges, new_face, normal, triangles, unit, updated_normals
from .cloth_ops import extract, fold, intersections, orient
from .cloth_regions import openings, regions


def outward(mesh, sheet_front=None):
    """Vote with the first surface visible in orthographic rays from six sides."""
    import trimesh

    orient(mesh, {"flip_seed_faces": []})
    faces, owners = triangles(mesh)
    surface = trimesh.Trimesh(mesh.points, faces, process=False)
    adjacency = defaultdict(set)
    for uses in edges(mesh).values():
        if len(uses) == 2:
            a, b = [use[0] for use in uses]
            adjacency[a].add(b)
            adjacency[b].add(a)
    from .cloth_ops import _components

    reports = []
    for group in _components(range(len(mesh.faces)), adjacency):
        ids = np.flatnonzero(np.isin(owners, group))
        patch = surface.submesh([ids], append=True, repair=False)
        mid = patch.bounds.mean(0)
        span = np.maximum(patch.extents, 0.000001)
        votes = []
        for axis in ((1,) if sheet_front == "+Y" else range(3)):
            u, v = [k for k in range(3) if k != axis]
            grid = np.linspace(-0.48, 0.48, 17)
            for sign in ((1,) if sheet_front == "+Y" else (-1, 1)):
                starts = np.tile(mid, (len(grid) ** 2, 1))
                starts[:, axis] += sign * (span.max() + 1)
                starts[:, u] += np.repeat(grid, len(grid)) * span[u]
                starts[:, v] += np.tile(grid, len(grid)) * span[v]
                directions = np.zeros_like(starts)
                directions[:, axis] = -sign
                hit = patch.ray.intersects_first(starts, directions)
                values = patch.face_normals[hit[hit >= 0], axis] * sign
                votes.extend(values[abs(values) > 0.35].tolist())
        if not votes or abs(float(np.mean(np.sign(votes)))) < 0.12:
            raise ValueError("开放布面外侧证据不明确，需要指定源外侧参照")
        flip = np.median(votes) < 0
        if flip:
            for i in group:
                mesh.faces[i] = mesh.faces[i].reversed()
        reports.append(
            dict(
                seed=group[0],
                samples=len(votes),
                flipped=bool(flip),
                agreement=float(np.mean((np.array(votes) < 0) == flip)),
            )
        )
    updated_normals(mesh)
    return {"outside_rays": reports, **openings(mesh)[1]}


def clean_quads(mesh, source, sheet_front=None):
    """Merge collapsed topology edges; retain all genuine garment openings."""
    used = edges(mesh)
    lengths = np.array([np.linalg.norm(mesh.points[a] - mesh.points[b]) for a, b in used])
    limit = float(np.median(lengths))
    parent = np.arange(len(mesh.points))
    for (a, b), length in zip(used, lengths):
        if length < limit * 0.0001 or (len(used[a, b]) == 1 and length < limit * 0.12):
            parent[b] = a
    for _ in range(12):
        parent = parent[parent]
    clean = []
    for face in mesh.faces:
        ring = [int(parent[i]) for i in face.points]
        ring = [v for j, v in enumerate(ring) if v != ring[j - 1]]
        if len(ring) >= 3 and len(set(ring)) == len(ring):
            clean.append(new_face(ring, face.labels))
    mesh.faces = clean
    # Two polygons sharing two consecutive sides form a valence-two lens.
    faces_at = defaultdict(list)
    for i, f in enumerate(mesh.faces):
        for v in f.points:
            faces_at[v].append(i)
    removed = set()
    for pair in faces_at.values():
        if len(pair) != 2 or removed.intersection(pair):
            continue
        a, b = pair
        sides = defaultdict(list)
        for i in pair:
            ring = mesh.faces[i].points
            for x, y in zip(ring, ring[1:] + ring[:1]):
                sides[tuple(sorted((x, y)))].append((x, y))
        if sum(len(h) == 2 for h in sides.values()) != 2:
            continue
        nxt = dict(h[0] for h in sides.values() if len(h) == 1)
        if len(nxt) < 3 or len(nxt) > 4:
            continue
        ring = [next(iter(nxt))]
        while nxt.get(ring[-1]) not in (*ring, None):
            ring.append(nxt[ring[-1]])
        if len(ring) == len(nxt) and nxt.get(ring[-1]) == ring[0]:
            mesh.faces[a] = new_face(ring, mesh.faces[a].labels)
            removed.add(b)
    extract(mesh, {"faces": [i for i in range(len(mesh.faces)) if i not in removed], "component_seeds": []})
    # Recover source chart identity after the Houdini field solver remeshes.
    from scipy.spatial import cKDTree

    tri, owners = triangles(source)
    lookup = cKDTree(source.points[tri].mean(1))
    face_ids = owners[lookup.query([mesh.points[list(f.points)].mean(0) for f in mesh.faces])[1]]
    labels = regions(source)
    for f, i in zip(mesh.faces, face_ids):
        obj, _, material, s = source.faces[i].labels
        f.labels = (obj, f"source_chart_{labels[i]}", material, s)
    from .cloth_repair import repair_contacts

    _, valid = triangles(mesh, strict=False)
    invalid = sorted(set(range(len(mesh.faces))) - set(valid.tolist()))
    for i in invalid:
        face = mesh.faces[i]
        if len(face.points) != 4:
            raise ValueError("无效多边形需要重新布线")
        a, b, c, d = face.points
        choices = [((a, b, c), (a, c, d)), ((a, b, d), (b, c, d))]

        def alignment(pair):
            return np.dot(*[unit(normal(mesh.points[list(t)])) for t in pair])

        first, second = max(choices, key=alignment)
        mesh.faces[i] = new_face(first, face.labels)
        mesh.faces.append(new_face(second, face.labels))
    contacts = repair_contacts(mesh, {"iterations": 14, "max_displacement": limit * 0.8})
    return {**outward(mesh, sheet_front), "contact_history": contacts["history"]}


class ClothReturnFailure(ValueError):
    def __init__(self, message, metrics):
        super().__init__(message)
        self.metrics = metrics


def return_sections(mesh):
    from .cloth_sections import retained_section

    loops, info = openings(mesh)
    for loop, candidate in zip(loops, info["opening_candidates"]):
        candidate["retained_return"] = retained_section(mesh, loop)
    return loops, info


def make_returns(mesh, decisions):
    loops, info = return_sections(mesh)
    if (
        not loops
        or {d.get("id") for d in decisions} != set(range(len(loops)))
        or len(decisions) != len(loops)
    ):
        raise ValueError("每个开口需要一条独立内折决策")
    conflicts = [
        (d["id"], f"开口 {d['id']} "
         + ("已有连贯的折返截面，请保留并复核" if geometry["retained_return"]["verified"]
            else "的既有折返截面不成立，请按裸边重建或说明跳过理由"))
        for d in decisions
        for geometry in (info["opening_candidates"][d["id"]],)
        if (d.get("action") == "build" and geometry["retained_return"]["verified"]
            or d.get("action") == "preserve" and not geometry["retained_return"]["verified"])
    ]
    if conflicts:
        raise ClothReturnFailure("。".join(message for _, message in conflicts),
                                 {f"opening_{index}_action": 1 for index, _ in conflicts})
    records = []
    base_count = len(mesh.faces)
    for d in decisions:
        index = d["id"]
        loop = loops[index]
        geometry = info["opening_candidates"][index]
        if d.get("action") != "build":
            # A retained fold must have an actual change of tangent at the rim.
            # No bare edge can pass as a source return.
            if d.get("action") == "preserve":
                sections = geometry["retained_return"]
                records.append({**geometry, **d, **sections})
                continue
            if d.get("action") == "skip" and str(d.get("reason", "")).strip():
                records.append({**geometry, **d})
                continue
            raise ValueError("边段决策需要 build / preserve / skip 及依据")
        width, gap = float(d["width"]), float(d["gap"])
        if not 0 < gap < width < geometry["perimeter"] / 3:
            raise ValueError(f"开口 {index} 回折宽度和间隙超出截面范围")
        source = deepcopy(mesh)
        history = []
        for scale in (1.0, 0.72, 0.48, 0.32, 0.2, 0.12, 0.07):
            candidate = deepcopy(source)
            result = fold(
                candidate,
                dict(
                    vertices=loop,
                    closed=True,
                    width=width * scale,
                    gap=gap * scale,
                    turn_rows=3,
                    return_rows=2,
                ),
            )
            first = result["first_added_face"]
            tri, owners = triangles(candidate, strict=False)
            invalid = set(range(len(candidate.faces))) - set(owners.tolist())
            collisions = intersections(candidate.points, tri, owners)
            history.append(dict(scale=scale, invalid=len(invalid), intersections=len(collisions)))
            rows = result["rows"]
            if invalid or collisions:
                from .cloth_sections import taper_conflicts

                rows = taper_conflicts(candidate, rows, first, invalid.union(collisions))
                if rows is None:
                    continue
                tri, owners = triangles(candidate, strict=False)
                invalid = set(range(len(candidate.faces))) - set(owners.tolist())
                collisions = intersections(candidate.points, tri, owners)
                history[-1].update(taper_invalid=len(invalid), taper_intersections=len(collisions))
                if invalid or collisions:
                    continue
            for f in candidate.faces[first:]:
                f.labels = (f.labels[0], f"return_{index}", f.labels[2], f.labels[3])
            # Compare the far edge with the adjacent exterior, independently
            # of the requested width and gap.
            import trimesh

            base_tri, _ = triangles(source, range(base_count))
            surface = trimesh.Trimesh(source.points, base_tri, process=False)
            active = np.asarray(rows[0]) != np.asarray(rows[-1])
            tip = candidate.points[np.asarray(rows[-1])[active]]
            closest, dist, hit = surface.nearest.on_surface(tip)
            signed = np.einsum("ij,ij->i", tip - closest, surface.face_normals[hit])
            fraction = float(np.mean(signed < -1e-6))
            history[-1]["inside_fraction"] = fraction
            if fraction < 0.95:
                continue
            records.append(
                {
                    **geometry,
                    **d,
                    "width_cm": width * scale,
                    "gap_cm": gap * scale,
                    "rows": rows,
                    "first_face": first,
                    "active_fraction": float(active.mean()),
                    "inside_fraction": fraction,
                    "minimum_surface_gap_cm": float(dist.min()),
                    "attempts": history,
                }
            )
            mesh.points, mesh.faces = candidate.points, candidate.faces
            break
        else:
            best = min(
                (entry.get("taper_invalid", entry["invalid"]) + entry.get("taper_intersections", entry["intersections"]),
                 max(0, 0.95 - entry.get("inside_fraction", 0)))
                for entry in history
            )
            raise ClothReturnFailure(
                f"开口 {index} 内折失败 {history}",
                {f"opening_{index}_surface_defects": best[0], f"opening_{index}_inside_shortfall": best[1]},
            )
    updated_normals(mesh)
    return {"boundaries": records, "base_faces": base_count, "passed": True}
