"""Measure collar face shape and repair only the failed neighborhood."""

import numpy as np
from scipy.sparse import coo_matrix

from .cloth_mesh import edges, triangles, updated_normals
from .cloth_ops import intersections
from .cloth_repair import _area_vectors


def _measure(points, polygons):
    corners = points[polygons]
    vectors = np.roll(corners, -1, axis=1) - corners
    previous = np.roll(vectors, 1, axis=1)
    lengths = np.linalg.norm(vectors, axis=2)
    cosine = -(vectors * previous).sum(axis=2) / np.maximum(lengths * np.roll(lengths, 1, axis=1), 1e-20)
    angles = np.degrees(np.arccos(cosine.clip(-1., 1.))).min(axis=1)
    ratios = lengths.max(axis=1) / np.maximum(lengths.min(axis=1), 1e-20)
    angles[lengths.min(axis=1) <= 1e-20] = 0.
    return ratios, angles


def collar_flow(mesh, p, *, repair=False):
    region = p["region"]
    if (len(region) != 6 or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in region)
            or any(a >= b for a, b in zip(region[:3], region[3:]))):
        raise ValueError("领区包围盒须为六个 0–1 的数字，且每个下界小于上界")
    source = mesh.points
    bounds = source.min(axis=0)
    size = source.max(axis=0) - bounds
    lower, upper = bounds + size * region[:3], bounds + size * region[3:]
    centers = np.asarray([source[list(face.points)].mean(axis=0) for face in mesh.faces])
    selected = np.flatnonzero(np.all((centers >= lower) & (centers <= upper), axis=1))
    face_sets = {width: [] for width in (3, 4)}
    unsupported = []
    for face_id in selected:
        face = mesh.faces[face_id]
        if len(face.points) in face_sets:
            face_sets[len(face.points)].append(int(face_id))
        else:
            unsupported.append(int(face_id))
    sets = [(np.asarray(ids), np.asarray([mesh.faces[i].points for i in ids])) for ids in face_sets.values() if ids]

    def metrics(points):
        measurements = [_measure(points, polygons) for _, polygons in sets]
        bad = list(unsupported)
        for (ids, _), (ratio, angle) in zip(sets, measurements):
            bad.extend(ids[(ratio > p["max_edge_ratio"]) | (angle < p["min_angle"])].tolist())
        ratios = np.concatenate([ratio for ratio, _ in measurements]) if measurements else []
        angles = np.concatenate([angle for _, angle in measurements]) if measurements else []
        p95 = float(np.quantile(ratios, .95)) if len(ratios) else None
        p05 = float(np.quantile(angles, .05)) if len(angles) else None
        return sorted(bad), p95, p05

    before, ratio, angle = metrics(source)
    bad, moved, maximum = before, 0, 0.
    allowed = int(len(selected) * p["max_bad_fraction"])
    if repair and len(bad) > allowed and sets:
        candidate = _repair(mesh, before, metrics, p["max_displacement"])
        if candidate is not None:
            bad, ratio, angle = metrics(candidate)
            distance = np.linalg.norm(candidate - source, axis=1)
            moved, maximum = int(np.count_nonzero(distance)), float(distance.max())
            mesh.points = candidate
            updated_normals(mesh)
    return {"passed": bool(len(selected) and len(bad) <= allowed), "region": region,
            "face_count": len(selected), "bad_face_count": len(bad), "allowed_bad_faces": allowed,
            "bad_face_ids": bad, "before_bad_faces": len(before), "edge_ratio_p95": ratio, "min_angle_p05_deg": angle,
            "repair_attempted": repair, "repair_applied": bool(moved), "moved_vertices": moved,
            "max_displacement": maximum}


def _repair(mesh, failed, metrics, maximum):
    source = mesh.points
    face_triangles, owner_ids = triangles(mesh, strict=False)
    if len(set(owner_ids)) != len(mesh.faces):
        return None
    vectors = _area_vectors(source, face_triangles)
    minimum = .15 * (vectors * vectors).sum(axis=1)
    edge_map = edges(mesh)
    boundary = np.asarray(sorted({v for edge, uses in edge_map.items() if len(uses) != 2 for v in edge}), dtype=int)
    a, b = np.asarray(list(edge_map)).T
    row, col = np.concatenate((a, b)), np.concatenate((b, a))
    adjacency = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(source), len(source))).tocsr()
    degree = np.maximum(1, np.asarray(adjacency.sum(axis=1)))
    active = np.zeros(len(source), dtype=bool)
    active[[vertex for index in failed for vertex in mesh.faces[index].points]] = True
    active |= (adjacency @ active) > 0
    active[boundary] = False
    if not active.any():
        return None
    normals = np.zeros_like(source)
    for corner in face_triangles.T:
        np.add.at(normals, corner, vectors)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    baseline_intersections = set(intersections(source, face_triangles, owner_ids))
    best_count, best = len(failed), None
    for weight in (.22, .45, .7):
        candidate = source.copy()
        for _ in range(4):
            direction = (adjacency @ candidate) / degree - candidate
            tangent = direction - (direction * normals).sum(axis=1)[:, None] * normals
            candidate[active] += weight * tangent[active]
            offset = candidate - source
            length = np.linalg.norm(offset, axis=1)
            capped = length > maximum
            candidate[capped] = source[capped] + offset[capped] * (maximum / length[capped])[:, None]
        bad, _, _ = metrics(candidate)
        if len(bad) >= best_count:
            continue
        if (np.einsum("ij,ij->i", vectors, _area_vectors(candidate, face_triangles)) < minimum).any():
            continue
        if set(intersections(candidate, face_triangles, owner_ids)) - baseline_intersections:
            continue
        best_count, best = len(bad), candidate
    return best
