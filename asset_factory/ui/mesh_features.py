from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np

from ..cloth_mesh import edges, normal, read_mesh, triangles


FEATURE_LABELS = {
    "mesh_inspect": "自由边界和网格异常",
    "mesh_extract": "选中的版片面",
    "mesh_match_seams": "匹配的缝合点对",
    "mesh_plan_seams": "试缝规划的版片和点对",
    "mesh_sew": "缝合边、焊点和补片",
    "mesh_fold": "内折边和新增条带",
    "mesh_project": "投影顶点和位移",
    "mesh_relax": "松弛顶点和位移",
    "mesh_contact_repair": "修复位移和剩余自交面",
    "mesh_collar_flow": "领区异常面和修整位移",
    "mesh_midpoint": "构造中面的位移",
    "pose_separate": "分离姿态的位移",
    "mesh_orient": "面绕序和法线",
    "uv_layout": "新 UV 缝边和受影响的面",
    "uv_transfer": "传递 UV 的面和缝边",
    "uv_inspect": "UV 缝边和异常面",
    "topology_compare": "多边形边和属性差异",
    "polyhole": "剩余开口边和新增补片",
    "quad_remesh": "重拓扑后的多边形边",
    "mesh_subdivide": "细分后的多边形边",
    "remesh": "重网格后的三角边",
    "reduce": "简化后的三角边",
    "tetmesh": "体网格表面和剖切边",
    "coacd": "按凸体着色",
    "surface_physics": "物理参数作用表面",
}


@dataclass(frozen=True)
class FeatureRequest:
    kind: str
    params: dict
    report: dict
    output: bool
    source: str | None = None
    reference: str | None = None
    pairs: tuple = ()


@dataclass(frozen=True)
class MeshFeatures:
    faces: np.ndarray
    issues: np.ndarray
    lines: np.ndarray
    points: np.ndarray


def ids(values, size):
    return {value for value in values if type(value) is int and 0 <= value < size} if isinstance(
        values, (list, tuple, range, set)) else set()


def pairs(values, size):
    if not isinstance(values, (tuple, list)):
        return set()
    return {tuple(sorted(pair)) for pair in values if isinstance(pair, (tuple, list)) and len(pair) == 2
            and len(ids(pair, size)) == 2}


def sample(values, maximum):
    return values[::max(1, (len(values) + maximum - 1) // maximum)]


def uv_coordinates(mesh, face):
    return tuple(mesh.uv[index] if index is not None else None for index in face.uv)


def uv_seams(mesh, topology):
    corner_maps = [dict(zip(face.points, uv_coordinates(mesh, face))) for face in mesh.faces]
    for a, b in topology:
        views = {(corner_maps[i][a], corner_maps[i][b]) for i, _, _ in topology[a, b]}
        if views != {(None, None)} and (len(topology[a, b]) == 1 or len(views) > 1):
            yield a, b


def load_related(path):
    try:
        return read_mesh(path) if path else None
    except (OSError, ValueError, TypeError, NotImplementedError):
        return None


def new_patch_faces(mesh, source):
    scale = max(float(np.ptp(source.points, axis=0).max()), 1e-6)
    origin = source.points.min(axis=0)

    def keys(data):
        points = [tuple(point) for point in np.round((data.points - origin) / (scale * 1e-6))]
        return [tuple(sorted(points[i] for i in face.points)) for face in data.faces]

    original = Counter(keys(source))
    added = []
    for i, key in enumerate(keys(mesh)):
        if original[key]:
            original[key] -= 1
        else:
            added.append(i)
    return added


def build_features(path, request):
    kind, parameters, report = request.kind, request.params, request.report
    label = FEATURE_LABELS[kind]
    if kind in ("coacd", "tetmesh"):
        return (label if request.output else "输入表面"), None
    mesh = load_related(path)
    if mesh is None:
        return "", None
    point_count, face_count = len(mesh.points), len(mesh.faces)
    topology = edges(mesh)
    boundary = {edge for edge, uses in topology.items() if len(uses) == 1}
    selected, issues, lines, points = set(), set(), set(), set()
    vectors = []
    compare_input = {"mesh_project", "mesh_relax", "mesh_contact_repair", "mesh_collar_flow", "mesh_midpoint",
                     "pose_separate", "mesh_orient", "uv_layout", "polyhole"}
    source = load_related(request.source) if kind in compare_input and request.output and request.source != path else None
    if kind == "mesh_inspect":
        lines.update(boundary)
        for key in ("nonmanifold_edges", "inconsistent_winding_edges"):
            lines.update(pairs(report.get(key), point_count))
        for key in ("nonmanifold_vertices", "unused_vertices"):
            points.update(ids(report.get(key), point_count))
        for key in ("self_intersecting_faces", "degenerate_faces", "invalid_polygon_faces"):
            issues.update(ids(report.get(key), face_count))
    elif kind == "mesh_extract":
        if request.output:
            if report.get("applied") is not False:
                selected.update(range(face_count))
        else:
            selected.update(ids(parameters.get("faces"), face_count))
            if parameters.get("component_seeds"):
                from ..cloth_ops import extract
                try:
                    copy = replace(mesh, faces=[replace(face) for face in mesh.faces])
                    selected.update(extract(copy, parameters)["source_face_ids"])
                except (TypeError, ValueError):
                    pass
    elif kind in ("mesh_match_seams", "mesh_plan_seams"):
        matches = pairs(request.pairs, point_count)
        partners = defaultdict(set)
        for a, b in matches:
            partners[a].add(b)
            partners[b].add(a)
        lines.update(matches)
        # Keep the matched boundary runs visible even when each pair is nearly coincident.
        lines.update((a, b) for a, b in boundary if any(
            tuple(sorted((left, right))) in boundary
            for left in partners.get(a, ()) for right in partners.get(b, ())
        ))
        points.update(i for pair in matches for i in pair)
        if kind == "mesh_plan_seams":
            for role in ("sim", "visual"):
                selected.update(ids(parameters.get(f"{role}_components"), face_count))
    elif kind == "mesh_sew":
        if request.output:
            selected.update(ids(report.get("added_faces"), face_count))
            mapped = Counter(v for v in report.get("point_map", []) if type(v) is int and 0 <= v < point_count)
            points.update(i for i, count in mapped.items() if count > 1)
            lines.update((a, b) for a, b in topology if a in points and b in points)
        else:
            lines.update(pairs(parameters.get("pairs"), point_count))
            chains = parameters.get("bridge_chains")
            if isinstance(chains, list):
                for chain in chains:
                    if isinstance(chain, list):
                        for side in chain:
                            if isinstance(side, list):
                                lines.update(pairs(list(pairwise(side)), point_count))
    elif kind == "mesh_fold":
        first, added = report.get("first_added_face"), report.get("added_faces")
        if type(first) is int and type(added) is int:
            selected.update(range(max(0, first), min(face_count, first + added)))
        rings = report.get("rows") or [parameters.get("vertices")]
        for ring in rings:
            if isinstance(ring, list) and ring:
                lines.update(pairs(list(pairwise(ring)) + [(ring[-1], ring[0])] *
                                   bool(parameters.get("closed")), point_count))
    elif kind in ("mesh_project", "mesh_relax", "mesh_contact_repair", "mesh_collar_flow", "mesh_midpoint", "pose_separate"):
        points.update(ids(report.get("vertices", parameters.get("vertices")), point_count))
        issues.update(ids(report.get("remaining_faces"), face_count))
        issues.update(ids(report.get("bad_face_ids"), face_count))
        if kind == "pose_separate" and not request.output and isinstance(parameters.get("offsets"), dict):
            points.update(ids([int(key) for key in parameters["offsets"] if isinstance(key, str)
                               and key.isascii() and key.isdecimal() and len(key) < 12], point_count))
        if source is not None and source.points.shape == mesh.points.shape:
            threshold = max(float(np.ptp(mesh.points, axis=0).max()) * 1e-7, 1e-10)
            moved = np.flatnonzero(np.linalg.norm(mesh.points - source.points, axis=1) > threshold)
            vectors.extend(zip(source.points[sample(moved, 1000)], mesh.points[sample(moved, 1000)]))
            points.update(moved.tolist())
    elif kind == "mesh_orient":
        seeds = ids(parameters.get("flip_seed_faces"), face_count)
        if source is not None and len(source.faces) == face_count:
            selected.update(i for i, (a, b) in enumerate(zip(mesh.faces, source.faces)) if a.points != b.points)
        if not request.output:
            selected.update(seeds)
        show_normals = sample(sorted(selected) or range(face_count), 240)
        length = max(float(np.ptp(mesh.points, axis=0).max()), 1e-6) * .035
        for i in show_normals:
            polygon = mesh.points[list(mesh.faces[i].points)]
            direction = normal(polygon)
            magnitude = np.linalg.norm(direction)
            if magnitude:
                origin = polygon.mean(axis=0)
                vectors.append((origin, origin + length * direction / magnitude))
    elif kind.startswith("uv_"):
        lines.update(uv_seams(mesh, topology))
        lines.update(pairs(parameters.get("seam_edges"), point_count) if not request.output else ())
        if kind == "uv_layout" and source is not None and len(source.faces) == face_count:
            selected.update(i for i, (a, b) in enumerate(zip(mesh.faces, source.faces))
                            if uv_coordinates(mesh, a) != uv_coordinates(source, b))
        if kind == "uv_transfer":
            selected.update(ids(report.get("faces", parameters.get("faces")), face_count))
        if kind == "uv_inspect":
            for key, values in report.items():
                if key.endswith("_faces") and key != "overlapping_faces":
                    issues.update(ids(values, face_count))
            issues.update(i for pair in pairs(report.get("overlapping_faces"), face_count) for i in pair)
            issues.update(ids(report.get("mixed_winding_islands"), face_count))
    elif kind == "topology_compare":
        lines.update(topology)
        reference = load_related(request.reference)
        if reference:
            issues.update(i for i, face in enumerate(mesh.faces)
                          if i >= len(reference.faces) or (face.points, face.uv, face.labels) !=
                          (reference.faces[i].points, reference.faces[i].uv, reference.faces[i].labels)
                          or uv_coordinates(mesh, face) != uv_coordinates(reference, reference.faces[i]))
    elif kind == "polyhole":
        lines.update(boundary)
        if source is not None:
            selected.update(new_patch_faces(mesh, source))
    elif kind == "surface_physics":
        selected.update(range(face_count))
    elif request.output:
        lines.update(topology)
    else:
        lines.update(boundary | pairs(parameters.get("feature_edges"), point_count))
        label = "输入边界和指定的特征边"

    def facets(indices):
        indices, _ = triangles(mesh, sample(sorted(indices), 1800), strict=False)
        return mesh.points[indices]

    for i in selected - issues:
        polygon = mesh.faces[i].points
        lines.update(tuple(sorted(edge)) for edge in pairwise((*polygon, polygon[0])))
    segments = mesh.points[np.asarray(sample(sorted(lines), 3800), dtype=int).reshape(-1, 2)]
    if vectors:
        segments = np.concatenate((segments, vectors))
    markers = mesh.points[sample(sorted(points), 1000)]
    return label, MeshFeatures(facets(selected - issues), facets(issues), segments, markers)
