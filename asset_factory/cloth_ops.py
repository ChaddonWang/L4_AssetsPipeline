"""Reusable explicit mesh operations extracted from the cloth workflow."""
from collections import defaultdict, deque

import numpy as np

from .cloth_mesh import edges, new_face, normal, triangles, unit, updated_normals


def checked_ids(values, length, label, minimum=1):
    if (type(values) is not list or len(values) < minimum
            or any(type(value) is not int or not 0 <= value < length for value in values)
            or len(set(values)) != len(values)):
        raise ValueError(f"{label} 必须是至少 {minimum} 个不同的有效 0-based ID")
    return values


def checked_pairs(values, length, label):
    for pair in values:
        if len(checked_ids(pair, length, label, 2)) != 2:
            raise ValueError(f"{label} 中的每个点对须恰有两个 ID")
    return values


def vector(value, label):
    if type(value) is not list or len(value) != 3 or any(type(x) not in (int, float) for x in value):
        raise ValueError(f"{label} 需要三个数值 [x, y, z]")
    v = np.asarray(value, dtype=float)
    if not np.isfinite(v).all():
        raise ValueError(f"{label} 需要有限的数值")
    return v


def _components(nodes, graph):
    unseen = set(nodes)
    for seed in nodes:
        if seed not in unseen:
            continue
        unseen.remove(seed)
        group, stack = [seed], [seed]
        while stack:
            for neighbor in sorted(graph[stack.pop()] & unseen):
                unseen.remove(neighbor)
                group.append(neighbor)
                stack.append(neighbor)
        yield group


def _boundary(edges_used):
    return {key: uses[0][1:] for key, uses in edges_used.items() if len(uses) == 1}


def _path(ids, boundary, closed):
    directed = list(zip(ids, ids[1:] + ids[:1] if closed else ids[1:]))
    direction = [boundary.get(tuple(sorted(edge))) for edge in directed]
    if direction == directed:
        return ids
    if all(a == (c, b) for a, (b, c) in zip(direction, directed)):
        return ids[::-1]
    raise ValueError("所选点须沿连贯、有一致绕序的实际自由边相连")


def _boundary_loops(boundary):
    adjacency = defaultdict(set)
    for a, b in boundary.values():
        adjacency[a].add(b)
        adjacency[b].add(a)
    loops, branches = [], []
    for group in _components(sorted(adjacency), adjacency):
        if any(len(adjacency[i]) != 2 for i in group):
            branches.append(sorted(group))
            continue
        start = group[0]
        loop = [start]
        next_point = min(adjacency[start])
        while next_point != start:
            previous = loop[-1]
            loop.append(next_point)
            next_point, = adjacency[next_point] - {previous}
        loops.append(loop)
    return loops, branches


def inspect(mesh, p):
    used = edges(mesh)
    vertex_neighbors = defaultdict(set)
    incident_faces = defaultdict(set)
    for (a, b), uses in used.items():
        vertex_neighbors[a].add(b)
        vertex_neighbors[b].add(a)
        ids = {face_id for face_id, _, _ in uses}
        incident_faces[a].update(ids)
        incident_faces[b].update(ids)
    components = list(_components(sorted(vertex_neighbors), vertex_neighbors))
    loops, branched = _boundary_loops(_boundary(used))
    nonmanifold_vertices = []
    vertex_face_neighbors = defaultdict(lambda: defaultdict(set))
    for (a, b), uses in used.items():
        if len(uses) == 2:
            i, j = uses[0][0], uses[1][0]
            for v in (a, b):
                vertex_face_neighbors[v][i].add(j)
                vertex_face_neighbors[v][j].add(i)
    for v, ids in incident_faces.items():
        fans = _components(sorted(ids), vertex_face_neighbors[v])
        next(fans)
        if next(fans, None) is not None:
            nonmanifold_vertices.append(v)

    vertices = mesh.points
    largest = []
    for group in sorted(components, key=len, reverse=True)[:32]:
        all_faces = {face for vertex in group for face in incident_faces[vertex]}
        positions = vertices[group]
        largest.append({"seed_face": min(all_faces), "faces": len(all_faces), "vertices": len(group),
                        "bounds": [positions.min(axis=0).round(3).tolist(), positions.max(axis=0).round(3).tolist()],
                        "center": positions.mean(axis=0).round(3).tolist()})
    bounds = np.stack([vertices.min(axis=0), vertices.max(axis=0)])
    diagonal = float(np.linalg.norm(bounds[1] - bounds[0]))
    lengths = np.array([np.linalg.norm(vertices[a] - vertices[b]) for a, b in used])
    triangles_by_face, owners = triangles(mesh, strict=False)
    points = vertices[triangles_by_face]
    area_twice = np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    triangle_edges = np.linalg.norm(np.roll(points, -1, axis=1) - points, axis=2)
    quality = np.divide(2 * np.sqrt(3) * area_twice, (triangle_edges ** 2).sum(axis=1),
                        out=np.zeros(len(area_twice)), where=(triangle_edges ** 2).sum(axis=1) > 0)
    quads = [vertices[list(face.points)] for face in mesh.faces if len(face.points) == 4]
    report = {
        "vertices": len(vertices), "polygons": len(mesh.faces), "bounds": bounds.tolist(),
        "largest_components": largest,
        "components": [{"vertex_count": len(group), "seed_face": min(incident_faces[group[0]])} for group in components],
        "unused_vertices": sorted(set(range(len(vertices))) - set(vertex_neighbors)),
        "boundary_edges": len(_boundary(used)), "boundary_loops": loops, "branched_boundaries": branched,
        "nonmanifold_edges": [list(edge) for edge, uses in used.items() if len(uses) > 2],
        "nonmanifold_vertices": sorted(nonmanifold_vertices),
        "inconsistent_winding_edges": [list(edge) for edge, uses in used.items() if len(uses) == 2 and uses[0][1:] == uses[1][1:]],
        "edge_length_quantiles": np.quantile(lengths, [0, .05, .5, .95, 1]).tolist(),
        "quad_fraction": len(quads) / len(mesh.faces),
        "triangle_quality_quantiles": np.quantile(quality, [0, .05, .5, .95, 1]).tolist() if len(quality) else [],
        "degenerate_faces": sorted(set(owners[(area_twice == 0) | (area_twice < diagonal ** 2 * 1e-12)].tolist())),
        "invalid_polygon_faces": sorted(set(range(len(mesh.faces))) - set(owners.tolist())),
    }
    if threshold := p.get("min_equilateral_fraction"):
        a, b, c = triangle_edges, np.roll(triangle_edges, 1, axis=1), np.roll(triangle_edges, 2, axis=1)
        cosine = np.divide(a*a + b*b - c*c, 2*a*b, out=np.ones_like(a), where=(a*b > 0))
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        near = np.all((angles >= 55) & (angles <= 65), axis=1)
        triangular = all(len(face.points) == 3 for face in mesh.faces)
        fraction = float(near.sum() / len(mesh.faces)) if triangular else 0.
        report.update(equilateral_fraction=fraction, equilateral_passed=triangular and fraction >= threshold)
    if threshold := p.get("max_edge_direction_bias"):
        vectors = np.array([vertices[b, [0, 2]] - vertices[a, [0, 2]] for a, b in used])
        vectors = vectors[np.linalg.norm(vectors, axis=1) > 1e-10]
        # Angular harmonics pick up regularly repeated edge directions as well
        # as a single dominant direction. Edges are undirected (period pi).
        angles = np.arctan2(vectors[:, 1], vectors[:, 0])
        bias = float(max(abs(np.exp(2j * order * angles).mean()) for order in range(1, 13))) if len(angles) else 1.
        report.update(edge_direction_bias=bias, edge_direction_passed=bias <= threshold)
    groups = defaultdict(list)
    for i, face in enumerate(mesh.faces):
        if any(face.labels[:3]):
            groups[face.labels[:3]].append(i)
    if groups:
        report["face_groups"] = [
            {"object": obj, "group": group, "material": material, "faces": ids}
            for (obj, group, material), ids in groups.items()
        ]
    if quads:
        polygon = np.asarray(quads)
        sides = np.roll(polygon, -1, axis=1) - polygon
        extents = np.linalg.norm(sides, axis=2)
        valid = np.min(extents, axis=1) > 0
        if valid.any():
            extents = extents[valid]
            ratio = extents.max(axis=1) / extents.min(axis=1)
            a = sides[valid] / extents[..., None]
            angle_cos = np.sum(-np.roll(a, 1, axis=1) * a, axis=2)
            report["quad_edge_ratio_quantiles"] = np.quantile(ratio, [0, .5, .95, 1]).tolist()
            report["quad_corner_angle_quantiles_deg"] = np.quantile(np.degrees(np.arccos(angle_cos.clip(-1, 1))), [0, .05, .5, .95, 1]).tolist()
    if p["self_intersections"]:
        report["self_intersecting_faces"] = intersections(vertices, triangles_by_face, owners)
    return report


def intersections(points, faces, owners):
    import pymeshlab

    if not len(faces):
        return []
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(points, faces.astype(np.int32)))
    ms.apply_filter("compute_selection_by_self_intersections_per_face")
    return np.unique(owners[ms.current_mesh().face_selection_array()]).tolist()


def extract(mesh, p):
    seeds = p.get("component_seeds", [])
    source_components = []
    if seeds:
        if p["faces"]:
            raise ValueError("请连接源面 ID 或连通块种子面，二者选一")
        by_point = defaultdict(list)
        for index, face in enumerate(mesh.faces):
            for point in face.points:
                by_point[point].append(index)
        visited, used_points = set(), set()
        for seed in checked_ids(seeds, len(mesh.faces), "连通块种子面"):
            queued = deque([seed])
            component = []
            while queued:
                index = queued.popleft()
                if index in visited:
                    continue
                visited.add(index)
                component.append(index)
                for point in mesh.faces[index].points:
                    if point not in used_points:
                        used_points.add(point)
                        queued.extend(by_point[point])
            if not component:
                continue
            ranges = []
            for index in sorted(component):
                if ranges and index == ranges[-1][1] + 1:
                    ranges[-1][1] = index
                else:
                    ranges.append([index, index])
            source_components.append({"source_seed": seed, "face_count": len(component),
                                      "source_face_ranges": ranges})
        face_ids = sorted(visited)
    else:
        face_ids = checked_ids(p["faces"], len(mesh.faces), "源面")
    mesh.faces = [mesh.faces[i] for i in face_ids]
    point_ids = sorted({j for face in mesh.faces for j in face.points})
    mapping = {old: new for new, old in enumerate(point_ids)}
    mesh.points = mesh.points[point_ids]
    for face in mesh.faces:
        face.points = tuple(mapping[j] for j in face.points)
    return {"source_point_ids": point_ids, "source_face_ids": face_ids,
            **({"component_seeds": list(seeds), "source_components": source_components} if seeds else {})}


def sew(mesh, p):
    count = len(mesh.points)
    boundary_points = set(i for edge in _boundary(edges(mesh)) for i in edge)
    parent = list(range(count))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pairs = checked_pairs(p["pairs"], count, "缝合点对")
    if not (pairs or p["bridge_chains"] or p["fill_loops"]):
        raise ValueError("请指定焊接点对、桥接点序或补面边界环")
    for a, b in pairs:
        if not {a, b} <= boundary_points:
            raise ValueError(f"缝合点 {a}, {b} 必须在自由边上")
        if np.linalg.norm(mesh.points[a] - mesh.points[b]) > p["tolerance"]:
            raise ValueError(f"缝合点 {a}, {b} 超出距离容差")
        left, right = sorted((root(a), root(b)))
        parent[right] = left
    merged = defaultdict(list)
    for i in range(count):
        merged[root(i)].append(i)
    reindex = {old: new for new, ids in enumerate(merged.values()) for old in ids}
    original_nonmanifold = {tuple(sorted(reindex[i] for i in edge)) for edge, uses in edges(mesh).items() if len(uses) > 2}
    mesh.points = np.asarray([mesh.points[ids].mean(axis=0) for ids in merged.values()])
    for face in mesh.faces:
        face.points = tuple(reindex[i] for i in face.points)
        if len(set(face.points)) != len(face.points):
            raise ValueError("缝合会折叠原有面，请检查点对")
    first_new_face = len(mesh.faces)
    for pair in p["bridge_chains"]:
        if type(pair) is not list or len(pair) != 2:
            raise ValueError("每组桥接需要两侧点序")
        chains = [[reindex[i] for i in checked_ids(chain, count, "桥接边界", 2)] for chain in pair]
        for chain in chains:
            checked_ids(chain, len(mesh.points), "焊接后的桥接边界", 2)
        _bridge(mesh, *chains)
    for raw in p["fill_loops"]:
        loop = [reindex[i] for i in checked_ids(raw, count, "补面边界", 3)]
        checked_ids(loop, len(mesh.points), "焊接后的补面边界", 3)
        boundary = _boundary(edges(mesh))
        degree = defaultdict(int)
        for a, b in boundary:
            degree[a] += 1
            degree[b] += 1
        if any(degree[i] != 2 for i in loop):
            raise ValueError("补面需要完整且无分叉的边界环")
        loop = _path(loop, boundary, True)
        mesh.faces.append(new_face(loop[::-1]))
    result_edges = edges(mesh)
    if any(len(uses) > 2 and edge not in original_nonmanifold for edge, uses in result_edges.items()):
        raise ValueError("缝合会产生非流形边，请检查点对")
    if len(mesh.faces) > first_new_face:
        indices, owners = triangles(mesh, range(first_new_face, len(mesh.faces)))
        for tri, owner in zip(indices, owners):
            if not np.linalg.norm(normal(mesh.points[tri])):
                raise ValueError(f"桥接或补面产生退化面 {owner}")
    updated_normals(mesh)
    return {"point_map": [reindex[i] for i in range(count)],
            "added_faces": list(range(first_new_face, len(mesh.faces)))}


def _bridge(mesh, a, b):
    if set(a).intersection(b):
        raise ValueError("桥接两侧须为无共享顶点的开放点序")
    incidence = edges(mesh)
    boundary = _boundary(incidence)
    if _path(a, boundary, False) != a:
        a, b = a[::-1], b[::-1]
    if _path(b, boundary, False) == b:
        raise ValueError("桥接两侧的绕序相冲突，请检查端点对应与面绕序")

    mesh.faces.extend(new_face(points) for points in bridge_faces(mesh.points, a, b))


def bridge_faces(vertices, a, b):
    """Zip two ordered chains by normalized arc length, including closed rings."""
    def fractions(chain):
        lengths = np.linalg.norm(np.diff(vertices[chain], axis=0), axis=1)
        if np.any(lengths == 0):
            raise ValueError("桥接边界含零长度边")
        return np.r_[0., np.cumsum(lengths) / lengths.sum()]

    fa, fb = fractions(a), fractions(b)
    i, j = 0, 0
    while i < len(a) - 1 or j < len(b) - 1:
        next_a = fa[i + 1] if i < len(a) - 1 else np.inf
        next_b = fb[j + 1] if j < len(b) - 1 else np.inf
        points = [a[i], b[j]]
        if next_b <= next_a + 1e-9:
            j += 1
            points.append(b[j])
        if next_a <= next_b + 1e-9:
            i += 1
            points.append(a[i])
        yield points


def midpoint(mesh, reference, p):
    if reference is not None:
        if not compare_topology(mesh, reference)["topology_equal"]:
            raise ValueError("构造中面要求两个输入具有相同点序、面序与绕序")
        mesh.points = (1 - p["weight"]) * mesh.points + p["weight"] * reference.points
        updated_normals(mesh)


def project(mesh, reference, p):
    import trimesh
    ids = checked_ids(p["vertices"], len(mesh.points), "源点")
    face_ids = checked_ids(p["faces"], len(reference.faces), "参照面")
    faces, owners = triangles(reference, face_ids)
    target = trimesh.Trimesh(vertices=reference.points, faces=faces, process=False)
    closest, distances, which = trimesh.proximity.closest_point(target, mesh.points[ids])
    beyond = np.asarray(ids)[distances > p["max_distance"]]
    if len(beyond) and p["apply"]:
        raise ValueError(f"{len(beyond)} 个点超出最大投影距离，点 ID {beyond[:20].tolist()}")
    if p["apply"]:
        mesh.points[ids] = closest
        updated_normals(mesh)
    return {"vertices": ids, "distances": distances.tolist(), "reference_faces": owners[which].tolist(),
            "outside_distance_vertices": beyond.tolist(), "max_distance": float(distances.max())}


def transfer_uv(mesh, reference, p):
    import trimesh

    faces = checked_ids(p["faces"], len(mesh.faces), "源面")
    candidate_ids = checked_ids(p["reference_faces"], len(reference.faces), "参照面")
    indices, owners = triangles(reference, candidate_ids)
    reference_uv = {}
    for i in candidate_ids:
        face = reference.faces[i]
        if None in face.uv:
            raise ValueError(f"参照面 {i} 缺少面角 UV")
        reference_uv[i] = dict(zip(face.points, face.uv))
    target = trimesh.Trimesh(vertices=reference.points, faces=indices, process=False)
    query, corners = [], []
    for i in faces:
        # Probe just inside each face to keep ties on a UV seam on that face's side.
        points = mesh.points[list(mesh.faces[i].points)]
        corners.extend(points)
        query.extend(points + 1e-7 * (points.mean(axis=0) - points))
    _, _, which = trimesh.proximity.closest_point(target, np.asarray(query))
    triangles_at_corners = target.triangles[which]
    corners = np.asarray(corners)
    closest = trimesh.triangles.closest_point(triangles_at_corners, corners)
    distances = np.linalg.norm(closest - corners, axis=1)
    maximum = float(distances.max())
    if maximum > p["max_distance"]:
        raise ValueError(f"UV 传递超出最大距离（{maximum:.6g}），请调整参照区域")
    weights = trimesh.triangles.points_to_barycentric(triangles_at_corners, closest)
    uv_corners = np.asarray([[reference.uv[reference_uv[owners[k]][i]] for i in indices[k]] for k in which])
    uv = np.einsum("ij,ijk->ik", weights, uv_corners).tolist()
    next_index = len(mesh.uv)
    for i in faces:
        face = mesh.faces[i]
        stop = next_index + len(face.points)
        face.uv = tuple(range(next_index, stop))
        next_index = stop
    mesh.uv.extend(uv)
    return {"faces": faces, "max_distance": maximum, "reference_faces": np.unique(owners[which]).tolist()}


def relax(mesh, p):
    selected = checked_ids(p["vertices"], len(mesh.points), "松弛区域")
    all_edges = edges(mesh)
    boundary = {point for edge in _boundary(all_edges) for point in edge}
    adjacency = defaultdict(list)
    for a, b in all_edges:
        adjacency[a].append(b)
        adjacency[b].append(a)
    selected = [i for i in selected if adjacency[i] and (not p["preserve_boundary"] or i not in boundary)]
    if not selected:
        raise ValueError("所选区域的点均在锁定边界或未被面使用")
    original = mesh.points
    points = original.copy()
    limit = p["max_displacement"]
    for _ in range(p["iterations"]):
        means = np.asarray([points[adjacency[i]].mean(axis=0) for i in selected])
        movement = points[selected] + p["weight"] * (means - points[selected]) - original[selected]
        magnitude = np.linalg.norm(movement, axis=1)
        over = magnitude > limit
        movement[over] *= (limit / magnitude[over])[:, None]
        points[selected] = original[selected] + movement
    affected = set(selected)
    for i, face in enumerate(mesh.faces):
        if affected.intersection(face.points):
            ids = list(face.points)
            if np.dot(normal(points[ids]), normal(original[ids])) <= 0:
                raise ValueError(f"松弛导致面 {i} 退化或反转，请缩小范围或位移")
    report = {"max_displacement": float(np.linalg.norm(points - original, axis=1).max()), "vertices": selected}
    if p["check_intersections"]:
        faces, owners = triangles(mesh)
        before = intersections(original, faces, owners)
        after = intersections(points, faces, owners)
        if set(after) - set(before):
            raise ValueError("局部松弛新增相交面，请缩小调整范围或降低位移")
        report.update(intersections_before=before, intersections_after=after)
    mesh.points = points
    updated_normals(mesh)
    return report


def orient(mesh, p):
    seeds = set(checked_ids(p["flip_seed_faces"], len(mesh.faces), "种子面", 0))
    adjacent = defaultdict(list)
    for uses in edges(mesh).values():
        if len(uses) > 2:
            raise ValueError("统一绕序前需修复非流形边")
        if len(uses) == 2:
            (i, a, b), (j, c, d) = uses
            same = (a, b) == (c, d)
            adjacent[i].append((j, same))
            adjacent[j].append((i, same))
    flip = {}
    for start in range(len(mesh.faces)):
        if start in flip:
            continue
        flip[start], stack, group = False, [start], []
        while stack:
            i = stack.pop()
            group.append(i)
            for j, same in adjacent[i]:
                choice = flip[i] ^ same
                if j not in flip:
                    flip[j] = choice
                    stack.append(j)
                elif flip[j] != choice:
                    raise ValueError("面绕序存在冲突，无法对网格定向")
        named = seeds.intersection(group)
        if len(named) > 1:
            raise ValueError("每个连通域最多允许指定一个种子面")
        invert = not flip[next(iter(named))] if named else False  # The specified face must reverse relative to its input.
        for i in group:
            if flip[i] ^ invert:
                mesh.faces[i] = mesh.faces[i].reversed()
    if mesh.normals and any(flip.values()):
        # Rebuild from winding. A normal shared by flipped and unflipped corners cannot represent both sides.
        mesh.normals = []
        for face in mesh.faces:
            face.normals = (None,) * len(face.points)
    elif seeds:
        updated_normals(mesh)


def fold(mesh, p):
    ids = checked_ids(p["vertices"], len(mesh.points), "自由边", 3 if p["closed"] else 2)
    edge_map = edges(mesh)
    ids = _path(ids, _boundary(edge_map), p["closed"])
    vertices = mesh.points
    start = vertices[ids]
    tangents = np.roll(start, -1, axis=0) - np.roll(start, 1, axis=0)
    if not p["closed"]:
        tangents[[0, -1]] = [start[1] - start[0], start[-1] - start[-2]]
    tangents = unit(tangents)
    count = len(ids)
    segments = list(zip(ids, ids[1:] + ids[:1] if p["closed"] else ids[1:]))
    face_ids = [edge_map[tuple(sorted(edge))][0][0] for edge in segments]
    face_normals = [unit(normal(vertices[list(mesh.faces[i].points)])) for i in face_ids]
    normals = np.zeros((count, 3))
    for j, n in enumerate(face_normals):
        normals[j] += n
        normals[(j + 1) % count] += n
    normals = unit(normals - np.sum(normals * tangents, axis=1)[:, None] * tangents)
    inward = unit(np.cross(normals, tangents))
    radius = p["gap"] / 2
    radians = np.linspace(0, np.pi, p["turn_rows"] + 1)[1:]
    rows = [start - (radius * np.sin(theta)) * inward - (radius * (1 - np.cos(theta))) * normals for theta in radians]
    rows.extend(start + parameter * inward - p["gap"] * normals
                for parameter in np.linspace(0, p["width"], p["return_rows"] + 1)[1:])
    mesh.points = np.vstack((vertices, *rows))
    previous = ids
    first_face = len(mesh.faces)
    row_ids = [ids]
    for row in range(len(rows)):
        ring = list(range(len(vertices) + row * count, len(vertices) + (row + 1) * count))
        for j, owner in enumerate(face_ids):
            k = (j + 1) % count
            mesh.faces.append(new_face((previous[k], previous[j], ring[j], ring[k]), mesh.faces[owner].labels))
        previous = ring
        row_ids.append(ring)
    return {"first_added_face": first_face, "added_faces": len(mesh.faces) - first_face, "rows": row_ids,
            "new_uv_required": True}


def separate(mesh, p):
    if not p["offsets"]:
        raise ValueError("请指定至少一个点的位移")
    adjacency = defaultdict(set)
    for a, b in edges(mesh):
        adjacency[a].add(b)
        adjacency[b].add(a)
    rings = p["falloff_rings"]
    offsets = {}
    for key, value in p["offsets"].items():
        if not isinstance(key, str) or not key.isascii() or not key.isdecimal() or str(int(key)) != key:
            raise ValueError("位移参数的键须为 0-based 点 ID")
        index, = checked_ids([int(key)], len(mesh.points), "位移种子")
        offsets[index] = vector(value, "位移")
    delta = np.zeros_like(mesh.points)
    weights = np.zeros(len(mesh.points))
    strength = np.zeros(len(mesh.points))
    for seed, displacement in offsets.items():
        queue, visited = deque([(seed, 0)]), {seed}
        while queue:
            i, distance = queue.popleft()
            t = 1 - distance / (rings + 1)
            w = t * t * (3 - 2 * t)
            delta[i] += displacement * w
            weights[i] += w
            strength[i] = max(strength[i], w)
            if distance < rings:
                neighbors = adjacency[i] - visited
                queue.extend((j, distance + 1) for j in neighbors)
                visited.update(neighbors)
    selected = weights > 0
    delta[selected] *= (strength[selected] / weights[selected])[:, None]
    for i, displacement in offsets.items():
        delta[i] = displacement
    mesh.points += delta
    updated_normals(mesh)


def compare_topology(a, b):
    report = {
        "point_count_equal": len(a.points) == len(b.points),
        "face_count_equal": len(a.faces) == len(b.faces),
        "face_indices_equal": [f.points for f in a.faces] == [f.points for f in b.faces],
        "uv_values_equal": a.uv == b.uv,
        "uv_corner_indices_equal": [f.uv for f in a.faces] == [f.uv for f in b.faces],
        "face_labels_equal": [f.labels for f in a.faces] == [f.labels for f in b.faces],
        "material_libraries_equal": a.libraries == b.libraries,
        "other_obj_attributes_equal": _other_obj_attributes(a) == _other_obj_attributes(b),
    }
    report["topology_equal"] = all(report[key] for key in ("point_count_equal", "face_count_equal", "face_indices_equal"))
    report["passed"] = all(report.values())
    return report


def _other_obj_attributes(mesh):
    records = []
    for line in mesh.source_lines or []:
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        if fields[0] == "v":
            records.append(("v", *fields[4:]))
        elif fields[0] == "vt":
            records.append(("vt", *map(float, fields[1:])))
        elif fields[0] not in {"f", "vn", "g", "o", "usemtl", "s", "mtllib"}:
            records.append(tuple(fields))
    return records


def inspect_uv(mesh, p):
    from shapely import Polygon, STRtree

    tolerance = p["area_tolerance"]
    missing, invalid, degenerate, out_of_bounds, invalid_geometry = [], [], [], [], []
    polygons, ids, signed, charts = [], [], defaultdict(set), defaultdict(set)
    uv_edges = defaultdict(list)
    uv_by_point = {}
    for i, face in enumerate(mesh.faces):
        if None in face.uv:
            missing.append(i)
            continue
        coords = np.asarray([mesh.uv[j] for j in face.uv])
        if coords.min() < -1e-9 or coords.max() > 1 + 1e-9:
            out_of_bounds.append(i)
        polygon = Polygon(coords)
        if polygon.area <= tolerance:
            degenerate.append(i)
        if not polygon.is_valid:
            invalid.append(i)
        if len(set(face.points)) != len(face.points):
            invalid_geometry.append(i)
            continue
        if not polygon.is_valid or polygon.area <= tolerance:
            continue
        corners = list(zip(face.points, map(tuple, coords)))
        uv_by_point[i] = dict(corners)
        for a, b in zip(corners, corners[1:] + corners[:1]):
            uv_edges[tuple(sorted((a, b)))].append(i)
    for neighbors in uv_edges.values():
        for i in neighbors:
            charts[i].update(set(neighbors) - {i})

    geometry, owners = triangles(mesh, uv_by_point, strict=False)
    invalid_geometry = sorted(set(invalid_geometry) | (set(uv_by_point) - set(owners.tolist())))
    for triangle, raw_id in zip(geometry, owners):
        i = int(raw_id)
        polygon = Polygon([uv_by_point[i][point] for point in triangle])
        if polygon.area <= tolerance:
            degenerate.append(i)
            continue
        polygons.append(polygon)
        ids.append(i)
        signed[i].add(polygon.exterior.is_ccw)
    islands = list(_components(uv_by_point, charts))
    mixed = [min(group) for group in islands if len(set().union(*(signed[i] for i in group))) > 1]
    mirrored = [min(group) for group in islands if set().union(*(signed[i] for i in group)) == {False}]
    overlap = set()
    if polygons:
        tree = STRtree(polygons)
        for i, polygon in enumerate(polygons):
            for j in tree.query(polygon, predicate="intersects"):
                if j > i and polygon.intersection(polygons[j]).area > tolerance:
                    overlap.add(tuple(sorted((ids[i], ids[j]))))
    return {"missing_uv_faces": missing, "invalid_uv_faces": invalid, "degenerate_uv_faces": sorted(set(degenerate)),
            "invalid_geometry_faces": invalid_geometry,
            "outside_unit_tile_faces": out_of_bounds, "island_count": len(islands), "mixed_winding_islands": mixed,
            "clockwise_islands": mirrored, "overlapping_faces": sorted(overlap),
            "passed": not any((missing, invalid, degenerate, invalid_geometry, out_of_bounds, mixed, overlap))}
