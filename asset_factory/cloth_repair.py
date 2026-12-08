"""Boundary matching and bounded geometry repair for garment stages."""
from bisect import bisect_left
from collections import defaultdict
from copy import deepcopy
from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from .cloth_mesh import edges, triangles, updated_normals
from .cloth_ops import _boundary, _components, intersections


def _match_boundaries(mesh, left, right, tolerance):
    a, a_edges, a_tree = left
    b, b_edges, b_tree = right
    distances, nearest_b = b_tree.query(mesh.points[a])
    _, nearest_a = a_tree.query(mesh.points[b])
    matches = (nearest_a[nearest_b] == np.arange(len(a))) & (distances <= tolerance)
    mapped = {int(a[i]): int(b[nearest_b[i]]) for i in np.flatnonzero(matches)}
    matched_edges = [edge for edge in a_edges if all(vertex in mapped for vertex in edge)
                     and tuple(sorted(mapped[vertex] for vertex in edge)) in b_edges]
    graph = defaultdict(set)
    for i, j in matched_edges:
        graph[i].add(j)
        graph[j].add(i)
    pairs = [[vertex, mapped[vertex]] for vertex in sorted(graph)]
    paths = _components(sorted(graph), graph)
    return pairs, {"matched_vertices": len(pairs), "matching_boundary_edges": len(matched_edges),
                   "continuous_runs": sorted(map(len, paths), reverse=True),
                   "length": sum(float(np.linalg.norm(mesh.points[i] - mesh.points[j])) for i, j in matched_edges),
                   "max_distance": max((float(np.linalg.norm(mesh.points[i] - mesh.points[j])) for i, j in pairs), default=0.)}


def _boundary_sample(mesh, boundary):
    vertices = np.asarray(sorted({point for edge in boundary for point in edge}))
    return vertices, boundary, cKDTree(mesh.points[vertices])


def seam_candidates(mesh, components, tolerance):
    boundary = _boundary(edges(mesh))
    adjacency = defaultdict(set)
    for face in mesh.faces:
        first = face.points[0]
        for vertex in face.points[1:]:
            adjacency[first].add(vertex)
            adjacency[vertex].add(first)
    owner = {vertex: index for index, group in enumerate(_components(adjacency, adjacency)) for vertex in group}
    buckets = defaultdict(set)
    for edge in boundary:
        buckets[owner[edge[0]]].add(edge)
    samples = {entry["seed_face"]: _boundary_sample(mesh, edges_for_panel) for entry in components
               if (edges_for_panel := buckets[owner[mesh.faces[entry["seed_face"]].points[0]]])}
    candidates = []
    for a, b in combinations(samples, 2):
        pairs, report = _match_boundaries(mesh, samples[a], samples[b], tolerance)
        if len(pairs) >= 4:
            centers = mesh.points[np.asarray(pairs)[:, 0]]
            candidates.append({"source_seeds": [a, b], **report,
                               "center": centers.mean(axis=0).round(3).tolist(),
                               "bounds": [centers.min(axis=0).round(3).tolist(), centers.max(axis=0).round(3).tolist()]})
    return sorted(candidates, key=lambda item: -item["length"])[:48]


def match_seams(mesh, selection, parameters):
    source_faces = selection.get("source_face_ids")
    if (not isinstance(source_faces, list) or len(source_faces) != len(mesh.faces)
            or any(type(value) is not int or value < 0 for value in source_faces)
            or any(a >= b for a, b in zip(source_faces, source_faces[1:]))):
        raise ValueError("缝线匹配需要与当前网格对应的选片面映射")
    pairs = parameters["component_pairs"]
    if not pairs and parameters.get("allow_empty"):
        return {"pairs": [], "report": {"passed": True, "seams": [], "pair_count": 0}}
    if not pairs or any(
        not isinstance(pair, list) or len(pair) != 2 or pair[0] == pair[1]
        or any(type(seed) is not int or seed < 0 for seed in pair)
        for pair in pairs
    ):
        raise ValueError("请指定允许连接的源种子面对")
    mesh_edges = edges(mesh)
    neighbors = defaultdict(set)
    for a, b in mesh_edges:
        neighbors[a].add(b)
        neighbors[b].add(a)
    components = {}
    for index, points in enumerate(_components(neighbors, neighbors)):
        components.update(dict.fromkeys(points, index))
    boundaries = defaultdict(set)
    for edge in _boundary(mesh_edges):
        boundaries[components[edge[0]]].add(edge)

    def component(seed):
        index = bisect_left(source_faces, seed)
        if index >= len(source_faces) or source_faces[index] != seed:
            raise ValueError(f"源种子面 {seed} 不在当前选片结果中，请核对采用的层")
        return components[mesh.faces[index].points[0]]

    output, report = [], []
    for left_seed, right_seed in pairs:
        left, right = component(left_seed), component(right_seed)
        a_edges, b_edges = boundaries[left], boundaries[right]
        if left == right or not a_edges or not b_edges:
            raise ValueError(f"源种子面 {left_seed} / {right_seed} 需要属于两个不同的开放版片")
        matched, evidence = _match_boundaries(mesh, _boundary_sample(mesh, a_edges), _boundary_sample(mesh, b_edges),
                                              parameters["tolerance"])
        if len(matched) < parameters["minimum_pairs"]:
            raise ValueError(f"源种子面 {left_seed} / {right_seed} 的连续匹配点不足，需复核边界")
        output.extend(matched)
        report.append({"source_seeds": [left_seed, right_seed], **evidence})
    unique = list({tuple(sorted(pair)): pair for pair in output}.values())
    return {"pairs": unique, "report": {"passed": True, "seams": report, "pair_count": len(unique),
            "distance_limit": parameters["tolerance"], "minimum_pairs": parameters["minimum_pairs"],
            "method": "mutual-nearest boundary vertices, retained only on matching consecutive free edges"}}


def preflight_seams(mesh, p):
    from .cloth_ops import _boundary_loops, extract, sew

    results, errors, source_pairs = {}, {}, set()
    for role in ("sim", "visual"):
        candidate = deepcopy(mesh)
        try:
            selection = extract(candidate, {"faces": [], "component_seeds": p[role + "_components"],
                                             "keep_all_if_empty": False})
            matched = match_seams(candidate, selection, {"component_pairs": p[role + "_seams"],
                                                        "tolerance": p["tolerance"], "minimum_pairs": 4,
                                                        "allow_empty": True})
            if matched["pairs"]:
                source_ids = selection["source_point_ids"]
                source_pairs.update(tuple(sorted((source_ids[a], source_ids[b]))) for a, b in matched["pairs"])
                sew(candidate, {"pairs": matched["pairs"], "tolerance": p["tolerance"],
                                "bridge_chains": [], "fill_loops": [], "skip_if_empty": False})
            used = edges(candidate)
            neighbors = defaultdict(set)
            for a, b in used:
                neighbors[a].add(b)
                neighbors[b].add(a)
            component_count = sum(1 for _ in _components(neighbors, neighbors))
            loops, branched = _boundary_loops(_boundary(used))
            expected = 1 if role == "sim" else p["visual_parts"]
            openings = p[role + "_openings"]
            if branched:
                raise ValueError(f"试缝产生 {len(branched)} 组分叉边界，请复核共享边和接缝端点")
            if component_count != expected or len(loops) != openings:
                raise ValueError(f"试缝实测连通块 {component_count}、边界环 {len(loops)}；规划为 {expected}、{openings}")
            results[role] = {"components": component_count, "boundary_loops": len(loops),
                             "seam_pairs": len(matched["pairs"])}
        except ValueError as error:
            errors[role] = str(error)
    return {"passed": not errors, "branches": results, "stage_errors": errors,
            "source_pairs": [list(pair) for pair in sorted(source_pairs)]}


def repair_contacts(mesh, parameters):
    faces, owners = triangles(mesh)
    source = mesh.points
    points = source.copy()
    original_vectors = _area_vectors(source, faces)
    min_alignment = .12 * np.einsum("ij,ij->i", original_vectors, original_vectors)
    directed = np.asarray(list(edges(mesh)))
    row, col = np.concatenate((directed, directed[:, ::-1])).T
    adjacency = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(points), len(points))).tocsr()
    degree = np.maximum(np.asarray(adjacency.sum(axis=1)), 1)
    collided = intersections(points, faces, owners)
    history = [len(collided)]
    for _ in range(parameters["iterations"]):
        if not collided:
            break
        mask = np.zeros(len(points))
        mask[np.unique(faces[np.isin(owners, collided)])] = 1
        for _ in range(4):
            mask = np.maximum(mask, .86 * (adjacency @ mask) / degree[:, 0])
        averaged = (adjacency @ points) / degree
        smooth = averaged - points
        vertex_normals = np.zeros_like(points)
        normals = _area_vectors(points, faces)
        for corner in faces.T:
            np.add.at(vertex_normals, corner, normals)
        vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1)[:, None], 1e-12)
        proposals = (smooth * .48, smooth * .86, vertex_normals * .04,
                     vertex_normals * -.04, vertex_normals * .10, vertex_normals * -.10,
                     (.4 * smooth + .6 * ((adjacency @ averaged) / degree - points)) * .45)
        best_points, best_issues = points, collided
        for displacement in proposals:
            candidate = points + mask[:, None] * displacement
            delta = candidate - source
            distance = np.linalg.norm(delta, axis=1)
            capped = distance > parameters["max_displacement"]
            candidate[capped] = source[capped] + delta[capped] * (
                parameters["max_displacement"] / distance[capped, None]
            )
            flipped = np.einsum("ij,ij->i", _area_vectors(candidate, faces), original_vectors) < min_alignment
            if flipped.any():
                fixed = np.unique(faces[flipped])
                candidate[fixed] = points[fixed]
                alignment = np.einsum("ij,ij->i", _area_vectors(candidate, faces), original_vectors)
                if (alignment < min_alignment).any():
                    continue
            issues = intersections(candidate, faces, owners)
            if len(issues) < len(best_issues):
                best_points, best_issues = candidate, issues
            if not best_issues:
                break
        if len(best_issues) >= len(collided):
            break
        points, collided = best_points, best_issues
        history.append(len(collided))
    mesh.points = points
    if len(history) > 1:
        updated_normals(mesh)
    return {"history": history, "remaining_faces": collided,
            "max_displacement": float(np.linalg.norm(points - source, axis=1).max()),
            "point_and_face_ids_preserved": True}


def _area_vectors(points, faces):
    a, b, c = (points[indices] for indices in faces.T)
    return np.cross(b - a, c - a)

CHART_PREFIX = "source_chart_"


def quad_remesh(source, p, *, source_grain=False, density=None, extended=False):
    if p["algorithm"] == "preserve_topology":
        return pair_quads(source, p["target_count"], p["preserve_feature_faces"])
    return pair_quads(source, p["target_count"], p["preserve_feature_faces"],
                      controls=p, source_grain=source_grain, density=density, extended=extended)


def pair_quads(source, target, preserve_feature_faces=0, *, controls=None, source_grain=False, density=None,
               extended=False):
    """Topology-preserving decimation then pair suitable triangles within source UV charts."""
    from .cloth_mesh import Mesh, new_face
    from .cloth_ops import checked_pairs, vector

    source_triangles, owners = triangles(source)
    labels = _source_labels(source)
    keep_edges = set()
    grain = None
    if controls is not None:
        keep_edges = {tuple(sorted(pair)) for pair in checked_pairs(
            controls["feature_edges"], len(source.points), "特征边")}
        if keep_edges - edges(source).keys():
            raise ValueError("特征边列表含不存在的边")
        if controls["grain"]:
            grain = vector(controls["grain"], "材料方向")
            length = np.linalg.norm(grain)
            if length == 0:
                raise ValueError("材料方向不能为零")
            grain /= length
    if source_grain:
        from .cloth_regions import regions
        labels = [(face.labels[0], f"{CHART_PREFIX}{chart}", *face.labels[2:])
                  for face, chart in zip(source.faces, regions(source))]
        if grain is None and controls["guide_weight"]:
            grain = _material_directions(source)
    source_centers = source.points[source_triangles].mean(axis=1)
    source_normals = _area_vectors(source.points, source_triangles)
    source_normals /= np.maximum(np.linalg.norm(source_normals, axis=1)[:, None], 1e-12)
    isotropic = density is not None and not keep_edges and len(source_triangles) > target * 2
    if keep_edges:
        points, faces = source.points, source_triangles
    elif isotropic:
        points, faces = _isotropic_triangles(source.points, source_triangles, target, density, controls)
    else:
        points, faces = _reduce_components(source.points, source_triangles, round(target * 7 / 3),
                                           preserve_feature_faces, controls)
    centers = points[faces].mean(axis=1)
    normals = _area_vectors(points, faces)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:, None], 1e-12)
    count = min(8, len(source_triangles))
    distances, nearest = cKDTree(source_centers).query(centers, k=count)
    if count == 1:
        distances, nearest = distances[:, None], nearest[:, None]
    align = np.einsum("ij,ikj->ik", normals, source_normals[nearest])
    similarity = distances * (1 + .35 * (1 - np.clip(align, -1, 1)))
    source_face_ids = owners[nearest[np.arange(len(faces)), similarity.argmin(axis=1)]]
    face_labels = [labels[i] for i in source_face_ids]
    neighbors = defaultdict(list)
    for index, face in enumerate(faces):
        a, b, c = map(int, face)
        for start, end, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            neighbors[tuple(sorted((start, end)))].append((index, start, end, opposite))
    candidates, strict_candidates = [], []
    min_bend, max_ratio, max_corner_cos = (.75, 4.5, .966) if extended else (.93, 3.5, .93)
    for edge, pair in neighbors.items():
        if len(pair) != 2 or edge in keep_edges:
            continue
        (i, a, b, c), (j, d, e, fourth) = pair
        if a != e or b != d or c == fourth or face_labels[i] != face_labels[j]:
            continue
        bend = float(np.dot(normals[i], normals[j]))
        if bend < min_bend:
            continue
        polygon = (a, fourth, b, c)
        corners = points[list(polygon)]
        side_vectors = np.roll(corners, -1, axis=0) - corners
        sides = np.linalg.norm(side_vectors, axis=1)
        if sides.min() <= 1e-7:
            continue
        ratio = sides.max() / sides.min()
        if ratio > max_ratio:
            continue
        previous = np.roll(side_vectors, 1, axis=0)
        corners_cos = np.einsum("ij,ij->i", side_vectors, -previous) / (sides * np.roll(sides, 1))
        corner_cos = np.abs(corners_cos).max()
        if corner_cos > max_corner_cos or (np.cross(previous, side_vectors) @ normals[i] <= 0).any():
            continue
        score = 2 * np.mean(np.abs(corners_cos)) + .5 * (sides.max() / sides.min() - 1) + (1 - bend)
        if controls is not None:
            score += controls["curvature_weight"] * (1 - bend)
            if grain is not None:
                direction = grain if grain.ndim == 1 else grain[source_face_ids[i]]
                projected = direction - normals[i] * np.dot(direction, normals[i])
                if np.linalg.norm(projected) > 1e-8:
                    alignment = np.abs(side_vectors @ projected) / (sides * np.linalg.norm(projected))
                    score += controls["guide_weight"] * (1 - alignment.max())
        candidate = float(score), i, j, polygon
        candidates.append(candidate)
        if source_grain and bend >= .93 and ratio <= 3.5 and corner_cos <= .93:
            strict_candidates.append(candidate)
    if source_grain:
        candidates = _preserve_rim_pairs(candidates, strict_candidates, face_labels, points, faces, neighbors)
    paired, polygons = _match_quads(candidates, face_labels, improve=controls is not None,
                                   global_coverage=source_grain)
    quads = len(polygons)
    polygons.extend(new_face(tuple(face), face_labels[i]) for i, face in enumerate(faces) if i not in paired)
    result = Mesh(points, polygons, [], [], source.libraries)
    report = {"quads": quads, "triangles": len(polygons) - quads,
              "source_uv_charts": len({label[1] for label in labels if label[1].startswith(CHART_PREFIX)})}
    if controls is not None:
        report.update(algorithm=("isotropic remeshing and chart-aware triangle pairing" if isotropic
                                 else "quadric decimation and chart-aware triangle pairing"),
                      target_count=target, feature_edges_preserved=len(keep_edges),
                      pairing="global" if source_grain else "local", extended_pairing=extended)
    return result, report


def _preserve_rim_pairs(candidates, strict_candidates, labels, points, faces, neighbors):
    """Keep the previous face flow at openings where hems and cuffs are built."""
    from .cloth_ops import _boundary_loops

    boundary = {edge: uses[0][0] for edge, uses in neighbors.items() if len(uses) == 1}
    if not boundary:
        return candidates
    adjacency = defaultdict(set)
    for uses in neighbors.values():
        if len(uses) == 2:
            a, b = (use[0] for use in uses)
            adjacency[a].add(b)
            adjacency[b].add(a)
    # Include adjacent faces so the inward frame at a rim does not change when
    # the interior is repartnered. The reference pairing uses the strict limits.
    rim = set(boundary.values())
    protected = set(rim)
    for _ in range(2):
        rim = {j for i in rim for j in adjacency[i]} - protected
        protected.update(rim)
    # A nearby facing can be several mesh rings away, especially at layered cuffs.
    # Use the local rim spacing to preserve those pairs before High subdivision.
    centers = points[faces].mean(axis=1)
    loops, _ = _boundary_loops({edge: edge for edge in boundary})
    for loop in loops:
        rim_points = points[loop]
        spacing = np.median(np.linalg.norm(np.roll(rim_points, -1, axis=0) - rim_points, axis=1))
        distances, _ = cKDTree(rim_points).query(centers)
        protected.update(np.flatnonzero(distances <= 2 * spacing).tolist())
    reference, _ = _match_quads(strict_candidates, labels, improve=True)
    protected.update(reference[i] for i in tuple(protected) if i in reference)
    return [(score, i, j, polygon) for score, i, j, polygon in candidates
            if (i not in protected and j not in protected) or reference.get(i) == j]


def _coverage_order(ordered, face_count):
    """Prioritize a sparse weighted matching, resolving fractional groups locally."""
    import networkx as nx
    from scipy.optimize import linprog

    left, right = np.asarray([(i, j) for _, i, j, _ in ordered]).T
    count = len(ordered)
    indices = np.arange(count)
    incidence = coo_matrix((np.ones(2 * count), (np.r_[left, right], np.tile(indices, 2))),
                           shape=(face_count, count)).tocsc()
    scores = np.asarray([score for score, *_ in ordered])
    solution = linprog(-1 + .015 * np.minimum(scores, 12), A_ub=incidence, b_ub=np.ones(face_count),
                       bounds=(0, 1), method="highs")
    if not solution.success:
        return ordered

    # The fractional part generally consists of small odd cycles. Resolve these
    # independently, keeping the integer pairs from the full-surface solution.
    fixed = {i for i, value in enumerate(solution.x) if value >= 1 - 1e-7}
    fractional = nx.Graph()
    for k, value in enumerate(solution.x):
        if 1e-7 < value < 1 - 1e-7:
            _, i, j, _ = ordered[k]
            fractional.add_edge(i, j, weight=-scores[k], index=k)
    for component in nx.connected_components(fractional):
        graph = fractional.subgraph(component)
        for i, j in nx.max_weight_matching(graph, maxcardinality=True):
            fixed.add(graph[i][j]["index"])
    return [candidate for i, candidate in enumerate(ordered) if i in fixed] + [
        candidate for i, candidate in enumerate(ordered) if i not in fixed
    ]


def _match_quads(candidates, labels, *, improve, global_coverage=False):
    from .cloth_mesh import new_face

    ordered = sorted(candidates)
    matched, polygons = {}, {}
    initial = _coverage_order(ordered, len(labels)) if global_coverage and ordered else ordered
    for _, i, j, polygon in initial:
        if i not in matched and j not in matched:
            matched[i], matched[j] = j, i
            polygons[min(i, j)] = new_face(polygon, labels[i])
    if improve:
        adjacency = defaultdict(list)
        for score, i, j, polygon in ordered:
            adjacency[i].append((score, j, polygon))
            adjacency[j].append((score, i, polygon))
        for a, neighbors in adjacency.items():
            if a in matched:
                continue
            options = []
            for score, b, left in neighbors:
                if b not in matched:
                    continue
                c = matched[b]
                choice = next(((cost, d, right) for cost, d, right in adjacency[c]
                               if d != a and d not in matched), None)
                if choice:
                    cost, d, right = choice
                    options.append((score + cost, b, c, d, left, right))
            if options:
                _, b, c, d, left, right = min(options)
                del polygons[min(b, c)]
                matched[a], matched[b], matched[c], matched[d] = b, a, d, c
                polygons[min(a, b)] = new_face(left, labels[a])
                polygons[min(c, d)] = new_face(right, labels[c])
    return matched, list(polygons.values())


def _isotropic_triangles(points, faces, target, density, controls):
    import pymeshlab as ml

    area = np.linalg.norm(_area_vectors(points, faces), axis=1).sum() / 2
    if area <= 0:
        raise ValueError("四边面布线需要有效的源表面")
    diagonal = np.linalg.norm(np.ptp(points, axis=0))
    length = density * np.sqrt(area / (np.sqrt(3) / 4 * target * 1.9))
    lab = ml.MeshSet()
    lab.add_mesh(ml.Mesh(points, faces.astype(np.int32)))
    try:
        lab.meshing_isotropic_explicit_remeshing(
            iterations=4, adaptive=controls["adaptive"], targetlen=ml.PureValue(length), featuredeg=35.,
            checksurfdist=True, maxsurfdist=ml.PureValue(diagonal * .004), smoothflag=True, reprojectflag=True,
        )
    except ml.PyMeshLabException as exc:
        raise ValueError(f"PyMeshLab 四边面基底重网格失败：{exc}") from exc
    mesh = lab.current_mesh()
    return mesh.vertex_matrix(), mesh.face_matrix()


def _material_directions(source):
    directions = np.zeros((len(source.faces), 3))
    for i, face in enumerate(source.faces):
        if None in face.uv:
            continue
        uv = np.asarray([source.uv[j] for j in face.uv])
        matrix = uv[1:] - uv[0]
        if np.linalg.matrix_rank(matrix) == 2:
            xyz = source.points[list(face.points)]
            directions[i] = np.linalg.lstsq(matrix, xyz[1:] - xyz[0], rcond=None)[0][1]
    return directions


def _reduce_components(source_points, source_triangles, target, preserve_limit, controls=None):
    import pymeshlab as ml
    from scipy.sparse.csgraph import connected_components

    def decimate(points, faces, count):
        if count >= len(faces):
            return points, faces
        lab = ml.MeshSet()
        lab.add_mesh(ml.Mesh(points, faces.astype(np.int32)))
        boundary = controls is None or controls["feature_boundaries"]
        weight = 2. if controls is None else max(1e-6, controls["boundary_weight"])
        adaptive = controls is not None and controls["adaptive"]
        lab.meshing_decimation_quadric_edge_collapse(
            targetfacenum=max(4, count), targetperc=0., preserveboundary=boundary, boundaryweight=weight,
            preservetopology=True, preservenormal=True, qualitythr=.1 if adaptive else .2,
            planarquadric=False, autoclean=True,
        )
        mesh = lab.current_mesh()
        return mesh.vertex_matrix(), mesh.face_matrix()

    if not preserve_limit:
        return decimate(source_points, source_triangles, target)
    row = source_triangles.ravel()
    col = np.roll(source_triangles, -1, axis=1).ravel()
    adjacency = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(source_points), len(source_points))).tocsr()
    _, components = connected_components(adjacency, directed=False)
    membership = components[source_triangles[:, 0]]
    groups = [source_triangles[membership == part] for part in np.unique(membership)]
    detailed = sum(len(group) for group in groups if len(group) <= preserve_limit)
    denominator = max(1, len(source_triangles) - detailed)
    points, faces, offset = [], [], 0
    for group in groups:
        used, local = np.unique(group, return_inverse=True)
        count = len(group) if len(group) <= preserve_limit else round((target - detailed) * len(group) / denominator)
        positions, topology = decimate(source_points[used], local.reshape(-1, 3), count)
        points.append(positions)
        faces.append(topology + offset)
        offset += len(positions)
    return np.vstack(points), np.vstack(faces)


def _source_labels(mesh):
    from scipy.sparse.csgraph import connected_components

    if not any(index is not None for face in mesh.faces for index in face.uv):
        return [face.labels for face in mesh.faces]
    uv = np.asarray(mesh.uv)
    connections = []
    for shared, uses in edges(mesh).items():
        if len(uses) != 2:
            continue
        i, j = (use[0] for use in uses)
        a, b = mesh.faces[i], mesh.faces[j]
        if a.labels[:3] != b.labels[:3]:
            continue
        corners = [(a.uv[a.points.index(point)], b.uv[b.points.index(point)]) for point in shared]
        if all(left == right or (left is not None and right is not None
                                and np.linalg.norm(uv[left] - uv[right]) <= 1e-7)
               for left, right in corners):
            connections.append((i, j))
    row, col = np.asarray(connections, dtype=int).reshape(-1, 2).T
    adjacency = coo_matrix((np.ones(len(row)), (row, col)), shape=(len(mesh.faces), len(mesh.faces))).tocsr()
    _, labels = connected_components(adjacency, directed=False)
    return [(face.labels[0], f"{CHART_PREFIX}{label}", *face.labels[2:])
            for label, face in zip(labels, mesh.faces)]


def chart_seams(mesh):
    result = []
    for edge, uses in edges(mesh).items():
        if len(uses) == 2:
            a, b = (mesh.faces[use[0]].labels[1] for use in uses)
            if a.startswith(CHART_PREFIX) and b.startswith(CHART_PREFIX) and a != b:
                result.append(list(edge))
    return result
