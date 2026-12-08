"""Material-region and opening evidence in the current mesh's native indexing."""

from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .cloth_mesh import edges, new_face, triangles, updated_normals
from .cloth_ops import _boundary, _boundary_loops, _components, _path, extract, orient


def regions(mesh):
    # A non-manifold sew can join different layers. Cross an edge only if both
    # face corners agree on material and UV, even when three faces use that edge.
    links = []
    owners = {}
    for index, face in enumerate(mesh.faces):
        corners = [(point, mesh.uv[uv] if uv is not None else ()) for point, uv in zip(face.points, face.uv)]
        for a, b in zip(corners, corners[1:] + corners[:1]):
            key = (face.labels[:3], *sorted((a, b)))
            if key in owners:
                links.append((owners[key], index))
            else:
                owners[key] = index
    row, col = np.asarray(links, int).reshape(-1, 2).T
    graph = coo_matrix((np.ones(len(links)), (row, col)), shape=(len(mesh.faces),) * 2)
    return connected_components(graph, directed=False)[1]


def region_inventory(mesh):
    labels = regions(mesh)
    tri, owners = triangles(mesh)
    points = mesh.points[tri]
    areas = 0.5 * np.linalg.norm(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]), axis=1)
    result = []
    for key in np.unique(labels):
        mask = labels[owners] == key
        xyz = points[mask].reshape(-1, 3)
        result.append(
            dict(
                id=int(key),
                area=round(float(areas[mask].sum()), 2),
                bounds=[xyz.min(0).round(2).tolist(), xyz.max(0).round(2).tolist()],
                material=mesh.faces[int(owners[mask][0])].labels[2],
            )
        )
    # Encode the two visible silhouettes as rows of panel IDs. Text-only
    # providers can inspect the same view without sending an image attachment.
    from PIL import Image, ImageDraw

    views = {}
    for sign in (1, -1):
        pix = Image.new("I", (40, 32), -1)
        draw = ImageDraw.Draw(pix)
        lo, hi = mesh.points.min(0), mesh.points.max(0)
        xy = (mesh.points[:, :2] - lo[:2]) / np.maximum(hi[:2] - lo[:2], 1e-7) * [39, 31]
        xy[:, 1] = 31 - xy[:, 1]
        for t in np.argsort(points[:, :, 2].mean(1) * sign):
            draw.polygon([tuple(x) for x in xy[tri[t]]], fill=int(labels[owners[t]]))
        views[str(sign)] = [" ".join("." if val < 0 else str(val) for val in row) for row in np.asarray(pix)]
    neighbors = defaultdict(lambda: defaultdict(int))
    for uses in edges(mesh).values():
        group = {int(labels[i]) for i, *_ in uses}
        for i in group:
            for j in group - {i}:
                neighbors[i][j] += 1
    for row in result:
        row["shared_edges_by_panel"] = dict(neighbors[row["id"]])
    return {"panel_candidates": result, "visible_panel_grid": views,
            "view_axes": {"1": "+Z", "-1": "-Z"}, "units": "cm", "up": "Y"}


def openings(mesh):
    loops, branched = _boundary_loops(_boundary(edges(mesh)))
    result = []
    for i, loop in enumerate(loops):
        xyz = mesh.points[loop]
        result.append(
            dict(
                id=i,
                points=len(loop),
                center=xyz.mean(0).round(3).tolist(),
                span=np.ptp(xyz, axis=0).round(3).tolist(),
                perimeter=round(float(np.linalg.norm(np.roll(xyz, -1, axis=0) - xyz, axis=1).sum()), 3),
            )
        )
    return loops, {"opening_candidates": result, "branched_boundaries": len(branched)}


def select_panels(mesh, ids):
    labels = regions(mesh)
    if not ids or any(type(i) is not int or i not in labels for i in ids):
        raise ValueError("请选择实测材料版片 ID")
    selected = np.flatnonzero(np.isin(labels, ids))
    extract(mesh, dict(faces=selected.tolist(), component_seeds=[]))
    # Resolve a three-panel seam consistently over its whole length. Two
    # triangles on the same side of a sewn edge compete for the same stitch.
    overlaps = set()
    priority = {key: rank for rank, key in enumerate(ids)}
    for edge, uses in edges(mesh).items():
        if len(uses) != 3:
            continue
        for direction in (edge, edge[::-1]):
            same = [f for f, a, b in uses if (a, b) == direction]
            if len(same) == 2 and labels[selected[same[0]]] != labels[selected[same[1]]]:
                overlaps.add(max(same, key=lambda f: priority[labels[selected[f]]]))
    if overlaps:
        kept = [i for i in range(len(mesh.faces)) if i not in overlaps]
        extract(mesh, dict(faces=kept, component_seeds=[]))
        selected = selected[kept]
    orient(mesh, {"flip_seed_faces": []})
    # A tiny isolated triangle fan touching the main fan at one point is not a sewn panel.
    used = edges(mesh)
    adjacency = defaultdict(lambda: defaultdict(set))
    incident = defaultdict(set)
    for edge, uses in used.items():
        faces = [entry[0] for entry in uses]
        for vertex in edge:
            incident[vertex].update(faces)
            if len(uses) == 2:
                a, b = faces
                adjacency[vertex][a].add(b)
                adjacency[vertex][b].add(a)
    tips = set()
    for v, members in incident.items():
        fans = sorted(_components(sorted(members), adjacency[v]), key=len)
        if len(fans) == 2 and len(fans[0]) == 1 and len(fans[1]) >= 5:
            f = fans[0][0]
            if len(mesh.faces[f].points) == 3 and all(
                len(used[tuple(sorted((v, k)))]) == 1 for k in mesh.faces[f].points if k != v
            ):
                tips.add(f)
    if tips:
        kept = [i for i in range(len(mesh.faces)) if i not in tips]
        extract(mesh, dict(faces=kept, component_seeds=[]))
        selected = selected[kept]
        used = edges(mesh)
    _, report = openings(mesh)
    if report["branched_boundaries"]:
        degree = defaultdict(int)
        for a, b in _boundary(used):
            degree[a] += 1
            degree[b] += 1
        junctions = {v for v, count in degree.items() if count != 2}
        panels = defaultdict(set)
        for edge, faces in used.items():
            for vertex in junctions.intersection(edge):
                panels[vertex].update(int(labels[selected[i]]) for i, *_ in faces)
        groups = sorted({tuple(sorted(ids)) for ids in panels.values()})
        report["boundary_junctions"] = [list(group) for group in groups[:16]]
    return {
        **report,
        "selected_panels": ids,
        "removed_point_contact_tips": len(tips),
        "overlap_seam_triangles": len(overlaps),
    }


def close_punctures(mesh, ids):
    loops, report = openings(mesh)
    if len(set(ids)) != len(ids) or any(type(i) is not int or not 0 <= i < len(loops) for i in ids):
        raise ValueError("补洞必须使用当前边界清单中的 ID")
    boundary = _boundary(edges(mesh))
    for index in ids:
        loop = _path(loops[index], boundary, True)
        # Use the triangulator's projected ear clipping to keep the cap inside its loop.
        mesh.faces.append(new_face(loop[::-1]))
        last = len(mesh.faces) - 1
        tris, _ = triangles(mesh, [last])
        mesh.faces.pop()
        mesh.faces.extend(new_face(tri.tolist()) for tri in tris)
    updated_normals(mesh)
    return {**openings(mesh)[1], "closed_punctures": [report["opening_candidates"][i] for i in ids]}


def shape_basis(mesh, punctures, seams, middle_pairs, source, sheet_front=None):
    from .cloth_repair import match_seams
    from .cloth_ops import sew

    report = close_punctures(mesh, punctures)
    if seams:
        pairs = match_seams(
            mesh,
            {"source_face_ids": list(range(len(mesh.faces)))},
            {"component_pairs": seams, "tolerance": 0.08, "minimum_pairs": 4},
        )["pairs"]
        sew(mesh, {"pairs": pairs, "bridge_chains": [], "fill_loops": [], "tolerance": 0.08})
    if middle_pairs:
        import trimesh

        labels = regions(source)
        for pair in middle_pairs:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or pair[0] == pair[1]
                or any(i not in labels for i in pair)
            ):
                raise ValueError("中面需要两个已识别的不同材料版片")
            outer, inner = pair
            tri, owners = triangles(source)
            shell = trimesh.Trimesh(source.points, tri[labels[owners] == inner], process=False)
            from scipy.spatial import cKDTree

            id_map = cKDTree(mesh.points)
            points = np.unique(tri[labels[owners] == outer])
            dist, ids = id_map.query(source.points[points])
            ids = np.unique(ids[dist < 1e-6])
            if not len(ids):
                raise ValueError("中面外层未包含在选片中")
            closest, gap, _ = shell.nearest.on_surface(mesh.points[ids])
            if np.max(gap) > np.linalg.norm(np.ptp(shell.vertices[shell.referenced_vertices], axis=0)) * 0.12:
                raise ValueError("两版片间距过大，无法证实为同层内外表面")
            mesh.points[ids] = (mesh.points[ids] + closest) * 0.5
    from .cloth_visual import outward

    return {**report, **outward(mesh, sheet_front), "sewn_pairs": seams, "mid_surface_pairs": middle_pairs}


def panel_image(mesh, folder):
    """Render both orthographic faces of the raw panels for visual recognition."""
    from PIL import Image, ImageDraw, ImageFont
    from colorsys import hsv_to_rgb

    labels = regions(mesh)
    tri, owners = triangles(mesh)
    image = Image.new("RGB", (1152, 560), (29, 33, 40))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("DejaVuSans.ttf", 17)
    lo, hi = mesh.points.min(0), mesh.points.max(0)
    scale = min(510 / max(hi[0] - lo[0], 1e-9), 465 / max(hi[1] - lo[1], 1e-9))
    colors = {i: np.array(hsv_to_rgb((i * 0.618) % 1, 0.55, 0.94)) * 255 for i in np.unique(labels)}
    xyz = mesh.points[tri]
    normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    for side, sign in enumerate((1, -1)):
        xy = np.stack(
            [
                (mesh.points[:, 0] - (lo[0] + hi[0]) * 0.5) * scale * sign + 288 + side * 576,
                (hi[1] - mesh.points[:, 1]) * scale + 60,
            ],
            axis=1,
        )
        depth = xyz[:, :, 2].mean(1) * sign
        for t in np.argsort(depth):
            color = colors[labels[owners[t]]] * (0.6 + 0.4 * abs(normals[t, 2]))
            draw.polygon([tuple(x) for x in xy[tri[t]]], fill=tuple(color.astype(int)))
        draw.text(
            (side * 576 + 18, 15),
            "RAW   " + ("+Z" if sign == 1 else "-Z") + "   /   material panels",
            font=font,
            fill="white",
        )
        for k in np.unique(labels):
            mask = labels[owners] == k
            if mask.sum() < len(tri) * 0.002 or np.median(depth[mask]) < np.median(depth):
                continue
            center = xy[tri[mask]].mean(axis=(0, 1))
            draw.text(tuple(center), str(k), font=font, fill="white", stroke_width=2, stroke_fill="black")
    path = folder / "raw_panel_views.png"
    image.save(path)
    return str(path)
