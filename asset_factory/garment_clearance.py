"""Soft clearance pose for separate lower legs and named dangling trims (Y up)."""

from pathlib import Path
import json
import shutil
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .cloth_ops import intersections
from .cloth_mesh import read_mesh, write_mesh, updated_normals, triangles

TRIMS = ("pendant", "tassel", "charm", "吊坠", "挂坠", "流苏")
POCKETS = ("pocket", "flap", "口袋", "袋盖")


def leg_regions(v, f, names, index):
    """Find the bifurcation from material panels or two separate lower branches."""
    groups = [
        np.flatnonzero(
            (np.char.endswith(names, s) & np.char.startswith(names, "pant_"))[index]
        )
        for s in ("_l", "_r")
    ]
    if all(len(group) for group in groups):
        ids = [np.unique(f[group]) for group in groups]
        joined = np.intersect1d(*ids)
        if len(joined):
            return ids, float(v[joined, 1].min())
    # Work with welded indexing only for adjacency. Never weld the deliverable.
    _, first, inv = np.unique(v, axis=0, return_index=True, return_inverse=True)
    geom = v[first]
    tri = inv[f]
    for cut in (0.72, 0.60, 0.48, 0.36, 0.26, 0.17, 0.10):
        below = tri[np.all(geom[tri, 1] < cut, axis=1)]
        if not len(below):
            continue
        links = np.vstack((below[:, [0, 1]], below[:, [1, 2]], below[:, [2, 0]]))
        adj = coo_matrix(
            (np.ones(len(links), dtype=bool), links.T), shape=(len(first), len(first))
        ).tocsr()
        _, parts = connected_components(adj, directed=False)
        used, counts = np.unique(parts[below.ravel()], return_counts=True)
        large = used[counts > below.size * 0.12]
        if len(large) != 2:
            continue
        ids = sorted(
            [np.flatnonzero(parts[inv] == i) for i in large],
            key=lambda idx: v[idx, 0].mean(),
        )
        a, b = (v[idx] for idx in ids)
        width = np.ptp(v[:, 0])
        if (
            max(a[:, 1].min(), b[:, 1].min()) < 0.08
            and min(np.ptp(a[:, 0]), np.ptp(b[:, 0])) > width * 0.18
            and a[:, 0].mean() < -width * 0.08
            and b[:, 0].mean() > width * 0.08
        ):
            return ids, cut
    return None


def section_gap(v, f, left, right, y):
    # Intersect actual triangles with the measuring plane. Compare the facing
    # contours at matching depths, retaining the sign of a horizontal overlap.
    curves = []
    for mask in (left, right):
        tri = f[mask[f].all(axis=1)]
        if not len(tri):
            return None
        pts = v[tri]
        pts = pts[(pts[:, :, 1].min(1) < y) & (pts[:, :, 1].max(1) >= y)]
        if not len(pts):
            return None
        end = np.roll(pts, -1, axis=1)
        crossed = (pts[:, :, 1] < y) != (end[:, :, 1] < y)
        a, b = pts[crossed], end[crossed]
        hits = (a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]).reshape(
            -1, 2, 3
        )
        curves.append(hits)
    low = max(c[:, :, 2].min() for c in curves)
    high = min(c[:, :, 2].max() for c in curves)
    gaps = []
    for z in np.linspace(low, high, 49)[1:-1] if low < high else ():
        sides = []
        for c in curves:
            a, b = c[:, 0], c[:, 1]
            keep = (a[:, 2] < z) != (b[:, 2] < z)
            a, b = a[keep], b[keep]
            if not len(a):
                break
            sides.append(
                a[:, 0] + (b[:, 0] - a[:, 0]) * (z - a[:, 2]) / (b[:, 2] - a[:, 2])
            )
        if len(sides) == 2:
            gaps.append(sides[1].min() - sides[0].max())
    if not gaps:
        return None
    projected = float(curves[1][:, :, 0].min() - curves[0][:, :, 0].max())
    return float(min(gaps)), projected


def clear_parts(points, faces, groups, gap, legs=True, trim_name=""):
    floor = points.min(0)
    height = np.ptp(points[:, 1])
    if height <= 0:
        raise ValueError("衣高为零")
    v = (points - floor) / height
    v[:, 0] -= 0.5 * np.ptp(v[:, 0])
    # Test names once per distinct group, even on million-face input.
    if isinstance(groups, tuple):
        names, index = groups
    else:
        names, index = np.unique(groups, return_inverse=True)
    norm = [str(n).lower() for n in names]
    excluded = np.array([any(s in n for s in POCKETS) for n in norm])[index]
    trim_groups = [
        i
        for i, n in enumerate(norm)
        if not any(s in n for s in POCKETS)
        and (
            any(s in n for s in TRIMS)
            or (trim_name and trim_name.lower() in n.split("|"))
        )
    ]
    delta = np.zeros_like(v)
    audit = {"target_gap_over_height": gap, "parts": []}
    if gap <= 0:
        return points.copy(), {**audit, "status": "disabled", "moved_vertices": 0}
    trim_checks = []
    body_faces = ~excluded & ~np.isin(index, trim_groups)
    region = (
        leg_regions(v, faces[body_faces], names, index[body_faces]) if legs else None
    )
    sections = []
    if region:
        ids, anchor = region
        ids.sort(key=lambda a: v[a, 0].mean())
        masks = [np.isin(np.arange(len(v)), idx) for idx in ids]
        lower = max(v[idx, 1].min() for idx in ids)
        for t in np.linspace(0.03, 0.94, 24):
            y = lower + (anchor - lower) * t
            actual = section_gap(v, faces, *masks, y)
            if actual is not None:
                sections.append((y, actual))

        def weight(y):
            t = np.clip((anchor - y) / max(anchor - lower, 1e-9), 0, 1)
            return t * t * (3 - 2 * t)

        # The front silhouette may touch while one cuff sits slightly forward.
        needed = max(
            [0.0]
            + [
                (gap * weight(y) - min(pair)) / (2 * weight(y))
                for y, pair in sections
                if weight(y) > 0.08 and pair[0] < gap * 1.5
            ]
        )
        amount = min(0.045, needed)
        sign = np.zeros(len(v))
        for side, idx in zip((-1, 1), ids):
            sign[idx] = side
        # Attached pocket panels ride with the local host, without opening the bag.
        attached = np.unique(faces[excluded])
        if len(attached):
            host = np.flatnonzero(sign != 0)
            sign[attached] = sign[host[cKDTree(v[host]).query(v[attached])[1]]]
        delta[:, 0] = sign * weight(v[:, 1]) * amount
        audit["parts"].append(
            {"kind": "legs", "anchor_height": anchor, "side_displacement": amount}
        )
    elif legs:
        audit["legs_status"] = "未识别到可独立移动的双腿截面"
    for group in trim_groups:
        selected = index == group
        idx = np.unique(faces[selected])
        host = np.unique(faces[~selected])
        shared = np.intersect1d(idx, host)
        host = np.setdiff1d(host, idx)
        if not len(host):
            continue
        part = v[idx]
        top = part[:, 1].max()
        if len(shared):
            top = min(top, v[shared, 1].min())
        span = top - part[:, 1].min()
        if span < 1e-6:
            continue
        t = np.clip((top - part[:, 1]) / span, 0, 1)
        w = t * t * (3 - 2 * t)
        free = np.flatnonzero(w > 0.55)
        if not len(free):
            continue
        # Closest points on host triangles catch contacts against broad flat faces.
        host_faces = faces[~selected]
        surface = trimesh.Trimesh(v, host_faces, process=False)
        chosen = free[np.linspace(0, len(free) - 1, min(len(free), 512), dtype=int)]
        nearest, dist, tri = surface.nearest.on_surface(part[chosen])
        k = int(np.argmin(dist))
        normal = surface.face_normals[tri[k]].copy()
        toward = part.mean(0) - v[host].mean(0)
        if np.dot(normal, toward) < 0:
            normal *= -1
        signed = float(np.dot(part[chosen[k]] - nearest[k], normal))
        if dist[k] > gap:
            continue
        amount = min(0.045, max(0.0, gap - signed) / w[chosen[k]])
        delta[idx] += normal * w[:, None] * amount
        entry = {
            "kind": "pendant",
            "group": str(names[group]),
            "signed_before": signed,
            "requested_tip_shift": amount,
        }
        audit["parts"].append(entry)
        trim_checks.append((entry, idx[chosen[k]], normal, nearest[k], host_faces))
    audit["scale"] = 0.0
    if np.any(delta):
        owners = np.arange(len(faces))
        # Use the same face IDs and welded control points in both intersection tests.
        _, unique, inv = np.unique(
            np.column_stack((points, delta)),
            axis=0,
            return_index=True,
            return_inverse=True,
        )
        tri = inv[faces]
        original = set(intersections(v[unique], tri, owners))
        for scale in (1.0, 0.5, 0.25):
            trial = v + scale * delta
            # Check face orientation as well as contact.
            a, b, c = v[faces].transpose(1, 0, 2)
            x, y, z = trial[faces].transpose(1, 0, 2)
            if np.any(
                np.einsum("ij,ij->i", np.cross(b - a, c - a), np.cross(y - x, z - x))
                < 0
            ):
                continue
            hits = set(intersections(trial[unique], tri, owners))
            if hits <= original:
                audit.update(
                    scale=scale,
                    self_intersecting_faces_before=len(original),
                    self_intersecting_faces_after=len(hits),
                )
                break
    move = delta * audit["scale"]
    audit["sections"] = []
    for y, (before, screen_before) in sections:
        after, screen_after = section_gap(v + move, faces, *masks, y)
        audit["sections"].append(
            dict(
                height=y,
                before=before,
                after=after,
                front_before=screen_before,
                front_after=screen_after,
            )
        )
    for entry, idx, normal, _, host_faces in trim_checks:
        final = v + move
        nearest, _, _ = trimesh.Trimesh(
            final, host_faces, process=False
        ).nearest.on_surface(final[[idx]])
        entry["signed_after"] = float(np.dot(final[idx] - nearest[0], normal))
    audit["moved_vertices"] = int(
        np.count_nonzero(np.linalg.norm(move, axis=1) > 1e-10)
    )
    audit["status"] = (
        "applied"
        if audit["moved_vertices"]
        else "retained_after_geometry_check"
        if np.any(delta)
        else "no_eligible_pair"
        if not audit["parts"]
        else "already_clear"
    )
    return points + height * move, audit


def process(inputs, params, folder):
    if inputs["report"].get("appearance_source") == "native_whole":
        from .garment_native_pose import pose
        return pose(inputs, params, folder)
    model, bundle = inputs["model"], inputs["asset_files"]
    path = Path(model["path"])
    root = Path(bundle["path"])
    mode = params["parts"]
    legs = mode != "仅吊坠"
    plan = root / "pattern/plan.json"
    if mode == "自动" and plan.is_file():
        legs = (
            json.loads(plan.read_text()).get("parameters", {}).get("meta.bottom")
            == "Pants"
        )
    jobs = inputs["report"].get("plan", {}).get("jobs", [])
    if mode == "自动" and any(j.get("role") == "sleeve" for j in jobs):
        legs = False
    opts = dict(
        gap=params["gap_percent"] / 100,
        legs=legs,
        trim_name=params["pendant_group"].strip(),
    )
    sewn_surface = None
    if inputs["report"].get("armholes") and path.suffix.lower() == ".glb":
        from .garment_seam_mesh import read_surface
        sewn_surface = read_surface(path)
        names = np.array([f"{label['job']}|{label['name']}".lower() for label in sewn_surface.labels])
        eligible = any(not any(s in name for s in POCKETS) and (
            any(s in name for s in TRIMS) or (opts["trim_name"] and opts["trim_name"].lower() in name.split("|"))
        ) for name in names)
        if legs or eligible:
            new, audit = clear_parts(sewn_surface.v, sewn_surface.f, (names, sewn_surface.group), **opts)
        else:
            audit = {"status": "no_eligible_pair", "moved_vertices": 0,
                     "target_gap_over_height": opts["gap"], "parts": [], "sections": [], "scale": 0.0}
    elif path.suffix.lower() == ".obj":
        mesh = read_mesh(path, native=True)
        tri, owner = triangles(mesh)

        # Pants panels have a separate object name preceding their group.
        def part_label(face):
            obj, group = (label.lower() for label in face.labels[:2])
            if group.startswith("pant_"):
                return group
            return "|".join(dict.fromkeys(filter(None, (group, obj))))

        labels = np.array([part_label(f) for f in mesh.faces])
        new, audit = clear_parts(mesh.points, tri, labels[owner], **opts)
    else:
        if path.suffix.lower() != ".glb":
            raise ValueError("间隙处理需要 OBJ 或 GLB")
        scene = trimesh.load_scene(path)
        nodes = list(scene.graph.nodes_geometry)
        local = []
        faces = []
        labels = []
        frames = []
        offset = 0
        axis = (
            inputs["report"].get("native_front", "+Z")
            if path.name != "garment_apose.glb"
            else "+Z"
        )
        basis = trimesh.transformations.rotation_matrix(
            np.deg2rad({"+Z": 0, "+X": -90, "-X": 90, "-Z": 180}[axis]), [0, 1, 0]
        )
        for i, node in enumerate(nodes):
            transform, key = scene.graph[node]
            part = scene.geometry[key]
            frame = basis @ transform
            frames.append((frame, key))
            local.append(trimesh.transform_points(part.vertices, frame))
            faces.append(part.faces + offset)
            labels.append(np.full(len(part.faces), i, np.int32))
            offset += len(part.vertices)
        part_names = np.array(
            [
                f"{node}|{key}".lower() if node != key else str(node).lower()
                for node, (_, key) in zip(nodes, frames)
            ]
        )
        new, audit = clear_parts(
            np.vstack(local),
            np.vstack(faces),
            (part_names, np.concatenate(labels)),
            **opts,
        )
    audit["method"] = (
        "Y-up; distances and heights expressed as fractions of garment height"
    )
    report = {**inputs["report"], "clearance": audit}
    (folder / "clearance.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2)
    )
    if not audit.get("moved_vertices"):
        return {"model": model, "asset_files": bundle, "report": report}
    dest = folder / root.name
    shutil.copytree(root, dest, dirs_exist_ok=True)
    result = dest / path.relative_to(root)
    result = result.with_name(result.stem + "_clearance" + result.suffix)
    if sewn_surface is not None:
        from .garment_armholes import readback as check_seams
        from .garment_seam_mesh import read_surface, save_surface, save_obj
        sewn_surface.v = new
        save_surface(sewn_surface, result)
        checked = read_surface(result)
        report["seam_readback"] = check_seams(checked, report["armholes"])
        if checked.materials != sewn_surface.materials or not np.array_equal(checked.uv, sewn_surface.uv):
            raise ValueError("间隙调整后 UV 或材质不一致")
        save_obj(checked, dest / "garment.obj")
        report["geometry_obj"] = str(dest / "garment.obj")
        (dest / "parts.json").write_text(json.dumps(report, ensure_ascii=False))
    elif path.suffix.lower() == ".obj":
        mesh.points = new
        updated_normals(mesh)
        write_mesh(result, mesh, preserve_records=True)
        readback = read_mesh(result, native=True)
        if (
            readback.faces != mesh.faces
            or mesh.uv != readback.uv
            or not np.allclose(new, readback.points)
        ):
            raise ValueError("间隙 OBJ 回读失败")
    else:
        if len({key for _, key in frames}) != len(frames):
            raise ValueError("该 GLB 使用共用几何实例，需先解除实例再调整间隙")
        offset = 0
        for (frame, key), arr in zip(frames, local):
            section = new[offset : offset + len(arr)]
            scene.geometry[key].vertices = trimesh.transform_points(
                section, np.linalg.inv(frame)
            )
            offset += len(arr)
        scene.export(result)
        reread = trimesh.load_scene(result)
        for node in nodes:
            transform, key = reread.graph[node]
            a = scene.geometry[scene.graph[node][1]]
            b = reread.geometry[key]
            if not np.array_equal(a.faces, b.faces) or not np.allclose(
                a.vertices, b.vertices, atol=1e-6
            ):
                raise ValueError("间隙 GLB 回读失败")
            if a.visual.kind == "texture" and (
                b.visual.kind != "texture" or not np.allclose(a.visual.uv, b.visual.uv)
            ):
                raise ValueError("间隙 GLB 贴图 UV 回读失败")
    (dest / "clearance.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2)
    )
    return {
        "model": {**model, "path": str(result)},
        "asset_files": {
            **bundle,
            "path": str(dest),
            "primary_file": str(result.relative_to(dest)),
        },
        "report": report,
    }
