"""Trace multiview fold guides on a sewn garment without changing its material seams."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
import trimesh

from .cloth_mesh import read_mesh, write_mesh
from .cloth_ops import intersections
from .garment_export import material_role
from .garment_preview import render


# Camera-space right, down and towards the viewer, on the Y-up garment.
CAMERAS = {
    "front": ((1, 0, 0), (0, -1, 0), (0, 0, 1)),
    "back": ((-1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "side_faces_left": ((0, 0, -1), (0, -1, 0), (1, 0, 0)),
    "side_faces_right": ((0, 0, 1), (0, -1, 0), (-1, 0, 0)),
}


def read_guides(recipe):
    guides = recipe.get("guides") if isinstance(recipe, dict) else None
    if not isinstance(guides, list) or len(guides) > 24:
        raise ValueError("褶皱规划需要 guides 列表，最多 24 条褶线")
    for guide in guides:
        line = np.asarray(guide["line"], dtype=float)
        if (guide["view"] not in CAMERAS or guide["kind"] not in ("ridge", "valley") or
                line.ndim != 2 or line.shape[1] != 2 or not 2 <= len(line) <= 8 or
                not np.isfinite(line).all() or np.any((line < 0) | (line > 1)) or
                not .5 <= guide["width_cm"] <= 3.5 or not .12 <= guide["height_cm"] <= 1.4):
            raise ValueError("褶线坐标、视角或厘米尺寸无效")
    return guides


def seam_weights(surface, face_groups, attachment_faces):
    edges = surface.edges_sorted
    unique, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    names, groups = np.unique(face_groups, return_inverse=True)
    face_group = groups[surface.edges_face]
    low = np.full(len(unique), len(groups))
    high = np.full(len(unique), -1)
    np.minimum.at(low, inverse, face_group)
    np.maximum.at(high, inverse, face_group)
    protected = np.array([material_role(name) != "fabric" for name in face_groups])
    # A joined centre-front/back index belongs to both half-bodices. Let it
    # follow a continuous waist fold. A short open placket still has boundary edges.
    seam = low != high
    for suffix in ("_ftorso", "_btorso"):
        halves = np.char.endswith(names, suffix)
        seam &= ~(halves[low] & halves[high])
    pins = np.unique(np.r_[unique[(counts != 2) | seam].ravel(), surface.faces[protected].ravel(),
                           surface.faces[attachment_faces].ravel()])
    if not len(pins):
        return np.ones(len(surface.vertices))
    # Nearby substrate under the entire pocket, flap or closure must follow its attachment.
    dist = cKDTree(surface.vertices[pins]).query(surface.vertices)[0]
    t = np.clip((dist-.8)/1.9, 0, 1)
    return t*t*(3-2*t)


def project(surface, camera):
    axes = np.asarray(CAMERAS[camera])
    coords = surface.vertices @ axes.T
    xy, depth = coords[:, :2], coords[:, 2]
    # A front-facing patch may still be behind the near leg or a folded sleeve.
    span = np.ptp(xy, axis=0)
    cell = max(.45, float(np.median(surface.edges_unique_length)))
    raster = np.floor((xy-xy.min(0))/cell).astype(int)
    zbuffer = np.full(raster.max(0)+1, -np.inf)
    np.maximum.at(zbuffer, tuple(raster.T), depth)
    top = maximum_filter(zbuffer, size=3)[tuple(raster.T)]
    visible = np.clip((2.8*cell-(top-depth))/(1.6*cell), 0, 1)
    facing = np.clip((surface.vertex_normals @ axes[2]-.08)/.58, 0, 1)
    return xy, span, visible*facing


def fold_profile(projected, guide):
    xy, span, visible = projected
    path = xy.min(0) + np.asarray(guide["line"])*span
    length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    length, first = np.unique(length, return_index=True)
    if len(length) < 2:
        return np.zeros(len(xy))
    width = guide["width_cm"]
    samples = np.linspace(0, length[-1], max(3, int(np.ceil(length[-1]/.18))+1))
    curve = PchipInterpolator(length, path[first], axis=0)(samples)
    dist, idx = cKDTree(curve).query(xy)
    u = dist/width
    # A raised crest with shallow troughs on either side; taper at both ends.
    envelope = np.minimum(samples[idx], length[-1]-samples[idx])
    tip = np.clip(envelope / min(2.5*width, .35*length[-1]), 0, 1)
    profile = (1-u*u)*np.exp(-.5*u*u)
    profile[u > 4] = 0
    sign = 1 if guide["kind"] == "ridge" else -1
    return sign*guide["height_cm"]*profile*tip*tip*(3-2*tip)*visible


def mannequin_limits(points, delta, folder):
    from .garment_raw import run_tool, runtime

    root, python = runtime()
    with TemporaryDirectory(dir=folder) as directory:
        scratch = Path(directory)
        np.save(scratch/"moves.npy", np.stack((points, delta)))
        run_tool([str(python), str(Path(__file__).with_name("garment_pattern.py")), "wrinkle_clearance",
                  str(scratch)], folder, "wrinkle_clearance", cwd=root)
        return np.load(scratch/"scale.npy")


def deform(surface, face_groups, guides, strength, clearance=None, attachment_faces=()):
    points, faces = surface.vertices, surface.faces
    mask = seam_weights(surface, face_groups, np.asarray(attachment_faces, dtype=int))
    offset = np.zeros(len(points))
    views, stats = {}, []
    for guide in guides:
        view = guide["view"]
        if view not in views:
            views[view] = project(surface, view)
        field = fold_profile(views[view], guide)*mask
        stats.append({"view": view, "peak_before_scaling_cm": round(float(np.abs(field).max()), 4)})
        offset += field
    offset = np.clip(offset*strength, -2.5, 2.5)
    delta = surface.vertex_normals * offset[:, None]
    limited = 0
    moving = np.abs(offset) > 1.e-9
    delta[~moving] = 0.
    if clearance is not None and moving.any():
        scales = clearance(points[moving], delta[moving])
        delta[moving] *= scales[:, None]
        limited = int(np.count_nonzero(scales < 1))
    owners = np.arange(len(faces))
    original_hits = set(intersections(points, faces, owners))
    trial_hits = original_hits
    for scale in (1., .75, .5, .25, .125, 0.):
        trial = points + scale*delta
        if not scale or not np.any(offset):
            trial_hits = original_hits
            break
        a, b, c = trial[faces].transpose(1, 0, 2)
        oriented = np.einsum("ij,ij->i", np.cross(b-a, c-a), surface.face_normals)
        if np.any(oriented <= 1.e-10):
            continue
        trial_hits = set(intersections(trial, faces, owners))
        if trial_hits <= original_hits:
            break
    distances = np.linalg.norm(trial-points, axis=1)
    status = "applied"
    if strength == 0:
        status = "disabled"
    elif not guides:
        status = "no_visible_folds"
    elif not np.any(delta):
        status = "outside_editable_surface"
    elif scale == 0:
        status = "no_safe_displacement"
    return trial, {"status": status, "guide_count": len(guides), "guides": stats, "strength": strength, "accepted_scale": scale,
                   "vertices_moved_over_0_1mm": int(np.count_nonzero(distances > .01)),
                   "max_displacement_cm": float(distances.max()), "protected_vertices": int(np.count_nonzero(mask == 0)),
                   "mannequin_limited_vertices": limited,
                   "self_intersecting_faces_before": len(original_hits), "self_intersecting_faces_after": len(trial_hits)}


def add_wrinkles(inputs, params, folder):
    guides = read_guides(inputs["object"])
    bundle, model = inputs["asset_files"], inputs["model"]
    src = Path(bundle["path"]).resolve()
    relative = Path(bundle["primary_file"])
    if relative.is_absolute() or ".." in relative.parts or (src/relative).resolve() != Path(model["path"]).resolve():
        raise ValueError("褶皱输入的成衣 OBJ 与资产目录不匹配")
    if model.get("meters_per_unit") != .01 or model.get("up_axis") != "Y":
        raise ValueError("褶皱节点需要厘米制 Y-up 的缝合成衣")
    mesh = read_mesh(src/relative, native=True)
    if any(len(f.points) != 3 or f.normals != f.points for f in mesh.faces) or len(mesh.normals) != len(mesh.points):
        raise ValueError("褶皱节点需要缝合节点输出的逐点法线三角网格")
    faces = np.array([f.points for f in mesh.faces])
    groups = [f.labels[1] for f in mesh.faces]
    source = trimesh.Trimesh(mesh.points, faces, process=False)
    stitches = src / "pattern/pocket_stitches.json"
    attachments = json.loads(stitches.read_text(encoding="utf-8")) if stitches.is_file() else []
    hosts = [face for item in attachments for face in item["host_triangle"]]
    mesh.points, audit = deform(source, groups, guides, params["strength"],
                               lambda p, d: mannequin_limits(p, d, folder), hosts)
    root = folder / src.name
    shutil.copytree(src, root, dirs_exist_ok=True)
    path = root/relative
    if audit["max_displacement_cm"]:
        mesh.normals = trimesh.Trimesh(mesh.points, faces, process=False).vertex_normals.tolist()
        write_mesh(path, mesh, preserve_records=True)
    reread = read_mesh(path, native=True)
    if (reread.faces != mesh.faces or reread.uv != mesh.uv or reread.libraries != mesh.libraries or
            not np.array_equal(reread.points, mesh.points) or not np.array_equal(reread.normals, mesh.normals)):
        raise ValueError("褶皱 OBJ 回读的点位、拓扑、UV、法线或材质不一致")
    report = json.loads((root/"report.json").read_text(encoding="utf-8"))
    report.update(wrinkles=audit, bounds_cm=np.ptp(mesh.points, axis=0).tolist(),
                  self_intersecting_faces=audit["self_intersecting_faces_after"])
    report["geometry_status"] = "review_self_intersections" if report["self_intersecting_faces"] else "checked"
    (root/"report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (root/"pattern/wrinkles.json").write_text(json.dumps(inputs["object"], ensure_ascii=False, indent=2), encoding="utf-8")
    plan = json.loads((root/"pattern/plan.json").read_text(encoding="utf-8"))
    palette = {k: list(bytes.fromhex(v[1:])) for k, v in {"fabric": plan["color"], **plan.get("trim_colors", {})}.items()}
    colors = np.array([palette[f.labels[2]] for f in mesh.faces])
    pockets = np.array(["_pocket_" in g or g == "placket" for g in groups])
    preview = root/"Previews"/(model["asset_id"]+".png")
    shutil.copyfile(preview, preview.with_name(preview.stem+"_before_wrinkles.png"))
    render(preview, mesh.points, faces, colors, pockets)
    review_images = [str(preview), *inputs["image"][1:]]
    atlas = root / "pattern/references/generated_atlas.png"
    if atlas.is_file():
        review_images.append(str(atlas))
    return {"asset_files": {**bundle, "path": str(root)}, "model": {**model, "path": str(path)},
            "images": review_images, "report": report}
