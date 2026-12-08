"""Tripo modelling jobs fitted onto the sewn panel topology in centimetres."""

import json
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
import trimesh

from .cloth_mesh import Face, read_mesh, write_mesh, updated_normals
from .cloth_ops import intersections
from .garment_preview import render

# Columns are screen right, up and towards the selected view in garment space.
FRAMES = {
    key: np.column_stack((np.cross([0, 1, 0], eye), [0, 1, 0], eye))
    for key, eye in {
        "front": (0, 0, 1),
        "back": (0, 0, -1),
        "left": (-1, 0, 0),
        "right": (1, 0, 0),
    }.items()
}


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def mask_crop(image, box, vertices, faces):
    bounds = np.asarray(box, dtype=float)
    if (
        bounds.shape != (4,)
        or not np.isfinite(bounds).all()
        or np.any(bounds < 0)
        or np.any(bounds > 1)
        or np.any(bounds[2:] <= bounds[:2])
    ):
        raise ValueError("版片的原图裁切框无效")
    rect = bounds * [image.width, image.height, image.width, image.height]
    crop = image.crop((*np.floor(rect[:2]).astype(int), *np.ceil(rect[2:]).astype(int)))
    if min(crop.size) < 4:
        raise ValueError("版片裁切过小")
    xy = vertices[:, :2] * [1, -1]
    patch = xy[faces]
    span = np.ptp(patch.reshape(-1, 2), axis=0)
    if min(span) < 1.0e-6:
        raise ValueError("所选版片在该角度没有可用的投影面积")
    xy = (xy - patch.min(axis=(0, 1))) / span * (np.array(crop.size) - 1)
    mask = Image.new("L", crop.size)
    painter = ImageDraw.Draw(mask)
    for tri in xy[faces].astype(int):
        painter.polygon(tri.ravel().tolist(), fill=255)
    mask = Image.fromarray(
        np.minimum(np.asarray(mask), np.asarray(crop.getchannel("A")))
    )
    if not mask.getbbox():
        raise ValueError("版片轮廓内没有可见原图像素")
    crop.putalpha(mask)
    return ImageOps.expand(
        crop, border=max(2, round(max(crop.size) * 0.04)), fill=(255, 255, 255, 0)
    )


def align_lateral_box(source, image, points, faces, proposed):
    """Reconcile a clearly lateral panel with the measured garment silhouette."""
    from .garment_fit import describe

    bounds = describe(source, return_box=True)
    if bounds is None:
        return proposed
    thumb = image.copy()
    thumb.thumbnail((512, 512))
    x0, _, x1, _ = bounds
    x0, x1 = x0 / thumb.width, x1 / thumb.width
    center = (x0 + x1) * 0.5
    x = points[:, 0]
    side = ((x[faces] - x.min()) / np.ptp(x)).mean() - 0.5
    l, t, r, b = proposed
    if abs(side) > 0.20 and ((l + r) * 0.5 - center) * side < 0:
        # Preserve the planner's pixel extent but use the wearer side of the
        # actual target piece. Central and wraparound pieces have no such prior.
        new_l = np.clip(2 * center - r, 0, 1 - (r - l))
        return [float(new_l), t, float(new_l + r - l), b]
    return proposed


def long_sleeve_masks(photo, *, front_open):
    """Use the photographed seams to isolate long sleeves, collar and front panels."""
    from .garment_regions import coat_regions
    from .garment_silhouette import spread_sleeve_masks

    masks = coat_regions(photo, refine=True)
    if not masks:
        return spread_sleeve_masks(photo)
    body = np.asarray(masks["body"]) > 0
    body_box = masks["body"].getbbox()
    if any(
        masks[key].getbbox()[3] - masks[key].getbbox()[1]
        < 0.64 * (body_box[3] - body_box[1])
        for key in ("sleeve_left", "sleeve_right")
    ):
        return spread_sleeve_masks(photo)

    # Locate a visible full-length opening near centre front when available.
    x0, y0, x1, y1 = body_box
    mid = (x0 + x1) // 2
    if front_open:
        width, height = x1 - x0, y1 - y0
        x_margin = max(1, round(0.13 * width))
        row = slice(y0 + round(0.21 * height), y1 - round(0.09 * height))
        col = slice(mid - x_margin, mid + x_margin)
        pixels = np.asarray(photo.convert("L"), dtype=float)
        edges = np.abs(np.gradient(pixels, axis=1))
        strength = np.median(np.where(body[row, col], edges[row, col], 0), axis=0)
        if strength.max() > 9:
            mid = col.start + int(strength.argmax())

    x = np.arange(photo.width)[None, :]
    collar = np.asarray(masks["collar"]) > 0
    # Use the same opening to divide the visible stand collar.
    result = {}
    for side, screen, half in (("right", "left", x < mid), ("left", "right", x >= mid)):
        result[f"{side}_sleeve_f"] = masks[f"sleeve_{screen}"]
        result[f"{side}_ftorso"] = Image.fromarray(body & half).convert("L")
        result[f"{side}_collar_front"] = Image.fromarray(collar & half).convert("L")
    return result


def isolate_cuff(masks, side):
    sleeve_key = side + "_sleeve_f"
    sleeve = np.asarray(masks[sleeve_key]) > 0
    y, x = np.nonzero(sleeve)
    if len(x) < 100:
        return
    points = np.column_stack((x, y))
    centered = points - points.mean(0)
    axis = np.linalg.eigh(centered.T @ centered)[1][:, -1]
    if axis[1] < 0:
        axis *= -1
    projected = centered @ axis
    cuff = projected >= np.quantile(projected, 0.88)
    cuff_mask = np.zeros_like(sleeve)
    cuff_mask[y[cuff], x[cuff]] = True
    masks[f"sl_{side}_cuff_f"] = Image.fromarray(cuff_mask).convert("L")
    masks[sleeve_key] = Image.fromarray(sleeve & ~cuff_mask).convert("L")


def photographed_panel(photo, mask):
    mask = Image.fromarray(
        np.minimum(np.asarray(mask), np.asarray(photo.getchannel("A")))
    )
    rect = mask.getbbox()
    if not rect or min(rect[2] - rect[0], rect[3] - rect[1]) < 8:
        return None
    fill = Image.new("RGB", photo.size, "white")
    fill.paste(photo.convert("RGB"), mask=mask)
    crop = fill.crop(rect)
    crop = ImageOps.expand(
        crop, border=max(4, round(max(crop.size) * 0.04)), fill="white"
    )
    return crop, (
        np.array(rect) / [photo.width, photo.height, photo.width, photo.height]
    ).tolist()


def source_view_labels(recipe, source_count):
    """Normalize the planner's per-photo view labels in original image order."""
    views = recipe.get("source_views")
    if not isinstance(views, list):
        return ["unknown"] * source_count
    labels = ["unknown"] * source_count
    for index, value in enumerate(views, 1):
        source, view = (
            (value.get("source"), value.get("view", value.get("viewpoint", value.get("side"))))
            if isinstance(value, dict)
            else (index, value)
        )
        if (
            type(source) is int
            and 1 <= source <= source_count
            and isinstance(view, str)
            and view in FRAMES
        ):
            labels[source - 1] = view
    return labels


def prepare(inputs, folder, *, from_pattern_plan=False):
    recipe = inputs["object"]
    if from_pattern_plan:
        views = recipe.get("source_views")
        grouped = (
            [view for view in views if isinstance(view, dict)]
            if isinstance(views, list)
            else []
        )
        pieces = recipe.get("pieces")
        if pieces is None and grouped:
            pieces = [
                {"source": view.get("source"), **piece}
                for view in grouped
                for piece in view.get("pieces", [])
            ]
        if not isinstance(pieces, list):
            raise ValueError("总体规划须列出逐片细节任务，可为空")
        reason = recipe.get("reason") or " ".join(
            view["reason"] for view in grouped if isinstance(view.get("reason"), str)
        )
        recipe = {
            **recipe,
            "mode": "panels",
            "pieces": pieces,
            "reason": reason,
            "source_views": source_view_labels(recipe, len(inputs["images"])),
        }
    mode, pieces = recipe["mode"], recipe["pieces"]
    sources = inputs["images"]
    if (
        not sources
        or mode not in ("whole", "panels")
        or not isinstance(pieces, list)
        or (mode == "whole" and pieces)
        or (mode == "panels" and not pieces and not from_pattern_plan)
    ):
        raise ValueError("Tripo 计划需要整衣一项或非空的版片清单")
    mesh = read_mesh(inputs["model"]["path"], native=True)
    names = np.array([face.labels[1] for face in mesh.faces])
    faces = np.asarray([face.points for face in mesh.faces])
    tasks = folder / "pieces"
    tasks.mkdir()
    jobs = []
    omitted = []
    evidence = inputs.get("report", {})
    views = recipe.get("source_views")
    if (
        views is not None
        and not from_pattern_plan
        and (
            len(views) < len(sources)
            or any(v not in FRAMES for v in views[: len(sources)])
        )
    ):
        raise ValueError("每张原图需要一个有效拍摄方向")
    seen = set()
    photo_masks = {}
    entries = (
        pieces
        if mode == "panels"
        else [dict(panel=None, source=1, view="front", box=[0, 0, 1, 1])]
    )
    for index, piece in enumerate(entries):
        panel, source = piece["panel"], piece["source"]
        view = piece.get("view", "front")
        if views and type(source) is int and 1 <= source <= len(sources):
            view = views[source - 1]
        if from_pattern_plan and (
            type(source) is not int or not 1 <= source <= len(sources)
        ):
            omitted.append({"panel": panel, "reason": "参考图编号超出实际输入"})
            continue
        if from_pattern_plan and view == "unknown":
            omitted.append({"panel": panel, "reason": "参考图视角不明确"})
            continue
        piece = {**piece, "view": view}
        if (
            view not in FRAMES
            or type(source) is not int
            or not 1 <= source <= len(sources)
        ):
            raise ValueError("版片的参考图或朝向无效")
        key = f"piece_{index:04d}"
        dest = tasks / key
        if mode == "panels":
            if from_pattern_plan and panel not in names:
                omitted.append({"panel": panel, "reason": "本次底模中没有该版片标签"})
                continue
            if from_pattern_plan and panel in seen:
                omitted.append(
                    {"panel": panel, "reason": "该片已分配参考图，避免重复加工"}
                )
                continue
            if (
                not isinstance(panel, str)
                or panel in seen
                or not np.any(names == panel)
            ):
                raise ValueError(f"重复或不存在的裁片 {panel}")
            seen.add(panel)
            cover = evidence.get("panel_candidates", {}).get(panel, {})
            if cover and (
                cover[view] == 0 or cover[view] < 0.065 * max(cover.values())
            ):
                omitted.append(
                    {"panel": panel, "reason": "目标在参考图拍摄方向上被遮挡"}
                )
                continue
            with Image.open(sources[source - 1]) as im:
                photo = ImageOps.exif_transpose(im).convert("RGBA")
                if (
                    from_pattern_plan
                    and view == "front"
                    and evidence.get("long_sleeve_pattern")
                ):
                    if source not in photo_masks:
                        masks = long_sleeve_masks(
                            photo, front_open=evidence.get("front_open", False)
                        )
                        for side in ("left", "right"):
                            if (
                                side + "_sleeve_f" in masks
                                and f"sl_{side}_cuff_f" in names
                            ):
                                isolate_cuff(masks, side)
                        photo_masks[source] = masks
                    mask = photo_masks[source].get(panel)
                    measured = (
                        photographed_panel(photo, mask) if mask is not None else None
                    )
                    if measured:
                        crop, box = measured
                        dest.mkdir()
                        crop.save(dest / "reference.png")
                        jobs.append(
                            {
                                **piece,
                                "box": box,
                                "id": key,
                                "crop_method": "photographed_panel",
                                "align_sleeve_axis": panel.endswith("_sleeve_f"),
                            }
                        )
                        continue
                projected = mesh.points @ FRAMES[view]
                piece_faces = faces[names == panel]
                proposed = piece["box"]
                if (
                    len(proposed) != 4
                    or not np.isfinite(proposed).all()
                    or min(proposed) < 0
                    or max(proposed) > 1
                    or proposed[0] >= proposed[2]
                    or proposed[1] >= proposed[3]
                ):
                    raise ValueError("AI 版片裁切框无效")
                detail = piece.get("detail", 0)
                details = evidence.get("source_details", [])
                if type(detail) is not int or not 0 <= detail <= len(details):
                    raise ValueError("原图细节编号无效")
                if detail:
                    observation = details[detail - 1]
                    if observation["source"] != source:
                        raise ValueError("细节和原图编号不匹配")
                    roi = observation["box"]
                    # A broad detail photograph can include a separate flap.
                    # Keep a smaller AI box only if it lies inside that detail.
                    if not (
                        roi[0] <= proposed[0] < proposed[2] <= roi[2]
                        and roi[1] <= proposed[1] < proposed[3] <= roi[3]
                    ):
                        proposed = roi
                box = align_lateral_box(
                    sources[source - 1], photo, projected, piece_faces, proposed
                )
                if not detail and evidence:
                    from .garment_fit import describe

                    subject = describe(sources[source - 1], return_box=True)
                    if subject:
                        thumb = photo.copy()
                        thumb.thumbnail((512, 512))
                        screen = (
                            np.array([subject[2] - subject[0], subject[3] - subject[1]])
                            / thumb.size
                        )
                        expected = (
                            screen
                            * np.ptp(projected[piece_faces].reshape(-1, 3), axis=0)[:2]
                            / np.maximum(np.ptp(projected, axis=0)[:2], 1.0e-8)
                        )
                        if np.any(np.subtract(box[2:], box[:2]) < 0.45 * expected):
                            omitted.append(
                                {"panel": panel, "reason": "原图框仅覆盖该版片的局部"}
                            )
                            continue
                if detail and box != proposed:
                    # When the planner swaps wearer sides, use a photographed
                    # detail on the correct side in preference to mirroring an
                    # asymmetric pocket. Capture both decisions for the artist.
                    role_tokens = {
                        "pocket": ("袋", "pocket"),
                        "flap": ("盖", "flap"),
                        "collar": ("领", "collar"),
                    }
                    tokens = next(
                        (
                            tokens
                            for role, tokens in role_tokens.items()
                            if role in panel.lower()
                        ),
                        (),
                    )
                    matches = [
                        d
                        for d in details
                        if d is not observation
                        and d["source"] == source
                        and any(t in d["feature"].lower() for t in tokens)
                        and align_lateral_box(
                            sources[source - 1], photo, projected, piece_faces, d["box"]
                        )
                        == d["box"]
                    ]
                    if matches:
                        best = min(
                            matches,
                            key=lambda d: abs(
                                (d["box"][0] + d["box"][2]) - (box[0] + box[2])
                            ),
                        )
                        box = best["box"]
                        piece = {**piece, "detail": details.index(best) + 1}
                crop = mask_crop(photo, box, projected, piece_faces)
                piece = {**piece, "box": box, "planned_box": proposed}
            dest.mkdir()
            crop.save(dest / "reference.png")
        else:
            dest.mkdir()
            with Image.open(sources[0]) as im:
                ImageOps.exif_transpose(im).convert("RGBA").save(dest / "reference.png")
        jobs.append({**piece, "id": key})
    if not jobs and not from_pattern_plan:
        raise ValueError("计划中的版片在参考图中均被遮挡，需重新选择可见版片或整衣")
    manifest = {
        "mode": mode,
        "reason": recipe["reason"],
        "jobs": jobs,
        "omitted": omitted,
        "requires_geometry_handoff": from_pattern_plan,
    }
    write_json(folder / "jobs.json", manifest)
    return {"asset_source": {"file_path": str(tasks)}, "object": manifest}


def item_image(inputs, folder):
    path = Path(inputs["file_path"]) / "reference.png"
    if not path.is_file():
        raise ValueError(f"缺少当前版片图 {path}")
    return {"images": [str(path)]}


def panel_result(inputs):
    """Consume the actual Tripo mesh and keep its identity in the loop output."""
    from .garment_native import read_glb_header

    model = inputs["model"]
    if model.get("provider") != "Tripo" or not model.get("task_id"):
        raise ValueError("版片结果需要一份有任务 ID 的 Tripo 几何")
    with Path(model["path"]).open("rb") as stream:
        doc = read_glb_header(stream)
    primitives = [
        p for mesh in doc.get("meshes", []) for p in mesh.get("primitives", [])
    ]
    triangles = [
        p for p in primitives if p.get("mode", 4) == 4 and "POSITION" in p["attributes"]
    ]
    if not triangles:
        raise ValueError("Tripo 版片结果缺少三角面")
    accessors = doc["accessors"]
    materials = doc.get("materials", [])
    report = {
        "task_id": model["task_id"],
        "mesh_primitives": len(triangles),
        "triangle_count": sum(
            accessors[p.get("indices", p["attributes"]["POSITION"])]["count"] // 3
            for p in triangles
        ),
        "uv_primitives": sum("TEXCOORD_0" in p["attributes"] for p in triangles),
        "double_sided_materials": sum(m.get("doubleSided", False) for m in materials),
        "material_count": len(materials),
    }
    return {"model": {**model, "tripo_geometry_receipt": report}, "report": report}


def collect(manifest, work):
    expected = {j["id"]: j for j in manifest["jobs"]}
    sources = {}
    for item in work:
        key = Path(item["element"]).name
        if key not in expected or key in sources or item["state"] != "done":
            raise ValueError(
                f"Tripo 建模任务不完整 {key} · {item.get('error', item['state'])}"
            )
        steps = [n for n in item["nodes"].values() if n["kind"] == "tripo"]
        if len(steps) != 1 or not (steps[0].get("result") or {}).get("model"):
            raise ValueError(f"{key} 缺少 Tripo 模型")
        original = steps[0]["result"]["model"]
        outputs = [
            (step.get("result") or {}).get("model")
            for step in item["nodes"].values()
            if step["kind"] == "garment_panel_result"
        ]
        if outputs:
            if (
                len(outputs) != 1
                or not outputs[0]
                or any(
                    outputs[0].get(field) != original.get(field)
                    for field in ("path", "task_id")
                )
                or not outputs[0].get("tripo_geometry_receipt")
            ):
                raise ValueError(f"{key} 循环输出与 Tripo 源网格不一致")
            sources[key] = outputs[0]
        elif manifest.get("requires_geometry_handoff"):
            raise ValueError(f"{key} 缺少循环内的 Tripo 版片输出")
        else:
            sources[key] = original
    if sources.keys() != expected.keys():
        raise ValueError("Tripo 返回的模型数量与计划不符")
    return sources


def registered_surface(path, target, view, whole, *, align_sleeve_axis=False):
    scene = trimesh.load_scene(path)
    cloud = scene.to_geometry()
    if not isinstance(cloud, trimesh.Trimesh) or not len(cloud.faces):
        raise ValueError("Tripo 任务返回空网格")
    # Tripo's native front is +X; the template uses centimetres, +Y up, +Z front.
    src = np.array(cloud.vertices[:, [2, 1, 0]])
    src[:, 0] *= -1
    frame = FRAMES[view]
    dst = target @ frame
    if align_sleeve_axis:
        # Align the generated sleeve axis to the sewn target in screen space.
        def down_axis(points):
            xy = points[:, :2] - np.median(points[:, :2], axis=0)
            _, basis = np.linalg.eigh(xy.T @ xy)
            axis = basis[:, -1]
            return axis if axis[1] < 0 else -axis

        source_axis, target_axis = down_axis(src), down_axis(dst)
        angle = np.arctan2(target_axis[1], target_axis[0]) - np.arctan2(
            source_axis[1], source_axis[0]
        )
        cosine, sine = np.cos(angle), np.sin(angle)
        src[:, :2] = src[:, :2] @ [[cosine, sine], [-sine, cosine]]
    src_span = np.ptp(src, axis=0)
    dst_span = np.ptp(dst, axis=0)
    if min(src_span[:2]) < 1e-9 or min(dst_span[:2]) < 1e-8:
        raise ValueError("建模结果或目标版片的投影尺寸为零")
    scale = dst_span[:2] / src_span[:2]
    depth_scale = (
        dst_span[2] / max(src_span[2], 1e-9)
        if whole
        else min(
            np.mean(scale),
            (dst_span[2] + min(dst_span[:2]) * 0.18) / max(src_span[2], 1e-9),
        )
    )
    registered = (src - (src.max(0) + src.min(0)) / 2) * [*scale, depth_scale] + (
        dst.max(0) + dst.min(0)
    ) / 2
    tris = registered[cloud.faces]
    centers = tris.mean(axis=1)
    if whole:
        # Surface correspondence in 3D distinguishes front, back and sleeves.
        tree = cKDTree(centers)
        matched = []
        for chunk in np.array_split(dst, max(1, (len(dst) + 999) // 1000)):
            _, nearest = tree.query(chunk, k=min(8, len(tris)))
            candidates = tris[np.asarray(nearest).reshape(len(chunk), -1)]
            close = trimesh.triangles.closest_point(
                candidates.reshape(-1, 3, 3),
                np.repeat(chunk, candidates.shape[1], axis=0),
            ).reshape(len(chunk), -1, 3)
            pick = np.linalg.norm(close - chunk[:, None], axis=2).argmin(axis=1)
            matched.append(close[np.arange(len(chunk)), pick])
        return (np.vstack(matched) - dst) @ frame.T
    # Sample the visible sheet of the generated part at each projected control
    # point. Tripo may cap the back; its hidden side must not enter the cloth.
    tree = cKDTree(centers[:, :2])
    displacement = np.zeros_like(dst)
    supported = np.zeros(len(dst), dtype=bool)
    for ids in np.array_split(np.arange(len(dst)), max(1, (len(dst) + 699) // 700)):
        query = dst[ids, :2]
        _, near = tree.query(query, k=min(48, len(tris)))
        candidates = tris[np.asarray(near).reshape(len(ids), -1)]
        a, b, c = candidates[:, :, 0], candidates[:, :, 1], candidates[:, :, 2]
        u, v = b - a, c - a
        q = query[:, None, :] - a[:, :, :2]

        def cross(x, y):
            return x[:, :, 0] * y[:, :, 1] - x[:, :, 1] * y[:, :, 0]

        det = cross(u, v)
        safe = np.where(abs(det) > 1e-12, det, 1.0)
        s, t = cross(q, v) / safe, cross(u, q) / safe
        inside = (abs(det) > 1e-12) & (s >= -1e-6) & (t >= -1e-6) & (s + t <= 1.000001)
        hits = inside.any(axis=1)
        depth = np.where(
            inside, a[:, :, 2] + u[:, :, 2] * s + v[:, :, 2] * t, -np.inf
        ).max(axis=1)
        supported[ids[hits]] = True
        displacement[ids[hits], 2] = depth[hits] - dst[ids[hits], 2]
    if supported.mean() < 0.15:
        raise ValueError("生成曲面与版片重叠不足，需复查取景或朝向")
    displacement[supported, 2] -= np.median(displacement[supported, 2])
    return displacement @ frame.T


def anchors(root, triangles, labels):
    pinned = set()
    for name in np.unique(labels):
        faces = triangles[labels == name]
        edges = np.sort(
            np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1
        )
        edges, counts = np.unique(edges, axis=0, return_counts=True)
        pinned.update(edges[counts != 2].ravel().tolist())
    # Attachment indices refer to the assembled mesh, including pocket strips
    # with barycentric anchors on triangles inside another panel.
    for filename in ("pocket_stitches.json", "front_flounce.json"):
        path = root / "pattern" / filename
        if path.exists():
            data = json.loads(path.read_text())
            for entry in data if isinstance(data, list) else [data]:
                for key in ("sewn_vertex", "sewn_top_vertices"):
                    pinned.update(entry.get(key, []))
                host = entry.get("host_triangle", [])
                if host:
                    pinned.update(triangles[host].ravel().tolist())
    return np.array(sorted(pinned), dtype=int)


def empty_material_slots(mesh, path):
    """Give each sewn pattern group one stable empty material slot."""
    slots = {
        group: f"MaterialNone{index:02d}"
        for index, group in enumerate(
            dict.fromkeys(face.labels[1] for face in mesh.faces), 1
        )
    }
    for face in mesh.faces:
        obj, group, _, smooth = face.labels
        face.labels = (obj, group, slots[group], smooth)
    mtl = path.with_name(path.stem + "_panels.mtl")
    mtl.write_text(
        "".join(f"newmtl {name}\n\n" for name in slots.values()), encoding="utf-8"
    )
    mesh.libraries = (mtl.name,)
    return slots, np.full((len(mesh.faces), 3), 204, dtype=np.uint8)


def material_slots(mesh, path):
    # Clone the former material definition so the initial appearance, including
    # relative map paths, survives assigning a unique editable slot per panel.
    definitions = {}
    for lib in mesh.libraries:
        block = None
        for line in (path.parent / lib).read_text().splitlines():
            fields = line.split(maxsplit=1)
            if fields and fields[0] == "newmtl":
                block = definitions.setdefault(fields[1], [])
            elif block is not None:
                block.append(line)
    slots, colors, lines = {}, [], []
    for face in mesh.faces:
        obj, group, material, smooth = face.labels
        key = (group, material)
        if key not in slots:
            slot = f"p{len(slots) + 1:03d}_" + re.sub(r"[^a-zA-Z0-9_]+", "_", group)
            block = definitions[material]
            rgb = next(
                (
                    list(map(float, line.split()[1:4]))
                    for line in block
                    if line.split()[:1] == ["Kd"]
                ),
                [0.8, 0.8, 0.8],
            )
            slots[key] = (slot, np.asarray(rgb) * 255)
            lines.extend(["newmtl " + slot, *block, ""])
        slot, rgb = slots[key]
        face.labels = (obj, group, slot, smooth)
        colors.append(rgb)
    mtl = path.with_name(path.stem + "_panels.mtl")
    mtl.write_text("\n".join(lines) + "\n")
    mesh.libraries = (mtl.name,)
    by_panel = {}
    for (group, _), (slot, _) in slots.items():
        by_panel.setdefault(group, []).append(slot)
    return {
        group: values[0] if len(values) == 1 else values
        for group, values in by_panel.items()
    }, np.asarray(colors)


def refine_piece_interiors(mesh, faces, labels, selected, pinned):
    """Insert independent Tripo sampling sites, preserving all sewn boundaries.

    Keep original face IDs for attachment-bearing and boundary triangles. A
    split face retains its ID for the first child, and its other children append.
    """
    eligible = np.isin(labels, selected) & ~np.isin(faces, pinned).any(axis=1)
    indices = np.flatnonzero(eligible)
    if not len(indices):
        return
    original_points = mesh.points
    centers = original_points[faces[indices]].mean(axis=1)
    mesh.points = np.vstack((original_points, centers))
    for idx, point in zip(indices, range(len(original_points), len(mesh.points))):
        old = mesh.faces[idx]
        tex = None
        if all(k is not None for k in old.uv):
            tex = len(mesh.uv)
            mesh.uv.append(np.mean([mesh.uv[k] for k in old.uv], axis=0).tolist())
        normal = None
        if all(k is not None for k in old.normals):
            normal = len(mesh.normals)
            mesh.normals.append(mesh.normals[old.normals[0]])
        children = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            children.append(
                Face(
                    (old.points[a], old.points[b], point),
                    (old.uv[a], old.uv[b], tex),
                    (old.normals[a], old.normals[b], normal),
                    old.labels,
                )
            )
        mesh.faces[idx] = children[0]
        mesh.faces.extend(children[1:])


def regularize_detail(points, faces, vertex_ids, offsets, pinned):
    """Smooth only the transferred displacement on the sewn panel graph."""
    links = np.unique(
        np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0
    )
    edge = np.searchsorted(vertex_ids, links)
    weights = 1 / np.maximum(
        np.linalg.norm(points[links[:, 0]] - points[links[:, 1]], axis=1), 0.15
    )
    neighbor = coo_matrix((weights, edge.T), shape=(len(vertex_ids),) * 2).tocsr()
    neighbor = neighbor + neighbor.T
    denominator = np.asarray(neighbor.sum(1)).ravel()
    fixed = np.isin(vertex_ids, pinned)

    def average(values):
        return (neighbor @ values) / np.maximum(denominator[:, None], 1.0e-8)

    def roughness(values):
        residual = values - average(values)
        inner = residual[~fixed]
        return (
            float(np.sqrt(np.mean(np.sum(inner * inner, axis=1))))
            if len(inner)
            else 0.0
        )

    raw = offsets.copy()
    raw[fixed] = 0
    smoothed = raw.copy()
    for _ in range(9):
        smoothed = 0.22 * raw + 0.78 * average(smoothed)
        smoothed[fixed] = 0
    return smoothed, {
        "neighbor_residual_rms_cm_before": roughness(raw),
        "neighbor_residual_rms_cm_after": roughness(smoothed),
    }


def front_detail_evidence(photo, points):
    """Estimate local photographic relief at front-projected torso vertices."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    from .garment_fit import foreground_image

    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    mask = foreground_image(image)
    if mask is None:
        return None
    image.thumbnail((512, 512))
    y, x = np.where(mask)
    scale = np.ptp(y) / np.ptp(points[:, 1])
    row = y.min() + (points[:, 1].max() - points[:, 1]) * scale
    col = (x.min() + x.max()) * 0.5 + (
        points[:, 0] - (points[:, 0].min() + points[:, 0].max()) * 0.5
    ) * scale
    gray = np.asarray(image.convert("L"), dtype=float)
    relief = gaussian_filter(
        abs(gaussian_filter(gray, 1) - gaussian_filter(gray, 4)), 2
    )
    local = map_coordinates(relief, [row, col], order=1, mode="nearest")
    # A smooth body with visible knit grain still has some pixel contrast.
    # Reserve large offsets for a coherent fold and taper the transition.
    w = np.clip((local - 1.8) / 7, 0, 1)
    return 0.45 * w * w * (3 - 2 * w)


def assemble(inputs, folder, *, preserve_pattern=False):
    manifest = inputs["object"]
    sources = collect(manifest, inputs["work_items"])
    bundle = inputs["asset_files"]
    original = Path(inputs["model"]["path"])
    root = Path(bundle["path"])
    mesh = read_mesh(original, native=True)
    points = mesh.points
    faces = np.array([f.points for f in mesh.faces])
    labels = np.array([f.labels[1] for f in mesh.faces])
    pinned = anchors(root, faces, labels)
    base_vertex_count = len(points)
    if manifest["mode"] == "panels" and not preserve_pattern:
        selected = [j["panel"] for j in manifest["jobs"]]
        refine_piece_interiors(mesh, faces, labels, selected, pinned)
        points = mesh.points
        faces = np.asarray([f.points for f in mesh.faces])
        labels = np.asarray([f.labels[1] for f in mesh.faces])
    height = np.ptp(points[:, 1])
    seam_tree = cKDTree(points[pinned]) if len(pinned) else None
    delta = np.zeros_like(points)
    photo = inputs.get("report", {}).get("reference_pose", {}).get("front_photo")
    evidence = front_detail_evidence(photo, points) if preserve_pattern and photo and Path(photo).is_file() else None
    provenance = {}
    rejected = []
    dest = folder / root.name
    shutil.copytree(root, dest, dirs_exist_ok=True)
    archive = dest / "pattern" / "tripo"
    archive.mkdir(parents=True, exist_ok=True)
    for job in manifest["jobs"]:
        key = job["id"]
        source = sources[key]
        extension = Path(source["path"]).suffix.lower()
        native = archive / (key + extension)
        shutil.copy2(source["path"], native)
        item = next(w for w in inputs["work_items"] if Path(w["element"]).name == key)
        shutil.copy2(Path(item["element"]) / "reference.png", archive / (key + ".png"))
        whole = manifest["mode"] == "whole"
        target_faces = faces if whole else faces[labels == job["panel"]]
        idx = np.unique(target_faces)
        if not len(idx):
            raise ValueError(f"配准时找不到版片 {job['panel']}")
        provenance[key] = {
            **job,
            "task_id": source.get("task_id"),
            "source_model": str(native.relative_to(dest)),
            "reference": str((archive / (key + ".png")).relative_to(dest)),
        }
        if "tripo_geometry_receipt" in source:
            provenance[key]["geometry_receipt"] = source["tripo_geometry_receipt"]
        try:
            offset = registered_surface(
                native,
                points[idx],
                job["view"],
                whole,
                align_sleeve_axis=job.get("align_sleeve_axis", False),
            )
        except ValueError as exc:
            if not preserve_pattern:
                raise
            rejected.append({"id": key, "panel": job["panel"], "reason": str(exc)})
            continue
        length = np.linalg.norm(offset, axis=1)
        limit = (0.018 if preserve_pattern else 0.04) * height
        offset *= np.minimum(1.0, limit / np.maximum(length, 1e-12))[:, None]
        if seam_tree is not None:
            dist = seam_tree.query(points[idx])[0]
            w = np.clip(dist / max(height * 0.025, 1.0e-8), 0, 1)
            offset *= (w * w * (3 - 2 * w))[:, None]
        if preserve_pattern:
            offset, smooth_check = regularize_detail(
                points, target_faces, idx, offset, pinned
            )
            provenance[key]["regularization"] = smooth_check
        if evidence is not None and job.get("view") == "front" and job.get("panel") in ("left_ftorso","right_ftorso"):
            offset *= evidence[idx, None]
            provenance[key]["mean_front_evidence_weight"] = float(evidence[idx].mean())
        delta[idx] = offset
    owner = np.arange(len(faces))
    prior = set(intersections(points, faces, owner))
    base_normals = trimesh.triangles.cross(points[faces])
    weights = np.ones(len(points))
    moving = np.linalg.norm(delta, axis=1) > 1.0e-8
    for _ in range(18):
        trial = points + weights[:, None] * delta
        orientation = np.einsum(
            "ij,ij->i", base_normals, trimesh.triangles.cross(trial[faces])
        )
        flipped = set(np.flatnonzero(orientation <= 0))
        hits = set(intersections(trial, faces, owner))
        bad = flipped | (hits - prior)
        if not bad:
            break
        # Local backtracking keeps a single pocket corner from flattening every
        # other generated piece. Include a one-ring collar around failing faces.
        affected = np.unique(faces[list(bad)])
        adjacent = np.isin(faces, affected).any(axis=1)
        ring = np.unique(faces[adjacent])
        weights[ring] *= 0.7
        weights[affected] *= 0.5
    else:
        if not preserve_pattern:
            raise ValueError(
                "生成曲面配准后引入翻面或新增自交；已保存逐片 Tripo 原模供复核"
            )
        for panel in np.unique(labels[list(bad)]):
            weights[np.unique(faces[labels == panel])] = 0
            rejected.append(
                {"panel": panel, "reason": "局部回贴未通过翻面和新增相交检查"}
            )
        trial = points + weights[:, None] * delta
        orientation = np.einsum(
            "ij,ij->i", base_normals, trimesh.triangles.cross(trial[faces])
        )
        hits = set(intersections(trial, faces, owner))
        if np.any(orientation <= 0) or hits - prior:
            trial, hits = points.copy(), prior
            weights.fill(0)
            rejected.append({"reason": "组合回贴未通过几何检查，采用原缝合底模"})
    strength = float(np.mean(weights[moving])) if np.any(moving) else 0.0
    mesh.points = trial
    if len(pinned) and not np.array_equal(points[pinned], trial[pinned]):
        raise ValueError("版片拼接改变了缝边坐标")
    updated_normals(mesh)
    path = dest / original.relative_to(root)
    assign_slots = empty_material_slots if preserve_pattern else material_slots
    slots, colors = assign_slots(mesh, path)
    write_mesh(path, mesh)
    check = read_mesh(path, native=True)
    if (
        check.faces != mesh.faces
        or not np.array_equal(check.uv, mesh.uv)
        or not np.array_equal(check.normals, mesh.normals)
        or not np.array_equal(check.points, mesh.points)
        or check.libraries != mesh.libraries
    ):
        raise ValueError("拼接 OBJ 版片、材质、面角 UV 或位置回读失败")
    panel_info = {}
    for panel in slots:
        ids = np.flatnonzero(labels == panel)
        ranges = np.split(ids, np.flatnonzero(np.diff(ids) != 1) + 1)
        job = next(
            (
                j["id"]
                for j in manifest["jobs"]
                if manifest["mode"] == "whole" or j["panel"] == panel
            ),
            None,
        )
        distances = np.linalg.norm(
            trial[np.unique(faces[ids])] - points[np.unique(faces[ids])], axis=1
        )
        panel_info[panel] = {
            "slot": slots[panel],
            "source_job": job,
            "face_ranges_zero_based": [[int(r[0]), int(r[-1])] for r in ranges],
            "moved_vertices": int((distances > 1.0e-6).sum()),
            "max_shift_cm": float(distances.max()),
        }
    mapping = {
        "mode": manifest["mode"],
        "reason": manifest["reason"],
        "jobs": provenance,
        "omitted": manifest.get("omitted", []),
        "rejected": rejected,
        "base_mesh_topology_and_uv_preserved": preserve_pattern,
        "panels": panel_info,
        "interior_samples_added": len(points) - base_vertex_count,
        "anchored_vertices": len(pinned),
        "fit_strength": strength,
        "intersecting_faces_before": len(prior),
        "intersecting_faces_after": len(hits),
    }
    write_json(archive / "panels.json", mapping)
    report = {
        **inputs["report"],
        "material_by_panel": slots,
        "geometry_obj": str(path),
        **({"reference_base_obj": str(original)} if preserve_pattern else {}),
        "bounds_cm": np.ptp(trial, axis=0).tolist(),
        "vertices": len(points),
        "triangles": len(faces),
        "self_intersecting_faces": len(hits),
        "tripo_assembly": {
            "mode": manifest["mode"],
            "tasks": len(sources),
            "omitted": len(manifest.get("omitted", [])),
            "rejected": len(rejected),
            "preserved_base_topology_and_uv": preserve_pattern,
            "fit_strength": strength,
            "moved_vertices": int(
                (np.linalg.norm(trial - points, axis=1) > 1.0e-6).sum()
            ),
            "manifest": "pattern/tripo/panels.json",
        },
    }
    write_json(dest / "report.json", report)
    preview = dest / "Previews" / (inputs["model"]["asset_id"] + ".png")
    render(
        preview, trial, faces, colors, np.array(["pocket" in label for label in labels])
    )
    return {
        "model": {
            **inputs["model"],
            "vertex_count": len(points),
            "polygon_count": len(faces),
            "path": str(path),
        },
        "asset_files": {
            **bundle,
            "path": str(dest),
            "primary_file": str(path.relative_to(dest)),
        },
        "images": [str(preview), *inputs["images"][1:]],
        "report": report,
    }


def catalog(inputs, folder):
    """Show the planner the actual A-pose pieces and what can be seen from each side."""
    from PIL import ImageFont

    mesh = read_mesh(inputs["model"]["path"], native=True)
    faces = np.array([face.points for face in mesh.faces])
    names, ids = np.unique([face.labels[1] for face in mesh.faces], return_inverse=True)
    font = ImageFont.load_default(size=15)
    canvas = Image.new("RGB", (850, 2 * 330 + 24 * (len(names) + 1)), "white")
    draw = ImageDraw.Draw(canvas)
    visible = {str(name): {} for name in names}
    for j, (view, frame) in enumerate(FRAMES.items()):
        xyz = mesh.points @ frame
        xy = xyz[:, :2] * [1, -1]
        xy = (xy - (xy.max(0) + xy.min(0)) / 2) * min(
            376 / max(np.ptp(xy[:, 0]), 1e-6), 284 / np.ptp(xy[:, 1])
        ) + [210, 162]
        tile = Image.new("I", (420, 330), 0)
        paint = ImageDraw.Draw(tile)
        polys = np.rint(xy[faces]).astype(int).reshape(-1, 6).tolist()
        order = np.argsort(xyz[faces, 2].mean(1))
        for i in order:
            paint.polygon(polys[i], fill=int(ids[i]) + 1)
        owner = np.asarray(tile)
        palette = np.asarray(
            [
                [242, 242, 242],
                *[
                    [90 + (83 * i) % 150, 85 + (61 * i) % 150, 85 + (107 * i) % 150]
                    for i in range(len(names))
                ],
            ],
            dtype="uint8",
        )
        tile = Image.fromarray(palette[owner])
        paint = ImageDraw.Draw(tile)
        paint.text((8, 5), view, fill="black", font=font)
        for i, name in enumerate(names):
            y, x = np.nonzero(owner == i + 1)
            visible[str(name)][view] = len(x)
            if len(x) >= 65:
                nearest = ((x - x.mean()) ** 2 + (y - y.mean()) ** 2).argmin()
                paint.text(
                    (x[nearest], y[nearest]),
                    str(i + 1),
                    fill="black",
                    stroke_width=2,
                    stroke_fill="white",
                    font=font,
                )
        canvas.paste(tile, (425 * (j % 2), 330 * (j // 2)))
    for i, name in enumerate(names):
        draw.text((6, 660 + i * 24), f"{i + 1}   {name}", fill="black", font=font)
    path = folder / "piece_views.png"
    canvas.save(path)
    # The scale marks are for the planner only. Job images use untouched pixels.
    guides = []
    for i, source in enumerate(inputs["images"]):
        with Image.open(source) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
            image.thumbnail((800, 800))
        width, h = image.size
        padded = ImageOps.expand(image, border=(36, 27, 4, 4), fill="white")
        pen = ImageDraw.Draw(padded)
        for tick in range(11):
            x = 36 + round((width - 1) * tick / 10)
            y = 27 + round((h - 1) * tick / 10)
            pen.text((x - 9, 5), str(tick * 10), fill="black", font=font)
            pen.text((0, y - 8), str(tick * 10), fill="black", font=font)
            for dash in range(0, h, 16):
                pen.line((x, 27 + dash, x, 27 + dash + 2), fill="#6295aa")
            for dash in range(0, width, 16):
                pen.line((36 + dash, y, 36 + dash + 2, y), fill="#6295aa")
        target = folder / f"source_grid_{i + 1}.png"
        padded.save(target)
        guides.append(str(target))
    root = Path(inputs["asset_files"]["path"])
    manifest = root / "manifest.json"
    survey = (
        json.loads(manifest.read_text()).get("survey", {}) if manifest.is_file() else {}
    )
    pattern_plan = root / "pattern" / "plan.json"
    plan = json.loads(pattern_plan.read_text()) if pattern_plan.is_file() else {}
    parameters = plan.get("parameters", {})
    return {
        "images": [*guides, str(path)],
        "report": {
            "panels": names.tolist(),
            "source_count": len(inputs["images"]),
            "geometry_guide": str(path),
            "panel_candidates": visible,
            "source_details": survey.get("details", []),
            "front_open": plan.get("front_open", False),
            "long_sleeve_pattern": bool(parameters.get("meta.upper"))
            and not parameters.get("meta.bottom")
            and parameters.get("sleeve.length", 0) >= 0.72,
            "visibility_unit": "可见像素数，按真实成衣投影，仅作为裁片定位线索。",
        },
    }
