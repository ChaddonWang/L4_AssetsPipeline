"""Apply the sole planner's view-space fold guides to the assembled Tripo parts."""

import os
import shutil
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import maximum_filter

from .garment_native import read_glb, write_glb
from .garment_panels import write_json
from .garment_wrinkles import CAMERAS, fold_profile, read_guides


def accessor(doc, data, index):
    a = doc["accessors"][index]
    view = doc["bufferViews"][a["bufferView"]]
    types = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}
    dtype = np.dtype(types[a["componentType"]])
    cols = {"VEC3": 3, "VEC2": 2, "SCALAR": 1}[a["type"]]
    if "sparse" in a or a.get("normalized"):
        raise ValueError("褶皱节点需要普通浮点顶点和整型面索引")
    return np.ndarray(
        (a["count"], cols),
        dtype=dtype,
        buffer=data,
        offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
        strides=(view.get("byteStride", cols * dtype.itemsize), dtype.itemsize),
    )


def primitive_frames(doc, root):
    def visit(i, transform):
        n = doc["nodes"][i]
        if "matrix" in n:
            m = np.asarray(n["matrix"]).reshape(4, 4).T
        else:
            x, y, z, w = n.get("rotation", [0, 0, 0, 1])
            m = trimesh.transformations.quaternion_matrix([w, x, y, z])
            m[:3, :3] *= np.asarray(n.get("scale", [1, 1, 1]))
            m[:3, 3] = n.get("translation", [0, 0, 0])
        frame = transform @ m
        if "mesh" in n:
            for p in doc["meshes"][n["mesh"]]["primitives"]:
                yield p, frame
        for child in n.get("children", []):
            yield from visit(child, frame)

    for child in root["children"]:
        yield from visit(child, np.eye(4))


def append_vectors(doc, data, values):
    v = np.asarray(values, dtype="<f4")
    data.extend(b"\0" * (-len(data) % 4))
    doc["bufferViews"].append(
        {"buffer": 0, "byteOffset": len(data), "byteLength": v.nbytes, "target": 34962}
    )
    doc["accessors"].append(
        {
            "bufferView": len(doc["bufferViews"]) - 1,
            "componentType": 5126,
            "type": "VEC3",
            "count": len(v),
            "min": v.min(0).tolist(),
            "max": v.max(0).tolist(),
        }
    )
    data.extend(v.tobytes())
    return len(doc["accessors"]) - 1


def apply_part(doc, source, binary, root, scale, guides):
    items = list(primitive_frames(doc, root))
    origin = trimesh.transformations.rotation_matrix(-np.pi / 2, (0, 1, 0))
    origin[:3, :3] *= scale * 100  # metres to photographed part-space in centimetres
    chunks, triangles, frames = [], [], []
    count = 0
    for prim, frame in items:
        frame = origin @ frame
        v = accessor(doc, source, prim["attributes"]["POSITION"])
        f = (
            accessor(doc, source, prim["indices"]).ravel()
            if "indices" in prim
            else np.arange(len(v))
        ).reshape(-1, 3)
        triangles.append(f.astype(np.int64) + count)
        chunks.append(trimesh.transform_points(v, frame))
        frames.append(frame)
        count += len(v)
    points, faces = np.vstack(chunks), np.vstack(triangles)
    delta = np.zeros_like(points)
    for view in {g["view"] for g in guides}:
        basis = np.array(CAMERAS[view])
        coords = points @ basis.T
        xy, depth = coords[:, :2], coords[:, 2]
        low, span = xy.min(0), np.ptp(xy, axis=0)
        cell = max(0.35, span.max() / 320)
        bins = ((xy - low) / cell).astype(int)
        surface = np.full(bins.max(0) + 1, -np.inf)
        np.maximum.at(surface, tuple(bins.T), depth)
        top = maximum_filter(surface, size=3)[tuple(bins.T)]
        visible = np.clip(1 - (top - depth) / (2 * cell), 0, 1)
        # Protect silhouette, armhole attachments and open ends.
        edge = np.minimum(xy - low, low + span - xy).min(1)
        weights = np.clip(edge / 1.2, 0, 1) * visible
        for guide in (g for g in guides if g["view"] == view):
            delta += fold_profile((xy, span, weights), guide)[:, None] * basis[2]
    a, b, c = points[faces].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    # Taper or discard a stroke which would reverse a previously valid face.
    for strength in (1.0, 0.5, 0.25, 0.125, 0.0):
        trial = points + strength * delta
        a, b, c = trial[faces].transpose(1, 0, 2)
        if not np.any(np.einsum("ij,ij->i", normal, np.cross(b - a, c - a)) < -1.0e-14):
            break
    moved = np.linalg.norm(trial - points, axis=1)
    if moved.max() > 1.0e-7:
        start = 0
        for (prim, _), frame, v, f in zip(items, frames, chunks, triangles):
            end = start + len(v)
            if moved[start:end].max() > 1.0e-7:
                new = trimesh.transform_points(trial[start:end], np.linalg.inv(frame))
                prim["attributes"]["POSITION"] = append_vectors(doc, binary, new)
                if "NORMAL" in prim["attributes"]:
                    normals = trimesh.Trimesh(
                        new, f - start, process=False
                    ).vertex_normals
                    prim["attributes"]["NORMAL"] = append_vectors(doc, binary, normals)
                prim["attributes"].pop(
                    "TANGENT", None
                )  # authored tangents belong to the source positions
            start = end
    return {
        "guides": len(guides),
        "applied_strength": strength,
        "vertices_over_0_1mm": int((moved > 0.01).sum()),
        "peak_mm": round(float(moved.max() * 10), 3),
        "flipped_faces": 0,
    }


def finish(inputs, folder):
    report = dict(inputs["report"])
    plan = report["plan"]
    jobs = {j["id"]: j for j in plan["jobs"]}
    model, bundle = inputs["model"], inputs["asset_files"]
    original = Path(model["path"])
    doc, source = read_glb(original)
    binary = bytearray(source)
    roots = {n["name"]: n for n in (doc["nodes"][i] for i in doc["scenes"][0]["nodes"])}
    audit = {}
    for item in report["sources"]:
        key = item["id"]
        guides = read_guides({"guides": jobs[key].get("fold_guides", [])})
        audit[key] = (
            apply_part(
                doc, source, binary, roots[key], item["placement"]["scale"], guides
            )
            if guides
            else {"guides": 0, "vertices_over_0_1mm": 0, "peak_mm": 0}
        )
    write_json(folder / "folds.json", audit)
    report["folds"] = audit
    if not any(part["peak_mm"] for part in audit.values()):
        return {"model": model, "asset_files": bundle, "report": report}
    root = folder / "garment"
    root.mkdir()

    def link(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)

    shutil.copytree(original.parent / "tripo", root / "tripo", copy_function=link)
    final = root / "garment_apose_detail.glb"
    doc["buffers"][0]["byteLength"] = len(binary)
    write_glb(final, doc, binary)
    scene = trimesh.load_scene(final, process=False)
    surface = scene.to_geometry()
    if len(surface.faces) != report["triangles"]:
        raise ValueError("褶皱后 GLB 面数回读不一致")
    reread, _ = read_glb(final)
    if reread["materials"] != doc["materials"]:
        raise ValueError("褶皱后材质槽回读不一致")
    comparison = root / "comparison_geometry.obj"
    comparison.write_text(
        trimesh.exchange.obj.export_obj(
            surface, include_texture=False, include_color=False
        )
    )
    report.update(geometry_obj=str(comparison), before_folds_glb=str(original))
    write_json(root / "parts.json", report)
    return {
        "model": {**model, "path": str(final)},
        "asset_files": {"path": str(root), "primary_file": final.name},
        "report": report,
    }
