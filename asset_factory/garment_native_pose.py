"""Pose a checked native garment while retaining its reference GLB and primitive bindings."""
import json
import shutil
from pathlib import Path

import numpy as np
import trimesh

from .garment_clearance import clear_parts
from .garment_native import read_glb, write_glb
from .garment_native_folds import accessor, append_vectors, primitive_frames
from .garment_panels import write_json
from .garment_tripo import spread_sleeves


def pose(inputs, params, folder):
    report = dict(inputs["report"])
    model, bundle = inputs["model"], inputs["asset_files"]
    base = Path(bundle["path"])
    paper = json.loads((base / report["sewing_reference"] / "plan.json").read_text())
    pattern = paper["parameters"]
    doc, source = read_glb(Path(model["path"]))
    frames, faces, points, groups, names = [], [], [], [], []
    seen = set()
    count = 0
    for index in doc["scenes"][doc["scene"]]["nodes"]:
        root = doc["nodes"][index]
        world = np.array(root["matrix"]).reshape(4, 4).T
        for primitive, local in primitive_frames(doc, root):
            if id(primitive) in seen:
                raise ValueError("共用网格实例无法独立展开，请先分离实例")
            seen.add(id(primitive))
            frame = world @ local
            vertices = accessor(doc, source, primitive["attributes"]["POSITION"])
            indices = (accessor(doc, source, primitive["indices"]).ravel() if "indices" in primitive
                       else np.arange(len(vertices))).astype(np.int64).reshape(-1, 3)
            points.append(trimesh.transform_points(vertices, frame))
            faces.append(indices + count)
            groups.append(np.full(len(indices), len(frames), np.int32))
            part = next(p for p in report["parts"]
                        if p["material"] == doc["materials"][primitive["material"]]["name"])
            names.append("|".join(filter(None, (part["provider_mesh"], part["material"], part["provider_material"]))).lower())
            frames.append((primitive, frame, indices))
            count += len(vertices)

    original = np.vstack(points)
    triangles = np.vstack(faces)
    posed = original
    sleeve = {"status": "not_applicable"}
    if pattern.get("meta.upper") and not pattern.get("sleeve.sleeveless"):
        candidate, sleeve = spread_sleeves(trimesh.Trimesh(original, triangles, process=False))
        if candidate is not None:
            from .cloth_ops import intersections
            _, first, inverse = np.unique(original, axis=0, return_index=True, return_inverse=True)
            tri = inverse[triangles]
            owners = np.arange(len(tri))
            before = set(intersections(original[first], tri, owners))
            after = set(intersections(candidate.vertices[first], tri, owners))
            sleeve["new_intersecting_faces"] = len(after - before)
            if after - before:
                sleeve["status"] = "retained_after_geometry_check"
            else:
                posed = candidate.vertices
    mode = params["parts"]
    legs = mode == "裤腿与吊坠" or (mode == "自动" and pattern.get("meta.bottom") == "Pants")
    result, audit = clear_parts(posed, triangles, (np.asarray(names), np.concatenate(groups)),
                                params["gap_percent"] / 100, legs=legs, trim_name=params["pendant_group"].strip())
    moved = np.linalg.norm(result - original, axis=1) > 1e-9
    report.update(sleeve_pose=sleeve, clearance=audit, pose_moved_vertices=int(moved.sum()))
    write_json(folder / "clearance.json", {"sleeves": sleeve, **audit})
    if not moved.any():
        return {"model": model, "asset_files": bundle, "report": report}

    # Keep the entire original binary prefix. Only moved primitives get new
    # position and normal accessors. Index buffers and UV seams stay shared.
    binary = bytearray(source)
    start = 0
    for (primitive, frame, indices), verts in zip(frames, points):
        stop = start + len(verts)
        if moved[start:stop].any():
            local = trimesh.transform_points(result[start:stop], np.linalg.inv(frame))
            attrs = primitive["attributes"]
            attrs["POSITION"] = append_vectors(doc, binary, local)
            if "NORMAL" in attrs:
                attrs["NORMAL"] = append_vectors(doc, binary, trimesh.Trimesh(local, indices, process=False).vertex_normals)
        start = stop
    dest = folder / "garment"
    shutil.copytree(base, dest)
    output = dest / "garment_apose.glb"
    doc["buffers"][0]["byteLength"] = len(binary)
    write_glb(output, doc, binary)
    checked, buf = read_glb(output)
    if checked != doc or buf[:len(source)] != source:
        raise ValueError("姿态输出的原始属性或材质绑定回读失败")
    report.update(reference_model=bundle["primary_file"], pose_model=output.name, assembly_pose="post_comparison")
    write_json(dest / "parts.json", report)
    return {"model": {**model, "path": str(output)}, "asset_files": {"path": str(dest), "primary_file": output.name},
            "report": report}
