"""Read the grouped FBX handoff without welding control points or triangulating High."""
from pathlib import Path
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from pxr import UsdGeom, UsdShade

from .cloth_fbx import compile_sdk_tool
from .raw_usd import _identifier, _material, _mesh


GROUPS = {
    "group_simmesh": {"sim": "sim"},
    "group_visualmesh": {"high": "high", "low": "low"},
    "group_viusalmesh": {"high": "high", "low": "low"},
    "group_low": {"low": "low"},
    "group_bindmesh": {"high": "bind_high", "sim": "bind_sim"},
    "group_posemesh": {"high": "pose_high", "sim": "pose_sim"},
}
SLOTS = (("diffuseColor", "rgb"), ("normal", "rgb"), ("bump", "r"),
         ("emissiveColor", "rgb"), ("opacity", "r"))
TEXTURE_SUFFIXES = {".png", ".jpg", ".jpeg", ".exr"}


def read_records(path):
    with path.open(encoding="utf-8") as stream:
        scale, axis, sign = stream.readline().split()
        scale = float(scale)
        if not np.isfinite(scale) or scale <= 0 or axis not in ("1", "2", "3") or sign not in ("-1", "1"):
            raise ValueError("FBX 单位或上轴无效")
        meshes = {}
        for line in stream:
            node, group, name, points, faces, uv_sets, materials = shlex.split(line)
            role = GROUPS.get(group.casefold(), {}).get(name.casefold().rsplit("_", 1)[-1])
            if role is None or role in meshes:
                raise ValueError(f"无法确定或已有重复 FBX 网格角色：{node}")
            origin, *axes = np.fromstring(stream.readline(), sep=" ").reshape(4, 3)
            transform = np.asarray(axes)
            determinant = np.linalg.det(transform)
            if not np.isfinite(determinant) or abs(determinant) < 1e-12:
                raise ValueError(f"FBX 网格变换不可逆：{node}")
            rows = [shlex.split(stream.readline()) for _ in range(int(materials))]
            local = np.asarray([stream.readline().split() for _ in range(int(points))], dtype=float)
            points = (local @ transform + origin) * scale
            counts, assignments, corners = [], [], []
            for _ in range(int(faces)):
                count, material = map(int, stream.readline().split())
                counts.append(count)
                assignments.append(material)
                polygon = [stream.readline().split() for _ in range(count)]
                corners.extend(polygon if determinant > 0 else polygon[::-1])
            corners = np.asarray(corners, dtype=float)
            normals = None
            if np.all(corners[:, 1]):
                normals = corners[:, 2:5] @ np.linalg.inv(transform).T
                lengths = np.linalg.norm(normals, axis=1)
                if not np.isfinite(lengths).all() or np.any(lengths == 0):
                    raise ValueError(f"FBX 法线无效：{node}")
                normals /= lengths[:, None]
            uv = corners[:, 6:8] if np.all(corners[:, 5]) else None
            meshes[role] = {"path": node, "points": points, "counts": np.asarray(counts),
                            "indices": corners[:, 0].astype(int), "normals": normals, "uv": uv,
                            "uv_sets": int(uv_sets), "materials": rows, "assignments": np.asarray(assignments)}
    return meshes, {"meters_per_unit": scale, "up_axis": ("-" if sign == "-1" else "") + "XYZ"[int(axis) - 1]}


def read_fbx(source, folder):
    log_path = folder / "surface_fbx.log"
    with TemporaryDirectory(dir=folder, prefix="fbx-sdk-") as working:
        working = Path(working)
        records = working / "meshes.txt"
        staged = working / "input.fbx"
        shutil.copyfile(source, staged)
        with log_path.open("w", encoding="utf-8") as log:
            try:
                binary = compile_sdk_tool("surface_fbx_sdk", working, log)
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"FBX 读取器编译失败，详见 {log_path}") from exc
            result = subprocess.run([str(binary), staged.name, records.name],
                                    cwd=working, text=True, capture_output=True)
            log.write(result.stderr)
        if result.returncode:
            raise ValueError(f"FBX 原生读取失败：{result.stderr.strip() or log_path}")
        return read_records(records)


def texture_path(files, paths):
    filenames = [item.replace("\\", "/").casefold() for item in paths if item]
    matches = [file for file in files if any(file.name.casefold() == Path(name).name for name in filenames)]
    if len(matches) > 1:
        raise ValueError(f"FBX 贴图名称有多个匹配项：{filenames}")
    if not matches:
        raise ValueError(f"FBX 引用的贴图缺失：{filenames}")
    return matches[0]


def add_materials(stage, root, high, data, asset, files, textures):
    files = [file for file in files if file.suffix.lower() in TEXTURE_SUFFIXES]
    material_rows = data["materials"] or [["Fabric", ".6", ".6", ".6", *([""] * 10)]]
    assignments = data["assignments"]
    if not data["materials"]:
        assignments = np.zeros_like(assignments)
    if np.any(assignments < 0) or np.any(assignments >= len(material_rows)):
        raise ValueError("High 的逐面 FBX 材质索引不完整")
    names = []
    used_materials = np.unique(assignments)
    for index in used_materials:
        label, r, g, b, *links = material_rows[index]
        name = _identifier(label)
        definition = {"colors": {"diffuseColor": list(map(float, (r, g, b)))}, "textures": {}}
        maps = definition["textures"]
        for (slot, channel), paths in zip(SLOTS, zip(links[::2], links[1::2])):
            if any(paths):
                if slot == "bump":
                    raise ValueError("FBX 高度凹凸贴图需要明确的转换依据")
                maps[slot] = (texture_path(files, paths), channel)
        for suffix, channels in (
            ("diffuse", (("diffuseColor", "rgb"),)),
            ("normal", (("normal", "rgb"),)),
            ("orm", (("occlusion", "r"), ("roughness", "g"), ("metallic", "b"))),
        ):
            prefixes = {label.casefold()}
            if len(material_rows) == 1:
                prefixes.add(asset.casefold())
            matches = [file for file in files if file.stem.casefold() in {f"{prefix}_{suffix}" for prefix in prefixes}]
            if len(matches) > 1:
                raise ValueError(f"FBX 材质 {label} 的 {suffix} 贴图有多个候选")
            if matches:
                for slot, channel in channels:
                    if slot not in maps:
                        maps[slot] = (matches[0], channel)
                        if slot == "diffuseColor":
                            definition["colors"].pop(slot, None)
        if maps and (data["uv"] is None or data["uv_sets"] != 1):
            raise ValueError(f"FBX 材质 {label} 需要一个完整且明确的 High UV 集")
        if name in names:
            raise ValueError(f"FBX High 材质名冲突：{name}")
        material = _material(stage, f"{root}/Materials/{name}", definition, textures)
        names.append(name)
        if len(names) == 1:
            UsdShade.MaterialBindingAPI.Apply(high.GetPrim()).Bind(material)
        if len(used_materials) > 1:
            subset = UsdGeom.Subset.CreateGeomSubset(
                high, f"material_{index}", "face", np.flatnonzero(assignments == index).tolist(), "materialBind")
            UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)
    return names


def build_handoff(stage, asset, source, files, textures, folder):
    from .surface_asset import mesh_data

    meshes, source_units = read_fbx(source, folder)
    if not {"high", "sim"} <= meshes.keys():
        raise ValueError("FBX 缺少分组下的最终 High 或 Sim")
    for prefix in ("bind_", "pose_"):
        if (prefix + "sim" in meshes) != (prefix + "high" in meshes):
            raise ValueError(f"FBX {prefix.rstrip('_')} 组需要配对的 High 与 Sim")
        for role in ("sim", "high"):
            if variant := meshes.get(prefix + role):
                base = meshes[role]
                if (len(variant["points"]) != len(base["points"]) or any(
                        not np.array_equal(variant[key], base[key]) for key in ("counts", "indices"))):
                    raise ValueError(f"FBX {variant['path']} 点数或面索引顺序与 {role} 不一致")
    root = str(stage.GetDefaultPrim().GetPath())
    evidence = {}
    for role, data in meshes.items():
        evidence[role] = {"source": data["path"], "points": len(data["points"]), "faces": len(data["counts"]),
                          "face_sizes": np.unique(data["counts"]).tolist(), "has_uv": data["uv"] is not None}
        if role.startswith("pose_"):
            evidence[role]["matches_geometry"] = bool(np.array_equal(data["points"], meshes[role[5:]]["points"]))
            continue
        mesh = _mesh(stage, f"{root}/Geometry/{asset}_{role}", data["points"], data["counts"], data["indices"],
                     data["uv"], data["normals"], face_varying=True)
        mesh_data(mesh)
        if role == "high":
            names = add_materials(stage, root, mesh, data, asset, files, textures)
    return {"source_units": source_units, "roles": evidence, "visual_materials": names,
            "bind_pose": "explicit" if "bind_sim" in meshes else "mesh_points"}
