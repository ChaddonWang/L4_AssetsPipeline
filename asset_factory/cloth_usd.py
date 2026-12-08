"""Export an inspected cloth mesh package for geometry handoff."""
import json
from pathlib import Path
from urllib.parse import quote
from shutil import copytree
from tempfile import TemporaryDirectory

import numpy as np
from pxr import Sdf, Usd, UsdGeom, UsdShade

from .cloth_fbx import prepare_delivery
from .cloth_mesh import normal, unit
from .cloth_source import texture_source
from .nucleus import download_directory
from .raw_usd import _identifier, _material, _mesh


def meters_z_up(vectors, scale=1, *, source_front_axis=""):
    values = np.asarray(vectors, dtype=float)[:, [0, 2, 1]].copy()
    if source_front_axis == "+Z":
        # Rotate 180° around USD Z so the confirmed front faces +Y.
        values[:, 0] *= -1
    else:
        values[:, 1] *= -1
    return values * scale


def export(inputs, params, folder, credentials=None):
    meshes, report = prepare_delivery(inputs, params)
    asset_id = report["asset_id"]
    root = "/" + _identifier(asset_id)
    output = Path(folder) / "delivery"
    if output.exists():
        raise ValueError("服装交付目录已存在，请使用独立的运行目录")
    primary_file = asset_id + ".usdc"
    report.update(units="m", up_axis="Z", simulation_ready=False)
    front = params.get("source_front_axis", "")
    if front not in ("", "+Z", "-Z", "unknown"):
        raise ValueError(f"不支持的原料服装正面轴：{front}")
    if front:
        report["front_orientation"] = {"source_axis": front, "usd_axis": "+Y" if front != "unknown" else "unknown"}
    with TemporaryDirectory(prefix="usd-", dir=folder) as temp:
        delivery = Path(temp) / "delivery"
        delivery.mkdir()
        textures = delivery / "textures"
        texture_path = params.get("texture_directory", "")
        location = texture_source(inputs.get("raw", {}), texture_path)
        if location.startswith("omniverse://"):
            download_directory(location, textures, credentials, allow_missing=not texture_path)
        elif location and (texture_path or Path(location).is_dir()):
            source = Path(location).expanduser()
            if not source.is_dir():
                raise ValueError(f"本地贴图目录不存在：{source}")
            if source.is_symlink() or any(path.is_symlink() for path in source.rglob("*")):
                raise ValueError(f"本地贴图目录包含符号链接：{source}")
            copytree(source, textures)
        else:
            textures.mkdir()
        report["texture_file_count"] = sum(path.is_file() for path in textures.rglob("*"))
        geometry = Usd.Stage.CreateNew(str(delivery / primary_file))
        component = UsdGeom.Xform.Define(geometry, root)
        geometry.SetDefaultPrim(component.GetPrim())
        Usd.ModelAPI(component).SetKind("component")
        UsdGeom.SetStageMetersPerUnit(geometry, 1.)
        UsdGeom.SetStageUpAxis(geometry, UsdGeom.Tokens.z)
        UsdGeom.Scope.Define(geometry, root + "/Geometry")
        checks = {}
        for role, source in meshes.items():
            prim_path = root + "/Geometry/" + _identifier(asset_id + "_" + role)
            points = meters_z_up(source.points, .01, source_front_axis=front)
            counts = [len(face.points) for face in source.faces]
            indices = [index for face in source.faces for index in face.points]
            normal_vectors = []
            corners = []
            material_faces = {}
            for index, face in enumerate(source.faces):
                face_normal = unit(normal(source.points[list(face.points)]).reshape(1, 3))[0]
                normal_vectors.extend(source.normals[i] if i is not None else face_normal for i in face.normals)
                corners.extend(None if i is None else source.uv[i][:2] for i in face.uv)
                material_faces.setdefault(face.labels[2], []).append(index)
            if role == "high":
                report["visual_materials"] = sorted(label for label in material_faces if label)
            uv = None if any(value is None for value in corners) else corners
            normals = meters_z_up(unit(np.asarray(normal_vectors)), source_front_axis=front)
            mesh = _mesh(geometry, prim_path, points, counts, indices, uv, normals, face_varying=True)
            towel_visual = role == "high" and inputs.get("raw", {}).get("sheet_front") == "+Y"
            if towel_visual:
                maps = {}
                for suffix, slots in (("diffuse", {"diffuseColor": "rgb"}), ("normal", {"normal": "rgb"}),
                                      ("orm", {"occlusion": "r", "roughness": "g", "metallic": "b"})):
                    image = textures / f"{asset_id}_{suffix}.png"
                    if image.is_file():
                        maps.update({slot: (image.relative_to(delivery).as_posix(), channel)
                                     for slot, channel in slots.items()})
                if maps:
                    material = _material(geometry, root + "/Materials/towel_material", {"textures": maps}, None)
                    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            mesh.CreateDoubleSidedAttr(towel_visual)
            mesh.CreatePurposeAttr("render" if role == "high" else "guide")
            if role != "high":
                mesh.CreateVisibilityAttr("invisible")
            for index, (label, faces) in enumerate(material_faces.items()):
                if not label:
                    continue
                subset = UsdGeom.Subset.CreateGeomSubset(mesh, f"material_{index}", "face", faces, "sourceMaterial")
                subset.GetPrim().SetCustomDataByKey("sourceMaterial", label)
            checks[prim_path] = points, counts, indices, uv, normals
        attachment = inputs.get("attachment", {})
        if attachment.get("required"):
            if (not attachment.get("passed") or not attachment.get("pairs")
                    or attachment.get("source_model") != inputs["sim"]["path"]):
                raise ValueError("连接点对须来自本次最终 Sim")
            attach_path = root + "/Attachments/fold"
            UsdGeom.Scope.Define(geometry, root + "/Attachments")
            prim = geometry.DefinePrim(attach_path, "OmniPhysicsVtxVtxAttachment")
            pairs = np.asarray(attachment["pairs"])
            stiffness = float(attachment["stiffness"])
            if (pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype.kind not in "iu"
                    or pairs.min() < 0 or pairs.max() >= len(meshes["sim"].points)
                    or np.any(pairs[:,0] == pairs[:,1]) or not np.isfinite(stiffness) or stiffness <= 0):
                raise ValueError("无效的软连接点对或刚度")
            sim_path = root + "/Geometry/" + _identifier(asset_id + "_sim")
            for side in (0, 1):
                prim.CreateRelationship(f"omniphysics:src{side}", custom=False).SetTargets([sim_path])
                prim.CreateAttribute(f"omniphysics:vtxIndicesSrc{side}", Sdf.ValueTypeNames.IntArray,
                                     custom=False).Set(pairs[:,side].tolist())
            prim.CreateAttribute("omniphysics:stiffness", Sdf.ValueTypeNames.Float, custom=False).Set(stiffness)
        geometry.GetRootLayer().Save()
        reopened = Usd.Stage.Open(str(delivery / primary_file))
        if reopened.GetRootLayer().subLayerPaths or reopened.GetCompositionErrors():
            raise ValueError("USDC 必须为可独立读取的单层文件")
        for path, (points, counts, indices, uv, normals) in checks.items():
            mesh = UsdGeom.Mesh.Get(reopened, path)
            if (list(mesh.GetFaceVertexCountsAttr().Get()) != counts
                    or list(mesh.GetFaceVertexIndicesAttr().Get()) != indices
                    or not np.array_equal(np.asarray(mesh.GetPointsAttr().Get()), points.astype(np.float32))
                    or not np.array_equal(np.asarray(mesh.GetNormalsAttr().Get()), normals.astype(np.float32))):
                raise ValueError(f"USD 网格回读失败: {path}")
            if uv is not None:
                st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
                if not np.array_equal(np.asarray(st.Get()), np.asarray(uv, dtype=np.float32)):
                    raise ValueError(f"USD UV 回读失败: {path}")
        if attachment.get("required"):
            prim = reopened.GetPrimAtPath(attach_path)
            for side in (0, 1):
                if (prim.GetRelationship(f"omniphysics:src{side}").GetTargets() != [Sdf.Path(sim_path)]
                        or list(prim.GetAttribute(f"omniphysics:vtxIndicesSrc{side}").Get()) != pairs[:,side].tolist()):
                    raise ValueError("USD 软连接目标或点序回读失败")
            if prim.GetAttribute("omniphysics:stiffness").Get() != np.float32(stiffness):
                raise ValueError("USD 软连接刚度回读失败")
            report["attachment"] = {"authored_pairs": len(pairs), "native_roundtrip": True, "solver_tested": False}
        report["native_usd_roundtrip_verified"] = True
        geometry.GetRootLayer().customLayerData = {
            "clothReport": json.dumps(report, ensure_ascii=False),
            **({"clothFrontAxis": report["front_orientation"]["usd_axis"]} if front else {}),
        }
        geometry.GetRootLayer().Save()
        entries = [
            {"path": item.relative_to(delivery).as_posix(), "directory": item.is_dir(), "status": "ready"}
            for item in sorted(delivery.rglob("*"))
        ]
        delivery.rename(output)
    raw = inputs.get("raw", {})
    source_root = ""
    if uri := raw.get("source_uri"):
        if raw.get("asset_id"):
            source_root = uri.rsplit("/", 2)[0]
    elif source := raw.get("source_path"):
        if Path(source).parent.name == "3d_raw":
            source_root = str(Path(source).parent.parent)
    intermediate = source_root.rstrip("/") + "/" + quote(asset_id) if source_root else ""
    return {"asset_files": {"path": str(output), "primary_file": primary_file, "status": "geometry_ready",
                            "entries": entries, "intermediate_directory": intermediate,
                            **({"source_asset_root": source_root} if source_root else {})},
            "report": report}
