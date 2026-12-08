"""Raw format conversion only: no repair, remesh, simulation or generated LODs."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import re
import shlex

import numpy as np
from pxr import Gf, Sdf, Tf, Usd, UsdGeom, UsdShade, Vt


class Textures:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.copied = {}

    def data(self, data, name):
        from PIL import Image
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
        except Exception as exc:
            raise ValueError(f"必要贴图无效或格式无法验证: {name}") from exc
        digest = hashlib.sha256(data).hexdigest()
        suffix = Path(name).suffix.lower() or ".png"
        stem = re.sub(r"[^A-Za-z0-9_]", "_", Path(name).stem)[:50] or "texture"
        filename = f"{stem}_{digest[:12]}{suffix}"
        key = (digest, suffix)
        if key not in self.copied:
            self.directory.mkdir(parents=True, exist_ok=True)
            output = self.directory / filename
            output.write_bytes(data)
            self.copied[key] = output
        return "./" + self.directory.name + "/" + self.copied[key].name

    def file(self, path):
        path = Path(path)
        if not path.is_file():
            from pxr import Ar
            resolved = Ar.GetResolver().Resolve(str(path))
            asset = Ar.GetResolver().OpenAsset(resolved) if resolved else None
            if asset is None:
                raise ValueError(f"必要贴图丢失，已停止: {path.name}")
            if asset.GetSize() > 256 * 1024 ** 2:
                raise ValueError("单张贴图超过 256 MiB")
            return self.data(bytes(asset.GetBuffer()), path.name.rstrip("]"))
        if path.stat().st_size > 256 * 1024 ** 2:
            raise ValueError("单张贴图超过 256 MiB")
        return self.data(path.read_bytes(), path.name)

    def image(self, image, name):
        output = io.BytesIO()
        image.save(output, format="PNG")
        return self.data(output.getvalue(), name + ".png")


def _identifier(name):
    return Tf.MakeValidIdentifier(re.sub(r"[^A-Za-z0-9_]", "_", str(name))) or "mesh"


def _material(stage, path, values, texture_store):
    UsdGeom.Scope.Define(stage, str(Sdf.Path(path).GetParentPath()))
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for name, value in values.get("colors", {}).items():
        shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*value[:3]))
    for name, value in values.get("scalars", {}).items():
        if not np.isfinite(value):
            raise ValueError("材质含无效数值")
        shader.CreateInput(name, Sdf.ValueTypeNames.Float).Set(float(value))
    maps = values.get("textures", {})
    if maps:
        uv = UsdShade.Shader.Define(stage, path + "/UVReader")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    for index, (name, description) in enumerate(maps.items()):
        source, channel = description
        if texture_store is None:
            texture_path = str(source)  # Already staged relative to this USD layer.
        elif isinstance(source, (str, Path)):
            texture_path = texture_store.file(source)
        else:
            texture_path = texture_store.image(source, name)
        texture = UsdShade.Shader.Define(stage, path + f"/Texture_{index}")
        texture.CreateIdAttr("UsdUVTexture")
        texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture_path))
        texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB" if name in ("diffuseColor", "emissiveColor") else "raw")
        if name == "normal":
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
            texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
        elif channel == "rgb":
            factor = values.get("colors", {}).get(name, (1, 1, 1))
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*factor[:3], 1))
        elif name in values.get("scalars", {}):
            scale = [1., 1., 1., 1.]
            scale["rgba".index(channel)] = float(values["scalars"][name])
            texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
        kind = Sdf.ValueTypeNames.Color3f if channel == "rgb" else Sdf.ValueTypeNames.Float
        texture.CreateOutput(channel, kind)
        shader.CreateInput(name, Sdf.ValueTypeNames.Normal3f if name == "normal" else kind).ConnectToSource(texture.ConnectableAPI(), channel)
    return material


def _mesh(stage, path, points, counts, indices, uv=None, normals=None, *, face_varying=False):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    counts, indices = np.asarray(counts, dtype=np.int32), np.asarray(indices, dtype=np.int32)
    if (not len(points) or not len(counts) or not np.isfinite(points).all() or np.any(counts < 3)
            or counts.sum() != len(indices) or np.any(indices < 0) or np.any(indices >= len(points))):
        raise ValueError("源模型点、面或索引无效，已停止")
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(counts.tolist())
    mesh.CreateFaceVertexIndicesAttr(indices.tolist())
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateOrientationAttr("rightHanded")
    mesh.CreateExtentAttr([Gf.Vec3f(*points.min(axis=0)), Gf.Vec3f(*points.max(axis=0))])
    interpolation = "faceVarying" if face_varying else "vertex"
    for data, width, label in ((uv, 2, "UV"), (normals, 3, "法线")):
        if data is not None:
            array = np.asarray(data, dtype=float)
            expected = len(indices) if face_varying else len(points)
            if array.shape != (expected, width) or not np.isfinite(array).all():
                raise ValueError(f"源模型{label}无效")
    if uv is not None:
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, interpolation)
        st.Set(Vt.Vec2fArray.FromNumpy(np.asarray(uv, dtype=np.float32)))
    if normals is not None:
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, dtype=np.float32)))
        mesh.SetNormalsInterpolation(interpolation)
    return mesh


def _obj_materials(source):
    from .cloth_mesh import read_mesh
    mesh = read_mesh(source, native=True)
    materials = {}
    for library in mesh.libraries:
        path = source.parent / library
        if not path.is_file():
            raise ValueError(f"必要材质文件丢失: {library}")
        current = None
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            tokens = shlex.split(line, comments=True, posix=True)
            if not tokens:
                continue
            key, *value = tokens
            if key == "newmtl":
                current = materials.setdefault(" ".join(value), {"colors": {}, "scalars": {}, "textures": {}})
            elif current is not None:
                if key in ("Kd", "Ke") and len(value) >= 3:
                    current["colors"]["diffuseColor" if key == "Kd" else "emissiveColor"] = list(map(float, value[:3]))
                elif key in ("d", "Tr", "Ni", "Pr", "Pm") and value:
                    number = float(value[0])
                    current["scalars"][{"d": "opacity", "Tr": "opacity", "Ni": "ior", "Pr": "roughness", "Pm": "metallic"}[key]] = 1 - number if key == "Tr" else number
                elif key in ("map_Kd", "map_Ke", "map_d", "map_Pr", "map_Pm", "norm", "map_Bump", "bump") and value:
                    # Unsupported options are rejected rather than silently changing UV placement.
                    if value[0].startswith("-"):
                        raise ValueError("MTL 贴图带变换选项，当前无法无损迁移，已停止")
                    if key in ("bump", "map_Bump"):
                        raise ValueError("MTL bump 高度图需要显式转换，当前阶段不自动生成法线贴图")
                    slot = {"map_Kd": "diffuseColor", "map_Ke": "emissiveColor", "map_d": "opacity", "map_Pr": "roughness", "map_Pm": "metallic", "norm": "normal"}[key]
                    current["textures"][slot] = (path.parent / " ".join(value), "rgb" if slot in ("diffuseColor", "emissiveColor", "normal") else "r")
    return mesh, materials


def _from_obj(source, stage, root, textures):
    data, definitions = _obj_materials(source)
    material_cache = {}
    groups = {}
    for face in data.faces:
        groups.setdefault(face.labels[:2], []).append(face)
    for index, (labels, faces) in enumerate(groups.items()):
        point_ids = sorted({p for face in faces for p in face.points})
        remap = {point: local for local, point in enumerate(point_ids)}
        uv_indices = [i for face in faces for i in face.uv]
        normal_indices = [i for face in faces for i in face.normals]
        uv = [data.uv[i] for i in uv_indices] if uv_indices and all(i is not None for i in uv_indices) else None
        normals = [data.normals[i] for i in normal_indices] if normal_indices and all(i is not None for i in normal_indices) else None
        mesh = _mesh(stage, root + f"/Mesh_{index}_{_identifier(labels[0] or labels[1])}", data.points[point_ids],
                     [len(face.points) for face in faces], [remap[p] for face in faces for p in face.points], uv, normals, face_varying=True)
        mesh.GetPrim().SetCustomDataByKey("sourceObject", labels[0])
        mesh.GetPrim().SetCustomDataByKey("sourceGroup", labels[1])
        by_material = {}
        for face_id, face in enumerate(faces):
            if face.labels[2]:
                by_material.setdefault(face.labels[2], []).append(face_id)
        for name, face_ids in by_material.items():
            if name not in definitions:
                raise ValueError(f"模型引用的材质不存在: {name}")
            if definitions[name]["textures"] and uv is None:
                raise ValueError("有贴图的模型缺少完整 UV，已停止")
            if name not in material_cache:
                material_cache[name] = _material(stage, root + f"/Materials/M_{len(material_cache)}_{_identifier(name)}", definitions[name], textures)
            if len(by_material) == 1:
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material_cache[name])
            else:
                subset = UsdGeom.Subset.CreateGeomSubset(mesh, "Material_" + str(len(by_material)) + "_" + _identifier(name), "face", face_ids, "materialBind")
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material_cache[name])
    return {"backend": "native OBJ → OpenUSD", "topology_encoding": "source_polygons"}


def _from_assimp(source, stage, root, textures):
    import assimp_py as assimp
    scene = assimp.import_file(str(source), assimp.Process_Triangulate | assimp.Process_ValidateDataStructure)
    if scene.num_animations or any(mesh.num_bones for mesh in scene.meshes):
        raise ValueError("当前格式转换不支持无损迁移骨骼／动画，已停止")
    if not scene.num_meshes:
        raise ValueError("源文件不含有效模型")
    materials = {}
    for index, row in enumerate(scene.materials):
        values = {"colors": {"diffuseColor": row.get("COLOR_DIFFUSE", [.6, .6, .6]), "emissiveColor": row.get("COLOR_EMISSIVE", [0, 0, 0])},
                  "scalars": {"opacity": row.get("OPACITY", 1.)}, "textures": {}}
        mapping = {1: ("diffuseColor", "rgb"), 4: ("emissiveColor", "rgb"), 6: ("normal", "rgb"), 8: ("opacity", "r"),
                   12: ("diffuseColor", "rgb"), 14: ("emissiveColor", "rgb"), 15: ("metallic", "r"), 16: ("roughness", "r")}
        for texture_type, names in row.get("TEXTURES", {}).items():
            if not names:
                continue
            if int(texture_type) not in mapping or len(names) != 1:
                raise ValueError("源材质使用当前转换器未支持的贴图通道，已停止")
            slot, channel = mapping[int(texture_type)]
            if names[0].startswith("*"):
                raise ValueError("此格式的嵌入贴图暂不支持无损提取，已停止")
            values["textures"][slot] = (source.parent / names[0].replace("\\", "/"), channel)
        materials[index] = (_material(stage, root + f"/Materials/Material_{index}", values, textures), bool(values["textures"]))

    def walk(node, parent):
        path = parent + "/" + _identifier(node.name) + "_" + str(walk.count)
        walk.count += 1
        xform = UsdGeom.Xform.Define(stage, path)
        transform = np.asarray(node.transformation, dtype=float)
        if not np.isfinite(transform).all():
            raise ValueError("源模型变换无效")
        xform.AddTransformOp().Set(Gf.Matrix4d(*transform.T.ravel().tolist()))
        for index in node.mesh_indices:
            data = scene.meshes[index]
            points = np.asarray(data.vertices).reshape(-1, 3)
            uv = None
            if data.texcoords:
                components = data.num_uv_components[0]
                uv = np.asarray(data.texcoords[0]).reshape(-1, components)[:, :2]
            if materials[data.material_index][1] and uv is None:
                raise ValueError("有贴图的模型缺少 UV")
            normals = np.asarray(data.normals).reshape(-1, 3) if data.normals is not None else None
            mesh = _mesh(stage, path + f"/Mesh_{index}", points, [3] * data.num_faces, np.asarray(data.indices), uv, normals)
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(materials[data.material_index][0])
        for child in node.children:
            walk(child, path)
    walk.count = 0
    walk(scene.root_node, root)
    return {"backend": "Assimp → OpenUSD", "topology_encoding": "importer_triangles"}


def _from_gltf(source, stage, root, textures):
    import json
    import trimesh
    if source.suffix.lower() == ".glb":
        data = source.read_bytes()
        document = json.loads(data[20:20 + int.from_bytes(data[12:16], "little")])
    else:
        document = json.loads(source.read_text())
    if document.get("animations") or document.get("skins"):
        raise ValueError("当前 GLTF 转换不支持无损迁移骨骼／动画，已停止")
    for entry in document.get("buffers", []) + document.get("images", []):
        uri = entry.get("uri", "")
        if uri and not uri.startswith("data:") and not (source.parent / uri).is_file():
            raise ValueError("GLTF 必要依赖丢失，已停止: " + uri)
    scene = trimesh.load(source, force="scene", process=False)
    if not scene.geometry:
        raise ValueError("GLTF 中没有有效模型")
    for index, name in enumerate(scene.graph.nodes_geometry):
        matrix, geometry = scene.graph.get(name)
        data = scene.geometry[geometry]
        path = root + f"/Object_{index}_{_identifier(name)}"
        xform = UsdGeom.Xform.Define(stage, path)
        xform.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(matrix).T.ravel().tolist()))
        uv = getattr(data.visual, "uv", None)
        material = getattr(data.visual, "material", None)
        values = {"colors": {}, "scalars": {}, "textures": {}}
        if material is not None:
            color = getattr(material, "baseColorFactor", None)
            if color is not None:
                values["colors"]["diffuseColor"] = np.asarray(color[:3], dtype=float) / 255.
                values["scalars"]["opacity"] = float(color[3]) / 255.
            emissive = getattr(material, "emissiveFactor", None)
            if emissive is not None:
                values["colors"]["emissiveColor"] = list(emissive)
            for parameter in ("roughness", "metallic"):
                value = getattr(material, parameter + "Factor", None)
                if value is not None:
                    values["scalars"][parameter] = value
            for attribute, slot, channel in (("baseColorTexture", "diffuseColor", "rgb"), ("normalTexture", "normal", "rgb"),
                                              ("emissiveTexture", "emissiveColor", "rgb"), ("metallicRoughnessTexture", "roughness", "g")):
                image = getattr(material, attribute, None)
                if image is not None:
                    values["textures"][slot] = (image, channel)
            image = getattr(material, "metallicRoughnessTexture", None)
            if image is not None:
                values["textures"]["metallic"] = (image, "b")
            if getattr(material, "alphaMode", "OPAQUE") != "OPAQUE":
                image = getattr(material, "baseColorTexture", None)
                if image is not None:
                    values["textures"]["opacity"] = (image, "a")
                if getattr(material, "alphaMode", "OPAQUE") == "MASK":
                    values["scalars"]["opacityThreshold"] = float(getattr(material, "alphaCutoff", .5))
        if values["textures"] and uv is None:
            raise ValueError("GLTF 贴图缺少 UV")
        mesh = _mesh(stage, path + "/Mesh", data.vertices, [3] * len(data.faces), data.faces.ravel(), uv,
                     data.vertex_normals if "vertex_normals" in data._cache.cache else None)
        bound = _material(stage, root + f"/Materials/Material_{index}", values, textures)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(bound)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, "Y")
    return {"backend": "GLTF → OpenUSD", "topology_encoding": "source_triangles"}


def validate_usdc(path, package_root):
    path, package_root = Path(path), Path(package_root).resolve()
    with path.open("rb") as stream:
        binary = stream.read(8)
    if binary != b"PXR-USDC":
        raise ValueError("输出不是实际的二进制 USDC")
    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise ValueError("无法回读归一化 USDC")
    counts = {"meshes": 0, "points": 0, "polygons": 0, "prim_outline": []}
    for prim in stage.Traverse():
        if len(counts["prim_outline"]) < 2000:
            counts["prim_outline"].append({"path": str(prim.GetPath()), "type": prim.GetTypeName() or "Prim"})
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(Usd.TimeCode.EarliestTime()))
            faces = np.asarray(mesh.GetFaceVertexCountsAttr().Get(Usd.TimeCode.EarliestTime()))
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.EarliestTime()))
            if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all()
                    or not len(faces) or np.any(faces < 3) or sum(faces) != len(indices)
                    or np.any(indices < 0) or np.any(indices >= len(points))):
                raise ValueError("USDC 回读发现无效模型，已停止")
            counts["meshes"] += 1
            counts["points"] += len(points)
            counts["polygons"] += len(faces)
        for attribute in prim.GetAttributes():
            if attribute.GetTypeName() in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
                values = [attribute.Get()] if attribute.GetTypeName() == Sdf.ValueTypeNames.Asset else (attribute.Get() or [])
                for value in values:
                    if not value or not value.path:
                        continue
                    asset = (path.parent / value.path).resolve()
                    if not asset.is_relative_to(package_root) or not asset.is_file():
                        raise ValueError("USDC 含包外或丢失的必要依赖: " + value.path)
    if not counts["meshes"]:
        raise ValueError("输出 USDC 不含有效模型，已停止")
    return counts


def convert(source, output, texture_directory):
    source, output = Path(source), Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    textures = Textures(texture_directory)
    if source.suffix.lower() in (".usd", ".usda", ".usdc", ".usdz"):
        original = Usd.Stage.Open(str(source), load=Usd.Stage.LoadAll)
        if not original:
            raise ValueError("无法读取源 USD")
        errors = original.GetCompositionErrors()
        if errors:
            raise ValueError("源 USD 合成不完整，已停止: " + str(errors[0]))
        stage = Usd.Stage.Open(original.Flatten())
        for prim in stage.Traverse():
            for attribute in prim.GetAttributes():
                if attribute.GetTypeName() not in (Sdf.ValueTypeNames.Asset, Sdf.ValueTypeNames.AssetArray):
                    continue
                for time in [Usd.TimeCode.Default(), *attribute.GetTimeSamples()]:
                    value = attribute.Get(time)
                    array = attribute.GetTypeName() == Sdf.ValueTypeNames.AssetArray
                    values = list(value or []) if array else [value]
                    mapped = []
                    for asset in values:
                        if not asset or not asset.path:
                            mapped.append(asset)
                            continue
                        filename = asset.resolvedPath or asset.path
                        file = Path(filename)
                        if not file.is_absolute():
                            file = source.parent / file
                        mapped.append(Sdf.AssetPath(textures.file(file)))
                    if array:
                        attribute.Set(Sdf.AssetPathArray(mapped), time)
                    elif mapped[0] is not None:
                        attribute.Set(mapped[0], time)
        report = {"backend": "OpenUSD composition snapshot", "topology_encoding": "source_polygons", "variant_policy": "current selections"}
    else:
        stage = Usd.Stage.CreateInMemory()
        root = "/" + _identifier(output.stem)
        prim = UsdGeom.Xform.Define(stage, root).GetPrim()
        stage.SetDefaultPrim(prim)
        if source.suffix.lower() == ".obj":
            report = _from_obj(source, stage, root, textures)
        elif source.suffix.lower() in (".glb", ".gltf"):
            report = _from_gltf(source, stage, root, textures)
        else:
            report = _from_assimp(source, stage, root, textures)
    if not stage.GetRootLayer().Export(str(output), args={"format": "usdc"}):
        raise ValueError("USDC 导出失败")
    return {**report, **validate_usdc(output, output.parent.parent), "texture_count": len(textures.copied)}


def to_obj(source, output, *, canonical_cloth=False):
    """Adapter for the existing polygon tools; the normalized delivery stays USDC."""
    from .cloth_mesh import Face, Mesh, write_mesh
    stage = Usd.Stage.Open(str(source))
    if not stage:
        raise ValueError("无法读取归一化 USD")
    points, faces, uv, normals = [], [], [], []
    cache = UsdGeom.XformCache(Usd.TimeCode.EarliestTime())
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        values = mesh.GetPointsAttr().Get(Usd.TimeCode.EarliestTime())
        counts = mesh.GetFaceVertexCountsAttr().Get(Usd.TimeCode.EarliestTime())
        indices = mesh.GetFaceVertexIndicesAttr().Get(Usd.TimeCode.EarliestTime())
        offset = len(points)
        matrix = cache.GetLocalToWorldTransform(prim)
        reverse = canonical_cloth and ((mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded) != (matrix.GetDeterminant() < 0))
        points.extend(tuple(matrix.Transform(Gf.Vec3d(*point))) for point in values)
        st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar("st")
        uvs = st.ComputeFlattened(Usd.TimeCode.EarliestTime()) if st else None
        interpolation = st.GetInterpolation() if st else None
        corner = 0
        for face_id, count in enumerate(counts):
            ps, ts = [], []
            for index in range(count):
                point = indices[corner + index]
                ps.append(offset + point)
                if uvs is not None:
                    value_index = {"constant": 0, "uniform": face_id, "vertex": point, "varying": point, "faceVarying": corner + index}.get(interpolation)
                    if value_index is None or value_index >= len(uvs):
                        raise ValueError("USD UV 数据无效")
                    ts.append(len(uv))
                    uv.append(tuple(uvs[value_index][:2]))
                else:
                    ts.append(None)
            face = Face(tuple(ps), tuple(ts), (None,) * count, (str(prim.GetPath()), "", "", "off"))
            if reverse:
                face = face.reversed()
            faces.append(face)
            corner += count
    if not faces:
        raise ValueError("USD 没有可供后续处理的网格")
    coordinates = np.asarray(points)
    if canonical_cloth:
        coordinates *= UsdGeom.GetStageMetersPerUnit(stage) * 100
        if UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z:
            coordinates = coordinates[:, [0, 2, 1]]
            coordinates[:, 2] *= -1
    write_mesh(output, Mesh(coordinates, faces, uv, normals))
