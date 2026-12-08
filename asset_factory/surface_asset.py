"""Convert a checked USD geometry handoff into a relocatable surface asset."""
from contextlib import contextmanager
from datetime import date
from hashlib import file_digest
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from traceback import clear_frames

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils, Vt

from .delivery_write import check_asset_manifest, manifest
from .normalization import relative_path
from .raw_usd import _identifier, _material

T = Sdf.ValueTypeNames
MATERIAL = {"density": 200., "dynamicFriction": .45, "poissonsRatio": .3, "surfaceBendStiffness": 500.,
            "surfaceThickness": .006, "youngsModulus": 800000.}
BODY = {"collisionIterationMultiplier": (T.UInt, 4), "collisionPairUpdateFrequency": (T.UInt, 4),
        "enableSpeculativeCCD": (T.Bool, True), "linearDamping": (T.Float, 1.),
        "maxDepenetrationVelocity": (T.Float, 1.), "maxLinearVelocity": (T.Float, 2.),
        "selfCollision": (T.Bool, True), "selfCollisionFilterDistance": (T.Float, .002),
        "solverPositionIterationCount": (T.UInt, 60)}
DAMPING = {"bendDamping": .8, "elasticityDamping": .5}
CONTACT_OFFSET = "physxCollision:contactOffset"
REST_OFFSET = "physxCollision:restOffset"
SURFACE_THICKNESS = "omniphysics:surfaceThickness"
VARIANTS = {"Material": ("UsdPreview", "./materials.usda"), "Collision": ("SurfaceMesh", "./collisions.usda"),
            "Physics": ("PhysX", "./Physics/physx.usda")}


def surface_parameters(overrides):
    defaults = {
        **{"omniphysics:" + k: v for k, v in MATERIAL.items()},
        **{"physxDeformableMaterial:" + k: v for k, v in DAMPING.items()},
        **{"physxDeformableBody:" + k: v for k, (_, v) in BODY.items()},
        "omniphysics:deformableBodyEnabled": True,
    }
    for key, value in overrides.items():
        if key not in defaults and key not in ("omniphysics:mass", CONTACT_OFFSET, REST_OFFSET):
            raise ValueError(f"不支持的 Surface 物理属性：{key}")
        expected = type(defaults.get(key, 0.))
        if expected is float:
            if type(value) not in (int, float) or not np.isfinite(float(value)) or abs(value) > np.finfo(np.float32).max:
                raise ValueError(f"{key} 需要有限的浮点数")
            if key == "omniphysics:poissonsRatio":
                if not 0 <= value <= .5:
                    raise ValueError("poissonsRatio 须在 [0, 0.5] 范围内")
            elif value < 0 or (value == 0 and key in ("omniphysics:mass", "omniphysics:density", "omniphysics:surfaceThickness")):
                raise ValueError(f"{key} 超出物理参数范围")
        elif type(value) is not expected or expected is int and value < 0:
            raise ValueError(f"{key} 的类型或取值无效")
    values = {**defaults, **overrides}
    thickness = values[SURFACE_THICKNESS]
    offset = values.setdefault(CONTACT_OFFSET, thickness * (7 / 6))
    if offset > np.finfo(np.float32).max or np.float32(offset) <= np.float32(thickness):
        raise ValueError("PhysX contact offset 须略大于 Surface 材料厚度")
    if REST_OFFSET in values and np.float32(values[REST_OFFSET]) >= np.float32(offset):
        raise ValueError("PhysX rest offset 须小于 contact offset")
    iterations = values["physxDeformableBody:solverPositionIterationCount"]
    frequency = values["physxDeformableBody:collisionPairUpdateFrequency"]
    multiplier = values["physxDeformableBody:collisionIterationMultiplier"]
    if not 1 <= iterations <= 255 or frequency > iterations or not 1 <= multiplier <= max(1, iterations // 2):
        raise ValueError("Surface 求解迭代数、碰撞更新频率与迭代倍数的组合超出 PhysX 范围")
    return values


def attribute(prim, name, kind, value, *, uniform=False):
    variability = Sdf.VariabilityUniform if uniform else Sdf.VariabilityVarying
    prim.CreateAttribute(name, kind, custom=False, variability=variability).Set(value)


def layer(path, root):
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.)
    return stage


def mesh_data(mesh):
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float32)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int32)
    ids = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all()
            or not len(counts) or np.any(counts < 3) or not mesh.ValidateTopology(ids.tolist(), counts.tolist(), len(points))[0]):
        raise ValueError(f"无效的交付网格拓扑：{mesh.GetPath()}")
    normals = np.asarray(mesh.GetNormalsAttr().Get())
    normal_count = {
        "vertex": len(points), "varying": len(points), "faceVarying": len(ids), "uniform": len(counts), "constant": 1
    }.get(mesh.GetNormalsInterpolation())
    if (normals.shape != (normal_count, 3) or not np.isfinite(normals).all()
            or np.any(np.linalg.norm(normals, axis=1) < 1e-8) or mesh.GetOrientationAttr().Get() != "rightHanded"):
        raise ValueError(f"交付网格法线或朝向无效：{mesh.GetPath()}")
    corners = points[ids].astype(float)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    following = np.roll(corners, -1, axis=0)
    following[np.cumsum(counts) - 1] = corners[starts]
    area_normals = np.add.reduceat(np.cross(corners, following), starts, axis=0)
    mode = mesh.GetNormalsInterpolation()
    if mode in ("vertex", "varying", "faceVarying"):
        normals = np.add.reduceat(normals if mode == "faceVarying" else normals[ids], starts, axis=0)
    if np.any(np.sum(area_normals * normals, axis=1) <= 0):
        raise ValueError(f"法线与面绕序不符：{mesh.GetPath()}")
    return points, counts, ids


def copy_prim(prim, stage, target):
    # The cloth handoff is single-layer, with local points already in metres.
    stage.OverridePrim(Sdf.Path(target).GetParentPath())
    if not Sdf.CopySpec(prim.GetStage().GetRootLayer(), prim.GetPath(), stage.GetRootLayer(), target):
        raise ValueError(f"无法复制 USD Prim：{prim.GetPath()}")


def write_mesh_layers(payloads, root, body, roles, paths):
    geometry = layer(payloads / "geometry.usda", root)
    UsdGeom.Scope.Define(geometry, root + "/Geometry")
    Usd.ModelAPI(UsdGeom.Xform.Define(geometry, body)).SetKind("subcomponent")
    UsdGeom.Scope.Define(geometry, body + "/Visuals")
    library = layer(payloads / "geometrylib.usd", root)
    library.OverridePrim(body + "/Visuals")
    source_root = roles["high"].GetPrim().GetStage().GetDefaultPrim()
    labels = source_root.GetChild("Labels") or source_root.GetChild("Geometry").GetChild("Labels")
    if labels:
        copy_prim(labels, geometry, body + "/Labels")
        for prim in Usd.PrimRange(geometry.GetPrimAtPath(body + "/Labels")):
            if prim.IsA(UsdGeom.Gprim):
                UsdGeom.Imageable(prim).CreatePurposeAttr("guide")
    same_surface = all(roles["sim"].GetPrim().GetAttribute(key).Get() == roles["high"].GetPrim().GetAttribute(key).Get()
                       for key in ("points", "faceVertexCounts", "faceVertexIndices"))
    for role, target in paths.items():
        mesh = roles[role]
        copy_prim(mesh.GetPrim(), library, target)
        data = library.GetPrimAtPath(target)
        for item in Usd.PrimRange.AllPrims(data):
            if role == "high" and item.IsA(UsdGeom.Subset) and item.GetCustomDataByKey("sourceMaterial"):
                UsdGeom.Subset(item).CreateFamilyNameAttr("materialBind")
            for rel in item.GetRelationships():
                if rel.GetName().startswith("material:binding"):
                    item.RemoveProperty(rel.GetName())
        physics_apis = {"PhysicsCollisionAPI", "PhysxCollisionAPI",
                        "OmniPhysicsSurfaceDeformableSimAPI", "OmniPhysicsDeformablePoseAPI:bind"}
        if schemas := data.GetMetadata("apiSchemas"):
            preserved = [api for api in schemas.GetAppliedItems() if api not in physics_apis]
            if preserved:
                data.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=preserved))
            else:
                data.ClearMetadata("apiSchemas")
        for attr in data.GetAttributes():
            name = attr.GetName()
            if name.startswith(("omniphysics:", "deformablePose:", "physxCollision:", "physics:collision")):
                data.RemoveProperty(name)
        for name in ("purpose", "visibility", "extent", "doubleSided", "primvars:displayColor"):
            data.RemoveProperty(name)
        prim = UsdGeom.Mesh.Define(geometry, target)
        prim.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(mesh.GetPointsAttr().Get()))
        prim.CreatePurposeAttr("render" if role == "high" else "guide")
        prim.CreateVisibilityAttr("invisible" if role == "sim" and same_surface else "inherited")
        prim.CreateDoubleSidedAttr(mesh.GetDoubleSidedAttr().Get())
        if role == "high":
            prim.CreateDisplayColorPrimvar("constant").Set([Gf.Vec3f(.55)])
    library.GetRootLayer().Save()
    geometry.GetRootLayer().Save()


def bind(prim, target, purpose=""):
    UsdShade.MaterialBindingAPI.Apply(prim)
    relationship = "material:binding" + (":" + purpose if purpose else "")
    prim.CreateRelationship(relationship, custom=False).SetTargets([target])


def write_materials(payloads, root, visual, source, textures, labels):
    stage = layer(payloads / "materials.usda", root)
    material_scope = root + "/Materials"
    UsdGeom.Scope.Define(stage, material_scope)
    targets = [(visual, source.GetPrim())]
    targets.extend((visual + "/" + sub.GetPrim().GetName(), sub.GetPrim()) for sub in UsdGeom.Subset.GetAllGeomSubsets(source))
    materials = {}
    semantics = {}
    for target, prim in targets:
        original = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        label = original.GetPrim().GetName() if original else prim.GetCustomDataByKey("sourceMaterial") or "Fabric"
        key = str(original.GetPath()) if original else label
        if key not in materials:
            path = f"{material_scope}/M_{_identifier(label)}_{len(materials) + 1:03d}"
            if original:
                copy_prim(original.GetPrim(), stage, path)
                material = UsdShade.Material.Get(stage, path)
            else:
                material = _material(stage, path, {}, None)
            material.GetPrim().SetDisplayName(label)
            material.GetPrim().AddAppliedSchema("SemanticsLabelsAPI:material")
            attr = material.GetPrim().GetAttribute("semantics:labels:material")
            if not attr or not attr.Get():
                semantic = labels.get(label, "metal" if "metal" in label.casefold() else "fabric")
                if not isinstance(semantic, str) or not semantic.strip():
                    raise ValueError(f"视觉材质 {label} 的语义必须是非空文本")
                attribute(material.GetPrim(), "semantics:labels:material", T.TokenArray, [semantic], uniform=True)
            semantics[label] = list(material.GetPrim().GetAttribute("semantics:labels:material").Get())
            materials[key] = path
        bind(stage.OverridePrim(target), materials[key])
    for prim in stage.Traverse():
        shader = UsdShade.Shader(prim)
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            continue
        for slot in shader.GetInputs():
            connection = slot.GetConnectedSource()
            if not connection:
                continue
            texture = UsdShade.Shader(connection[0].GetPrim())
            if texture and texture.GetIdAttr().Get() == "UsdUVTexture":
                color = "sRGB" if slot.GetBaseName() in ("diffuseColor", "emissiveColor") else "raw"
                texture.CreateInput("sourceColorSpace", T.Token).Set(color)
    if unknown := labels.keys() - semantics.keys():
        raise ValueError(f"转换规划引用了源交付中不存在的材质：{sorted(unknown)}")
    # Paths in the source shader networks were relative to the handoff layer.
    def rebase_texture(identifier):
        key = PurePosixPath(identifier).as_posix()
        if key not in textures:
            raise ValueError(f"材质包含未交付的依赖：{identifier}")
        return "../Textures/" + textures[key]
    UsdUtils.ModifyAssetPaths(stage.GetRootLayer(), rebase_texture)
    stage.GetRootLayer().Save()
    return semantics


def copy_textures(primary, files, usd):
    source_dir = primary.parent / "textures"
    mapping = {}
    for relative, file in files.items():
        if not relative.is_relative_to(source_dir):
            continue
        rel = relative.relative_to(source_dir)
        if rel.suffix.lower() not in (".png", ".jpg", ".jpeg", ".exr"):
            raise ValueError(f"贴图扩展名不符合规范：{rel}")
        if rel.suffix.lower() == ".exr":
            probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                    "stream=codec_name,width,height", "-of", "json", str(file)],
                                   check=True, text=True, capture_output=True)
            image, = json.loads(probe.stdout)["streams"]
            size = image["width"], image["height"]
            if image["codec_name"] != "exr":
                raise ValueError(f"无效的 EXR 贴图：{rel}")
        else:
            from PIL import Image
            with Image.open(file) as image:
                expected = "PNG" if rel.suffix.lower() == ".png" else "JPEG"
                if image.format != expected:
                    raise ValueError(f"贴图扩展名与内容不符：{rel}")
                size = image.size
                image.verify()
        if min(size) <= 0 or max(size) > 16384:
            raise ValueError(f"贴图尺寸超过规范：{rel} {size}")
        safe = Path(*(re.sub(r"[^A-Za-z0-9_.]", "_", part) for part in rel.parts))
        dest = usd / "Textures" / safe
        if dest.exists():
            raise ValueError(f"两张贴图规范化后的名称冲突：{safe}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, dest)
        mapping[relative.relative_to(primary.parent).as_posix()] = safe.as_posix()
    return mapping


def author_collision(stage, body, sim_path, material, values):
    base = UsdShade.Material.Define(stage, material).GetPrim()
    for api in ("OmniPhysicsDeformableMaterialAPI", "OmniPhysicsSurfaceDeformableMaterialAPI"):
        base.AddAppliedSchema(api)
    for key in MATERIAL:
        attribute(base, "omniphysics:" + key, T.Float, values["omniphysics:" + key])
    bind(stage.OverridePrim(body), material, "physics")
    sim = stage.OverridePrim(sim_path)
    UsdPhysics.CollisionAPI.Apply(sim).CreateCollisionEnabledAttr(True)
    bind(sim, material, "physics")


def author_physx(stage, body, material, paths, roles, values, triangles):
    prim = stage.OverridePrim(body)
    for api in ("OmniPhysicsDeformableBodyAPI", "PhysxSurfaceDeformableBodyAPI"):
        prim.AddAppliedSchema(api)
    attribute(prim, "omniphysics:mass", T.Float, values["omniphysics:mass"])
    attribute(prim, "omniphysics:deformableBodyEnabled", T.Bool, values["omniphysics:deformableBodyEnabled"])
    for key, (kind, _) in BODY.items():
        attribute(prim, "physxDeformableBody:" + key, kind, values["physxDeformableBody:" + key])
    mat = stage.OverridePrim(material)
    mat.AddAppliedSchema("PhysxSurfaceDeformableMaterialAPI")
    for key in DAMPING:
        attribute(mat, "physxDeformableMaterial:" + key, T.Float, values["physxDeformableMaterial:" + key])
    sim = stage.OverridePrim(paths["sim"])
    sim.AddAppliedSchema("OmniPhysicsSurfaceDeformableSimAPI")
    sim.AddAppliedSchema("PhysxCollisionAPI")
    attribute(sim, CONTACT_OFFSET, T.Float, values[CONTACT_OFFSET])
    if REST_OFFSET in values:
        attribute(sim, REST_OFFSET, T.Float, values[REST_OFFSET])
    attribute(sim, "omniphysics:restTriVtxIndices", T.Int3Array, Vt.Vec3iArray.FromNumpy(triangles))
    attribute(sim, "omniphysics:restShapePoints", T.Point3fArray, roles["sim"].GetPointsAttr().Get())
    for role, path in paths.items():
        mesh = roles[role]
        pose = roles.get("bind_" + role, mesh)
        prim = stage.OverridePrim(path)
        prim.AddAppliedSchema("OmniPhysicsDeformablePoseAPI:bind")
        attribute(prim, "deformablePose:bind:omniphysics:purposes", T.TokenArray, ["bindPose"], uniform=True)
        attribute(prim, "deformablePose:bind:omniphysics:points", T.Point3fArray, pose.GetPointsAttr().Get())


def write_physics(payloads, root, body, paths, roles, values, triangles):
    material = root + "/Physics/PhysicsMaterial"
    stage = layer(payloads / "collisions.usda", root)
    author_collision(stage, body, paths["sim"], material, values)
    stage.GetRootLayer().Save()

    stage = layer(payloads / "Physics/physx.usda", root)
    author_physx(stage, body, material, paths, roles, values, triangles)
    attachments = roles["sim"].GetPrim().GetStage().GetDefaultPrim().GetChild("Attachments")
    if attachments:
        target = body + "/Attachments"
        copy_prim(attachments, stage, target)
        for attachment in stage.GetPrimAtPath(target).GetAllChildren():
            for side in (0, 1):
                rel = attachment.GetRelationship(f"omniphysics:src{side}")
                if rel.GetTargets() != [roles["sim"].GetPath()]:
                    raise ValueError("软连接未指向输入 Sim 网格")
                rel.SetTargets([paths["sim"]])
    stage.GetRootLayer().Save()


def compose(entry, root, source_name, extent, mass, metadata, mass_source, front_orientation):
    payloads = entry.parent / "Payloads"
    stage = layer(payloads / "content.usda", root)
    stage.GetRootLayer().subLayerPaths = ["./geometry.usda", "./geometrylib.usd"]
    prim = stage.GetDefaultPrim()
    for scope in ("Geometry", "Materials", "Physics"):
        UsdGeom.Scope.Define(stage, root + "/" + scope)
    for name, (choice, path) in VARIANTS.items():
        variant = prim.GetVariantSets().AddVariantSet(name)
        variant.AddVariant(choice)
        variant.SetVariantSelection(choice)
        with variant.GetVariantEditContext():
            prim.GetReferences().AddReference(path, root)
    stage.GetRootLayer().Save()

    stage = layer(entry, root)
    prim = stage.GetDefaultPrim()
    Usd.ModelAPI(prim).SetKind("component")
    UsdGeom.ModelAPI.Apply(prim).SetExtentsHint(extent)
    prim.SetAssetInfo({"name": entry.stem, "version": "1", "identifier": Sdf.AssetPath("./" + entry.name)})
    prim.GetPayloads().AddPayload("./Payloads/content.usda", root)
    qcode = metadata.get("qcode", "Q11460")
    for label, value in (("class", metadata.get("category", "clothing")), ("wikidata_qcode", qcode)):
        prim.AddAppliedSchema("SemanticsLabelsAPI:" + label)
        attribute(prim, "semantics:labels:" + label, T.TokenArray, [value], uniform=True)
    generated = date.today().isoformat()
    meta = {"author": metadata.get("author", "1011USD (USD conversion)"), "asset_name": entry.stem,
            "asset_type": "deformable_surface", "asset_license": metadata.get("asset_license", "unspecified"),
            "category": metadata.get("category", "clothing"), "source_file": source_name, "qcode": qcode,
            "usd_date_generated": generated, "rigid_body_count": 0, "mass": Vt.Float(mass),
            "asset_extents": extent[1] - extent[0]}
    stage.GetRootLayer().customLayerData = {
        "SimReady_Metadata": meta, "assetKey": entry.stem, "displayName": entry.stem,
        "dateGenerated": generated, "generator": "1011USD", "targetIsaacSimVersion": "6.2",
        "validation": {"profile": "deformable_surface", "version": "20261123", "status": "static"},
        "massSource": mass_source,
        **({"clothFrontAxis": front_orientation["usd_axis"],
            "clothSourceFrontAxis": front_orientation["source_axis"]} if front_orientation else {}),
    }
    stage.GetRootLayer().Save()


def render_preview(entry, log):
    windows = sys.platform == "win32"
    launcher = "python.bat" if windows else "python.sh"
    configured = os.environ.get("ISAACSIM_PYTHON")
    if configured:
        candidates = [Path(configured).expanduser()]
    elif windows:
        candidates = [Path(Path.home().anchor) / "isaacsim" / launcher, Path.home() / "isaacsim" / launcher]
    else:
        candidates = [Path.home() / ".local/opt/isaac-sim-6.2.0" / launcher]
    python = next((path.resolve() for path in candidates if path.is_file()), None)
    if python is None:
        raise ValueError(f"生成规范要求的真实预览需要 Isaac Sim，请设置 ISAACSIM_PYTHON 指向 {launcher}")
    script = Path(__file__).with_name("surface_preview.py").resolve()
    env = os.environ.copy()
    command = [str(python), str(script), str(entry.resolve())]
    cwd = None
    if windows and python.suffix.lower() in (".bat", ".cmd"):
        if python.name.lower() != "python.bat":
            raise ValueError("请将 ISAACSIM_PYTHON 指向 Isaac Sim 的 python.bat 或 Python 可执行文件")
        # Keep project paths out of cmd.exe's command string, including spaces, % and &.
        env["OZOO_ISAAC_PREVIEW_SCRIPT"] = str(script)
        env["OZOO_ISAAC_PREVIEW_ENTRY"] = str(entry.resolve())
        bootstrap = ("import os, runpy, sys; "
                     "sys.argv = [os.environ['OZOO_ISAAC_PREVIEW_SCRIPT'], os.environ['OZOO_ISAAC_PREVIEW_ENTRY']]; "
                     "runpy.run_path(sys.argv[0], run_name='__main__')")
        command = [os.environ.get("COMSPEC") or "cmd.exe", "/d", "/c", r".\python.bat", "-c", bootstrap]
        cwd = python.parent
    with log.open("w") as stream:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode or not (entry.parent / ".thumbs/256x256" / (entry.name + ".png")).is_file():
        raise ValueError(f"Isaac Sim 预览或柔体 Schema 检查失败，见 {log}")


def input_files(bundle, temp, credentials):
    if not bundle["path"].startswith("omniverse://"):
        return manifest(bundle)
    from .nucleus import download, remote_file

    root = temp / "input"
    location = {"directory": True, "uri": bundle["path"]}
    for item in bundle["entries"]:
        name = relative_path(item["path"], metadata=True)
        path = root / name
        if item.get("directory"):
            path.mkdir(parents=True, exist_ok=True)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            download(remote_file(location, name), path, credentials)
    return manifest({**bundle, "path": str(root)})


def read_handoff(primary, files):
    if primary.suffix.lower() not in (".usd", ".usdc", ".usda"):
        raise ValueError("deformable surface 转换需要服装交付节点的 USD 入口（Sim / High）")
    source = Usd.Stage.Open(str(files[primary]))
    if (not source or not source.GetDefaultPrim() or source.GetCompositionErrors()
            or source.GetRootLayer().GetCompositionAssetDependencies()
            or UsdGeom.GetStageMetersPerUnit(source) != 1 or UsdGeom.GetStageUpAxis(source) != "Z"):
        raise ValueError("请连接米制 Z-up 单层服装 USD 交付文件")
    info = source.GetRootLayer().customLayerData
    report = json.loads(info.get("clothReport", "{}"))
    asset = report.get("asset_id", source.GetDefaultPrim().GetName())
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_]{0,79}", asset):
        raise ValueError("交付资产名无效")
    scope = source.GetDefaultPrim().GetChild("Geometry")
    roles = {}
    for role in ("high", "sim", "bind_high", "bind_sim"):
        prim = scope.GetChild(_identifier(asset + "_" + role)) if scope else None
        if prim and prim.IsA(UsdGeom.Mesh):
            roles[role] = UsdGeom.Mesh(prim)
    xforms = UsdGeom.XformCache()
    if any(xforms.GetLocalToWorldTransform(m.GetPrim()) != Gf.Matrix4d(1) for m in roles.values()):
        raise ValueError("服装交付 USD 需要已烘焙到米制的网格坐标")
    if not {"high", "sim"} <= roles.keys() or ("bind_high" in roles) != ("bind_sim" in roles):
        raise ValueError("USD 交付缺少 High / Sim 或绑定姿态不成对")
    data = {key: mesh_data(mesh) for key, mesh in roles.items()}
    for role in ("high", "sim"):
        if "bind_" + role in data:
            a, b = data[role], data["bind_" + role]
            if len(a[0]) != len(b[0]) or not np.array_equal(a[1], b[1]) or not np.array_equal(a[2], b[2]):
                raise ValueError(f"{role} 绑定姿态的点数或拓扑顺序无效")
    points, counts, indices = data["sim"]
    if np.any(counts != 3):
        raise ValueError("Surface Sim 需要三角面")
    triangles = indices.reshape(-1, 3)
    vertices = points[triangles].astype(float)
    areas = np.linalg.norm(np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]), axis=1) / 2
    if np.any(areas <= 0):
        raise ValueError("Sim 含退化三角面")
    return source, report, asset, roles, data, triangles, float(areas.sum())


def physics_values(info, overrides, area):
    metadata = info.get("SimReady_Metadata", {})
    physics = surface_parameters(overrides)
    mass_source = "simulation area * density * thickness"
    if "mass" in metadata:
        mass = float(metadata["mass"])
        mass_source = "upstream metadata"
    elif "omniphysics:mass" in physics:
        mass = float(physics["omniphysics:mass"])
        mass_source = "explicit physics parameters"
    else:
        mass = float(area * physics["omniphysics:density"] * physics["omniphysics:surfaceThickness"])
    physics["omniphysics:mass"] = mass
    if not np.isfinite(mass) or mass <= 0:
        raise ValueError("柔体质量无效")
    return physics, mass_source


def physics_attributes(stage, body, sim, material):
    for name in (*surface_parameters({}), REST_OFFSET, "omniphysics:mass"):
        if name in (CONTACT_OFFSET, REST_OFFSET):
            attr = stage.GetPrimAtPath(sim).GetAttribute(name)
            if attr and attr.HasAuthoredValueOpinion():
                if attr.GetTypeName() != T.Float or attr.Get() is None:
                    raise ValueError(f"USD 的 {name} 类型或数值无效：{sim}")
                yield name, attr
            continue  # Existing USDC handoffs may rely on the runtime default.
        owner = body if name.startswith("physxDeformableBody:") or name in (
            "omniphysics:mass", "omniphysics:deformableBodyEnabled") else material
        attr = stage.GetPrimAtPath(owner).GetAttribute(name)
        if not attr or not attr.HasAuthoredValueOpinion() or attr.Get() is None:
            raise ValueError(f"USD 缺少已写入的 PhysX 属性：{name}")
        yield name, attr


def read_physics(stage, body, sim, material):
    return {name: attr.Get() for name, attr in physics_attributes(stage, body, sim, material)}


def read_surface_evidence(stage, body, sim, material):
    schemas = {}
    for path, required in (
        (body, ("OmniPhysicsDeformableBodyAPI", "PhysxSurfaceDeformableBodyAPI")),
        (sim, ("OmniPhysicsSurfaceDeformableSimAPI", "PhysicsCollisionAPI", "OmniPhysicsDeformablePoseAPI:bind")),
        (material, ("PhysxSurfaceDeformableMaterialAPI", "OmniPhysicsSurfaceDeformableMaterialAPI")),
    ):
        prim = stage.GetPrimAtPath(path)
        applied = prim.GetMetadata("apiSchemas") if prim else None
        schemas[path] = list(applied.GetAppliedItems()) if applied else []
        if not set(required).issubset(schemas[path]):
            raise ValueError(f"PhysX schema 回读不完整：{path}")
    target = Sdf.Path(material)
    for owner in (body, sim):
        binding = UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(owner)).ComputeBoundMaterial(materialPurpose="physics")[0]
        if not binding or binding.GetPath() != target:
            raise ValueError(f"PhysX 材质绑定回读不一致：{owner}")
    attributes = dict(physics_attributes(stage, body, sim, material))
    if contact := attributes.get(CONTACT_OFFSET):
        if "PhysxCollisionAPI" not in schemas[sim]:
            raise ValueError(f"Sim 网格设置了 contact offset 但缺少 PhysxCollisionAPI：{sim}")
        offset = contact.Get()
        rest = stage.GetPrimAtPath(sim).GetAttribute("physxCollision:restOffset")
        if (not np.isfinite(offset) or offset <= attributes[SURFACE_THICKNESS].Get()
                or rest and rest.HasAuthoredValueOpinion() and offset <= rest.Get()):
            raise ValueError(f"Sim 网格的 contact offset 须大于材料厚度和已设置的 rest offset：{sim}")
    return {"body": body, "sim": sim, "material": material, "schemas": schemas,
            "parameters": {name: attr.Get() for name, attr in attributes.items()},
            "attribute_types": {name: str(attr.GetTypeName()) for name, attr in attributes.items()},
            "attribute_owners": {name: str(attr.GetPrimPath()) for name, attr in attributes.items()},
            "material_bound": True}


@contextmanager
def usd_staging(folder, prefix):
    with TemporaryDirectory(dir=folder, prefix=prefix) as staging:
        try:
            yield Path(staging)
        except Exception as exc:
            # A traceback can keep memory-mapped USD layers alive during Windows cleanup.
            clear_frames(exc.__traceback__)
            raise


def stage_physx(bundle, temp, output, credentials, overrides):
    primary, files, dirs = input_files(bundle, temp, credentials)
    source, report, _, roles, data, triangles, area = read_handoff(primary, files)
    body = str(source.GetDefaultPrim().GetPath())
    material = body + "/Physics/PhysicsMaterial"
    paths = {role: str(roles[role].GetPath()) for role in ("sim", "high")}
    info = source.GetRootLayer().customLayerData
    previous_mass_source = info.get("surfaceMassSource")
    previous = read_physics(source, body, paths["sim"], material) if previous_mass_source else {}
    if SURFACE_THICKNESS in overrides:
        previous.pop(CONTACT_OFFSET, None)
    if (previous_mass_source == "simulation area * density * thickness"
            and overrides.keys() & {"omniphysics:density", "omniphysics:surfaceThickness"}):
        previous.pop("omniphysics:mass")
    physics, mass_source = physics_values(info, {**previous, **overrides}, area)
    if "omniphysics:mass" in previous and "omniphysics:mass" not in overrides:
        mass_source = previous_mass_source
    delivery = temp / "delivery"
    for directory in sorted(dirs):
        (delivery / directory).mkdir(parents=True, exist_ok=True)
    delivery.mkdir(exist_ok=True)
    for name, file in files.items():
        shutil.copyfile(file, delivery / name)
    stage = Usd.Stage.Open(str(delivery / primary))
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    UsdGeom.Scope.Define(stage, body + "/Physics")
    author_collision(stage, body, paths["sim"], material, physics)
    author_physx(stage, body, material, paths, roles, physics, triangles)
    authored = stage.GetRootLayer()
    authored.customLayerData = {**authored.customLayerData, "surfaceMassSource": mass_source}
    authored.Save()
    reopened = Usd.Stage.Open(str(delivery / primary))
    evidence = read_surface_evidence(reopened, body, paths["sim"], material)
    actual = evidence["parameters"]
    if any(actual.get(name) != (float(np.float32(value)) if name in actual and type(actual[name]) is float else value)
           for name, value in physics.items()):
        raise ValueError("中间 USDC 的 PhysX 属性回读不一致")
    entries = [{"path": item.relative_to(delivery).as_posix(), "directory": item.is_dir(), "status": "ready"}
               for item in sorted(delivery.rglob("*"))]
    return {"asset_files": {"path": str(output), "primary_file": primary.as_posix(), "entries": entries,
                            "status": "physx_ready",
                            **({"source_asset_root": bundle["source_asset_root"]} if bundle.get("source_asset_root") else {})},
            "report": {"passed": True, "stage": "single_layer_physx_usdc",
                       "physics": {**evidence, "mass_source": mass_source, "area_m2": area,
                                   "sim_extent_m": np.ptp(data["sim"][0], axis=0).tolist(),
                                   "parameters_match": True}, "source_report": report,
                        "intermediate": {"directory": bundle["path"], "file": primary.as_posix()}}}


def add_physx(bundle, folder, credentials, overrides):
    folder = Path(folder)
    output = folder / "delivery"
    with usd_staging(folder, "physx-") as temp:
        result = stage_physx(bundle, temp, output, credentials, overrides)
        (temp / "delivery").rename(output)
    return result


def build(primary, files, package_root, log, params):
    source, report, asset, roles, data, triangles, area = read_handoff(primary, files)
    info = source.GetRootLayer().customLayerData
    name = _identifier(asset)
    root = "/" + name
    name = params.get("body_name") or name
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
        raise ValueError("柔体主体名称必须是有效的 USD Prim 名")
    body = root + "/Geometry/" + name
    paths = {"high": body + "/Visuals/" + name, "sim": body + "/" + name + "_Sim001"}
    metadata = info.get("SimReady_Metadata", {})
    if mass_source := info.get("surfaceMassSource"):
        original_body = str(source.GetDefaultPrim().GetPath())
        physics = surface_parameters(read_physics(source, original_body, str(roles["sim"].GetPath()),
                                                   original_body + "/Physics/PhysicsMaterial"))
    else:
        physics, mass_source = physics_values(info, params.get("physics_parameters", {}), area)
    mass = physics["omniphysics:mass"]
    package = package_root / asset
    usd = package / "simready_usd"
    entry = usd / (asset + ".usda")
    payloads = usd / "Payloads"
    (payloads / "Physics").mkdir(parents=True)
    write_mesh_layers(payloads, root, body, roles, paths)
    textures = copy_textures(primary, files, usd)
    labels = write_materials(payloads, root, paths["high"], roles["high"], textures, params.get("material_labels", {}))
    write_physics(payloads, root, body, paths, roles, physics, triangles)
    all_points = np.concatenate([data[role][0] for role in paths])
    extent = [Gf.Vec3f(*map(float, row)) for row in (all_points.min(axis=0), all_points.max(axis=0))]
    front_orientation = report.get("front_orientation", {})
    source_name = report.get("source_file", primary.name)
    compose(entry, root, source_name, extent, mass, metadata, mass_source, front_orientation)

    (package / "L4.md").write_text(f"# {asset}\n\n入口为 `simready_usd/{entry.name}`。\n\n"
                                   f"源交付为 `{source_name}`。{report.get('structure_notes', '')}\n"
                                   f"\n柔体质量 {mass:.6g} kg。质量依据见入口层 massSource。\n", encoding="utf-8")
    composed = Usd.Stage.Open(str(entry))
    if front_orientation and composed.GetRootLayer().customLayerData.get("clothFrontAxis") != front_orientation["usd_axis"]:
        raise ValueError("服装正面轴元数据回读不一致")
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(entry))
    if (composed.GetCompositionErrors() or unresolved
            or any(not Path(p).is_relative_to(usd) for p in [*(l.realPath for l in layers), *assets])):
        raise ValueError("USD 组合有遗漏或包外依赖")
    for prim in composed.TraverseAll():
        if not prim.IsDefined():
            raise ValueError(f"合成后缺少 Prim 定义：{prim.GetPath()}")
        for relationship in prim.GetRelationships():
            if any(not composed.GetObjectAtPath(t) for t in relationship.GetTargets()):
                raise ValueError(f"无效的关系目标：{relationship.GetPath()}")
    visual = UsdGeom.Mesh.Get(composed, paths["high"])
    for target in [visual, *UsdGeom.Subset.GetAllGeomSubsets(visual)]:
        bound = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial()[0]
        shader = bound.ComputeSurfaceSource()[0] if bound else None
        if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
            raise ValueError(f"可视材质缺少 UsdPreviewSurface：{target.GetPath()}")
    for role, target in paths.items():
        mesh = UsdGeom.Mesh.Get(composed, target)
        if not all(np.array_equal(a, b) for a, b in zip(data[role], mesh_data(mesh))):
            raise ValueError(f"{role} 网格回读与源交付不一致")
        pose = roles.get("bind_" + role, roles[role])
        if mesh.GetPrim().GetAttribute("deformablePose:bind:omniphysics:points").Get() != pose.GetPointsAttr().Get():
            raise ValueError(f"{role} 绑定姿态回读与源不符")
    attachments = {}
    attachment_scope = composed.GetPrimAtPath(body + "/Attachments")
    for prim in attachment_scope.GetChildren() if attachment_scope else []:
        original = source.GetDefaultPrim().GetChild("Attachments").GetChild(prim.GetName())
        for side in (0, 1):
            ids = f"omniphysics:vtxIndicesSrc{side}"
            if (prim.GetRelationship(f"omniphysics:src{side}").GetTargets() != [Sdf.Path(paths["sim"])]
                    or prim.GetAttribute(ids).Get() != original.GetAttribute(ids).Get()):
                raise ValueError("软连接顶点配对或目标回读不一致")
        attachments[prim.GetName()] = len(prim.GetAttribute("omniphysics:vtxIndicesSrc0").Get())
    render_preview(entry, log)
    from PIL import Image
    previews = {}
    for path in (usd / "Previews/thumbnails.png", usd / ".thumbs/256x256" / (entry.name + ".png")):
        with Image.open(path) as image:
            previews[path.relative_to(usd).as_posix()] = list(image.size)
    evidence = read_surface_evidence(composed, body, paths["sim"], root + "/Physics/PhysicsMaterial")
    actual = evidence["parameters"]
    for key, expected in physics.items():
        value = actual.get(key)
        if value is None or value != (float(np.float32(expected)) if type(value) is float else expected):
            raise ValueError(f"柔体参数回读与设置不符：{key}")
    variants = composed.GetDefaultPrim().GetVariantSets()
    physics_check = {"body": body, "requested": params.get("physics_parameters", {}), "parameters": actual, "mass_source": mass_source, "area_m2": area,
                     "material_bound": evidence["material_bound"], "parameters_match": True}
    package_check = {"entry": entry.relative_to(package).as_posix(), "roles": paths,
                     "front_orientation": front_orientation,
                     "previews": previews, "level_documents": [p.name for p in package.glob("L[345].md")],
                     "attachment_pairs": attachments, "material_labels": labels,
                     "layers": sorted(Path(layer.realPath).relative_to(usd).as_posix() for layer in layers),
                     "unresolved": list(unresolved), "variants": {k: variants.GetVariantSelection(k) for k in VARIANTS},
                     "bind_roles": sorted(k for k in roles if k.startswith("bind_")),
                     "mesh_roundtrip": True, "bind_pose_roundtrip": True, "texture_count": len(textures)}
    return package, entry, {"passed": physics_check["material_bound"], "physics": physics_check, "package": package_check, "mode": "deformable_surface", "standard": "20261123",
                            "mass_kg": mass, "source": primary.as_posix(), "solver_tested": False,
                            "texture_paths": textures, "source_report": report,
                            "prims": [{"path": str(p.GetPath()), "type": p.GetTypeName()} for p in composed.Traverse()]}


def convert(bundle, folder, credentials=None, *, params=None):
    folder = Path(folder)
    output = folder / "delivery"
    with usd_staging(folder, "surface-") as temp:
        primary, files, _ = input_files(bundle, temp, credentials)
        package, entry, report = build(primary, files, temp / "package", folder / "surface_preview.log", params or {})
        relative = entry.relative_to(package).as_posix()
        entries = [{"path": p.relative_to(package).as_posix(), "directory": p.is_dir(), "status": "ready"}
                   for p in sorted(package.rglob("*"))]
        package.parent.rename(output)
    return {"asset_files": {"path": str(output / package.name), "primary_file": relative, "status": "surface_asset",
                            "entries": entries, "prims": report["prims"],
                            **({"source_asset_root": bundle["source_asset_root"]} if bundle.get("source_asset_root") else {})},
            "report": report}

def check_published(bundle, temp, credentials, report):
    from PIL import Image

    primary, files, _ = input_files(bundle, temp, credentials)
    expected = {entry["path"]: entry.get("sha256") for entry in bundle["entries"]
                if not entry.get("directory")}
    for name, file in files.items():
        with file.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected.get(name.as_posix()):
                raise ValueError(f"目标文件与写入清单不一致：{name}")
    layers, assets = check_asset_manifest(primary, files)
    stage = Usd.Stage.Open(str(files[primary]))
    if not stage or stage.GetCompositionErrors() or not stage.GetDefaultPrim():
        raise ValueError("实际写出的 USD 入口无法完整组合")
    root = stage.GetDefaultPrim()
    metadata = stage.GetRootLayer().customLayerData
    front = metadata.get("clothFrontAxis")
    if front is not None:
        source_axis = metadata.get("clothSourceFrontAxis")
        if (source_axis, front) not in (("+Z", "+Y"), ("-Z", "+Y"), ("unknown", "unknown")):
            raise ValueError("目标入口的服装正面轴元数据无效")
        report["front_orientation"] = {"source_axis": source_axis, "usd_axis": front}
    if (root.GetTypeName() != "Xform" or Usd.ModelAPI(root).GetKind() != "component"
            or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z or UsdGeom.GetStageMetersPerUnit(stage) != 1
            or UsdPhysics.GetStageKilogramsPerUnit(stage) != 1):
        raise ValueError("目标入口的根 Prim 或单位不符合 Surface 规范")
    variants = {name: root.GetVariantSet(name).GetVariantSelection() for name in VARIANTS}
    if variants != {name: choice for name, (choice, _) in VARIANTS.items()}:
        raise ValueError("目标资产的默认变体不符合 Surface 规范")
    variant_options = {name: root.GetVariantSet(name).GetVariantNames() for name in VARIANTS}
    relationships = 0
    for prim in stage.TraverseAll():
        for relationship in prim.GetRelationships():
            targets = relationship.GetTargets()
            if any(not stage.GetObjectAtPath(target) for target in targets):
                raise ValueError(f"目标 USD 的关系路径无效：{relationship.GetPath()}")
            relationships += len(targets)
    geometry = root.GetChild("Geometry")
    bodies = [prim for prim in geometry.GetChildren() if prim.IsA(UsdGeom.Xform)] if geometry else []
    if len(bodies) != 1:
        raise ValueError("目标柔体包需要一个位于 Geometry 的主体 Xform")
    body = bodies[0]
    sim = body.GetChild(body.GetName() + "_Sim001")
    visuals = body.GetChild("Visuals")
    visual_meshes = [prim for prim in visuals.GetChildren() if prim.IsA(UsdGeom.Mesh)] if visuals else []
    if not sim or not sim.IsA(UsdGeom.Mesh) or not visual_meshes:
        raise ValueError("目标柔体包缺少 Sim 或 Visual Mesh")
    physics_path = str(root.GetPath()) + "/Physics/PhysicsMaterial"
    physics = read_surface_evidence(stage, str(body.GetPath()), str(sim.GetPath()), physics_path)["parameters"]
    if CONTACT_OFFSET in physics:
        report["physics_contact_offset_m"] = physics[CONTACT_OFFSET]
        report["physics_surface_thickness_m"] = physics[SURFACE_THICKNESS]
    meshes = {}
    visual_materials = {}
    for prim in (sim, *visual_meshes):
        mesh = UsdGeom.Mesh(prim)
        points, counts, _ = mesh_data(mesh)
        pose = prim.GetAttribute("deformablePose:bind:omniphysics:points")
        pose_points = pose.Get() if pose else None
        schemas = prim.GetMetadata("apiSchemas")
        bind_api = "OmniPhysicsDeformablePoseAPI:bind"
        if (not schemas or bind_api not in schemas.GetAppliedItems()
                or pose_points is None or len(pose_points) != len(points)
                or not np.isfinite(np.asarray(pose_points)).all()):
            raise ValueError(f"目标网格绑定姿态无效：{prim.GetPath()}")
        if not mesh.GetOrientationAttr().HasAuthoredValueOpinion():
            raise ValueError(f"目标网格没有明确声明朝向：{prim.GetPath()}")
        purpose = mesh.GetPurposeAttr().Get()
        if purpose != ("guide" if prim == sim else "render"):
            raise ValueError(f"目标网格 purpose 无效：{prim.GetPath()}")
        meshes[str(prim.GetPath())] = {"purpose": purpose, "points": len(points), "faces": len(counts),
                                        "orientation": mesh.GetOrientationAttr().Get(), "normals_match_winding": True,
                                        "normal_interpolation": mesh.GetNormalsInterpolation(),
                                        "normals": len(mesh.GetNormalsAttr().Get()),
                                        "bind_points": len(pose_points), "bind_schema": bind_api}
    visual_bindings = {}
    for prim in visual_meshes:
        mesh = UsdGeom.Mesh(prim)
        for owner in (mesh, *UsdGeom.Subset.GetAllGeomSubsets(mesh)):
            material = UsdShade.MaterialBindingAPI(owner).ComputeBoundMaterial()[0]
            shader = material.ComputeSurfaceSource()[0] if material else None
            labels = material.GetPrim().GetAttribute("semantics:labels:material").Get() if material else None
            if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface" or not labels:
                raise ValueError(f"目标材质缺少语义标签或 UsdPreviewSurface：{owner.GetPath()}")
            visual_materials[str(material.GetPath())] = list(labels)
            visual_bindings[str(owner.GetPath())] = str(material.GetPath())
    previews = {}
    for relative, size in [("Previews/thumbnails.png", (1024, 1024)),
                           (f".thumbs/256x256/{primary.name}.png", (256, 256))]:
        with Image.open(files[primary.parent / relative]) as image:
            if image.size != size:
                raise ValueError(f"目标预览尺寸不符合规范：{relative}，{image.size}")
            previews[relative] = list(image.size)
            image.verify()
    report.update(passed=True, verified_files=len(files), previews=previews, default_prim=str(root.GetPath()),
                  units={"up_axis": "Z", "meters_per_unit": 1.0, "kilograms_per_unit": 1.0},
                  surface_body=str(body.GetPath()), sim_mesh=str(sim.GetPath()), physics_material_bound=True,
                  physics_material=physics_path, meshes=meshes, visual_material_semantics=visual_materials,
                  visual_material_bindings=visual_bindings, usd_preview_surface_bound=True,
                  composition_errors=[], unresolved_dependencies=[], package_bytes_match=True,
                  variants=variants, variant_options=variant_options, resolved_relationship_targets=relationships,
                  layers=sorted(Path(layer.realPath).relative_to(files[primary].parent).as_posix()
                                                   for layer in layers),
                  texture_count=len(assets), level_documents=[name.as_posix() for name in files
                                                               if name.as_posix() in ("L3.md", "L4.md", "L5.md")])


def verify_published(bundle, folder, credentials=None):
    from pxr import Tf

    report = {"passed": False, "destination": bundle["path"], "entry": bundle["primary_file"]}
    try:
        with usd_staging(folder, "published-") as temp:
            check_published(bundle, temp, credentials, report)
    except (ValueError, OSError, Tf.ErrorException) as exc:
        report["failure"] = str(exc)
    return {"report": report}
