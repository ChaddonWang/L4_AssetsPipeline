"""Author and independently reopen the visual USD, its materials and component frames."""
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
import trimesh
import manifold3d as mf

from .furniture_geometry import inspect_assembly
from .furniture_views import color_map, face_uv, rgb


def make_material(stage, path, key, mat, folder):
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(mat["metallic"])
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(mat["roughness"])
    diffuse = surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    color = rgb(mat) / 255.
    if mat["finish"] in ("plain", "stone", "lacquer"):
        linear = np.where(color <= .04045, color / 12.92, ((color + .055) / 1.055) ** 2.4)
        diffuse.Set(Gf.Vec3f(*linear))
    else:
        pixels = color_map(mat)
        texture = Path("Textures") / (key + ".png")
        (folder / texture.parent).mkdir(exist_ok=True)
        Image.fromarray(pixels).save(folder / texture)
        reader = UsdShade.Shader.Define(stage, path + "/UV")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Color")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture.as_posix()))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        for axis in ("wrapS", "wrapT"):
            tex.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        diffuse.ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material


CHANNELS = {
    "BaseColor": ("diffuseColor", "rgb", Sdf.ValueTypeNames.Color3f, Sdf.ValueTypeNames.Float3, "sRGB"),
    "Roughness": ("roughness", "r", Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Float, "raw"),
    "Normal": ("normal", "rgb", Sdf.ValueTypeNames.Normal3f, Sdf.ValueTypeNames.Float3, "raw"),
    "Metallic": ("metallic", "r", Sdf.ValueTypeNames.Float, Sdf.ValueTypeNames.Float, "raw"),
}


def baked_material(stage, path, maps):
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path + "/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    reader = UsdShade.Shader.Define(stage, path + "/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
    coords = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    for channel, (name, output, input_type, output_type, space) in CHANNELS.items():
        tex = UsdShade.Shader.Define(stage, path + "/" + channel)
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(space)
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(maps[channel]))
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(coords)
        if channel == "Normal":
            tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set((2., 2., 2., 1.))
            tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set((-1., -1., -1., 0.))
        for axis in ("wrapS", "wrapT"):
            tex.CreateInput(axis, Sdf.ValueTypeNames.Token).Set("clamp")
        surface.CreateInput(name, input_type).ConnectToSource(tex.CreateOutput(output, output_type))
    material.CreateSurfaceOutput().ConnectToSource(surface.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return material


def verify_maps(material, maps):
    surface, _ = material.ComputeSurfaceSource()[:2]
    if not surface or surface.GetIdAttr().Get() != "UsdPreviewSurface":
        raise ValueError("USD 缺少 Preview Surface")
    for channel, (name, output, _, _, space) in CHANNELS.items():
        link = surface.GetInput(name).GetConnectedSource()
        tex = UsdShade.Shader(link[0]) if link else None
        if not tex or link[1] != output or tex.GetIdAttr().Get() != "UsdUVTexture":
            raise ValueError(f"{name} 的 USD 纹理连接无效")
        coords = tex.GetInput("st").GetConnectedSource()
        reader = UsdShade.Shader(coords[0]) if coords else None
        if (tex.GetInput("file").Get().path != maps[channel] or tex.GetInput("sourceColorSpace").Get() != space
                or not reader or reader.GetIdAttr().Get() != "UsdPrimvarReader_float2"
                or reader.GetInput("varname").Get() != "st"):
            raise ValueError(f"{name} 的纹理、色彩空间或 UV 来源不匹配")


def write_usd(path, design, meshes, surfaces=None, *, placeholders=False):
    stage = Usd.Stage.CreateNew(str(path))
    root = "/" + design["asset_id"]
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, root).GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    looks = root + ("/Materials" if placeholders else "/Looks")
    UsdGeom.Scope.Define(stage, looks)
    UsdGeom.Scope.Define(stage, root + "/Geometry")
    materials = {key: make_material(stage, looks + "/" + key, key, mat, path.parent)
                 for key, mat in design["materials"].items()} if placeholders or surfaces is None else {}
    index = []
    pivots = {m["owner"]:m for m in design.get("sweeps",[]) if design.get("mechanism")}
    for part in design["parts"]:
        key, owner = part["id"], part["owner"]
        mesh = meshes[key]
        group_path = root + "/Geometry/" + owner
        owner_xform = UsdGeom.Xform.Define(stage, group_path)
        if owner in pivots and not owner_xform.GetOrderedXformOps():
            owner_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble,"pivot").Set(Gf.Vec3d(*pivots[owner]["pivot_m"]))
            axis=int(np.argmax(np.abs(pivots[owner]["turn_deg"])))
            (owner_xform.AddRotateXOp,owner_xform.AddRotateYOp,owner_xform.AddRotateZOp)[axis]().Set(0)
            owner_xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble,"pivot",True)
        if placeholders:
            group_path += "/Visuals"
            UsdGeom.Scope.Define(stage, group_path)
        target = UsdGeom.Mesh.Define(stage, group_path + "/" + key)
        local = np.asarray(mesh.vertices) - part["origin_m"]
        target.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*part["origin_m"]))
        target.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local.astype("f")))
        if surfaces is None:
            faces, normals = mesh.faces, mesh.face_normals
            uv = face_uv(local, faces, normals, part)
            bound = materials[part["material"]]
            maps = None
        else:
            faces, uv, maps = surfaces[key]
            normals = mesh.face_normals[::2]
            bound = materials[part["material"]] if placeholders else baked_material(stage, looks + "/" + key, maps)
        if placeholders:
            target.CreatePurposeAttr("render")
            target.CreateExtentAttr([Gf.Vec3f(*local.min(axis=0)), Gf.Vec3f(*local.max(axis=0))])
            target.CreateOrientationAttr("rightHanded")
            target.CreateDoubleSidedAttr(False)
            target.CreateVisibilityAttr("inherited")
            target.CreateDisplayColorAttr([bound.ComputeSurfaceSource()[0].GetInput("diffuseColor").Get()])
        target.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), faces.shape[1], "i")))
        target.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel().astype("i")))
        target.CreateSubdivisionSchemeAttr("none")
        # Average the bevel's shallow facets and preserve hard creases on planar panels.
        smooth = mesh.vertex_normals[faces].copy()
        hard = (smooth * normals[:, None, :]).sum(axis=2) < np.cos(np.radians(35))
        smooth[hard] = np.broadcast_to(normals[:, None, :], smooth.shape)[hard]
        target.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(smooth.reshape(-1, 3).astype("f")))
        target.SetNormalsInterpolation("faceVarying")
        st = UsdGeom.PrimvarsAPI(target).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
        st.Set(Vt.Vec2fArray.FromNumpy(uv.reshape(-1, 2).astype("f")))
        UsdShade.MaterialBindingAPI.Apply(target.GetPrim()).Bind(bound)
        index.append({"id": key, "owner": owner, "prim": str(target.GetPath()), "origin_m": part["origin_m"],
                      "material": part["material"], "binding": str(bound.GetPath()),
                      "corners_per_face": faces.shape[1], **({"textures": maps} if maps else {})})
    stage.GetRootLayer().Save()
    return index


def readback(path, design, index):
    stage = Usd.Stage.Open(str(path))
    if UsdGeom.GetStageUpAxis(stage) != "Z" or UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError("USD 坐标或单位不符")
    xf = UsdGeom.XformCache()
    parts, meshes, attributes = {}, {}, {}
    expected = {row["prim"] for row in index}
    if expected != {str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)}:
        raise ValueError("USD 部件清单与装配网格不一致")
    for row in index:
        key = row["id"]
        target = UsdGeom.Mesh.Get(stage, row["prim"])
        local = np.asarray(target.GetPointsAttr().Get(), dtype=float)
        transform = xf.GetLocalToWorldTransform(target.GetPrim())
        vertices = trimesh.transform_points(local, np.array(transform).T)
        width = row["corners_per_face"]
        counts = np.asarray(target.GetFaceVertexCountsAttr().Get())
        if not len(counts) or not np.all(counts == width):
            raise ValueError(f"{key} 的 USD 面类型与交付要求不符")
        faces = np.asarray(target.GetFaceVertexIndicesAttr().Get()).reshape(len(counts), width)
        uv = np.asarray(UsdGeom.PrimvarsAPI(target).GetPrimvar("st").ComputeFlattened()).reshape(-1, width, 2)
        tri = [0, 1, 2, 0, 2, 3] if width == 4 else [0, 1, 2]
        corners = uv[:, tri].reshape(-1, 3, 2)
        u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
        normals = np.asarray(target.GetNormalsAttr().Get())
        material, _ = UsdShade.MaterialBindingAPI(target).ComputeBoundMaterial()
        if (not material or str(material.GetPath()) != row["binding"]
                or len(uv) != len(faces) or not np.isfinite(uv).all()
                or np.any(np.abs(u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]) <= 1e-16)
                or len(normals) != faces.size or not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-4)
                or not np.allclose(np.asarray(transform.ExtractTranslation()), row["origin_m"], atol=1e-8)):
            raise ValueError(f"USD 回读 {key} 材质、UV、法线或局部原点无效")
        if width == 4:
            with np.load(path.parent / "UV" / (key+".npz")) as atlas, np.load(path.parent / "Topology" / (key+".npz")) as topo:
                if (not np.array_equal(uv, atlas["uv"].astype("f")) or not np.array_equal(faces, topo["quads"])
                        or not np.allclose(vertices, topo["points"], atol=1e-7)):
                    raise ValueError(f"{key} 的 USD 数据与烘焙输入不符")
            if "textures" in row:
                verify_maps(material, row["textures"])
            else:
                shader = material.ComputeSurfaceSource()[0]
                if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface" or shader.GetInput("diffuseColor").Get() is None:
                    raise ValueError(f"{key} 的默认材质无效")
        faces = faces[:, tri].reshape(-1, 3)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        solid = mf.Manifold(mf.Mesh64(np.ascontiguousarray(vertices), np.ascontiguousarray(faces, dtype="uint64")))
        if solid.status() != mf.Error.NoError or len(solid.decompose()) != 1:
            raise ValueError(f"USD 回读 {key} 的流形拓扑无效")
        meshes[key], parts[key] = mesh, solid
        attributes[key] = {"material": str(material.GetPath()), "uv_corners": int(uv.size // 2),
                           "face_count": len(counts), "corners_per_face": width, "normal_corners": len(normals), "origin_m": list(transform.ExtractTranslation())}
    textures = set()
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader):
            file = UsdShade.Shader(prim).GetInput("file")
            if file:
                asset_path = file.Get()
                if not asset_path.resolvedPath:
                    raise ValueError(f"USD 贴图无法解析 {prim.GetPath()}")
                textures.add(asset_path.path)
    report = inspect_assembly(design, parts, meshes)
    for key, fields in attributes.items():
        report["components"][key].update(fields)
    report.update(source_file=path.name, meters_per_unit=1, up_axis="Z", texture_dependencies=sorted(textures))
    return report
