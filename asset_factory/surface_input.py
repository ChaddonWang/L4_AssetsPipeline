"""Resolve and check a surface handoff before conversion or publication."""
import json
from pathlib import Path, PurePosixPath
import re
import shutil
from urllib.parse import unquote, urlsplit

from pxr import Usd, UsdShade, UsdUtils

from .normalization import relative_path
from .normalization_io import inventory
from .nucleus import read_path, remote_file
from .personal_paths import asset_path
from .raw_usd import Textures, _identifier
from .surface_asset import copy_textures, input_files, layer, read_handoff, usd_staging


USD_SUFFIXES = {".usd", ".usda", ".usdc"}
FORMATS = USD_SUFFIXES | {".fbx"}


def source_path(source, requested, credentials):
    remote = "omni_path" in source
    if remote:
        location = source["omni_path"]
        path, directory = location["uri"], location["directory"]
        name = lambda value: PurePosixPath(unquote(urlsplit(value).path)).name
        join = lambda base, child: remote_file({"uri": base, "directory": True}, child)
        listing = lambda folder: read_path(folder, credentials)["entries"]
    else:
        path = str(asset_path(source["file_path"]))
        directory = Path(path).is_dir()
        name = lambda value: Path(value).name
        join = lambda base, child: str(Path(base) / child)
        listing = lambda folder: [{"name": p.name, "directory": p.is_dir()} for p in Path(folder).iterdir()
                                  if not p.is_symlink()]
        if directory:
            location = {"entries": listing(path)}
    if requested:
        if not directory:
            raise ValueError("地址已指向文件，请清空相对 FBX / USD")
        file = join(path, relative_path(requested, metadata=True))
    elif not directory:
        file = path
    else:
        rows = location["entries"]
        if any(row["directory"] and row["name"] == name(path) for row in rows):
            path = join(path, name(path))
            rows = listing(path)
        files = sorted(row["name"] for row in rows if not row["directory"] and Path(row["name"]).suffix.lower() in FORMATS)
        preferred = [file for file in files if Path(file).stem.casefold() == (name(path) + "_methodDefault").casefold()]
        candidates = preferred or files
        if len(candidates) != 1:
            raise ValueError(f"目录需要唯一 FBX / USD，或指定相对文件。候选：{files}")
        file = join(path, candidates[0])
    if Path(name(file)).suffix.lower() not in FORMATS:
        raise ValueError("输入需要 FBX、USD、USDA 或 USDC")
    parent = file.rsplit("/", 1)[0] if remote else str(Path(file).parent)
    outer = parent.rsplit("/", 1)[0] if remote else str(Path(parent).parent)
    if name(outer) == name(parent) or name(parent) == "simready_usd":
        parent = outer
    return file, parent


def snapshot(source, folder, credentials):
    listing = inventory(source, credentials)
    primary = listing["selected_file"]
    entries = [{"path": row["path"]} for row in listing["files"]]
    filename, files, _ = input_files({"path": listing["source_root"], "primary_file": primary, "entries": entries},
                                     folder, credentials)
    return files[filename], list(files.values())


def usd_evidence(stage, roles):
    names = set()
    high = roles["high"]
    for owner in (high, *[sub for sub in high.GetPrim().GetChildren() if sub.GetTypeName() == "GeomSubset"]):
        material = UsdShade.MaterialBindingAPI(owner).ComputeBoundMaterial()[0]
        if material:
            shader = material.ComputeSurfaceSource()[0]
            if not shader or shader.GetIdAttr().Get() != "UsdPreviewSurface":
                raise ValueError(f"USD 视觉材质缺少 UsdPreviewSurface：{material.GetPath()}")
            names.add(material.GetPrim().GetName())
    if stage.GetCompositionErrors():
        raise ValueError("USD 存在未解析的组合依赖")
    return sorted(names)


def check_handoff(uri, temp, output, credentials):
    original, files = snapshot(uri, temp, credentials)
    handoff = temp / "handoff"
    handoff.mkdir()
    if original.suffix.casefold() == ".fbx":
        from .surface_fbx import build_handoff

        asset = re.sub(r"_method[a-z0-9_]+$", "", original.stem, flags=re.IGNORECASE)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_]{0,79}", asset):
            raise ValueError("FBX 文件名需要包含合法资产 ID")
        primary = handoff / (asset + ".usdc")
        stage = layer(primary, "/" + _identifier(asset))
        textures = Textures(handoff / "textures")
        evidence = build_handoff(stage, asset, original, files, textures, output)
        intermediate = {"asset_id": asset, "source_file": original.name,
                        "structure_notes": "角色、拓扑、点序和材质由 FBX SDK 原生回读。"}
        metadata = {"category": "towel", "qcode": "Q131696"} if re.fullmatch(r"towel\d*", asset, re.I) else {}
        stage.GetRootLayer().customLayerData = {"clothReport": json.dumps(intermediate, ensure_ascii=False),
                                                "SimReady_Metadata": metadata}
        stage.GetRootLayer().Save()
    else:
        primary = handoff / original.name
        layers, dependencies, unresolved = UsdUtils.ComputeAllDependencies(str(original))
        if not layers or unresolved or any(Path(path).resolve() not in files for path in dependencies):
            raise ValueError(f"USD 存在未交付的包外或缺失依赖：{list(unresolved)}")
        if len(layers) != 1:
            raise ValueError("请输入单层 Sim / High 几何交付 USD")
        shutil.copyfile(original, primary)
        for filename in dependencies:
            source_file = Path(filename).resolve()
            relative = source_file.relative_to(original.parent)
            if not relative.is_relative_to("textures"):
                raise ValueError(f"USD 贴图需要位于文件旁的 textures 目录：{relative}")
            target_file = handoff / relative
            target_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file, target_file)
        evidence = {"source_units": {"meters_per_unit": 1.0, "up_axis": "Z"}}

    _, files, _ = input_files({"path": str(handoff), "primary_file": primary.name, "entries": [
        {"path": file.relative_to(handoff).as_posix()} for file in handoff.rglob("*") if file.is_file()]}, temp, None)
    stage, _, asset, roles, data, _, area = read_handoff(PurePosixPath(primary.name), files)
    if original.suffix.casefold() in USD_SUFFIXES:
        copy_textures(PurePosixPath(primary.name), files, temp / "checked_textures")
        evidence.update(roles={role: {"source": str(roles[role].GetPath()), "points": len(values[0]),
                                     "faces": len(values[1])} for role, values in data.items()},
                        visual_materials=usd_evidence(stage, roles),
                        bind_pose="explicit" if "bind_sim" in roles else "mesh_points")
    evidence.update(passed=True, asset_id=asset, input_format=original.suffix.lstrip(".").upper(),
                    source=uri, sim_area_m2=area, texture_count=len(files) - 1)
    entries = [{"path": file.as_posix(), "directory": False} for file in sorted(files)]
    return primary.name, entries, evidence


def inspect_source(source, params, output, credentials=None):
    uri, asset_root = source_path(source, params["relative_file"], credentials)
    destination = output / "handoff"
    with usd_staging(output, "surface-input-") as temp:
        primary, entries, evidence = check_handoff(uri, temp, output, credentials)
        (temp / "handoff").rename(destination)
    return {"asset_files": {"path": str(destination), "primary_file": primary, "entries": entries,
                            "source_asset_root": asset_root}, "report": evidence}
