"""Select a mesh inside a normalized cloth asset directory."""
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

from .base_tools import MESH_FORMATS


def texture_source(raw, configured):
    if configured:
        return configured
    if uri := raw.get("source_uri"):
        return uri.rsplit("/", 1)[0] + "/textures"
    if path := raw.get("source_path"):
        return str(Path(path).parent / "textures")
    return ""


def select_raw(names, asset_id, requested):
    names = sorted(name for name in names if PurePosixPath(name).suffix.lower() in MESH_FORMATS)
    request = requested.strip()
    if request.startswith("3d_raw/"):
        request = request.removeprefix("3d_raw/")
    if request:
        if request not in names:
            raise ValueError("指定模型不在 3d_raw 的直接子文件中")
        return request
    canonical = f"{asset_id}_raw.usdc"
    if canonical in names:
        return canonical
    if len(names) == 1:
        return names[0]
    if not names:
        raise ValueError("3d_raw 中没有可处理的 USD / FBX / OBJ")
    raise ValueError("3d_raw 中有多个源模型，请在导入节点指定文件：" + ", ".join(names[:15]))


def local_raw(directory, requested):
    raw = directory / "3d_raw"
    if not raw.is_dir() or not raw.resolve().is_relative_to(directory):
        raise ValueError("请选择包含 3d_raw 子目录的服装资产路径")
    name = select_raw([p.name for p in raw.iterdir() if p.is_file() and p.resolve().is_relative_to(raw.resolve())],
                      directory.name, requested)
    return raw / name, directory.name


def nucleus_raw(location, requested, credentials):
    from .nucleus import read_path, remote_file

    if not location.get("directory"):
        raise ValueError("omniPath 须指向包含 3d_raw 的资产目录")
    uri = location["uri"]
    asset_id = PurePosixPath(unquote(urlsplit(uri).path)).name
    if not any(entry["name"] == "3d_raw" and entry["directory"] for entry in location["entries"]):
        raise ValueError("Nucleus 资产路径下没有 3d_raw")
    raw = read_path(remote_file(location, "3d_raw"), credentials)
    name = select_raw([entry["name"] for entry in raw["entries"] if not entry["directory"] and "/" not in entry["name"]],
                      asset_id, requested)
    return remote_file(raw, name), asset_id
