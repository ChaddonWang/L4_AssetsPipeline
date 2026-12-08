"""Bounded source inventory and byte-preserving local packages (worker-only IO)."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
from urllib.parse import quote

from .normalization import MAX_FILES, MAX_TOTAL_BYTES, MESH_SUFFIXES, relative_path, validate_plan, output_paths

IGNORE = {".git", ".thumbs", "__pycache__", ".pytest_cache"}
SIDE_SUFFIXES = {".mtl", ".bin", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".exr", ".webp", ".bmp", ".dds", ".json"}
SIDE_DIRECTORIES = {"textures", "texture", "materials", "maps", "images", "payloads", "layers", "assets", "buffers", "dependencies", "deps", "tex"}


def _budget(files):
    if not files:
        raise ValueError("输入路径没有可整理的文件")
    if len(files) > MAX_FILES or sum(row["size"] for row in files) > MAX_TOTAL_BYTES:
        raise ValueError("归一化输入超过 512 个文件或 1 GiB，请拆分资产")
    if not any(PurePosixPath(row["path"]).suffix.lower() in MESH_SUFFIXES for row in files):
        raise ValueError("输入清单中没有可识别的模型文件")


def _included(name, directory, selected):
    return (selected is None or name == selected
            or directory and name.casefold() in SIDE_DIRECTORIES
            or (not directory and PurePosixPath(name).suffix.lower() in SIDE_SUFFIXES | {".usd", ".usda", ".usdc"}))


def inventory(target, credentials=None):
    if target.startswith("omniverse://"):
        from .nucleus import open_client, normalize_uri, _check
        root = normalize_uri(target)
        client, registration = open_client(root, credentials)
        status, info = client.stat(root)
        _check(client, status, "读取归一化输入")
        is_directory = bool(info.flags & client.ItemFlags.CAN_HAVE_CHILDREN)
        selected = None if is_directory else PurePosixPath(root).name
        if not is_directory:
            from urllib.parse import unquote
            selected = unquote(selected)
            root = root.rsplit("/", 1)[0]
        files = []

        def walk(uri, prefix="", depth=0):
            if depth > 10:
                raise ValueError("输入目录深度超过 10 层")
            status, rows = client.list(uri)
            _check(client, status, "列出归一化目录")
            for entry in rows:
                name = entry.relative_path
                if name in IGNORE:
                    continue
                if "/" in name or "\\" in name or name in (".", ".."):
                    raise ValueError("Nucleus 返回了无效的目录项")
                directory = bool(entry.flags & client.ItemFlags.CAN_HAVE_CHILDREN)
                if not prefix and not _included(name, directory, selected):
                    continue
                path = prefix + name
                relative_path(path, metadata=True)
                if directory:
                    walk(uri + "/" + quote(name, safe=""), path + "/", depth + 1)
                else:
                    files.append({"path": path, "size": int(entry.size), "modified": str(entry.modified_time)})
                if len(files) > MAX_FILES or sum(row["size"] for row in files) > MAX_TOTAL_BYTES:
                    raise ValueError("归一化输入超过 512 个文件或 1 GiB，请拆分资产")
        walk(root)
        kind = "nucleus"
    else:
        source = Path(target).expanduser()
        if not source.exists() or source.is_symlink():
            raise ValueError("target file path 不存在或为符号链接")
        source = source.resolve()
        selected = None if source.is_dir() else source.name
        root = source if source.is_dir() else source.parent
        files = []

        def walk(directory, prefix="", depth=0):
            if depth > 10:
                raise ValueError("输入目录深度超过 10 层")
            for entry in sorted(directory.iterdir()):
                if entry.name in IGNORE:
                    continue
                if not prefix and not _included(entry.name, entry.is_dir(), selected):
                    continue
                if entry.is_symlink():
                    continue
                path = prefix + entry.name
                relative_path(path, metadata=True)
                if entry.is_dir():
                    walk(entry, path + "/", depth + 1)
                elif entry.is_file():
                    stat = entry.stat()
                    files.append({"path": path, "size": stat.st_size, "modified": str(stat.st_mtime_ns)})
                if len(files) > MAX_FILES or sum(row["size"] for row in files) > MAX_TOTAL_BYTES:
                    raise ValueError("归一化输入超过 512 个文件或 1 GiB，请拆分资产")
        walk(root)
        root = str(root)
        kind = "local"
    files.sort(key=lambda row: row["path"].casefold())
    _budget(files)
    return {"source_root": root, "source_type": kind, "selected_file": selected,
            "asset_hint": selected.rsplit(".", 1)[0] if selected else PurePosixPath(root).name,
            "files": files}


def materialize(p, folder, credentials=None):
    inventory_data, plan, rules = p["inventory"], p["plan"], p["rules"]
    validate_plan(plan, inventory_data, rules)
    # Recheck the inventory before writing so changing the source during an AI
    # call cannot silently produce a package from different source metadata.
    current = inventory(p["target_file_path"], credentials)
    if current != inventory_data:
        raise ValueError("输入在 AI 规划期间发生变化，请重新运行")
    folder = Path(folder).resolve()
    destination = folder / plan["asset_id"]
    staging = folder / "normalized.partial"
    if destination.exists() or staging.exists():
        raise ValueError("归一化输出目录已存在，请使用新的运行目录")
    if inventory_data["source_type"] == "local" and inventory_data["selected_file"] is None and folder.is_relative_to(Path(inventory_data["source_root"])):
        raise ValueError("归一化输出不能放在被扫描的源目录内")
    staging.mkdir()
    client = registration = None
    if inventory_data["source_type"] == "nucleus":
        from .nucleus import open_client, _check
        client, registration = open_client(inventory_data["source_root"], credentials)
    source_name = plan["source_model"]
    primary, texture_dir = output_paths(rules["settings"], plan["asset_id"])
    cache = folder / "source_cache"
    try:
        by_source = {row["path"]: row for row in inventory_data["files"]}
        if client:
            cache.mkdir()
            usd_source = Path(source_name).suffix.lower() in {".usd", ".usda", ".usdc", ".usdz"}
            for source, row in by_source.items():
                suffix = Path(source).suffix.lower()
                if source != source_name and suffix in MESH_SUFFIXES and not (usd_source and suffix in {".usd", ".usda", ".usdc"}):
                    continue
                if source != source_name and suffix not in SIDE_SUFFIXES | {".usd", ".usda", ".usdc", ".mdl", ".tga"}:
                    continue
                uri = inventory_data["source_root"] + "/" + quote(source, safe="/")
                status, _, content = client.read_file(uri)
                _check(client, status, "读取归一化源文件")
                data = bytes(content)
                if len(data) != row["size"]:
                    raise ValueError("源文件在复制时发生变化")
                local = cache / source
                local.parent.mkdir(parents=True, exist_ok=True)
                local.write_bytes(data)
            source_file = cache / source_name
        else:
            source_file = Path(inventory_data["source_root"]) / source_name
        from .raw_usd import convert
        with source_file.open("rb") as stream:
            source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        conversion = convert(source_file, staging / primary, staging / texture_dir)
        with source_file.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != source_hash:
                raise ValueError("源模型在格式转换期间发生变化，已停止")
        metadata = folder / "normalization_audit"
        metadata.mkdir()
        report = {"status": "ready_for_processing", "ai_used": True,
                  "geometry_processing_performed": False, "format_conversion_performed": True, "source_unchanged": True,
                  "rules_sha256": rules["sha256"], "prompt_sha256": hashlib.sha256(p["prompt"].encode()).hexdigest(),
                  "source_model": source_name, "source_sha256": source_hash, "conversion": conversion,
                  "reference_uri": rules["settings"].get("reference_uri")}
        for name, value in (("plan", plan), ("inventory", inventory_data), ("report", report)):
            (metadata / (name + ".json")).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        (metadata / "rules.md").write_text(rules["content"], encoding="utf-8")
        (metadata / "prompt.txt").write_text(p["prompt"], encoding="utf-8")
        entries = []
        for path in sorted(staging.rglob("*")):
            entries.append({"path": path.relative_to(staging).as_posix(), "directory": path.is_dir(),
                            "status": "actual", "size": path.stat().st_size if path.is_file() else 0})
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging)
        raise
    finally:
        if cache.exists():
            shutil.rmtree(cache)
    bundle = {"path": str(destination), "primary_file": primary,
              "preset": rules["settings"].get("preset", "custom"),
              "outline": {"path": str(destination), "status": report["status"], "entries": entries,
                          "primary_file": primary, "prims": conversion["prim_outline"]}}
    return {"asset_files": bundle, "report": report}
