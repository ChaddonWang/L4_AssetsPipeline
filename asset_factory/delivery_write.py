"""Publish an upstream delivery manifest without regenerating its contents."""

from hashlib import file_digest, sha256
from pathlib import Path, PurePosixPath
import os
import shutil
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from uuid import uuid4

from .nucleus import _check, normalize_uri, open_client
from .normalization import relative_path


LOCK = ".1011usd-write-lock"
STAGING_PREFIX = ".1011usd-stage-"


def destination_path(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Write: 请指定本地目录或 omniverse:// 目标目录")
    if value.startswith("omniverse://"):
        return normalize_uri(value)
    if "://" in value:
        raise ValueError("Write: 目标仅支持本地目录和 omniverse://")
    from .personal_paths import asset_path
    return str(asset_path(value))


def write_destination(bundle, params):
    mode = params["mode"]
    source = bundle.get("source_asset_root")
    if mode == "intermediate":
        return destination_path(params["destination"] or bundle.get("intermediate_directory"))
    destination = destination_path(params["destination"] or (source if mode == "path" else ""))
    if mode != "path":
        return destination

    primary = PurePosixPath(relative_path(bundle["primary_file"], metadata=True))
    asset = primary.stem
    target = PurePosixPath(unquote(urlsplit(destination).path))
    if target.name == "simready_usd" and target.parent.name == asset:
        destination = destination.rsplit("/", 1)[0]
    if source:
        original_root = destination_path(source)
        if destination == original_root.rstrip("/") + "/" + asset:
            destination = original_root
    if PurePosixPath(unquote(urlsplit(destination).path)).name != asset:
        destination = destination.rstrip("/") + "/" + asset
    if len(unquote(destination) + "/" + primary.as_posix()) > 260:
        raise ValueError("目标入口路径超过规范的 260 字符限制")
    return destination


def manifest(bundle):
    listing = bundle.get("entries", bundle.get("outline", {}).get("entries"))
    if not isinstance(listing, list):
        raise ValueError("Write 需要交付节点提供文件清单")
    from .personal_paths import asset_path
    root = asset_path(bundle["path"])
    primary = PurePosixPath(relative_path(bundle["primary_file"], metadata=True))
    files, folders = {}, set()
    for entry in listing:
        name = PurePosixPath(relative_path(entry["path"], metadata=True))
        if any(part == LOCK or part.startswith(STAGING_PREFIX) for part in name.parts):
            raise ValueError(f"交付清单占用 Write 保留路径：{name}")
        source = (root / name).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f"交付路径越界：{name}")
        if entry.get("directory") and source.is_dir():
            folders.add(name)
        elif not entry.get("directory") and source.is_file():
            files[name] = source
        elif entry.get("status") != "optional":
            raise ValueError(f"交付清单文件不存在或类型不符：{name}")
    if primary not in files:
        raise ValueError("交付清单缺少入口文件")
    folders.update(parent for name in files for parent in name.parents if parent.parts)
    return primary, files, folders


class LocalStore:
    def __init__(self, destination):
        self.root = Path(destination)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name=PurePosixPath()):
        path = self.root / name
        if not path.resolve().is_relative_to(self.root) or path.is_symlink():
            raise ValueError(f"目标路径越界或指向符号链接：{path}")
        return path

    def kind(self, name):
        path = self.path(name)
        return "folder" if path.is_dir() else "file" if path.exists() else None

    def mkdir(self, name):
        try:
            self.path(name).mkdir()
        except FileExistsError:
            return False
        return True

    def same(self, source, name):
        with source.open("rb") as original, self.path(name).open("rb") as current:
            return file_digest(original, "sha256").digest() == file_digest(current, "sha256").digest()

    def upload(self, source, target):
        shutil.copyfile(source, self.path(target))

    def backup(self, source, target):
        shutil.copyfile(self.path(source), self.path(target))

    def promote(self, source, target, overwrite):
        a, b = self.path(source), self.path(target)
        if overwrite:
            os.replace(a, b)
        else:
            os.link(a, b)

    def remove_file(self, name):
        self.path(name).unlink(missing_ok=True)

    def remove_folder(self, name):
        self.path(name).rmdir()

    def clear_staging(self, name):
        shutil.rmtree(self.path(name))


class NucleusStore:
    def __init__(self, destination, credentials):
        self.root = destination
        self.client, self.registration = open_client(destination, credentials)
        existing = self.kind(PurePosixPath())
        if existing == "folder":
            return
        if existing == "file":
            raise ValueError(f"目标目录被同名文件占用：{destination}")
        parts = urlsplit(destination)
        folders = PurePosixPath(unquote(parts.path).lstrip("/"))
        self.root = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
        ensure_folder(self, folders)
        self.root = destination

    def path(self, name=PurePosixPath()):
        return self.root + ("/" + "/".join(quote(part, safe="") for part in name.parts) if name.parts else "")

    def kind(self, name):
        result, entry = self.client.stat(self.path(name))
        if result == self.client.Result.ERROR_NOT_FOUND:
            return None
        _check(self.client, result, "查询写入路径")
        return "folder" if entry.flags & self.client.ItemFlags.CAN_HAVE_CHILDREN else "file"

    def mkdir(self, name):
        result = self.client.create_folder(self.path(name))
        if result == self.client.Result.ERROR_ALREADY_EXISTS:
            return False
        _check(self.client, result, "创建目录")
        return True

    def same(self, source, name):
        uri = self.path(name)
        result, entry = self.client.stat(uri)
        _check(self.client, result, "核对同名文件")
        if entry.size != source.stat().st_size:
            return False
        result, _, data = self.client.read_file(uri)
        _check(self.client, result, "读取同名文件")
        with source.open("rb") as stream:
            return file_digest(stream, "sha256").digest() == sha256(bytes(data)).digest()

    def upload(self, source, target):
        _check(self.client, self.client.write_file(self.path(target), source.read_bytes()), "暂存文件")

    def backup(self, source, target):
        self.promote(source, target, False)

    def promote(self, source, target, overwrite):
        behavior = self.client.CopyBehavior.OVERWRITE if overwrite else self.client.CopyBehavior.ERROR_IF_EXISTS
        _check(self.client, self.client.copy(self.path(source), self.path(target), behavior=behavior), "发布文件")

    def remove_file(self, name):
        result = self.client.delete(self.path(name))
        if result != self.client.Result.ERROR_NOT_FOUND:
            _check(self.client, result, "回收本次写入")

    clear_staging = remove_file

    def remove_folder(self, name):
        result, children = self.client.list(self.path(name))
        if result == self.client.Result.ERROR_NOT_FOUND:
            return
        _check(self.client, result, "检查待回收目录")
        if not children:
            self.remove_file(name)


def ensure_folder(store, folder, created=None):
    for name in (*reversed(folder.parents), folder):
        if not name.parts:
            continue
        existing = store.kind(name)
        if existing == "folder":
            continue
        if existing != "file" and store.mkdir(name):
            if created is not None:
                created.append(name)
        elif store.kind(name) != "folder":
            raise ValueError(f"目标目录被同名文件占用：{store.path(name)}")


def publication_plan(store, primary, files, folders, overwrite):
    # A single entry and its textures can share the requested folder. Other
    # sidecars may refer back to the primary by name, so isolate their versions.
    textures = primary.parent / "textures"
    simple = all(name == primary or name.is_relative_to(textures) for name in files) and all(
        name in primary.parents or name.is_relative_to(textures) for name in folders
    )
    collisions = set()
    identical = set()
    for name, source in files.items():
        kind = store.kind(name)
        if kind is not None:
            if not overwrite and name != primary and kind == "file" and store.same(source, name):
                identical.add(name)
            else:
                collisions.add(name)
    folder_conflict = any(store.kind(name) == "file" for name in folders)
    if overwrite or not collisions and not folder_conflict:
        return primary, {name: name for name in files}, folders, identical
    if simple and not folder_conflict and collisions <= {primary}:
        for index in range(1, 10000):
            new = primary.with_name(f"{primary.stem}_{index}{primary.suffix}")
            if store.kind(new) is None and store.kind(primary.parent / new.stem) is None:
                return new, {name: new if name == primary else name for name in files}, folders, identical
    else:
        for index in range(1, 10000):
            versioned = primary.with_name(f"{primary.stem}_{index}{primary.suffix}")
            prefix = PurePosixPath(versioned.stem)
            if store.kind(prefix) is None and store.kind(versioned) is None:
                name = versioned if simple else primary
                return prefix / name, {source: prefix / (name if source == primary else source) for source in files}, {
                    prefix / directory for directory in folders
                } | {prefix}, set()
    raise ValueError("同名交付版本已用完")


def check_asset_manifest(primary, files):
    asset = primary.stem
    if primary != PurePosixPath("simready_usd", asset + ".usda"):
        raise ValueError("Write Path 需要上游转换节点的完整 USD Asset")
    required = {primary.parent / "Payloads" / layer for layer in
                ("content.usda", "geometry.usda", "geometrylib.usd", "materials.usda", "collisions.usda",
                 "Physics/physx.usda")}
    required.update((primary.parent / "Previews/thumbnails.png",
                     primary.parent / ".thumbs/256x256" / (primary.name + ".png")))
    if required - files.keys() or len({PurePosixPath(level) for level in ("L3.md", "L4.md", "L5.md")} & files.keys()) != 1:
        raise ValueError("Write Path 收到的资产清单缺少规范层、预览或等级文档")
    from pxr import UsdUtils
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(files[primary]))
    dependencies = {Path(path).resolve() for path in [*(layer.realPath for layer in layers), *assets]}
    if not layers or unresolved or dependencies - set(files.values()):
        raise ValueError("Write Path 清单未包含入口依赖的全部文件")
    return layers, assets


def write_delivery(bundle, params, credentials=None):
    primary, files, folders = manifest(bundle)
    intermediate = params["mode"] == "intermediate"
    destination = write_destination(bundle, params)
    if intermediate and (len(primary.parts) != 1 or primary.suffix != ".usdc"):
        raise ValueError("中间保存需要交付节点的单层 USDC")
    path_mode = params["mode"] == "path"
    if path_mode:
        check_asset_manifest(primary, files)
    hashes = {}
    if path_mode:
        for name, file in files.items():
            with file.open("rb") as stream:
                hashes[name] = file_digest(stream, "sha256").hexdigest()
    store = NucleusStore(destination, credentials) if destination.startswith("omniverse://") else LocalStore(destination)
    lock = PurePosixPath(LOCK)
    if not store.mkdir(lock):
        raise ValueError("目标目录有另一个 Write 正在发布，或留有待恢复的发布事务")
    staging = PurePosixPath(STAGING_PREFIX + uuid4().hex)
    committed, created, backups = [], [], {}
    staged = False
    rollback_ok = True
    overwrite = path_mode or intermediate or params["mode"] == "overwrite"
    try:
        output, mapping, directories, reused = publication_plan(store, primary, files, folders, overwrite)
        if not store.mkdir(staging):
            raise ValueError("无法建立 Write 暂存目录")
        staged = True
        for folder in sorted(directories):
            ensure_folder(store, folder, created)
        pending = [name for name in files if name not in reused]
        pending.sort(key=lambda name: name == primary)
        for index, name in enumerate(pending):
            target = mapping[name]
            kind = store.kind(target)
            if kind == "folder" or kind == "file" and not overwrite:
                raise ValueError(f"目标已存在：{store.path(target)}")
            if kind == "file":
                backups[target] = staging / f"old-{index}"
                store.backup(target, backups[target])
            store.upload(files[name], staging / f"new-{index}")
        for index, name in enumerate(pending):
            target = mapping[name]
            store.promote(staging / f"new-{index}", target, overwrite)
            committed.append(target)
    except Exception:
        try:
            for target in reversed(committed):
                if target in backups:
                    store.promote(backups[target], target, True)
                else:
                    store.remove_file(target)
            for folder in reversed(created):
                store.remove_folder(folder)
        except Exception as rollback_error:
            rollback_ok = False
            raise ValueError(f"Write 发布与回滚失败，已保留锁与备份：{store.path(staging)} · {rollback_error}") from rollback_error
        raise
    finally:
        if rollback_ok:
            if staged:
                store.clear_staging(staging)
            store.remove_folder(lock)
    entries = [{"path": name.as_posix(), "directory": True, "status": "written"} for name in sorted(directories)]
    entries.extend({"path": name.as_posix(), "directory": False,
                    **({"sha256": hashes[source]} if path_mode else {}),
                    "status": "reused" if source in reused else "written"}
                   for source, name in mapping.items())
    return {"asset_files": {"path": destination, "primary_file": output.as_posix(),
                            "status": "written", "entries": entries,
                            **({"source_asset_root": bundle["source_asset_root"]} if bundle.get("source_asset_root") else {})},
            "report": {"passed": True, "mode": params["mode"], "primary_uri": str(store.path(output)),
                       "written": [str(store.path(path)) for path in committed]}}
