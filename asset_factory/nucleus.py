"""Read-only Nucleus access via the locally installed NVIDIA OmniClient."""
import importlib
from importlib.machinery import EXTENSION_SUFFIXES
import os
from pathlib import Path, PurePosixPath
import sys
from urllib.parse import quote, unquote, urlsplit, urlunsplit


MAX_DOWNLOAD_BYTES = 256 * 1024 * 1024
_dll_directories = {}


def normalize_uri(value, *, allow_empty=False):
    if not isinstance(value, str) or any(ord(char) < 32 for char in value):
        raise ValueError("请输入有效的 omniverse://服务器/目录 地址")
    if allow_empty and not value.strip():
        return ""
    try:
        parts = urlsplit(value.strip())
        port = parts.port
    except ValueError:
        raise ValueError("Nucleus 地址中的服务器或端口无效") from None
    if (parts.scheme != "omniverse" or not parts.hostname or "@" in parts.netloc
            or any(char.isspace() or char in "\\%" for char in parts.netloc)
            or parts.query or parts.fragment):
        raise ValueError("请输入不含账号、查询参数或片段的 omniverse://服务器/目录 地址")
    path = unquote(parts.path)
    if "\\" in path or any(ord(char) < 32 for char in path) or any(p in {".", ".."} for p in path.split("/")):
        raise ValueError("Nucleus 地址不能包含控制字符、反斜杠、. 或 ..")
    if port == 0:
        raise ValueError("Nucleus 端口需在 1–65535 之间")
    return urlunsplit(("omniverse", parts.netloc.lower(), quote(path.rstrip("/"), safe="/"), "", ""))


def authority(uri):
    return urlsplit(normalize_uri(uri)).netloc


def sdk_location():
    if explicit := os.environ.get("OMNI_CLIENT_PATH"):
        return Path(explicit).expanduser().resolve()
    if sys.platform == "win32":
        appdata = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
        installs = [Path.home() / "isaacsim", Path(Path.home().anchor) / "isaacsim",
                    *sorted((appdata / "ov/pkg").glob("isaac-sim-*"), reverse=True)]
        if configured := os.environ.get("ISAACSIM_PYTHON"):
            installs.insert(0, Path(configured).expanduser().parent)
    else:
        installs = sorted((Path.home() / ".local/opt").glob("isaac-sim-*"), reverse=True)
    locations = [install / "kit/extscore/omni.client.lib" for install in installs]
    for candidate in locations:
        impl = candidate / "omni/client/impl"
        if any((impl / ("_omniclient" + suffix)).is_file() for suffix in EXTENSION_SUFFIXES):
            return candidate.resolve()
    return None


def sdk_library_dirs(candidate):
    directories = [candidate / "bin", candidate]
    kit = candidate.parent.parent
    if kit.name.lower() == "kit":
        directories.append(kit)
    return [path for path in directories if path.is_dir()]


def sdk_environment():
    """Resolve a library built for this interpreter and set loader paths in the child."""
    env = os.environ.copy()
    if candidate := sdk_location():
        env["OMNI_CLIENT_PATH"] = str(candidate)
        key = "PATH" if sys.platform == "win32" else "LD_LIBRARY_PATH"
        libraries = [str(directory) for directory in sdk_library_dirs(candidate)]
        if env.get(key):
            libraries.extend(env[key].split(os.pathsep))
        env[key] = os.pathsep.join(dict.fromkeys(libraries))
    return env


def open_client(uri, credentials=None):
    try:
        if sdk := sdk_location():
            if sys.platform == "win32":
                # Python 3.8+ extension imports ignore PATH when resolving dependent DLLs.
                for directory in sdk_library_dirs(sdk):
                    if directory not in _dll_directories:
                        _dll_directories[directory] = os.add_dll_directory(str(directory))
            if str(sdk) not in sys.path:
                sys.path.insert(0, str(sdk))
        client = importlib.import_module("omni.client")
        client.set_log_level(client.LogLevel.ERROR)
        if not client.initialize():
            raise RuntimeError("OmniClient 初始化失败")
    except (ImportError, OSError, RuntimeError) as exc:
        raise ValueError("无法加载 OmniClient，请安装匹配 Python 版本的 NVIDIA OmniClient，或设置 OMNI_CLIENT_PATH") from exc
    registration = None
    if credentials:
        target = urlsplit(normalize_uri(uri))

        def authenticate(prefix):
            server = urlsplit(prefix)
            if (server.scheme == target.scheme and server.hostname == target.hostname
                    and (target.port is None or server.port == target.port)):
                return tuple(credentials)
            return None

        registration = client.register_authentication_callback(authenticate)
    return client, registration


def _check(client, status, action):
    if status != client.Result.OK:
        raise ValueError(f"Nucleus {action}失败（{status.name}）。请核对地址、网络和 Nucleus 登录权限。")


def _entry(client, entry, name):
    return {
        "name": name,
        "directory": bool(entry.flags & client.ItemFlags.CAN_HAVE_CHILDREN),
        "size": int(entry.size),
        "modified": str(entry.modified_time),
    }


def read_path(uri, credentials=None):
    """MCP omniPath result is a URI and stat/list metadata, never an auth token."""
    uri = normalize_uri(uri)
    client, registration = open_client(uri, credentials)
    status, entry = client.stat(uri)
    # Some servers don't expose the mount root through stat.
    if status != client.Result.OK and not urlsplit(uri).path:
        status, entries = client.list(uri)
        _check(client, status, "列出目录")
        return _directory(client, uri, entries)
    _check(client, status, "读取路径")
    metadata = _entry(client, entry, unquote(PurePosixPath(urlsplit(uri).path).name))
    if not metadata["directory"]:
        return {"uri": uri, "directory": False, "file": metadata}
    status, entries = client.list(uri)
    _check(client, status, "列出目录")
    return _directory(client, uri, entries)


def _directory(client, uri, entries):
    rows = [_entry(client, entry, unquote(entry.relative_path)) for entry in entries]
    return {"uri": uri, "directory": True,
            "entries": sorted(rows, key=lambda row: (not row["directory"], row["name"].casefold()))}


def remote_file(location, relative_file):
    uri = normalize_uri(location["uri"])
    relative_file = relative_file.strip()
    if not location["directory"]:
        if relative_file:
            raise ValueError("omniPath 已指向文件，请清空相对路径")
        return uri
    parts = relative_file.split("/")
    if any(part in {"", ".", ".."} for part in parts) or "\\" in relative_file or ":" in relative_file:
        raise ValueError("请输入相对于 omniPath 目录的模型路径")
    return normalize_uri(uri + "/" + "/".join(quote(part, safe="") for part in parts))


def download(uri, destination, credentials=None):
    client, registration = open_client(uri, credentials)
    status, info = client.stat(uri)
    _check(client, status, "读取文件")
    if info.flags & client.ItemFlags.CAN_HAVE_CHILDREN:
        raise ValueError("请选择具体模型文件")
    if info.size > MAX_DOWNLOAD_BYTES:
        raise ValueError("Nucleus 模型文件超过 256 MiB")
    status, _, content = client.read_file(uri)
    _check(client, status, "下载文件")
    data = bytes(content)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError("Nucleus 模型文件超过 256 MiB")
    staging = destination.with_suffix(".download")
    try:
        staging.write_bytes(data)
        staging.replace(destination)
    finally:
        staging.unlink(missing_ok=True)


def download_directory(uri, destination, credentials=None, *, allow_missing=False):
    """Copy a source directory tree into fresh local delivery staging."""
    uri = normalize_uri(uri)
    client, registration = open_client(uri, credentials)
    status, info = client.stat(uri)
    if allow_missing and status == client.Result.ERROR_NOT_FOUND:
        destination.mkdir()
        return
    _check(client, status, "读取贴图目录")
    if not info.flags & client.ItemFlags.CAN_HAVE_CHILDREN:
        raise ValueError(f"贴图路径需要指向目录：{uri}")

    def copy_folder(folder_uri, folder):
        folder.mkdir()
        status, entries = client.list(folder_uri)
        _check(client, status, "列出贴图目录")
        for entry in entries:
            name = entry.relative_path
            if not name or name in (".", "..") or any(c in name for c in "/\\") or any(ord(c) < 32 for c in name):
                raise ValueError("Nucleus 返回了无效的贴图文件名")
            child_uri = folder_uri + "/" + quote(name, safe="")
            child = folder / name
            if entry.flags & client.ItemFlags.CAN_HAVE_CHILDREN:
                copy_folder(child_uri, child)
            else:
                status = client.copy(child_uri, child.resolve().as_uri(), behavior=client.CopyBehavior.ERROR_IF_EXISTS)
                _check(client, status, "下载贴图")

    copy_folder(uri, destination)
