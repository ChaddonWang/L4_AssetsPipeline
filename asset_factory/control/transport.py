"""Per-user, local-only transport. Runtime endpoints disappear with the process."""

import json
import os
from pathlib import Path
import re
import socket
import sys
import tempfile
import time

MAX_REQUEST = 1024 * 1024
MAX_REPLY = 16 * 1024 * 1024
WINDOWS = sys.platform == "win32"
WINDOWS_INSTANCES = r"Software\1011USD\AssetFactory\Control"


def runtime_dir():
    base = Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
    directory = base / f"1011usd-{os.getuid()}"
    directory.mkdir(mode=0o700, exist_ok=True)
    stat = directory.lstat()
    if directory.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise RuntimeError("本机控制目录须为当前用户私有")
    return directory


def instances():
    if WINDOWS:
        import winerror
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, WINDOWS_INSTANCES) as key:
                names = []
                for i in range(winreg.QueryInfoKey(key)[1]):
                    try:
                        names.append(winreg.EnumValue(key, i)[0])
                    except OSError as exc:
                        if exc.winerror != winerror.ERROR_NO_MORE_ITEMS:
                            raise
                        break
        except FileNotFoundError:
            return []
        found = []
        for pid in sorted(names):
            if re.fullmatch(r"[0-9]+", pid):
                try:
                    windows_exchange(pid)
                except OSError:
                    continue
                found.append(pid)
        return found
    found = []
    for p in sorted(runtime_dir().glob("*.sock")):
        pid = p.stem
        if not pid.isdecimal():
            continue
        try:
            os.kill(int(pid), 0)
            with socket.socket(socket.AF_UNIX) as sock:
                sock.settimeout(0.2)
                sock.connect(str(p))
            found.append(pid)
        except OSError:
            continue
    return found


def register_pipe(pid, endpoint):
    import winreg

    if endpoint:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, WINDOWS_INSTANCES) as key:
            winreg.SetValueEx(key, pid, 0, winreg.REG_SZ, endpoint)
    else:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, WINDOWS_INSTANCES, 0, winreg.KEY_SET_VALUE) as key:
                winreg.DeleteValue(key, pid)
        except FileNotFoundError:
            pass


def windows_exchange(pid, payload=None):
    import winreg
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtNetwork import QLocalSocket

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, WINDOWS_INSTANCES) as key:
        endpoint, kind = winreg.QueryValueEx(key, pid)
    if kind != winreg.REG_SZ or not re.fullmatch(r"1011usd-[0-9a-f]{32}", endpoint):
        raise OSError("本机控制实例地址无效")
    app = QCoreApplication.instance() or QCoreApplication([])
    sock = QLocalSocket(app)
    try:
        sock.setReadBufferSize(MAX_REPLY + 1)
        sock.connectToServer(endpoint)
        if not sock.waitForConnected(200 if payload is None else 2000):
            raise OSError(sock.errorString())
        if payload is None:
            return None
        if sock.write(payload) != len(payload):
            raise OSError(sock.errorString())
        deadline = time.monotonic() + 120
        while not sock.canReadLine():
            if sock.bytesAvailable() > MAX_REPLY:
                raise ValueError("结果超出限制，请按节点或分页查询")
            remaining = max(0, int((deadline - time.monotonic()) * 1000))
            if not remaining or (not sock.waitForReadyRead(remaining) and not sock.canReadLine()):
                raise OSError(sock.errorString())
        return bytes(sock.readLine(MAX_REPLY + 1))
    finally:
        sock.abort()
        sock.setParent(None)


def call(name, args, instance=None):
    if not instance:
        choices = instances()
        if len(choices) != 1:
            raise ValueError(
                f"需要一个运行中且启用本机控制的窗口，当前实例 {choices}。使用 --instance 选择。"
            )
        instance = choices[0]
    if not re.fullmatch(r"[0-9]+", str(instance)):
        raise ValueError("无效的实例 ID")
    payload = (
        json.dumps({"op": name, "args": args}, ensure_ascii=False).encode() + b"\n"
    )
    if len(payload) > MAX_REQUEST:
        raise ValueError("请求超过限制")
    if WINDOWS:
        line = windows_exchange(str(instance), payload)
    else:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(120)
            sock.connect(str(runtime_dir() / f"{instance}.sock"))
            sock.sendall(payload)
            with sock.makefile("rb") as stream:
                line = stream.readline(MAX_REPLY + 1)
    if len(line) > MAX_REPLY:
        raise ValueError("结果超出限制，请按节点或分页查询")
    return json.loads(line)
