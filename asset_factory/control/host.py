import json
import os
from uuid import uuid4
from PySide6.QtCore import QObject, QTimer
from PySide6.QtNetwork import QLocalServer

from .registry import ControlError
from .transport import MAX_REQUEST, MAX_REPLY, WINDOWS, register_pipe, runtime_dir


class LocalHost(QObject):
    def __init__(self, controller, mode):
        super().__init__(controller)
        self.controller = controller
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        self.server.newConnection.connect(self.accept)
        self.sockets = set()
        self.pipe_pid = None
        self.configure(mode)
        controller.app.aboutToQuit.connect(self.close)

    def close(self):
        self.server.close()
        for sock in list(self.sockets):
            sock.abort()
        if self.pipe_pid is not None:
            register_pipe(self.pipe_pid, None)
            self.pipe_pid = None

    def configure(self, mode):
        self.close()
        self.mode = "off"
        if mode not in ("read", "write"):
            return
        pid = str(os.getpid())
        endpoint = "1011usd-" + uuid4().hex if WINDOWS else str(runtime_dir() / f"{pid}.sock")
        if not self.server.listen(endpoint):
            raise RuntimeError(self.server.errorString())
        try:
            if WINDOWS:
                register_pipe(pid, endpoint)
                self.pipe_pid = pid
            else:
                os.chmod(endpoint, 0o600)
        except OSError:
            self.server.close()
            raise
        self.mode = mode

    def accept(self):
        while self.server.hasPendingConnections():
            sock = self.server.nextPendingConnection()
            self.sockets.add(sock)
            sock.setReadBufferSize(MAX_REQUEST + 1)
            sock.disconnected.connect(lambda s=sock: self.discard(s))
            sock.readyRead.connect(lambda s=sock: self.receive(s))
            QTimer.singleShot(120000, sock, sock.abort)
            if sock.bytesAvailable():
                self.receive(sock)

    def discard(self, sock):
        self.sockets.discard(sock)
        sock.deleteLater()

    def receive(self, sock):
        if sock.bytesAvailable() > MAX_REQUEST:
            sock.abort()
            return
        if not sock.canReadLine():
            return
        try:
            msg = json.loads(bytes(sock.readLine()))
            op, args = msg["op"], msg.get("args", {})
            w = self.controller.window
            if op in ("_personal", "_chat") and w.assistant is None:
                raise ControlError("ASSISTANT_DISABLED", "个人智能体已停用。")
            if op == "_catalog":
                data = {"data": w.workbench.catalog(self.mode)}
            elif op == "_personal":
                if self.mode != "write":
                    raise ValueError("个人终端操作需要读写接入")
                data = {
                    "data": w.assistant.personal_command(
                        args["action"], args.get("values", {})
                    )
                }
            elif op == "_chat":
                if self.mode != "write":
                    raise ValueError("终端对话需要读写接入")

                def answer(text):
                    if sock in self.sockets:
                        sock.write(
                            json.dumps(
                                {"ok": True, "data": text}, ensure_ascii=False
                            ).encode()
                            + b"\n"
                        )
                        sock.disconnectFromServer()

                w.assistant.submit(args["text"], answer)
                return
            else:
                data = w.workbench.call(op, args, self.mode)
            reply = {"ok": True, **data}
        except Exception as exc:
            reply = {
                "ok": False,
                "error": {
                    "code": getattr(exc, "code", "INVALID_REQUEST"),
                    "message": str(exc),
                },
            }
        raw = json.dumps(reply, default=str, ensure_ascii=False).encode()
        if len(raw) > MAX_REPLY - 1:
            raw = b'{"ok":false,"error":{"code":"RESULT_TOO_LARGE","message":"Use a narrower query"}}'
        sock.write(raw + b"\n")
        sock.disconnectFromServer()


def connection_settings(window):
    from PySide6.QtWidgets import QInputDialog

    controller = window.ensure_reload_controller()
    host = getattr(controller, "local_host", None)
    keys = ["off", "read", "write"]
    labels = ["关闭", "只读", "读写"]
    index = keys.index(host.mode if host else "off")
    selected, ok = QInputDialog.getItem(
        window, "本机 MCP / CLI", "当前操作系统用户的本机接入权限", labels, index, False
    )
    if ok:
        chosen = keys[labels.index(selected)]
        if host is None:
            controller.local_host = LocalHost(controller, chosen)
        else:
            host.configure(chosen)
        window.settings.setValue("control/mode", chosen)
