import json
import os
import subprocess
import sys
from uuid import uuid4

import pytest
from PySide6.QtCore import QPoint, QTimer
from PySide6.QtWidgets import QPushButton


@pytest.fixture
def window(qt_app, tmp_path, monkeypatch):
    from asset_factory.ui.main_window import MainWindow
    from asset_factory.graph import Graph

    data_variable = "LOCALAPPDATA" if sys.platform == "win32" else "XDG_DATA_HOME"
    monkeypatch.setenv(data_variable, str(tmp_path / "personal"))
    w = MainWindow()
    w.reset_project(Graph("Test"))
    w.show()
    qt_app.processEvents()
    yield w
    w.maybe_save = lambda: True
    w.close()
    w.deleteLater()
    qt_app.processEvents()


def test_atomic_gui_commands_and_conflicts(window):
    s = window.workbench
    original = window.graph.to_dict()
    step = {"op": "node.create", "args": {"kind": "text_input"}}
    with pytest.raises(ValueError):
        s.call(
            "graph.apply",
            {"steps": [step, {"op": "node.delete", "args": {"target": "begin"}}]},
        )
    assert original == window.graph.to_dict()
    rev = s.revision
    a, b, _ = s.call(
        "graph.apply",
        {
            "expected_revision": rev,
            "steps": [
                step,
                {"op": "node.create", "args": {"kind": "prompt_ai"}},
                {
                    "op": "edge.connect",
                    "args": {
                        "source": "$0",
                        "output": "text",
                        "target": "$1",
                        "input": "text",
                    },
                },
            ],
        },
    )["data"]
    assert window.graph.edges[-1].source == a and window.graph.edges[-1].target == b
    with pytest.raises(ValueError, match="项目已改变"):
        s.call("node.delete", {"target": b, "expected_revision": rev})
    s.call("graph.undo")
    assert original == window.graph.to_dict()
    with pytest.raises(ValueError, match="仅可读取"):
        s.call("graph.redo", access="read")
    assert not any(op["name"].startswith("agent_") for op in s.catalog("write"))


def test_companion_bounds_and_private_data(window, qt_app, tmp_path):
    from asset_factory.graph import Graph

    panel = window.assistant
    panel.open()
    qt_app.processEvents()
    assert panel.avatar.parentWidget() is panel.transcript.viewport()
    assert set(b.text() for b in panel.dock.widget().findChildren(QPushButton)) == {
        "发送",
        "历史对话",
    }
    labels = []
    def inspect_menu():
        menu = qt_app.activePopupWidget()
        labels.extend(a.text() for a in menu.actions())
        menu.close()
    QTimer.singleShot(10, inspect_menu)
    panel.context_menu(QPoint(0, 0))
    assert {"固定当前选区", "清除焦点", "新对话", "停止回复", "个人智能体设置…"} <= set(
        labels
    )
    for point in (QPoint(-300, -500), QPoint(9999, 9999)):
        panel.avatar.move(panel.avatar.bounded(point))
        assert panel.stage.rect().contains(panel.avatar.geometry())
    replies = []
    panel.submit("记住私人记忆-123", replies.append)
    assert replies and "私人" in replies[0]
    store = panel.store
    assert "私人记忆-123" in str(store.history(panel.shown_session))
    path = tmp_path / "publish" / "pipeline.ozoo"
    path.parent.mkdir()
    window.graph.save(path)
    assert "私人记忆-123" not in path.read_text()
    assert str(store.root) not in path.read_text()
    if os.name == "posix":
        assert store.db_path.stat().st_mode & 0o077 == 0
    node = window.graph.add("file_path", file_path=str(store.db_path))
    with pytest.raises(ValueError, match="个人智能体目录"):
        window.graph.save(path)
    assert node.id not in Graph.load(path).nodes
    panel.store.update({"enabled": False})
    panel.apply_config()
    assert not panel.avatar.isVisible()
    assert window.workbench.call("app.status")["data"]["name"] == "1011USD"


def test_mcp_excludes_personal_calls(monkeypatch, capsys):
    import io, sys
    from asset_factory.control import cli

    requests = [
        {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"method": "notifications/initialized"},
        {
            "id": 2,
            "method": "tools/call",
            "params": {"name": "_personal", "arguments": {}},
        },
        {
            "id": 3,
            "method": "tools/call",
            "params": {"name": "graph_get", "arguments": {}},
        },
    ]
    calls = []

    def call(name, args, instance):
        calls.append(name)
        return {"ok": True, "data": {}}

    monkeypatch.setattr(cli, "call", call)
    monkeypatch.setattr(
        sys, "stdin", io.StringIO("\n".join(json.dumps(r) for r in requests))
    )
    cli.serve(None)
    responses = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["id"] for r in responses] == [1, 2, 3]
    assert responses[1]["error"]
    assert calls == ["graph.get"]


def test_local_control_discovers_instance_and_transfers_utf8():
    from asset_factory.control.transport import call, instances

    host = """
from PySide6.QtCore import QCoreApplication, QObject, QTimer
from types import SimpleNamespace
from asset_factory.control.host import LocalHost

app = QCoreApplication([])
controller = QObject()
controller.app = app
def handle(op, args, mode):
    if op == 'quit':
        QTimer.singleShot(100, app.quit)
    return {'data': {'text': args.get('text', ''), 'mode': mode}}
controller.window = SimpleNamespace(workbench=SimpleNamespace(call=handle))
host = LocalHost(controller, 'read')
print('ready', flush=True)
QTimer.singleShot(15000, app.quit)
app.exec()
"""
    with subprocess.Popen([sys.executable, "-c", host], stdout=subprocess.PIPE, text=True) as process:
        try:
            assert process.stdout.readline().strip() == "ready"
            pid = str(process.pid)
            assert pid in instances()
            message = "测试" * 20000
            assert call("echo", {"text": message}, pid) == {
                "ok": True, "data": {"text": message, "mode": "read"},
            }
            assert call("quit", {}, pid)["ok"]
            assert process.wait(timeout=5) == 0
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=5)
    assert pid not in instances()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Credential Manager")
def test_windows_credentials_roundtrip():
    from asset_factory.credentials import keyring

    provider = "test-" + uuid4().hex
    assert keyring(provider) == ""
    try:
        keyring(provider, "store", "测试密钥")
        assert keyring(provider) == "测试密钥"
    finally:
        keyring(provider, "clear")
    assert keyring(provider) == ""
