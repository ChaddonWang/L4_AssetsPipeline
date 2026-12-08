import os
from pathlib import Path
import shutil
import sys

import pytest
from PySide6.QtCore import QEventLoop, QPointF, QTimer
from PySide6.QtTest import QTest

from asset_factory.hot_reload import HotReloadController
from asset_factory.ui.main_window import MainWindow


@pytest.fixture
def host(qt_app, tmp_path):
    source = tmp_path / "asset_factory"
    shutil.copytree(Path(__file__).parents[1] / "asset_factory", source,
                    ignore=shutil.ignore_patterns("__pycache__"))
    window = MainWindow()
    window.show()
    QTest.qWait(180)
    controller = HotReloadController(qt_app, window, source_root=source, watch=False)
    # A reload swaps module objects. Restore the original registry after each isolated test.
    original = {k: v for k, v in sys.modules.copy().items() if controller.replaceable(k)}
    package_attrs = {k: dict(v.__dict__) for k, v in sys.modules.copy().items()
                     if k in ("asset_factory", "asset_factory.ui")}
    yield controller, source
    controller.shutdown()
    w = controller.window
    if w.busy:
        w.worker.cancelled.set()
        for _ in range(200):
            QTest.qWait(20)
            if not w.busy:
                break
    w.edit_timer.stop()
    w.dirty = False
    w.close()
    w.deleteLater()
    QTest.qWait(10)
    for k in list(sys.modules):
        if controller.replaceable(k):
            del sys.modules[k]
    sys.modules.update(original)
    for name, attrs in package_attrs.items():
        module = sys.modules[name]
        for key in list(module.__dict__):
            if key not in attrs:
                del module.__dict__[key]
        module.__dict__.update(attrs)
    controller.deleteLater()
    qt_app.processEvents()


def test_button_loads_fresh_source_without_restarting_and_preserves_session(host, qt_app):
    controller, source = host
    old = controller.window
    pid = os.getpid()
    geometry = next(n for n in old.graph.nodes.values() if n.kind == "model_generate")
    old.open_bound_view(geometry.id)
    viewer_id = old.inspector.node.id
    old.preview.pin_mesh.click()
    text = next(n for n in old.graph.nodes.values() if n.kind == "text_input")
    old.select_node(text.id)
    old.scene.node_items[text.id].parameters.fields["text"].setPlainText("unsaved hot reload prompt")
    old.config.keys["OpenAI"] = "private-in-memory"
    old.preview.mesh.yaw = 1.25
    old.preview.mesh.zoom = 1.4
    old.preview.perspective_button.click()
    old.preview.wireframe_button.click()
    old.view.scale(1.1, 1.1)
    old.view.centerOn(QPointF(430, 230))
    old_transform = old.view.transform().m11()
    old.results[text.id] = {"text": "previous output"}
    old.commit()
    old.results[text.id] = {"text": "previous output"}
    old.states[text.id] = "done"
    old_history = old.history
    path = source / "ui" / "main_window.py"
    code = path.read_text()
    path.write_text(code.replace("class MainWindow(QMainWindow):", "class MainWindow(QMainWindow):\n    RELOAD_MARKER = 'fresh source'"))
    # Real click on the right-hand toolbar button.
    old.reload_button.click()
    qt_app.processEvents()
    new = controller.window
    assert new is not old
    assert os.getpid() == pid
    assert new.RELOAD_MARKER == "fresh source"
    assert new.graph.nodes[text.id].params["text"] == "unsaved hot reload prompt"
    assert new.dirty
    assert new.config.keys["OpenAI"] == "private-in-memory"
    assert new.results[text.id]["text"] == "previous output"
    assert new.states[text.id] == "done"
    assert new.history == old_history
    assert new.inspector.node.id == text.id
    assert new.pinned_mesh_preview == viewer_id
    assert new.preview.mesh_node_id == viewer_id
    assert new.preview.tabs.isTabVisible(new.preview.mesh_tab)
    assert new.preview.mesh.yaw == 1.25
    assert new.preview.mesh.zoom == 1.4
    assert new.preview.mesh.perspective
    assert new.preview.perspective_button.isChecked()
    assert new.preview.wireframe_button.isChecked()
    assert all(view.wireframe for view in (new.preview.mesh, new.preview.reference, new.preview.branch))
    assert new.view.transform().m11() == pytest.approx(old_transform)
    assert "private-in-memory" not in new.console.toPlainText()
    assert controller.count == 1
    # Repeated reloads work and keep the original stable host.
    new.reload_button.click()
    qt_app.processEvents()
    assert controller.count == 2
    assert controller.window.reload_controller is controller


@pytest.mark.parametrize("broken", ["not valid python !!!", "raise RuntimeError('invalid update')"])
def test_bad_update_retains_old_window_and_module_registry(host, broken):
    controller, source = host
    old = controller.window
    old_graph = old.graph.to_dict()
    old_module = sys.modules["asset_factory.ui.main_window"]
    path = source / "ui" / "theme.py"
    path.write_text(path.read_text()+"\n"+broken+"\n")
    outcomes = []
    controller.reloaded.connect(lambda ok, message: outcomes.append(ok))
    controller.request_reload()
    assert outcomes == [False]
    assert controller.window is old
    assert old.isVisible()
    assert old.graph.to_dict() == old_graph
    assert sys.modules["asset_factory.ui.main_window"] is old_module
    assert "热更新失败" in old.console.toPlainText()
    # Fixing the file recovers without closing the existing application.
    original = Path(__file__).parents[1]/"asset_factory"/"ui"/"theme.py"
    path.write_bytes(original.read_bytes())
    controller.request_reload()
    assert outcomes == [False, True]


def test_reload_preserves_shared_reference_expansion_position_and_selection(host, qt_app):
    from asset_factory.graph import Graph

    controller, _ = host
    window = controller.window
    graph = Graph()
    source = graph.add("text_input", text="shared reference")
    target = graph.add("prompt_ai", 520, 0)
    graph.connect(source.id, "text", target.id, "text")
    graph.set_group("Source", "#4586aa", [source.id])
    graph.set_group("Target", "#8864aa", [target.id])
    window.reset_project(graph)
    key = ("out", source.id, "text")
    endpoint = window.scene.group_variables[key]
    endpoint.setSelected(True)
    endpoint.toggle_expanded()
    endpoint.moveBy(35, 24)
    position = endpoint.pos()
    controller.request_reload()
    qt_app.processEvents()
    restored = controller.window.scene.group_variables[key]
    assert restored.expanded and restored.pos() == position
    assert restored.isSelected() and restored.highlighted
    assert all(link.isVisible() for link in controller.window.scene.reference_links.values())


def test_reload_preserves_project_tab_order_and_inactive_edits(host, qt_app):
    from asset_factory.graph import Graph

    controller, _ = host
    old = controller.window
    old.reset_project(Graph("First"))
    old.graph.add("text_input", text="inactive edit")
    old.commit()
    old.new_project()
    old.graph.name = "Second"
    old.commit()
    controller.request_reload()
    qt_app.processEvents()
    new = controller.window
    try:
        assert new is not old
        tabs = new.project_pages.tabs
        assert [tabs.tabText(index) for index in range(tabs.count())] == ["First *", "Second *"]
        assert tabs.currentIndex() == 1
        tabs.setCurrentIndex(0)
        assert new.graph.name == "First"
        assert any(node.params.get("text") == "inactive edit" for node in new.graph.nodes.values())
        assert new.history_index == 1
        tabs.setCurrentIndex(1)
        assert new.graph.name == "Second"
    finally:
        new.maybe_save = lambda: True


def test_reload_queues_until_running_task_finishes(host, tmp_path):
    controller, _ = host
    old = controller.window
    old.output_dir = tmp_path / "outputs"
    old.run_pipeline()
    assert old.busy
    old.reload_button.click()
    assert controller.pending
    assert controller.window is old
    wait = QEventLoop()
    timeout = QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(wait.quit)
    controller.reloaded.connect(wait.quit)
    timeout.start(6000)
    wait.exec()
    timeout.stop()
    assert controller.count == 1
    assert not controller.window.busy
    assert len(controller.window.results) == 9
    assert all(state == "done" for state in controller.window.states.values())


def test_file_watcher_handles_atomic_editor_saves_and_auto_toggle(host):
    controller, source = host
    controller.watching = True
    controller.refresh_watch()
    path = source/"ui"/"theme.py"
    # Save by rename, as VS Code and many external editors do.
    temporary = path.with_suffix(".saving")
    temporary.write_text(path.read_text()+"\nSTYLE += '\\n/* hot-reload-watcher */'\n")
    temporary.replace(path)
    for _ in range(120):
        QTest.qWait(20)
        if controller.count:
            break
    assert controller.count == 1
    assert "hot-reload-watcher" in controller.app.styleSheet()
    controller.window.auto_reload_action.setChecked(False)
    assert not controller.automatic
    path.write_text(path.read_text()+"\n# change while automatic reload is off\n")
    QTest.qWait(900)
    assert controller.count == 1
    controller.window.reload_button.click()
    assert controller.count == 2


def test_reload_keeps_agent_skill_draft(host, qt_app, tmp_path):
    from asset_factory.graph import Graph

    controller, _ = host
    window = controller.window
    skill = tmp_path / "SKILL.md"
    skill.write_text("# Saved\n", encoding="utf-8")
    graph = Graph()
    node = graph.add("agent_skill", file=str(skill))
    window.reset_project(graph)
    window.select_node(node.id)
    window.inspector.skill_editor.text.setPlainText("# Draft\n")
    try:
        controller.request_reload()
        qt_app.processEvents()
        restored = controller.window
        assert restored is not window
        assert restored.inspector.node.id == node.id
        editor = restored.inspector.skill_editor
        assert editor.text.toPlainText() == "# Draft\n"
        assert skill.read_text(encoding="utf-8") == "# Saved\n"
        assert editor.save_button.isEnabled()
        editor.save_button.click()
        assert skill.read_text(encoding="utf-8") == "# Draft\n"
    finally:
        controller.window.inspector.skill_editor.drafts.clear()
