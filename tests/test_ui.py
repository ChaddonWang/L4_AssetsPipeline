import json
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QMimeData, Qt, QPoint, QPointF
from PySide6.QtGui import QContextMenuEvent, QDragEnterEvent, QDragMoveEvent, QDropEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox, QMenu, QPushButton

from asset_factory.ai_cap import settings
from asset_factory.ui.graph_view import NODE_MIME_TYPE
from asset_factory.ui.main_window import MainWindow
from asset_factory.graph import Graph


def make_window(qt_app):
    window = MainWindow()
    window.show()
    qt_app.processEvents()
    window.view.fit_nodes()
    return window


def dispose(window, qt_app):
    window.dirty = False
    window.close()
    window.deleteLater()
    qt_app.processEvents()


def test_drag_project_skill_to_ai_node_or_empty_canvas(qt_app, monkeypatch, tmp_path):
    existing = tmp_path / "context.md"
    existing.write_text("Existing context", encoding="utf-8")
    skill = tmp_path / "project-skill" / "SKILL.md"
    skill.parent.mkdir()
    skill.write_text("Mounted context", encoding="utf-8")
    monkeypatch.setattr("asset_factory.ui.main_window.project_skills", lambda _: [skill])
    graph = Graph()
    target = graph.add("ai_recognize", 240, 180, skill_files=[str(existing)])
    w = MainWindow(restoring=True)
    try:
        w.reset_project(graph)
        w.show()
        qt_app.processEvents()
        w.view.fit_nodes()
        w.select_node(target.id)
        item = w.scene.node_items[target.id]
        original_height, original_nodes = item.H, set(graph.nodes)
        assert item.H > item.footer_bottom
        group = next(w.library.topLevelItem(i) for i in range(w.library.topLevelItemCount())
                     if w.library.topLevelItem(i).text(0) == "AgentSkill")
        library_skill = group.child(1)
        mime = QMimeData()
        mime.setData(NODE_MIME_TYPE, library_skill.data(0, Qt.ItemDataRole.UserRole).encode())
        viewport = w.view.viewport()
        args = (Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)

        def drop(position, highlight=False):
            point = QPointF(w.view.mapFromScene(item.mapToScene(position)))
            enter = QDragEnterEvent(point, *args)
            move = QDragMoveEvent(point, *args)
            event = QDropEvent(point, *args)
            QCoreApplication.sendEvent(viewport, enter)
            QCoreApplication.sendEvent(viewport, move)
            assert enter.isAccepted() and move.isAccepted()
            assert item.skill_drop_highlight == highlight
            QCoreApplication.sendEvent(viewport, event)
            assert event.isAccepted() and not item.skill_drop_highlight

        drop(QPointF(95, item.footer_bottom + 11), highlight=True)
        assert set(graph.nodes) == original_nodes
        assert target.params["skill_files"] == [str(existing), str(skill)]
        assert item.H == original_height + item.SKILL_ROW_HEIGHT
        assert w.inspector.skill_list.item(1).text() == "project-skill"
        assert "Mounted context" in w.inspector.context_preview.toPlainText()
        assert str(skill) in item.toolTip()
        drop(QPointF(95, 20), highlight=True)
        assert w.history_index == 1

        project = tmp_path / "project.ozoo"
        graph.save(project)
        assert Graph.load(project).nodes[target.id].params["skill_files"] == [str(existing), str(skill)]
        w.undo()
        assert w.graph.nodes[target.id].params["skill_files"] == [str(existing)]
        assert w.scene.node_items[target.id].H == original_height
        w.redo()
        item = w.scene.node_items[target.id]
        assert item.H == original_height + item.SKILL_ROW_HEIGHT

        w.select_node(target.id)
        w.view.centerOn(item)
        first_remove = w.view.mapFromScene(item.mapToScene(item.skill_remove_rect(0).center()))
        QTest.mousePress(viewport, Qt.MouseButton.LeftButton, pos=first_remove)
        QTest.mouseRelease(viewport, Qt.MouseButton.LeftButton, pos=first_remove - QPoint(30, 0))
        assert len(item.node.params["skill_files"]) == 2
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=first_remove)
        assert item.node.params["skill_files"] == [str(skill)]
        assert w.inspector.skill_list.count() == 1
        assert "Existing context" not in w.inspector.context_preview.toPlainText()
        QTest.mouseClick(viewport, Qt.MouseButton.LeftButton, pos=first_remove)
        assert item.node.params["skill_files"] == []
        assert item.H == item.footer_bottom + item.SKILL_HEADER_HEIGHT
        w.undo()
        assert w.graph.nodes[target.id].params["skill_files"] == [str(skill)]
        w.redo()
        item = w.scene.node_items[target.id]
        assert item.node.params["skill_files"] == []

        drop(QPointF(95, -35))
        new_id, = w.graph.nodes.keys() - original_nodes
        document = w.graph.nodes[new_id]
        assert document.kind == "agent_skill" and document.params["file"] == str(skill)
    finally:
        dispose(w, qt_app)


def test_ctrl_f_filters_canvas_nodes_and_centers_chosen_result(qt_app):
    from asset_factory.ui.main_window import NodeSearch

    graph = Graph()
    first = graph.add("reduce", 120, 0)
    target = graph.add("reduce", 2800, 1400)
    first.name = target.name = "Finish mesh"
    w = MainWindow(restoring=True)
    try:
        w.reset_project(graph)
        w.show()
        w.activateWindow()
        w.view.setFocus()
        qt_app.processEvents()
        w.view.resetTransform()
        w.view.centerOn(w.scene.node_items[first.id])
        before = graph.to_dict()
        item = w.scene.node_items[target.id]
        assert not w.view.viewport().rect().contains(w.view.mapFromScene(item.sceneBoundingRect().center()))
        QTest.keyClick(w.view.viewport(), Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
        qt_app.processEvents()
        dialog = qt_app.activeModalWidget()
        assert isinstance(dialog, NodeSearch)
        assert dialog.query.hasFocus()
        QTest.keyClicks(dialog.query, "no-match")
        assert dialog.results.count() == 0 and dialog.empty.isVisible()
        QTest.keyClick(dialog.query, Qt.Key.Key_Return)
        assert dialog.isVisible()
        dialog.query.selectAll()
        QTest.keyClicks(dialog.query, "FINISH reduce")
        assert dialog.results.count() == 2
        assert target.id[:6] in dialog.results.item(1).text()
        QTest.keyClick(dialog.query, Qt.Key.Key_Down)
        assert dialog.results.currentRow() == 1
        QTest.keyClick(dialog.query, Qt.Key.Key_Return)
        qt_app.processEvents()
        assert qt_app.activeModalWidget() is None
        assert w.scene.selectedItems() == [item]
        assert w.inspector.node is target
        assert (w.view.mapFromScene(item.sceneBoundingRect().center()) - w.view.viewport().rect().center()).manhattanLength() < 4
        assert w.view.transform().m11() == 1.0

        QTest.keyClick(w.view.viewport(), Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
        qt_app.processEvents()
        dialog = qt_app.activeModalWidget()
        QTest.keyClicks(dialog.query, first.id)
        assert dialog.results.count() == 1
        position = dialog.results.visualItemRect(dialog.results.item(0)).center()
        QTest.mouseClick(dialog.results.viewport(), Qt.MouseButton.LeftButton, pos=position)
        qt_app.processEvents()
        assert qt_app.activeModalWidget() is None
        assert w.inspector.node is first
        assert graph.to_dict() == before
    finally:
        if dialog := qt_app.activeModalWidget():
            dialog.reject()
        dispose(w, qt_app)


def test_art_and_physics_nodes_share_the_canvas_and_support_undo(qt_app):
    w = make_window(qt_app)
    text = next(n for n in w.graph.nodes.values() if n.kind == "text_input")
    w.select_node(text.id)
    original = text.params["text"]
    w.scene.node_items[text.id].parameters.fields["text"].setPlainText("red cotton cloth")
    w.commit()
    assert w.graph.nodes[text.id].params["text"] == "red cotton cloth"
    w.undo()
    assert w.graph.nodes[text.id].params["text"] == original
    w.redo()
    assert w.graph.nodes[text.id].params["text"] == "red cotton cloth"
    assert set(w.scene.node_items) == set(w.graph.nodes)
    assert len(w.scene.node_items) == 9
    surface = next(n for n in w.graph.nodes.values() if n.kind == "surface_physics")
    w.select_node(surface.id)
    w.scene.node_items[surface.id].parameters.fields["preset"].setCurrentIndex(1)
    assert surface.params["preset"] == "Cotton"
    assert surface.params["density"] == 200
    w.scene.node_items[surface.id].parameters.fields["density"].setValue(300)
    assert surface.params["preset"] == "Custom"
    w.commit()
    dispose(w, qt_app)


def test_asset_class_selection_survives_save_and_undo(qt_app, tmp_path):
    w = make_window(qt_app)
    w.path = str(tmp_path / "classes.1011")
    assert list(w.category_buttons) == ["deformable", "rigid", "particle"]
    assert w.category_buttons["deformable"].isChecked()
    for category in ("rigid", "particle"):
        w.category_buttons[category].click()
        assert w.graph.category == category
        assert w.save_project()
        assert Graph.load(w.path).category == category
    w.undo()
    assert w.graph.category == "rigid"
    assert w.category_buttons["rigid"].isChecked()
    assert not w.category_buttons["particle"].isChecked()
    dispose(w, qt_app)


def test_rigid_template_shelf_and_mesh_generate_insertion(qt_app, tmp_path):
    w = MainWindow(restoring=True)
    w.template_directory = tmp_path
    w.reset_project(Graph())
    try:
        w.show()
        qt_app.processEvents()

        def visible_groups():
            return [name for name, button in w.module_buttons.items() if button.isVisible()]

        assert visible_groups() == ["surface", "volume", "curve"]
        w.module_buttons["volume"].click()
        w.category_buttons["rigid"].click()
        assert visible_groups() == ["纯刚体", "铰链刚体", "线缆刚体"]
        assert w.module_buttons["纯刚体"].isChecked()
        assert not w.template_buttons["TetMesh"].isVisible()
        assert not w.template_buttons["meshGenerate"].isVisible()
        w.module_buttons["线缆刚体"].click()
        assert not w.template_buttons["meshGenerate"].isVisible()
        w.module_buttons["铰链刚体"].click()
        assert w.template_buttons["meshGenerate"].isVisible()
        assert w.workbench.call("library.templates")["data"]["铰链刚体"] == ("meshGenerate",)

        before = w.graph.to_dict()
        w.template_buttons["meshGenerate"].click()
        graph = w.graph
        assert graph.name == "meshGenerate" and graph.category == "rigid"
        assert w.inspector.node.kind == "text_input" and w.inspector.node.params["text"] == ""
        assert {n.kind for n in graph.nodes.values()} == {
            "begin", "end", "text_input", "image_input", "furniture_intake", "ai_recognize",
            "furniture_blockout", "ai_validate", "furniture_retopo", "furniture_unwrap",
            "furniture_publish", "mesh_preview", "furniture_raw_study", "image_generate", "tripo",
            "exec_switch", "tripo_visual_export",
        }
        assert {graph.nodes[owner].kind for owner, _ in graph.view_bindings()} == {"furniture_blockout", "furniture_retopo", "furniture_publish"}
        gate, = (n for n in graph.nodes.values() if n.kind == "ai_validate")
        assert {graph.nodes[nid].kind for nid in gate.params["recovery_points"].values()} == {"ai_recognize"}
        path = tmp_path / "hinge.ozoo"
        graph.save(path)
        saved = Graph.load(path)
        assert saved.to_dict() == graph.to_dict()

        w.undo()
        assert w.graph.to_dict() == before
        w.undo()
        assert w.module_buttons["volume"].isChecked()
        assert visible_groups() == ["surface", "volume", "curve"]
        w.reset_project(saved, str(path))
        assert visible_groups() == ["纯刚体", "铰链刚体", "线缆刚体"]
        assert w.template_buttons["meshGenerate"].isVisible()
    finally:
        dispose(w, qt_app)


def test_legacy_partical_project_opens_and_saves_as_particle(qt_app, tmp_path, monkeypatch):
    graph = Graph()
    source = graph.add("text_input")
    target = graph.add("image_generate", 330, 0)
    graph.connect(source.id, "text", target.id, "text")
    legacy = {**graph.to_dict(), "category": "partical"}
    path = tmp_path / "legacy.1011"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(QMessageBox, "warning", lambda _parent, _title, message: pytest.fail(message))

    w = MainWindow(restoring=True)
    try:
        w.open_project()
        assert w.category_buttons["particle"].isChecked()
        assert w.graph.to_dict() == {**legacy, "category": "particle"}
        assert w.save_project()
        assert Path(w.path) == path.with_suffix(".ozoo")
        assert json.loads(Path(w.path).read_text(encoding="utf-8")) == w.graph.to_dict()
        assert json.loads(path.read_text(encoding="utf-8")) == legacy
    finally:
        dispose(w, qt_app)


def test_project_tabs_keep_unsaved_edits_and_restore_each_canvas(qt_app, tmp_path, monkeypatch):
    first, second = Graph("First"), Graph("Second")
    node = first.add("text_input", 230, 130, text="original")
    first_path, second_path = tmp_path / "first.ozoo", tmp_path / "second.ozoo"
    first.save(first_path)
    second.save(second_path)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *args: (str(second_path), ""))
    window = MainWindow(restoring=True)
    try:
        window.reset_project(Graph.load(first_path), str(first_path))
        window.show()
        qt_app.processEvents()
        window.select_node(node.id)
        window.view.scale(0.8, 0.8)
        zoom = window.view.transform().m11()
        window.scene.node_items[node.id].parameters.fields["text"].setPlainText("unsaved")
        window.commit()
        window.results[node.id] = {"text": "first result"}
        window.log("first log")
        project_id = window.workbench.project_id
        tabs = window.project_pages.tabs

        window.open_action.trigger()
        assert tabs.count() == 2 and window.path == str(second_path)
        assert tabs.tabText(0) == "first *" and tabs.tabText(1) == "second"
        assert not window.results and "first log" not in window.console.toPlainText()
        window.open_action.trigger()
        assert tabs.count() == 2
        window.set_running(True)
        tabs.setCurrentIndex(0)
        assert tabs.currentIndex() == 1 and window.path == str(second_path)
        window.set_running(False)
        QTest.mouseClick(tabs, Qt.MouseButton.LeftButton, pos=tabs.tabRect(0).center())
        assert window.graph.nodes[node.id].params["text"] == "unsaved"
        assert window.results[node.id] == {"text": "first result"}
        assert "first log" in window.console.toPlainText()
        assert window.inspector.node.id == node.id
        assert window.view.transform().m11() == pytest.approx(zoom)
        assert window.workbench.project_id == project_id
        assert window.undo_action.isEnabled()
        window.undo()
        assert window.graph.nodes[node.id].params["text"] == "original"
        opened = window.workbench.call("project.open", {"path": str(second_path)})
        assert tabs.count() == 2 and opened["data"]["project"] == str(second_path)
    finally:
        window.maybe_save = lambda: True
        dispose(window, qt_app)


def test_project_tabs_confirm_dirty_closes_and_guard_save_destination(qt_app, tmp_path, monkeypatch):
    project = tmp_path / "one.ozoo"
    Graph("One").save(project)
    window = MainWindow(restoring=True)
    try:
        window.reset_project(Graph.load(project), str(project))
        window.new_action.trigger()
        window.graph.name = "Two"
        window.commit()
        tabs = window.project_pages.tabs
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(project), ""))
        warnings = []
        monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[-1]))
        assert not window.save_project(True) and warnings
        assert Graph.load(project).name == "One"

        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Cancel)
        tabs.tabCloseRequested.emit(1)
        assert tabs.count() == 2 and window.graph.name == "Two"
        tabs.setCurrentIndex(0)
        assert not window.close()  # The inactive dirty tab also participates in window close.
        assert tabs.count() == 2 and window.graph.name == "Two"

        monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Discard)
        tabs.tabCloseRequested.emit(1)
        assert tabs.count() == 1 and window.path == str(project)
    finally:
        window.maybe_save = lambda: True
        dispose(window, qt_app)


def test_geometry_viewport_requires_preview_activation_and_follows_pinned_node(qt_app, tmp_path):
    import trimesh

    first_path, second_path = tmp_path / "first.obj", tmp_path / "second.obj"
    trimesh.creation.box().export(first_path)
    trimesh.creation.icosphere(subdivisions=0).export(second_path)
    graph = Graph()
    first = graph.add("model_input", source_mode="file", file=str(first_path))
    second = graph.add("model_generate", 340, 0)
    text = graph.add("text_input", 680, 0)
    unattached = graph.add("mesh_preview")
    with pytest.raises(ValueError, match="匹配的数据源"):
        graph.attach_view(text.id, unattached.id)
    with pytest.raises(ValueError, match="端口类型不匹配"):
        graph.connect(text.id, "text", unattached.id, "model")

    w = MainWindow(restoring=True)
    try:
        w.reset_project(graph)
        w.show()
        qt_app.processEvents()
        preview = w.preview
        assert not preview.tabs.isTabVisible(preview.mesh_tab)
        assert preview.mesh.vertices is None
        w.select_node(unattached.id)
        assert not preview.tabs.isTabVisible(preview.mesh_tab)

        w.results[second.id] = {"model": {"path": str(second_path)}}
        w.select_node(second.id)
        assert not preview.tabs.isTabVisible(preview.mesh_tab)
        w.open_bound_view(second.id)
        second_preview = w.inspector.node.id
        assert second.id in w.results
        assert preview.mesh_node_id == second_preview
        assert preview.mesh.name == "second.obj"
        assert preview.tabs.currentIndex() == preview.mesh_tab

        preview.pin_mesh.click()
        w.open_bound_view(first.id)
        first_preview = w.inspector.node.id
        assert preview.mesh_node_id == second_preview
        assert preview.mesh.name == "second.obj"
        assert preview.pin_mesh.isChecked()
        w.active_order = [first.id, second.id]
        w.on_node_status(first.id, "done", {"model": {"path": str(first_path)}})
        assert preview.mesh.name == "second.obj"
        w.on_node_status(second.id, "done", {"model": {"path": str(first_path)}})
        assert preview.mesh.name == "first.obj" and preview.mesh_node_id == second_preview
        preview.pin_mesh.click()
        assert preview.mesh_node_id == first_preview
        assert preview.mesh.name == "first.obj"
        preview.pin_mesh.click()
        w.select_node(text.id)
        assert preview.mesh_node_id == first_preview
        assert preview.tabs.isTabVisible(preview.mesh_tab)
        graph.edges = [edge for edge in graph.edges if edge.target != first_preview]
        w.scene.update_edges(rebuild=True)
        w.commit()
        assert w.pinned_mesh_preview is None
        assert not preview.tabs.isTabVisible(preview.mesh_tab)
        assert preview.mesh.vertices is None
    finally:
        dispose(w, qt_app)


def test_real_mouse_selection_and_drag_connections(qt_app):
    w = make_window(qt_app)
    text = next(n for n in w.graph.nodes.values() if n.kind == "text_input")
    model = next(n for n in w.graph.nodes.values() if n.kind == "model_generate")
    # Remove one edge, then reconnect it by dragging actual graphics ports.
    w.graph.edges = [e for e in w.graph.edges if not (e.source == text.id and e.target == model.id)]
    w.commit()
    w.reload_scene()
    a = w.scene.node_items[text.id].ports[(True, "text")].scenePos()
    b = w.scene.node_items[model.id].ports[(False, "text")].scenePos()
    start, end = w.view.mapFromScene(a), w.view.mapFromScene(b)
    QTest.mousePress(w.view.viewport(), Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(w.view.viewport(), end, 20)
    QTest.mouseRelease(w.view.viewport(), Qt.MouseButton.LeftButton, pos=end)
    qt_app.processEvents()
    assert any(e.source == text.id and e.target == model.id for e in w.graph.edges)
    node_pos = w.view.mapFromScene(w.scene.node_items[model.id].pos()+QPointF(70, 20))
    QTest.mouseClick(w.view.viewport(), Qt.MouseButton.LeftButton, pos=node_pos)
    assert w.inspector.node.id == model.id
    dispose(w, qt_app)


def test_inspector_shows_live_parameter_and_project_variable_values(qt_app):
    graph = Graph()
    source = graph.add("text_input", 0, 0, text="布料\n第二行")
    reduce = graph.add("reduce", 340, 0, keep_percent=65.5)
    planner = graph.add("ai_recognize", 340, 280, outputs={"use_bind": "boolean"})
    graph.define_variable("Prompt", source.id, "text")
    graph.define_variable("Bind", planner.id, "use_bind")
    reference = graph.add_variable_reference("Prompt", 0, 230)
    w = MainWindow(restoring=True)
    try:
        w.reset_project(graph)
        w.show()
        qt_app.processEvents()
        w.view.fit_nodes()
        w.select_node(reduce.id)
        assert w.inspector.value_rows["keep_percent"].text(1) == "65.5"
        item = w.scene.node_items[reduce.id]
        row = item.parameters.rows["keep_percent"]
        point = item.parameter_proxy.mapToScene(QPointF(row.geometry().topLeft() + QPoint(30, 10)))
        QTest.mouseClick(w.view.viewport(), Qt.MouseButton.LeftButton, pos=w.view.mapFromScene(point))
        assert w.inspector.value_text.toPlainText() == "65.5"
        item.parameters.fields["keep_percent"].setValue(42)
        assert w.inspector.value_text.toPlainText() == "42.0"

        variable = w.variable_list.item(0)
        QTest.mouseClick(w.variable_list.viewport(), Qt.MouseButton.LeftButton, pos=w.variable_list.visualItemRect(variable).center())
        assert w.inspector.variable == "Prompt"
        assert w.inspector.node is None and not w.scene.selectedItems()
        assert w.inspector.value_text.toPlainText() == "布料\n第二行"
        w.on_node_status(source.id, "running", {"text": "已运行的值"})
        assert w.inspector.value_text.toPlainText() == "已运行的值"

        w.select_node(reference.id)
        assert not w.variable_list.selectedItems()
        assert w.inspector.node is reference
        assert w.inspector.value_rows["source"].text(1) == f"{source.name}.text"
        assert w.inspector.value_text.toPlainText() == "已运行的值"
        w.commit()
        assert w.inspector.value_text.toPlainText() == "布料\n第二行"
        w.variable_list.setCurrentRow(1)
        assert w.inspector.value_text.toPlainText() == "尚未生成"
        w.on_node_status(planner.id, "running", {"use_bind": False})
        assert w.inspector.value_text.toPlainText() == "false"
    finally:
        dispose(w, qt_app)


def test_cross_group_data_displays_linked_variables_and_execution_stays_direct(qt_app, tmp_path):
    from asset_factory.engine import Executor
    from asset_factory.providers import APIConfig

    graph = Graph()
    source = graph.add("text_input", 0, 0, text="Linen")
    target = graph.add("prompt_ai", 510, 0)
    graph.set_group("Source", "#4586aa", ["begin", source.id])
    graph.set_group("Prompt", "#8864aa", [target.id])
    graph.connect("begin", "exec", target.id, "exec")
    w = MainWindow(restoring=True)
    try:
        w.reset_project(graph)
        w.show()
        qt_app.processEvents()
        w.view.fit_nodes()
        scene, view = w.scene, w.view
        send = scene.node_items[source.id].ports[(True, "text")]
        receive = scene.node_items[target.id].ports[(False, "text")]
        start, end = (view.mapFromScene(port.scenePos()) for port in (send, receive))
        QTest.mousePress(view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(view.viewport(), end, 20)
        QTest.mouseRelease(view.viewport(), Qt.MouseButton.LeftButton, pos=end)
        execution, data = scene.edge_items
        assert execution.edge.is_execution and not execution.group_variables
        assert not data.edge.is_execution and data.path().isEmpty()
        outgoing, incoming = data.group_variables
        assert outgoing.color == incoming.color and outgoing.peer is incoming
        assert not outgoing.highlighted and not incoming.highlighted
        view.fit_nodes()
        for endpoint in (outgoing, incoming):
            pos = view.mapFromScene(endpoint.sceneBoundingRect().center())
            QTest.mouseMove(view.viewport(), pos)
            QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=pos)
            assert scene.selectedItems() == [endpoint]
            assert outgoing.highlighted and incoming.highlighted
            assert w.inspector.value_text.toPlainText() == "Linen"

        project = tmp_path / "groups.1011"
        graph.save(project)
        loaded = Graph.load(project)
        assert loaded.edges == graph.edges
        results, _ = Executor(loaded, APIConfig(), tmp_path / "runs", demo=True).run([target.id])
        assert "text" in results[target.id]
        w.delete_selected()
        assert graph.edges == [execution.edge]
        assert all(not item.group_variables for item in scene.edge_items)
        w.undo()
        assert len(next(item for item in scene.edge_items if not item.edge.is_execution).group_variables) == 2
    finally:
        dispose(w, qt_app)


def test_replace_and_move_capped_connections_by_dragging_ports(qt_app):
    graph = Graph()
    first = graph.add("text_input", 0, 40)
    second = graph.add("text_input", 0, 270)
    capped = graph.add("prompt_ai", 450, 140)
    capped.ai_cap = settings(capped.kind, {})
    target = graph.add("prompt_ai", 450, 410)
    graph.connect(first.id, "text", capped.id, "text")
    w = MainWindow(restoring=True)
    w.reset_project(graph)
    w.show()
    qt_app.processEvents()
    w.view.fit_nodes()

    def drag(a, output, b):
        a_port = w.scene.node_items[a.id].ports[(output, "text")]
        b_port = w.scene.node_items[b.id].ports[(False, "text")]
        start, end = (w.view.mapFromScene(port.scenePos()) for port in (a_port, b_port))
        QTest.mousePress(w.view.viewport(), Qt.MouseButton.LeftButton, pos=start)
        QTest.mouseMove(w.view.viewport(), end, 20)
        QTest.mouseRelease(w.view.viewport(), Qt.MouseButton.LeftButton, pos=end)

    try:
        drag(second, True, capped)
        assert [(edge.source, edge.target) for edge in graph.edges] == [(second.id, capped.id)]
        drag(capped, False, target)
        assert [(edge.source, edge.target) for edge in graph.edges] == [(second.id, target.id)]
        w.undo()
        assert [(edge.source, edge.target) for edge in w.graph.edges] == [(second.id, capped.id)]
    finally:
        dispose(w, qt_app)


def test_alt_right_drag_zooms_horizontally_without_editing_or_opening_menu(qt_app, monkeypatch):
    from asset_factory.ui import graph_view

    w = make_window(qt_app)
    menus = []

    class Menu(QMenu):
        def exec(self, *_):
            menus.append(self)

    monkeypatch.setattr(graph_view, "QMenu", Menu)
    view, viewport = w.view, w.view.viewport()
    original = w.graph.to_dict()
    selected = {item.node.id for item in w.scene.selectedItems() if hasattr(item, "node")}
    start = viewport.rect().center()
    anchor = view.mapToScene(start)
    scale = view.transform().m11()
    try:
        QTest.mousePress(viewport, Qt.MouseButton.RightButton, Qt.KeyboardModifier.AltModifier, start)
        QTest.mouseMove(viewport, start + QPoint(90, 0), 20)
        assert view.transform().m11() > scale
        # Zoom stays centered on the position where the gesture began.
        assert (view.mapFromScene(anchor) - start).manhattanLength() <= 2
        enlarged = view.transform().m11()
        QTest.mouseMove(viewport, start + QPoint(90, 60), 20)
        assert view.transform().m11() == enlarged
        QTest.mouseMove(viewport, start - QPoint(90, 0), 20)
        assert view.transform().m11() < scale
        QTest.mouseRelease(viewport, Qt.MouseButton.RightButton, pos=start - QPoint(90, 0))
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, start, viewport.mapToGlobal(start))
        qt_app.sendEvent(viewport, event)
        assert not menus
        stopped = view.transform()
        QTest.mouseMove(viewport, start + QPoint(100, 0), 20)
        assert view.transform() == stopped
        assert w.graph.to_dict() == original
        assert {item.node.id for item in w.scene.selectedItems() if hasattr(item, "node")} == selected
        # An ordinary right click still opens the graph menu after zooming.
        blank = QPoint(12, 12)
        QTest.mouseClick(viewport, Qt.MouseButton.RightButton, pos=blank)
        qt_app.sendEvent(viewport, QContextMenuEvent(QContextMenuEvent.Reason.Mouse, blank, viewport.mapToGlobal(blank)))
        assert len(menus) == 1
    finally:
        dispose(w, qt_app)


def test_canvas_saves_new_templates_and_confirms_overwrites(qt_app, monkeypatch, tmp_path):
    from asset_factory.pipeline_templates import template_path
    from asset_factory.ui import graph_view

    w = MainWindow(restoring=True)
    w.template_directory = tmp_path / "templates"
    graph = Graph("原始项目")
    node = graph.add("text_input", text="初版")
    w.reset_project(graph)
    w.show()
    qt_app.processEvents()
    w.view.fit_nodes()
    template_name = "布料 / 检测"
    menu_text = "将当前产线保存为模板…"
    menus = []

    class Menu(QMenu):
        def exec(self, *_):
            menus.append(self)

    monkeypatch.setattr(graph_view, "QMenu", Menu)
    selected = iter([(template_name, True)] * 3 + [("cloth", True)])
    choices = []

    def get_item(_parent, _title, _label, names, _current, editable):
        assert editable
        choices.append(names)
        return next(selected)

    confirmations = []
    answers = iter([QMessageBox.StandardButton.No, QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.Yes])

    def question(_parent, title, message, _buttons, default):
        assert title == "覆盖模板" and default == QMessageBox.StandardButton.No
        confirmations.append(message)
        return next(answers)

    monkeypatch.setattr(QInputDialog, "getItem", get_item)
    monkeypatch.setattr(QMessageBox, "question", question)

    def right_click(pos):
        viewport = w.view.viewport()
        event = QContextMenuEvent(QContextMenuEvent.Reason.Mouse, pos, viewport.mapToGlobal(pos))
        qt_app.sendEvent(viewport, event)
        return {action.text(): action for action in menus[-1].actions()}

    try:
        item = w.scene.node_items[node.id]
        assert menu_text not in right_click(w.view.mapFromScene(item.mapToScene(QPointF(60, 20))))
        blank = QPoint(12, 12)
        assert w.view.itemAt(blank) is None
        right_click(blank)[menu_text].trigger()
        saved = template_path(w.template_directory, template_name)
        original = saved.read_bytes()
        assert Graph.load(saved).nodes[node.id].params["text"] == "初版"
        assert not confirmations and template_name not in choices[0]
        assert w.graph is graph and w.graph.name == "原始项目" and not w.dirty and w.path is None

        node.params["text"] = "新版"
        w.commit()
        right_click(blank)[menu_text].trigger()
        assert saved.read_bytes() == original and template_name in choices[1]
        right_click(blank)[menu_text].trigger()
        assert Graph.load(saved).nodes[node.id].params["text"] == "新版"
        assert len(confirmations) == 2 and all(template_name in msg for msg in confirmations)

        right_click(blank)[menu_text].trigger()
        assert "cloth" in confirmations[-1]
        w.reset_project(Graph())
        w.template_buttons["cloth"].click()
        assert [n.params["text"] for n in w.graph.nodes.values() if n.kind == "text_input"] == ["新版"]
        assert len(w.graph.nodes) == 3
    finally:
        dispose(w, qt_app)


def test_saved_template_menu_reuses_connections_groups_and_variables(qt_app, tmp_path):
    from asset_factory.pipeline_templates import template_path

    source = Graph("我的产线")
    source.category = "rigid"
    source.budget_usd = 1.0
    local = source.add("file_path", 0, 200, file_path="@root")
    source.add("global_variables", 0, 0, values={"root": str(tmp_path)})
    generator = source.add("model_generate", 340, 0)
    model = source.add("model_input", 680, 0, source_node=generator.id)
    source.define_variable("model", model.id, "model")
    ref = source.add_variable_reference("model", 1020, 0)
    preview = source.add("mesh_preview", 1020, 200)
    source.attach_view(ref.id, preview.id)
    source.mesh_reference = preview.id
    source.connect("begin", "exec", generator.id, "exec")
    source.connect(generator.id, "exec", "end", "exec")
    source.set_group("模型", "#886644", [model.id, ref.id])
    source.save(template_path(tmp_path, source.name))

    w = MainWindow(restoring=True)
    w.template_directory = tmp_path
    w.reset_project(Graph())
    initial_billing = w.graph.billing_id
    try:
        assert all(button.text() != "自定义模板" for button in w.module_shelf.findChildren(QPushButton))
        pipeline_menu = next(action.menu() for action in w.menuBar().actions() if action.text() == "产线")
        menu = next(action.menu() for action in pipeline_menu.actions() if action.text() == "插入自定义模板")
        menu.aboutToShow.emit()
        action, = menu.actions()
        assert action.text() == source.name
        action.trigger()
        assert w.graph.name == source.name and w.graph.category == source.category
        assert w.graph.budget_usd == source.budget_usd and w.graph.billing_id == initial_billing
        assert w.graph.nodes.keys() & source.nodes.keys() == {"begin", "end"}
        seen = set(w.graph.nodes)
        first_mesh_reference = w.graph.mesh_reference
        action.trigger()

        current = w.graph
        added = {node.kind: node for nid, node in current.nodes.items() if nid not in seen}
        assert added["model_input"].params["source_node"] == added["model_generate"].id
        assert added["variable_get"].params["variable"] == "model_2"
        assert current.variables["model_2"]["source"] == added["model_input"].id
        assert added["file_path"].params["file_path"] == "@root_2"
        assert current.resolved_parameters(added["file_path"]) == source.resolved_parameters(local)
        assert (added["variable_get"].id, added["mesh_preview"].id) in set(current.view_bindings())
        assert {added["model_input"].id, added["variable_get"].id} in [set(g["members"]) for g in current.groups.values()]
        assert current.mesh_reference == first_mesh_reference
        assert w.variable_list.count() == 2
        assert Graph.from_dict(current.to_dict()).to_dict() == current.to_dict()
        w.undo()
        assert set(w.graph.nodes) == seen and w.variable_list.count() == 1
    finally:
        dispose(w, qt_app)


def test_hold_y_to_cut_multiple_cables_in_one_undo(qt_app):
    graph = Graph()
    source = graph.add("prompt_ai", 0, 80)
    target = graph.add("prompt_ai", 500, 185)
    target.ai_cap = settings(target.kind, {})
    graph.connect(source.id, "text", target.id, "text")
    graph.connect(source.id, "exec", target.id, "exec")
    original = list(graph.edges)
    w = MainWindow(restoring=True)
    w.reset_project(graph)
    w.show()
    qt_app.processEvents()
    w.view.fit_nodes()
    w.view.setFocus()
    middle = [item.path().pointAtPercent(.5) for item in w.scene.edge_items]
    x = middle[0].x()
    top = min(point.y() for point in middle) - 32
    bottom = max(point.y() for point in middle) + 32
    start, end = (w.view.mapFromScene(QPointF(x, y)) for y in (top, bottom))
    try:
        QTest.mouseMove(w.view.viewport(), start)
        QTest.keyPress(w.view, Qt.Key.Key_Y)
        QTest.mouseMove(w.view.viewport(), start + QPoint(0, 2))
        QTest.mouseMove(w.view.viewport(), end, 20)
        QTest.keyRelease(w.view, Qt.Key.Key_Y)
        assert not graph.edges and not w.scene.edge_items
        assert w.history_index == 1
        w.undo()
        assert w.graph.edges == original
    finally:
        dispose(w, qt_app)


def test_node_parameter_display_cycle_and_inline_keyboard_edit(qt_app, tmp_path):
    graph = Graph()
    reduce = graph.add("reduce")
    path = tmp_path / "reduce.1011"
    w = MainWindow(restoring=True)
    w.reset_project(graph, str(path))
    w.show()
    qt_app.processEvents()
    w.view.fit_nodes()
    item = w.scene.node_items[reduce.id]
    fields = item.parameters.fields
    port_positions = {key: port.scenePos() for key, port in item.ports.items()}
    partial_height = item.H

    def click(widget, proxy):
        position = widget.mapTo(proxy.widget(), widget.rect().center())
        viewport_pos = w.view.mapFromScene(proxy.mapToScene(QPointF(position)))
        QTest.mouseMove(w.view.viewport(), viewport_pos)
        QTest.mouseClick(w.view.viewport(), Qt.MouseButton.LeftButton, pos=viewport_pos)

    def visible_keys():
        return [key for key, field in fields.items() if field.isVisible()]

    def cycle_to(mode):
        click(item.display_button, item.display_proxy)
        qt_app.processEvents()
        assert qt_app.activePopupWidget() is None
        assert item.display_mode == mode

    def filled_rows():
        image = item.display_button.icon().pixmap(item.display_button.iconSize()).toImage()
        return [image.pixelColor(9, y).alpha() for y in (3, 9, 14)]

    assert not item.display_button.text()
    assert not item.display_button.icon().isNull()
    assert visible_keys() == ["target_mode", "keep_percent", "preserve_boundary"]
    assert filled_rows() == [255, 0, 0]
    cycle_to("full")
    assert item.H > partial_height
    assert visible_keys() == list(fields)
    assert not fields["target_count"].isEnabled()
    assert filled_rows() == [255, 255, 255]
    cycle_to("collapsed")
    assert item.H < partial_height
    assert visible_keys() == []
    assert filled_rows() == [0, 0, 0]
    cycle_to("partial")
    assert item.H == partial_height
    assert filled_rows() == [255, 0, 0]
    assert port_positions == {key: port.scenePos() for key, port in item.ports.items()}
    assert not w.dirty

    target_mode = fields["target_mode"]
    target_mode.setCurrentIndex(target_mode.findData("count"))
    qt_app.processEvents()
    assert visible_keys() == ["target_mode", "target_count", "preserve_boundary"]
    click(fields["target_count"], item.parameter_proxy)
    QTest.keyClick(w.view.viewport(), Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    QTest.keyClicks(w.view.viewport(), "1250")
    QTest.keyClick(w.view.viewport(), Qt.Key.Key_Backspace)
    assert reduce.id in graph.nodes
    assert w.save_project()
    saved = Graph.load(w.path).nodes[reduce.id]
    assert saved.params["target_mode"] == "count"
    assert saved.params["target_count"] == 125
    dispose(w, qt_app)


def test_threaded_offline_pipeline_finishes_and_updates_results(qt_app, tmp_path):
    w = make_window(qt_app)
    w.output_dir = tmp_path
    w.run_button.click()
    for _ in range(250):
        QTest.qWait(30)
        if not w.busy:
            break
    qt_app.processEvents()
    assert not w.busy
    assert len(w.results) == 9
    assert w.progress.value() == 100
    assert w.run_button.isEnabled()
    assert Path(w.last_output).is_dir()
    assert all(state == "done" for state in w.states.values())
    # Moving a node preserves outputs; editing its inputs invalidates only dependent results.
    item = next(item for item in w.scene.node_items.values() if item.node.kind == "image_input")
    item.setPos(item.pos()+QPointF(10, 10))
    w.commit()
    assert len(w.results) == 9
    w.select_node(item.node.id)
    item.node.params["files"] = []
    w.commit()
    assert {w.graph.nodes[nid].kind for nid in w.results} == {"begin", "text_input"}
    dispose(w, qt_app)


def test_glb_geometry_preview(qt_app, tmp_path):
    import trimesh
    from asset_factory.ui.viewer import MeshViewport
    mesh = trimesh.creation.box(extents=(1, 2, 3))
    path = tmp_path / "box.glb"
    mesh.export(path)
    viewport = MeshViewport()
    errors = []
    viewport.error.connect(errors.append)
    viewport.load(path, demo=False)
    assert errors == []
    assert viewport.counts == (8, 12)
    assert viewport.demo is False


def test_mesh_viewport_alt_drag_moves_camera_in_the_requested_directions(qt_app):
    import numpy as np
    from asset_factory.ui.viewer import PreviewPanel

    panel = PreviewPanel()
    panel.set_mesh_reference("reference")
    view = panel.mesh
    left, middle, right = Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton
    no_button = Qt.MouseButton.NoButton
    no_modifier = Qt.KeyboardModifier.NoModifier
    alt = Qt.KeyboardModifier.AltModifier

    def drag(button, modifiers, dx, dy=0):
        start = QPointF(100, 100)
        end = start + QPointF(dx, dy)
        for kind, position, changed, buttons in (
            (QEvent.Type.MouseButtonPress, start, button, button),
            (QEvent.Type.MouseMove, end, no_button, button),
            (QEvent.Type.MouseButtonRelease, end, button, no_button),
        ):
            event = QMouseEvent(kind, position, position, changed, buttons, modifiers)
            QCoreApplication.sendEvent(view, event)
        assert view.last_pos is None

    yaw, pitch = view.yaw, view.pitch
    drag(left, no_modifier, 45, 12)
    assert view.yaw > yaw and view.pitch > pitch
    pitch = view.pitch
    drag(left, alt, 45, 12)
    assert view.yaw == pytest.approx(yaw) and view.pitch > pitch
    angles = view.yaw, view.pitch
    drag(right, alt, 48, 30)
    assert view.zoom > 1
    drag(right, alt, -48)
    assert view.zoom == pytest.approx(1) and (view.yaw, view.pitch) == angles
    drag(right, no_modifier, 48)
    assert view.zoom == pytest.approx(1)

    points = np.array([[1., 0., -1.], [1., 0., 1.]])
    before, _ = view.projection(points)
    zoom = view.zoom
    drag(middle, no_modifier, 50, 50)
    assert view.pan_offset == QPointF()
    drag(middle, alt, 32, 17)
    after, _ = view.projection(points)
    assert (after - before) == pytest.approx(np.array([[32., 17.], [32., 17.]]))
    assert (view.yaw, view.pitch) == angles and view.zoom == zoom
    assert panel.reference.pan_offset == panel.branch.pan_offset == view.pan_offset == QPointF(32, 17)

    position = QPointF(100, 100)
    event = QMouseEvent(QEvent.Type.MouseButtonDblClick, position, position, left, left, no_modifier)
    QCoreApplication.sendEvent(view, event)
    assert all(mesh.pan_offset == QPointF() for mesh in (view, panel.reference, panel.branch))
    panel.deleteLater()


def test_mesh_viewport_projection_control_applies_to_all_comparison_views(qt_app):
    import numpy as np
    from asset_factory.ui.viewer import PreviewPanel

    panel = PreviewPanel()
    mesh = panel.mesh
    mesh.resize(640, 400)
    mesh.yaw = mesh.pitch = 0
    points = np.array([[1., 0., -1.], [1., 0., 1.]])
    ortho, _ = mesh.projection(points)
    assert panel.perspective_button.isCheckable() and not panel.perspective_button.isChecked()
    assert ortho[0, 0] == pytest.approx(ortho[1, 0])

    panel.perspective_button.click()
    assert panel.perspective_button.isChecked()
    perspective, _ = mesh.projection(points)
    assert perspective[0, 0] > perspective[1, 0]
    mesh.zoom_by(1.5)
    dolly, _ = mesh.projection(points)
    assert dolly[0, 0] - dolly[1, 0] > perspective[0, 0] - perspective[1, 0]
    assert all(view.perspective for view in (panel.reference, panel.mesh, panel.branch))
    panel.perspective_button.click()
    assert not any(view.perspective for view in (panel.reference, panel.mesh, panel.branch))
    panel.deleteLater()


def test_cloth_export_format_enables_only_applicable_fields(qt_app):
    from asset_factory.ui.node_parameters import NodeParameters

    graph = Graph()
    node = graph.add("cloth_export")
    form = NodeParameters(node, graph, inspector=True)
    selector = form.fields["format"]
    assert [selector.itemText(i) for i in range(selector.count())] == ["USD", "FBX"]
    assert node.params["format"] == "usd"
    assert form.fields["texture_directory"].isEnabled()
    selector.setCurrentIndex(selector.findData("fbx"))
    assert node.params["format"] == "fbx"
    assert not form.fields["texture_directory"].isEnabled()
    assert not form.fields["source_front_axis"].isEnabled()
    selector.setCurrentIndex(selector.findData("usd"))
    assert form.fields["texture_directory"].isEnabled()
    assert form.fields["source_front_axis"].isEnabled()


def test_agent_skill_editor_saves_shared_source_and_keeps_draft_across_selection(qt_app, tmp_path):
    skill = tmp_path / "SKILL.md"
    original = b"\xef\xbb\xbf# Original\r\n\r\nRule.\r\n"
    skill.write_bytes(original)
    graph = Graph()
    graph.add("global_variables", values={"skillPath": str(skill)})
    node = graph.add("agent_skill", file="@skillPath")
    planner = graph.add("ai_recognize")
    graph.connect(node.id, "document", planner.id, "document")
    window = MainWindow(restoring=True)
    editor = window.inspector.skill_editor
    try:
        window.reset_project(graph)
        window.select_node(node.id)
        assert window.inspector.tabs.currentWidget() is window.inspector.scroll
        assert not editor.isHidden() and not editor.text.isReadOnly()
        assert editor.text.toPlainText() == "# Original\n\nRule.\n"
        assert not editor.save_button.isEnabled()
        draft = "# Updated\n\n新规则。\n"
        editor.text.setPlainText(draft)
        assert skill.read_bytes() == original

        window.select_node(planner.id)
        assert editor.isHidden()
        assert "# Original" in window.inspector.context_preview.toPlainText()
        window.select_node(node.id)
        assert editor.text.toPlainText() == draft
        assert editor.save_button.isEnabled()
        editor.save_button.click()
        saved = b"\xef\xbb\xbf" + draft.replace("\n", "\r\n").encode()
        assert skill.read_bytes() == saved
        assert editor.status.text() == "技能文件已保存。"
        assert not editor.save_button.isEnabled()
        window.select_node(planner.id)
        assert "# Updated" in window.inspector.context_preview.toPlainText()
        assert graph.nodes[node.id].params["file"] == "@skillPath"

        window.select_node(node.id)
        editor.text.setPlainText("# Local draft")
        skill.write_text("# Externally edited", encoding="utf-8")
        editor.save_button.click()
        assert skill.read_text(encoding="utf-8") == "# Externally edited"
        assert editor.text.toPlainText() == "# Local draft"
        assert "磁盘上的文件已更新" in editor.status.text()
        assert editor.save_button.isEnabled()
    finally:
        editor.drafts.clear()
        dispose(window, qt_app)


def test_text_to_image_is_in_node_library_with_sol_high_selected(qt_app):
    window = MainWindow(restoring=True)
    try:
        window.reset_project(Graph())
        library = window.library
        items = [library.topLevelItem(i).child(j) for i in range(library.topLevelItemCount())
                 for j in range(library.topLevelItem(i).childCount())]
        entry, = (item for item in items if item.data(0, Qt.ItemDataRole.UserRole) == "text_to_image")
        window.library_add(entry, 0)
        inspector = window.inspector
        assert inspector.node.kind == "text_to_image"
        assert inspector.node.input_ports == {"exec": "exec", "text": "text"}
        assert inspector.node.output_ports == {"exec": "exec", "images": "image"}
        assert inspector.node_profile_box.currentData() == "sol_high"
        assert inspector.parameter_editor.fields["prompt"].isVisibleTo(inspector.scroll)
        assert inspector.parameter_editor.fields["image_model"].text() == "gpt-image-1.5"
    finally:
        dispose(window, qt_app)


def test_tripo_visible_fields_roundtrip_per_operation(qt_app):
    from asset_factory.tripo import P2_MULTIVIEW_OPTIONS, build_request
    from asset_factory.ui.node_parameters import NodeParameters
    graph = Graph()
    node = graph.add("tripo", operation="multiview-to-model",
                     options={"multiview-to-model": dict(P2_MULTIVIEW_OPTIONS)})
    editor = NodeParameters(node, graph)
    try:
        assert "native.quad" in editor.applicable_tripo_fields()
        assert not editor.rows["native.generate_parts"].isEnabled()
        assert editor.fields["native.quad"].currentData() is False
        assert editor.fields["native.export_orientation"].currentData() == "+x"
        editor.set_tripo_option("face_limit", 12345)
        editor.set_tripo_option("delight", False)
        _, _, request = build_request(node.params, {"task_id": "four-views"})
        assert request["face_limit"] == 12345 and request["delight"] is False
        editor.set_param("operation", "image-to-model")
        assert editor.fields["native.face_limit"].text() == ""
        editor.set_param("operation", "multiview-to-model")
        assert editor.fields["native.face_limit"].text() == "12345"
    finally:
        editor.deleteLater()
