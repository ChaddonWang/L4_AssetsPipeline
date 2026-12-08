from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QLabel

from asset_factory.graph import Graph, NODE_DESCRIPTIONS, SPECS
from asset_factory.ui.mesh_features import FeatureRequest, build_features


def test_global_variables_show_and_refresh_one_row_per_definition(qt_app):
    from asset_factory.ui.main_window import MainWindow

    graph = Graph()
    source = "omniverse://server/Clothes/longsleeves001"
    node = graph.add("global_variables", values={"sourceLibPath": source, "outLibPath": "@sourceLibPath"})
    window = MainWindow(restoring=True)
    try:
        window.reset_project(graph)
        window.show()
        window.select_node(node.id)
        qt_app.processEvents()
        item = window.scene.node_items[node.id]
        inspector = window.inspector
        details = inspector.global_variable_details
        rows = details.layout()
        assert item.global_rows == (("@sourceLibPath", source), ("@outLibPath", "@sourceLibPath"))
        assert item.H == item.footer_bottom + 2 * item.GLOBAL_ROW_HEIGHT + 2 * item.GLOBAL_PADDING
        assert details.isVisible() and rows.count() == 4
        assert rows.itemAtPosition(0, 0).widget().text() == "@sourceLibPath"
        field = rows.itemAtPosition(0, 1).widget()
        assert field.text() == source and field.isReadOnly()

        inspector.parameter_editor.fields["values"].setPlainText("{")
        assert not item.global_rows and item.H == item.footer_bottom
        assert not details.isVisible() and not rows.count()

        item.parameters.fields["values"].setPlainText('{"materialName":"cotton","unused":""}')
        assert item.global_rows == (("@materialName", "cotton"), ("@unused", ""))
        assert "cotton" in item.toolTip()
        assert rows.itemAtPosition(0, 1).widget().text() == "cotton"
        assert rows.itemAtPosition(1, 1).widget().text() == ""
        assert details.isVisible() and rows.count() == 4
    finally:
        window.commit()
        window.dirty = False
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def test_attributes_edit_typed_value_and_keep_canvas_in_sync(qt_app):
    from asset_factory.ui.main_window import MainWindow

    assert set(NODE_DESCRIPTIONS) == set(SPECS)
    graph = Graph()
    node = graph.add("reduce", keep_percent=65.)
    window = MainWindow(restoring=True)
    try:
        window.reset_project(graph)
        window.show()
        window.select_node(node.id)
        panel = window.inspector
        assert panel.findChild(QLabel, "nodeDescription").text() == NODE_DESCRIPTIONS[node.kind]
        panel.select_value("keep_percent")
        inspector = panel.parameter_editor.fields["keep_percent"]
        canvas = window.scene.node_items[node.id].parameters.fields["keep_percent"]
        inspector.setValue(48.5)
        assert node.params["keep_percent"] == canvas.value() == 48.5
        assert panel.value_text.toPlainText() == "48.5"
        canvas.setValue(31.25)
        assert inspector.value() == 31.25
        window.commit()
        window.undo()
        assert window.graph.nodes[node.id].params["keep_percent"] == 65.
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def test_features_use_original_polygon_and_vertex_indices(qt_app, tmp_path):
    from asset_factory.ui.main_window import MainWindow

    source = tmp_path / "panels.obj"
    source.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n"
        "v 2 0 0\nv 3 0 0\nv 2 1 0\nf 5 6 7\n",
        encoding="utf-8",
    )
    graph = Graph()
    model = graph.add("model_input", source_mode="file", file=str(source))
    extract = graph.add("mesh_extract", component_seeds=[1])
    match = graph.add("mesh_match_seams")
    graph.connect(model.id, "model", extract.id, "model")
    graph.connect(model.id, "model", match.id, "model")
    window = MainWindow(restoring=True)
    try:
        window.reset_project(graph)
        window.show()
        window.select_node(extract.id)
        mesh = window.preview.mesh
        assert mesh.features.faces.shape == (1, 3, 3)
        assert mesh.features.faces[0, :, 0].min() == 2
        window.results[match.id] = {"pairs": [[1, 4], [2, 6]], "report": {"passed": True}}
        window.select_node(match.id)
        assert window.preview.mesh_node_id == match.id
        assert mesh.features.lines.shape == (4, 2, 3)
        assert mesh.features.points.shape == (4, 3)
        assert not mesh.grab().isNull()
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def test_preview_identifies_a_new_patch_and_real_vertex_movement(tmp_path):
    source = tmp_path / "source.obj"
    patched = tmp_path / "patched.obj"
    moved = tmp_path / "moved.obj"
    geometry = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3\n"
    source.write_text(geometry, encoding="utf-8")
    patched.write_text(geometry + "f 1 3 4\n", encoding="utf-8")
    moved.write_text(geometry.replace("v 1 0 0", "v 1 0 0.25"), encoding="utf-8")

    _, patch = build_features(str(patched), FeatureRequest("polyhole", {}, {}, True, str(source)))
    assert patch.faces.shape == (1, 3, 3)
    assert patch.faces[0, :, 1].max() == 1
    _, shift = build_features(str(moved), FeatureRequest("mesh_relax", {}, {"vertices": [1]}, True, str(source)))
    assert shift.lines.tolist() == [[[1., 0., 0.], [1., 0., .25]]]
    assert shift.points.tolist() == [[1., 0., .25]]


def test_api_tab_resolves_profiles_and_shows_connected_ai(qt_app):
    from asset_factory.ai_cap import settings
    from asset_factory.ui.inspector import Inspector

    graph = Graph()
    planner = graph.add("ai_recognize", api_profile="deepseek_fast", outputs={"parameters": "object"})
    tool = graph.add("surface_physx")
    tool.parameter_ports = ["physics_parameters"]
    graph.connect(planner.id, "parameters", tool.id, "param_physics_parameters")
    capped = graph.add("reduce")
    capped.ai_cap = settings("reduce", {"api_profile": "sol_high"})
    panel = Inspector()
    panel.api_config.bases["DeepSeek"] = "https://user:secret@example.com/v1?key=token"
    assert not panel.tabs.isTabVisible(panel.api_tab)

    def detail(label):
        group = panel.api.topLevelItem(0)
        return next(group.child(index).text(1) for index in range(group.childCount())
                    if group.child(index).text(0) == label)

    panel.show_node(planner, graph)
    assert panel.tabs.isTabVisible(panel.api_tab)
    assert detail("模型") == "deepseek-flash"
    assert detail("API 地址") == "https://example.com/v1"
    panel.show_node(tool, graph)
    assert detail("接入端口") == "param_physics_parameters"
    assert not panel.api_profile_boxes
    panel.show_node(capped, graph)
    assert detail("推理强度") == "high"
    panel.show_node(graph.nodes["end"], graph)
    assert not panel.tabs.isTabVisible(panel.api_tab)


def test_api_tab_changes_active_node_and_analysis_templates(qt_app):
    from asset_factory.ai_cap import settings
    from asset_factory.api_profiles import default_profiles
    from asset_factory.ui.main_window import MainWindow

    graph = Graph()
    gate = graph.add("ai_validate", api_profile="sol_medium")
    tool = graph.add("reduce")
    tool.ai_cap = settings(tool.kind, {"api_profile": "sol_medium"})
    window = MainWindow(restoring=True)
    try:
        window.config.profiles = default_profiles()
        window.reset_project(graph)
        window.show()
        window.select_node(gate.id)
        window.network_view.setCurrentIndex(window.network_view.findData("validation"))
        gate_item = window.scene.node_items[gate.id]
        assert gate_item.network_api_models == ("OpenAI · gpt-6.2-sol",)
        panel = window.inspector
        panel.tabs.setCurrentIndex(panel.api_tab)
        window.results[gate.id] = {"validation": {"status": "pass"}}

        picker, = panel.api_profile_boxes
        picker.setCurrentIndex(picker.findData("deepseek_fast"))
        qt_app.processEvents()
        assert gate.params["api_profile"] == "deepseek_fast"
        assert gate.id not in window.results
        assert panel.tabs.currentIndex() == panel.api_tab
        assert panel.node_profile_box.currentData() == "deepseek_fast"
        assert panel.value_rows["provider"].text(1) == "DeepSeek"
        assert panel.value_rows["model"].text(1) == "deepseek-flash"
        assert gate_item.network_api_models == ("DeepSeek · deepseek-flash",)
        assert "deepseek-flash" in gate_item.toolTip()
        window.set_running(True)
        assert not panel.api_profile_boxes[0].isEnabled()
        window.set_running(False)
        assert panel.api_profile_boxes[0].isEnabled()

        window.select_node(tool.id)
        window.network_view.setCurrentIndex(window.network_view.findData("analysis"))
        tool_item = window.scene.node_items[tool.id]
        picker, = panel.api_profile_boxes
        picker.setCurrentIndex(picker.findData("deepseek_fast"))
        qt_app.processEvents()
        assert tool.ai_cap["api_profile"] == "deepseek_fast"
        assert tool_item.network_api_models == ("DeepSeek · deepseek-flash",)
        picker, = panel.api_profile_boxes
        picker.setCurrentIndex(picker.findData(""))
        qt_app.processEvents()
        assert "api_profile" not in tool.ai_cap
        assert tool_item.network_api_models == ("OpenAI · gpt-4.1",)
        assert Graph.from_dict(graph.to_dict()).nodes[gate.id].params["api_profile"] == "deepseek_fast"
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)


def test_api_connections_adds_deepseek_presets_to_legacy_settings(qt_app, tmp_path, monkeypatch):
    import json

    from PySide6.QtCore import QSettings, Qt

    from asset_factory.api_profiles import default_profiles, save_profiles
    from asset_factory.ui import main_window
    from asset_factory.ui.inspector import ConnectionsDialog

    settings = QSettings(str(tmp_path / "api.ini"), QSettings.Format.IniFormat)
    quick = default_profiles()["deepseek_fast"]
    legacy = {"deepseek_fast": {**quick, "name": "我的快速模板"}, "custom": quick}
    settings.setValue("api/profiles", json.dumps(legacy))
    monkeypatch.setattr(main_window, "QSettings", lambda *_: settings)
    monkeypatch.setattr("asset_factory.ui.inspector.keyring", lambda *_: "")
    window = main_window.MainWindow(restoring=True)
    try:
        dialog = ConnectionsDialog(window.config, window)
        profiles = window.config.profiles
        listed = [dialog.profile_list.item(index).data(Qt.ItemDataRole.UserRole)
                  for index in range(dialog.profile_list.count())]
        assert listed == ["deepseek_fast", "custom", "deepseek_medium", "deepseek_high"]
        assert {key: profiles[key] for key in legacy} == legacy
        del profiles["deepseek_high"]
        save_profiles(settings, profiles)
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)

    window = main_window.MainWindow(restoring=True)
    try:
        assert set(window.config.profiles) == {"deepseek_fast", "custom", "deepseek_medium"}
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
