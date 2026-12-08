from threading import Event

import pytest
from PySide6.QtCore import QPointF, QSettings, Qt

from asset_factory import cloth_command
from asset_factory.branding import CLOTH_SETTINGS
from asset_factory.cloth_workspace import CLOTH_NODES, check_project
from asset_factory.graph import Graph
from asset_factory.ui.main_window import MainWindow


def test_release_only_exposes_cloth_templates_and_nodes(tmp_path, qt_app):
    bad = Graph()
    bad.add("model_generate")
    path = tmp_path / "unrelated.ozoo"
    bad.save(path)
    window = MainWindow(restoring=True, assistant_enabled=False, cloth_only=True)
    try:
        assert set(window.module_buttons) == {"surface"}
        assert set(window.category_buttons) == {"deformable"}
        assert set(window.template_buttons) == {
            "cloth", "NormalizeResource", "deformableUsdAssetStd", "garmentRawNative",
        }
        for i in range(window.library.topLevelItemCount()):
            group = window.library.topLevelItem(i)
            for j in range(group.childCount()):
                kind = group.child(j).data(0, Qt.ItemDataRole.UserRole)
                assert kind.split(":", 1)[0] in CLOTH_NODES

        with pytest.raises(ValueError, match="model_generate"):
            window.project_pages.open_path(path)
        window.add_node("tetmesh", QPointF())
        window.add_template("meshGenerate")
        check_project(window.graph)
        assert not {"tetmesh", "model_generate"} & {node.kind for node in window.graph.nodes.values()}
        for template in window.template_buttons:
            window.reset_project(Graph())
            window.add_template(template)
            assert window.graph.name == template
            check_project(window.graph)
            if template == "NormalizeResource":
                assert "foreach" not in {node.kind for node in window.graph.nodes.values()}
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()


def test_cloth_api_settings_start_clean_and_are_shared(tmp_path, monkeypatch, qt_app):
    def settings(_, name):
        return QSettings(str(tmp_path / f"{name}.ini"), QSettings.Format.IniFormat)

    old = settings("1011USD", "AssetFactory")
    old.setValue("api/OpenAI", "https://legacy.example/v1")
    old.sync()
    seen = set()

    def credentials(provider, *, namespace):
        seen.add(namespace)
        return ""

    monkeypatch.setattr(cloth_command, "QSettings", settings)
    monkeypatch.setattr(cloth_command, "keyring", credentials)
    monkeypatch.setattr("asset_factory.ui.main_window.QSettings", settings)
    monkeypatch.setattr("asset_factory.ui.main_window.keyring", credentials)
    first = cloth_command.desktop_config()
    assert not first.keys
    assert first.bases["OpenAI"] == "https://api.openai.com/v1"
    assert "Meshy" not in first.bases
    window = MainWindow(assistant_enabled=False, cloth_only=True)
    try:
        assert window.config.bases == first.bases
        assert window.config.keys == first.keys
        window.settings.setValue("api/OpenAI", "https://cloth.example/v1")
        window.settings.sync()
        assert cloth_command.desktop_config().bases["OpenAI"] == "https://cloth.example/v1"
        assert old.value("api/OpenAI") == "https://legacy.example/v1"
        assert seen == {CLOTH_SETTINGS}
    finally:
        window.dirty = False
        window.close()
        window.deleteLater()


def test_cloth_input_selection_requires_one_model(tmp_path):
    raw = tmp_path / "shirt" / "3d_raw"
    raw.mkdir(parents=True)
    for name in ("shirt.fbx", "shirt.obj"):
        (raw / name).touch()
    assert cloth_command.find_raw_file(str(raw.parent), "", Event()) == "shirt.fbx"
    (raw / "shirt_raw.usdc").touch()
    assert cloth_command.find_raw_file(str(raw.parent), "", Event()) == "shirt_raw.usdc"
    assert cloth_command.find_raw_file(str(raw.parent), "shirt.obj", Event()) == "shirt.obj"
    with pytest.raises(ValueError, match="指定模型"):
        cloth_command.find_raw_file(str(raw.parent), "../shirt.obj", Event())

    loose = tmp_path / "loose"
    loose.mkdir()
    source = loose / "shirt.obj"
    source.touch()
    assert cloth_command.normalization_source(str(loose), None, Event()) == str(source)
    (loose / "other.obj").touch()
    with pytest.raises(ValueError, match="一个顶层主模型"):
        cloth_command.normalization_source(str(loose), None, Event())
    assert cloth_command.normalization_source(str(source), None, Event()) == str(source)
