import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from asset_factory.base_tools import describe_base_tools, run_base_tool
from asset_factory.cloth_mesh import read_mesh
from asset_factory.engine import Executor
from asset_factory.graph import Graph
from asset_factory.nucleus import normalize_uri, remote_file
from asset_factory.providers import APIConfig


PLANE = """v 0 0 0 1 0 0
v 1 0 0 0 1 0
v 1 1 0 0 0 1
v 0 1 0 1 1 0
vt 0 0
vt 1 0
vt 1 1
vt 0 1
vn 0 0 1
o panel
usemtl cloth
f 1/1/1 2/2/1 3/3/1 4/4/1
"""


def test_module_shelf_appends_to_the_current_network():
    # Exercise the Qt shelf in its own process so this window and the hot
    # reload test windows never share deleted Qt objects.
    subprocess.run([sys.executable, "-c", """
from PySide6.QtWidgets import QApplication
from asset_factory.graph import Graph
from asset_factory.ui.main_window import MainWindow

app = QApplication([])
window = MainWindow(restoring=True)
window.show()
app.processEvents()
window.view.fit_nodes()
graph = window.graph
window.path = "existing.1011"
original_items = dict(window.scene.node_items)
original_edges = list(window.scene.edge_items)
original_nodes = set(graph.nodes)
window.dirty = True
window.maybe_save = lambda: (_ for _ in ()).throw(AssertionError("Unexpected save prompt"))
zoom = window.view.transform()
assert window.module_buttons["surface"].isChecked()
assert window.template_buttons["cloth"].isVisible()
assert not window.template_buttons["TetMesh"].isVisible()
assert {"cloth", "NormalizeResource", "deformableUsdAssetStd", "garmentRawNative"} <= set(window.template_buttons)
assert {"garmentRaw", "garmentTripo"}.isdisjoint(window.template_buttons)
assert "OmniLibPreview" not in window.template_buttons
window.template_buttons["deformableUsdAssetStd"].click()
assert window.graph is graph and window.path == "existing.1011"
surface_nodes = [n for n in graph.nodes.values() if n.id not in original_nodes]
source = next(n for n in surface_nodes if n.kind == "omniPath")
assert source.params["uri"] == ""
assert window.inspector.node is source and window.worker is None
assert {"Surface 物理添加与回读", "USD 转换与写出", "最终 USD 格式验收"} <= {g["title"] for g in graph.groups.values()}
assert {n.kind for n in surface_nodes} == {
    "file_path", "omniPath", "path_switch", "deformable_surface_check", "ai_recognize",
    "surface_physx", "usd_asset_convert", "write", "usd_delivery_readback", "ai_validate",
}
window.module_buttons["volume"].click()
assert window.module_buttons["volume"].isChecked()
assert not window.module_buttons["surface"].isChecked()
assert not window.template_buttons["cloth"].isVisible()
assert len(graph.nodes) == len(original_nodes) + len(surface_nodes)
window.template_buttons["TetMesh"].click()
assert [node.kind for node in list(graph.nodes.values())[-2:]] == ["mesh_import", "tetmesh"]
assert graph.edges[-1].input == "model"
window.module_buttons["curve"].click()
assert window.template_buttons["File Path"].isVisible()
window.template_buttons["File Path"].click()
curve = window.inspector.node
assert curve.kind == "file_path" and curve.name == "Curve"
assert window.view.transform() == zoom
assert window.scene.edge_items[:len(original_edges)] == original_edges
assert all(window.scene.node_items[nid] is item for nid, item in original_items.items())
window.undo()
assert curve.id not in window.graph.nodes
window.redo()
assert window.graph.nodes[curve.id].name == "Curve"
assert Graph.from_dict(window.graph.to_dict()).to_dict() == window.graph.to_dict()
graph = window.graph
original_nodes = set(graph.nodes)
window.module_buttons["surface"].click()
assert set(graph.nodes) == original_nodes
window.template_buttons["cloth"].click()
assert window.graph is graph and window.path == "existing.1011"
assert original_nodes < set(graph.nodes)
cloth_nodes = {nid: graph.nodes[nid] for nid in graph.nodes.keys() - original_nodes}
assert next(n for n in cloth_nodes.values() if n.kind == "omniPath").params["uri"] == ""
assert next(n for n in cloth_nodes.values() if n.kind == "file_path").params["file_path"] == ""
assert next(n for n in cloth_nodes.values() if n.kind == "exec_switch").params["condition"] is False
assert any(e.source == "begin" and e.target in cloth_nodes for e in graph.edges)
assert any(e.target == "end" and e.source in cloth_nodes for e in graph.edges)
assert {"Visual 边缘内折", "版片 UV", "条件制作 · Bind 与软连接"} <= {g["title"] for g in graph.groups.values()}
assert {graph.nodes[target].kind for n in cloth_nodes.values() if n.kind == "ai_validate"
        for target in n.params["recovery_points"].values()} == {"ai_recognize"}
assert Graph.from_dict(graph.to_dict()).to_dict() == graph.to_dict()
switch = window.inspector.node
assert switch.kind == "path_switch"
choice = window.scene.node_items[switch.id].parameters.fields["source"]
assert [choice.itemText(i) for i in range(choice.count())] == ["0", "1"]
assert choice.currentData() == 0
incoming = {item.edge.input: item for item in window.scene.edge_items if item.edge.target == switch.id}
assert incoming["file_path"].active and not incoming["omni_path"].active
window.scene.node_items[switch.id].parameters.fields["source"].setCurrentIndex(1)
window.commit()
assert switch.params["source"] == 1
assert not incoming["file_path"].active and incoming["omni_path"].active
window.undo()
window.undo()
assert set(window.graph.nodes) == original_nodes
group = window.library.topLevelItem(window.library.topLevelItemCount() - 1)
assert group.text(0) == "BaseTools"
listed = {group.child(i).text(0).strip() for i in range(group.childCount())}
assert {"Remesh 重网格", "Quad Remesh 四边面", "保点序分离姿态"} <= listed
window.module_buttons["surface"].click()
window.template_buttons["NormalizeResource"].click()
loop = window.inspector.node
assert loop.kind == "foreach"
ports = window.scene.node_items[loop.id].ports
assert ports[True, "exec"].y() < ports[True, "completed"].y() < ports[True, "array_element"].y()
sources = {item.edge.input: item for item in window.scene.edge_items if item.edge.target == loop.id}
assert set(sources) == {"array"} and sources["array"].active
owner = window.scene.node_items[loop.id]
assert set(owner.parameters.fields) == {"count"}
owner.parameters.fields["count"].setValue(2)
window.commit()
assert loop.params == {"count": 2}
manager = next(n for n in window.graph.nodes.values() if n.kind == "foreach_manager")
viewer = window.scene.node_items[manager.id]
assert viewer.view_owner is owner and viewer.x() == owner.x()
assert viewer.y() > owner.y() + owner.H
offset = viewer.pos() - owner.pos()
owner.moveBy(25, 35)
assert viewer.pos() - owner.pos() == offset
owner.set_display_mode("collapsed")
assert viewer.y() > owner.y() + owner.H and viewer.pos() - owner.pos() != offset
window.select_node(manager.id)
assert window.inspector.tabs.currentWidget() is window.inspector.work_items
window.set_running(True)
items = [{"element": "/assets/a", "index": 0, "state": "done", "nodes": {}},
         {"element": "/assets/b", "index": 1, "state": "error", "nodes": {}, "error": "missing texture"}]
window.on_node_status(loop.id, "running", {"work_items": items})
table = window.inspector.work_items
assert table.isEnabled() and table.list.count() == 2
table.list.setCurrentRow(1)
assert "missing texture" in table.details.toPlainText()
window.set_running(False)
window.commit()
del window.maybe_save
window.dirty = False
window.close()
"""], check=True, timeout=15)


def test_nucleus_directory_import_uses_typed_port_and_session_secrets(tmp_path, monkeypatch):
    sdk = tmp_path / "sdk/omni/client"
    sdk.mkdir(parents=True)
    (sdk.parent / "__init__.py").touch()
    (sdk / "__init__.py").write_text(f"""
from enum import Enum, IntFlag
from types import SimpleNamespace

class Result(Enum):
    OK = 0
class ItemFlags(IntFlag):
    CAN_HAVE_CHILDREN = 1
class LogLevel(Enum):
    ERROR = 0
def initialize():
    return True
def set_log_level(level):
    pass
def register_authentication_callback(callback):
    assert callback('omniverse://unrelated.example') is None
    assert callback('omniverse://nucleus.example:443') == ('test-user', 'test-password')
    return callback
def stat(uri):
    assert 'test-password' not in uri
    directory = uri.endswith('/Clothes')
    return Result.OK, SimpleNamespace(flags=int(directory), size=256, modified_time=0)
def list(uri):
    return Result.OK, [SimpleNamespace(relative_path='Panel%20A.obj', flags=0, size=256, modified_time=0)]
def read_file(uri):
    assert uri.endswith('/Panel%20A.obj')
    print('test-password')
    return Result.OK, '', {PLANE.encode()!r}
""", encoding="utf-8")
    monkeypatch.setenv("OMNI_CLIENT_PATH", str(sdk.parents[1]))
    graph = Graph()
    path = graph.add("omniPath", uri="omniverse://nucleus.example:443/Clothes/")
    source = graph.add("mesh_import", relative_file="Panel A.obj")
    graph.connect(path.id, "omni_path", source.id, "omni_path")
    project = tmp_path / "project.1011"
    graph.save(project)
    config = APIConfig(nucleus={"nucleus.example:443": ("test-user", "test-password")})
    results, directory = Executor(Graph.load(project), config, tmp_path / "runs").run([source.id])
    assert results[path.id]["omni_path"]["entries"][0]["name"] == "Panel A.obj"
    assert results[source.id]["model"]["polygon_count"] == 1
    assert Path(results[source.id]["model"]["path"]).read_text() == PLANE
    for artifact in [project, *Path(directory).rglob("*.json"), *Path(directory).rglob("*.log")]:
        assert "test-password" not in artifact.read_text()
        assert "test-user" not in artifact.read_text()


def test_uri_rejects_secrets_and_mount_escape():
    with pytest.raises(ValueError, match="不含账号"):
        normalize_uri("omniverse://name:secret@nucleus.example/Clothes")
    for relative in ("", "../outside.obj", "a/../../outside.obj", "omniverse://other/cloth.obj"):
        with pytest.raises(ValueError):
            remote_file({"uri": "omniverse://nucleus.example/Clothes", "directory": True}, relative)
    assert normalize_uri("omniverse://nucleus.example/Clothes/A%20B.obj") == "omniverse://nucleus.example/Clothes/A%20B.obj"


def test_pose_keeps_native_order_and_face_corner_data(tmp_path):
    obj = tmp_path / "panel.obj"
    obj.write_text(PLANE, encoding="utf-8")
    model = {"path": str(obj)}
    result = run_base_tool("pose_separate", {"model": model},
                           {"offsets": {"0": [0, 0, .3]}, "falloff_rings": 1}, tmp_path / "pose")
    deformed = read_mesh(result["model"]["path"])
    assert np.isclose(deformed.points[0, 2], .3)
    assert np.isclose(deformed.points[2, 2], 0)
    checked = run_base_tool("topology_compare", {"model": result["model"], "reference": model}, {}, tmp_path / "compare")
    assert checked["report"]["passed"]
    obj.write_text(PLANE.replace("v 0 0 0 1 0 0", "v 0 0 0 0 0 0"), encoding="utf-8")
    checked = run_base_tool("topology_compare", {"model": result["model"], "reference": model}, {}, tmp_path / "compare_second")
    assert not checked["report"]["other_obj_attributes_equal"]
    assert checked["report"]["topology_equal"]


def test_fold_and_precise_uv_report(tmp_path):
    obj = tmp_path / "panel.obj"
    obj.write_text(PLANE, encoding="utf-8")
    model = {"path": str(obj)}
    result = run_base_tool("mesh_fold", {"model": model},
                           {"vertices": [0, 3, 2, 1], "width": .03, "gap": .01}, tmp_path / "fold")
    folded = read_mesh(result["model"]["path"])
    assert result["report"]["added_faces"] == 24
    assert np.allclose(folded.points[-4:, 2], -.01)
    assert folded.faces[0].points == (0, 1, 2, 3)
    assert folded.faces[0].uv == (0, 1, 2, 3)

    obj.write_text(PLANE + "f 1/1/1 2/2/1 3/3/1 4/4/1\n", encoding="utf-8")
    result = run_base_tool("uv_inspect", {"model": model}, {}, tmp_path / "audit")
    assert not result["report"]["passed"]
    assert result["report"]["overlapping_faces"] == [[0, 1]]
    assert "target_size" in describe_base_tools()["remesh"]["parameters"]["properties"]
    json.dumps(describe_base_tools(), allow_nan=False)
