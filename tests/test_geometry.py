import json
from pathlib import Path
import subprocess
import threading

import meshio
import numpy as np
import pytest
import trimesh

from asset_factory.engine import Executor
from asset_factory.geometry import process_geometry
from asset_factory.graph import Graph, Node
from asset_factory.providers import APIConfig, Cancelled


def process(kind, source, folder, **params):
    return process_geometry(kind, {"path": str(source)}, Node(kind, params=params).params,
                            folder, threading.Event(), lambda _: None)


@pytest.fixture
def sphere(tmp_path):
    path = tmp_path / "sphere.ply"
    trimesh.creation.icosphere(subdivisions=2).export(path)
    return path


@pytest.fixture
def open_box(tmp_path):
    mesh = trimesh.creation.box()
    mesh.update_faces(mesh.face_normals[:, 2] < .5)
    path = tmp_path / "open_box.ply"
    mesh.export(path)
    assert not mesh.is_watertight
    return path


@pytest.mark.parametrize("params", [{"keep_percent": 25}, {"target_mode": "count", "target_count": 80}])
def test_qem_reduces_geometry_and_retains_closed_topology(sphere, tmp_path, params):
    result = process("reduce", sphere, tmp_path / "reduce", **params)
    mesh = trimesh.load(result["path"], process=False)
    assert len(mesh.faces) == 80
    assert mesh.is_watertight
    assert mesh.euler_number == 2
    assert np.isfinite(mesh.vertices).all()


def test_remesh_changes_edge_density_and_preserves_surface(sphere, tmp_path):
    result = process("remesh", sphere, tmp_path / "remesh", mode="adaptive", target_size=.04)
    mesh = trimesh.load(result["path"], process=False)
    assert len(mesh.faces) > 320
    assert mesh.is_watertight
    assert np.median(mesh.edges_unique_length) < .2
    assert np.max(np.abs(np.linalg.norm(mesh.vertices, axis=1) - 1)) < .05


def test_polyhole_fills_missing_box_cap(open_box, tmp_path):
    result = process("polyhole", open_box, tmp_path / "fill", max_hole_edges=4)
    mesh = trimesh.load(result["path"], process=False)
    assert result["boundary_edges_before"] == 4
    assert result["boundary_edges_after"] == 0
    assert mesh.is_watertight
    assert abs(mesh.volume) == pytest.approx(1)


def test_tetmesh_rejects_open_shell(open_box, tmp_path):
    with pytest.raises(ValueError, match="闭合"):
        process("tetmesh", open_box, tmp_path / "tets")


def test_tetmesh_fast_mode_uses_simple_tetrahedralization(tmp_path):
    path = tmp_path / "box.ply"
    trimesh.creation.box().export(path)
    result = process("tetmesh", path, tmp_path / "fast", high_quality=False)
    assert result["max_tet_volume"] is None
    assert result["tet_count"] == 6


def test_fill_tetmesh_export_pipeline_preserves_volume_and_scale(open_box, tmp_path):
    graph = Graph("geometry pipeline")
    source = graph.add("model_input", source_mode="file", file=str(open_box))
    fill = graph.add("polyhole")
    tet = graph.add("tetmesh", max_tet_scale=.15)
    physics = graph.add("surface_physics", scale=.5)
    export = graph.add("export_asset")
    graph.connect(source.id, "model", fill.id, "model")
    graph.connect(fill.id, "model", tet.id, "model")
    graph.connect(tet.id, "model", physics.id, "model")
    graph.connect(physics.id, "asset", export.id, "asset")
    results, _ = Executor(graph, APIConfig(), tmp_path / "outputs").run()
    model = results[tet.id]["model"]
    data = np.load(model["volume_data_path"])
    points, cells = data["points"], data["tetrahedra"]
    volumes = np.linalg.det(points[cells[:, 1:]] - points[cells[:, :1]]) / 6
    assert np.all(volumes > 0)
    assert volumes.sum() == pytest.approx(1)
    assert volumes.max() <= model["max_tet_volume"] * 1.001
    assert len(cells) == model["tet_count"]
    surface = trimesh.load(model["path"], process=False)
    assert surface.is_watertight
    package = Path(results[export.id]["package"])
    manifest = json.loads((package / "asset.json").read_text())
    assert manifest["tetrahedral_mesh"]["cells"] == len(cells)
    exported = meshio.read(package / "volume.vtu")
    assert np.allclose(exported.points, points * .5)
    assert np.array_equal(exported.get_cells_type("tetra"), cells)
    assert (package / "volume.npz").is_file()


def test_coacd_writes_separate_convex_parts_and_collision_export(tmp_path):
    source = tmp_path / "ring.ply"
    trimesh.creation.annulus(r_min=.5, r_max=1, height=.4, sections=12).export(source)
    result = process("coacd", source, tmp_path / "coacd", threshold=.15, max_convex_hull=8,
                     preprocess_mode="off", resolution=500, mcts_iterations=10, mcts_nodes=5)
    assert 1 < result["part_count"] <= 8
    assert len(result["convex_parts"]) == result["part_count"]
    for path in result["convex_parts"]:
        part = trimesh.load(path, process=False)
        assert part.is_watertight
        distances = np.einsum("fvi,fi->fv", part.vertices[None, :, :] - part.triangles_center[:, None, :], part.face_normals)
        assert distances.max() < 1e-6
    from asset_factory.engine import export_package
    model = {"model": result, "physics": Node("surface_physics").params}
    package = Path(export_package(model, Node("export_asset").params, tmp_path))
    manifest = json.loads((package / "asset.json").read_text())
    assert len(manifest["collision_meshes"]["parts"]) == result["part_count"]
    assert all((package / path).is_file() for path in manifest["collision_meshes"]["parts"])


def test_native_worker_can_be_cancelled_without_leaking_process(sphere, tmp_path, monkeypatch):
    stop, processes = threading.Event(), []
    original = subprocess.Popen

    def start(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        stop.set()
        return process

    monkeypatch.setattr(subprocess, "Popen", start)
    with pytest.raises(Cancelled):
        process_geometry("remesh", {"path": str(sphere)}, Node("remesh").params,
                         tmp_path / "cancelled", stop, lambda _: None)
    assert len(processes) == 1
    assert processes[0].poll() is not None


def test_local_source_roundtrip_and_geometry_preflight(tmp_path, sphere):
    graph = Graph()
    source = graph.add("model_input", source_mode="file", file=str(sphere), source_node="stale-ai-id")
    reduce = graph.add("reduce", keep_percent=float("nan"))
    graph.connect(source.id, "model", reduce.id, "model")
    assert graph.order() == ["begin", source.id, reduce.id, "end"]
    project = tmp_path / "local.1011"
    graph.save(project)
    saved = next(n for n in json.loads(project.read_text())["nodes"] if n["id"] == source.id)
    assert saved["params"]["file"] == "sphere.ply"
    assert Graph.load(project).nodes[source.id].params["file"] == str(sphere)
    with pytest.raises(ValueError, match="keep_percent"):
        Executor(graph, APIConfig(), tmp_path / "invalid").run()
    assert not (tmp_path / "invalid").exists()


def test_node_parameter_fields_and_volume_preview(qt_app, tmp_path, sphere):
    from asset_factory.ui.viewer import PreviewPanel
    from asset_factory.ui.graph_view import GraphScene
    graph = Graph()
    expected = {}
    for kind, field in [("remesh", "target_size"), ("reduce", "keep_percent"),
                        ("tetmesh", "max_tet_scale"), ("coacd", "threshold"),
                        ("polyhole", "max_hole_edges")]:
        node = graph.add(kind)
        expected[node.id] = field
    scene = GraphScene()
    scene.load(graph)
    assert len(scene.node_items) == 7
    for nid, field in expected.items():
        assert field in scene.node_items[nid].parameters.fields
    model = process("tetmesh", sphere, tmp_path / "preview")
    preview = PreviewPanel()
    errors = []
    preview.message.connect(errors.append)
    preview.show_mesh("preview", "3D Preview", model)
    assert errors == []
    assert preview.mesh.tet_count == model["tet_count"]
    preview.slice_slider.setValue(50)
    assert len(preview.mesh.faces) > 0
    assert np.isfinite(preview.mesh.vertices).all()
    preview.mesh.resize(600, 300)
    assert not preview.mesh.grab().isNull()


def test_towel_sim_replaces_diagonal_splits_with_uniform_triangles(tmp_path):
    from asset_factory.base_tools import run_base_tool

    source = tmp_path / "sheet.obj"
    source.write_text("v 0 0 0\nv 0 .16 8\nv 12 .12 0\nv 12 .28 8\nf 1 2 4\nf 1 4 3\n")
    model = {"path": str(source), "sheet_front": "+Y"}
    checks = {"self_intersections": False, "min_equilateral_fraction": .95, "report_failures": True,
              "expected_components": 1, "expected_boundary_loops": 1}
    rejected = run_base_tool("mesh_inspect", {"model": model}, checks, tmp_path / "before")["report"]
    assert not rejected["passed"] and rejected["equilateral_fraction"] == 0
    remesh = run_base_tool("remesh", {"model": model}, {"mode": "equilateral_sheet", "size_mode": "absolute",
                                                        "target_size": .16}, tmp_path / "remesh")
    mesh = trimesh.load(remesh["model"]["path"], process=False)
    assert mesh.face_normals[:, 1].min() > .99
    x, y, z = mesh.vertices.T
    assert np.allclose(y, .01 * x + .02 * z)
    assert np.allclose(mesh.bounds, [[0, 0, 0], [12, .28, 8]])
    assert np.quantile(mesh.edges_unique_length, [.05, .95]) == pytest.approx([.16, .16], rel=.02)
    accepted = run_base_tool("mesh_inspect", remesh, checks, tmp_path / "after")["report"]
    assert accepted["passed"] and accepted["equilateral_fraction"] > .95
    directional = run_base_tool("mesh_inspect", remesh, {**checks, "max_edge_direction_bias": .2},
                                tmp_path / "directional")["report"]
    assert not directional["passed"] and directional["edge_direction_bias"] > .97
