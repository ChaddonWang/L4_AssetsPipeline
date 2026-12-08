from pathlib import Path

import numpy as np
import pytest

from asset_factory.base_tools import run_base_tool
from asset_factory.cloth_mesh import Face, Mesh, edges, new_face, read_mesh, write_mesh
from asset_factory.cloth_ops import inspect, inspect_uv
from asset_factory.graph import Graph


def cylinder(path):
    sides, rows = 16, 5
    points = np.array([(10 * np.cos(a), z, 10 * np.sin(a))
                       for z in np.linspace(0, 14, rows)
                       for a in np.arange(sides) * 2 * np.pi / sides])
    faces = []
    for j in range(rows - 1):
        for i in range(sides):
            a, b = j * sides + i, j * sides + (i + 1) % sides
            ring = (a, b, b + sides, a + sides)
            for child in (ring[:3], (ring[0], ring[2], ring[3])):
                faces.append(Face(child, (None,) * 3, (None,) * 3, ("cuff", "knit", "cotton", "off")))
    write_mesh(path, Mesh(points, faces, [], []))
    return [[j * sides, (j + 1) * sides] for j in range(rows - 1)]


@pytest.mark.parametrize("method", ["conformal", "harmonic", "abf"])
def test_uv_and_subdivision_keep_seam_openings_and_material(tmp_path, monkeypatch, method):
    monkeypatch.setenv("HOUDINI_HYTHON", str(tmp_path / "missing-hython"))
    source = tmp_path / "cuff.obj"
    seam = cylinder(source)
    data = {"model": {"path": str(source)}}
    result = run_base_tool("uv_layout", data, {"method": method, "seam_edges": seam}, tmp_path / "unwrap")
    low = read_mesh(result["model"]["path"], native=True)
    original = read_mesh(source, native=True)
    assert np.array_equal(low.points, original.points)
    assert [f.points for f in low.faces] == [f.points for f in original.faces]
    assert inspect_uv(low, {"area_tolerance": 1e-10})["passed"]
    seam_uv = {low.uv[f.uv[f.points.index(seam[1][0])]] for f in low.faces if seam[1][0] in f.points}
    assert len(seam_uv) == 2

    high = run_base_tool("mesh_subdivide", {"model": result["model"]},
                         {"shape_smoothing": 0.2}, tmp_path / "subdivide")
    mesh = read_mesh(high["model"]["path"], native=True)
    assert len(mesh.faces) == len(low.faces) * 3
    assert {len(face.points) for face in mesh.faces} == {4}
    assert {face.labels[2] for face in mesh.faces} == {"cotton"}
    assert len(inspect(mesh, {"self_intersections": True})["boundary_loops"]) == 2
    assert inspect_uv(mesh, {"area_tolerance": 1e-10})["passed"]


def test_quad_remesh_and_legacy_triangle_mode_use_local_algorithms(tmp_path, monkeypatch):
    monkeypatch.setenv("HOUDINI_HYTHON", str(tmp_path / "missing-hython"))
    source = tmp_path / "cuff.obj"
    cylinder(source)
    inputs = {"model": {"path": str(source)}}
    result = run_base_tool("quad_remesh", inputs, {"algorithm": "houdini", "target_count": 64}, tmp_path / "quad")
    mesh = read_mesh(result["model"]["path"], native=True)
    assert result["report"]["quads"] > 0
    assert len(inspect(mesh, {"self_intersections": True})["boundary_loops"]) == 2
    logs = []
    result = run_base_tool("cloth_quads", inputs, {"target_count": 64}, tmp_path / "cloth_quad", log=logs.append)
    assert "依赖错误" in logs[0] and "本地备用算法" in logs[0]
    assert result["report"]["backend"] == "local" and result["report"]["warnings"] == [logs[0]]
    assert result["report"]["passed"] and result["report"]["boundary_count"] == 2

    legacy = Graph().add("remesh", mode="houdini_uniform")
    assert legacy.params["mode"] == "two_pass_uniform"
    result = run_base_tool("remesh", inputs, {"mode": "houdini_uniform", "iterations": 2}, tmp_path / "tri")
    assert "two passes" in result["model"]["algorithm"]
    assert Path(result["model"]["path"]).is_file()


def test_houdini_failure_is_not_hidden_by_local_cache(tmp_path, monkeypatch):
    import sys

    from asset_factory import engine

    source = tmp_path / "cuff.obj"
    cylinder(source)
    graph = Graph()
    imported = graph.add("mesh_import", file=str(source))
    high = graph.add("mesh_subdivide")
    graph.connect(imported.id, "model", high.id, "model")
    output = tmp_path / "runs"
    monkeypatch.setenv("HOUDINI_HYTHON", str(tmp_path / "missing-hython"))
    results, _ = engine.Executor(graph, engine.APIConfig(), output).run([high.id])
    assert results[high.id]["model"]["backend"] == "local"

    monkeypatch.setenv("HOUDINI_HYTHON", sys.executable)
    run_tool = engine.run_base_tool

    def fail_houdini(kind, *args, **kwargs):
        if kind == "mesh_subdivide":
            assert kwargs["backend"]["name"] == "houdini"
            raise ValueError("Houdini 加工失败")
        return run_tool(kind, *args, **kwargs)

    monkeypatch.setattr(engine, "run_base_tool", fail_houdini)
    with pytest.raises(ValueError, match="Houdini 加工失败"):
        engine.Executor(graph, engine.APIConfig(), output).run([high.id])


def test_panel_uv_rechecks_both_faces_of_an_overlap(monkeypatch):
    from asset_factory import cloth_panel_uv

    vertices = np.array([(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.), (.5, -1., 0.)])
    mesh = Mesh(vertices, [new_face((0, 1, 2, 3)), new_face((1, 0, 4))], [], [])
    seam_attempts = []

    def layout(_, params):
        seam_attempts.append(set(map(tuple, params["seam_edges"])))

    def inspect(_, __):
        first = len(seam_attempts) == 1
        return {"passed": not first, "island_count": 2, "overlapping_faces": [(0, 1)] if first else [],
                "invalid_uv_faces": [], "degenerate_uv_faces": [], "mixed_winding_islands": []}

    monkeypatch.setattr(cloth_panel_uv, "layout", layout)
    monkeypatch.setattr(cloth_panel_uv, "inspect_uv", inspect)
    _, report = cloth_panel_uv._unwrap_body(mesh, mesh, {"method": "conformal", "padding": 8})
    assert report["passed"]
    assert seam_attempts == [set(), set(edges(mesh))]


def test_global_pairing_finds_quad_pairs_across_a_long_strip():
    from asset_factory.cloth_repair import _match_quads

    candidates = [(score, i, i + 1, (i, i + 1, i + 2, i + 3))
                  for i, score in enumerate((2., .1, 2., .1, 2.))]
    labels = [("strip", "panel", "fabric", "off")] * 6
    matched, quads = _match_quads(candidates, labels, improve=True, global_coverage=True)

    assert len(quads) == 3
    assert matched == {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4}
