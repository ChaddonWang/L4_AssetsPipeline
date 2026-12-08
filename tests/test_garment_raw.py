from pathlib import Path

import pytest
from PIL import Image

from asset_factory.engine import Executor
from asset_factory.garment_pipeline import garment_raw_template
from asset_factory.graph import Graph
from asset_factory.providers import APIConfig


@pytest.mark.parametrize("source", ["image", "text", "both", "empty"])
def test_reference_route(tmp_path, source):
    """The inactive image generator must never run (or require its API key)."""
    graph = garment_raw_template()
    ref = tmp_path / "shirt.png"
    Image.new("RGB", (16, 16), "#627782").save(ref)
    nodes = {n.kind: n for n in graph.nodes.values()}
    if source in ("image", "both"):
        nodes["image_input"].params["files"] = [str(ref)]
    if source in ("text", "both"):
        nodes["text_input"].params["text"] = "短袖上衣"
    route = nodes["switch"]
    executor = Executor(graph, APIConfig(), tmp_path / "runs", demo=True)
    if source == "empty":
        with pytest.raises(ValueError, match="请选择服装参考图"):
            executor.run([route.id])
        return
    results, _ = executor.run([route.id])
    generated = nodes["image_generate"].id
    if source == "text":
        assert results[route.id]["value"] == results[generated]["images"]
    else:
        assert results[route.id]["value"] == [str(ref)] and generated not in results


def test_surface_shelf_and_portable_template(qt_app, tmp_path):
    from asset_factory.ui.main_window import MainWindow

    window = MainWindow(restoring=True)
    window.template_directory = tmp_path
    window.reset_project(Graph())
    try:
        window.template_buttons["garmentRawNative"].click()
        assert window.graph.name == "garmentRawNative"
        assert window.inspector.node.kind == "image_input"
        example = Graph.load(Path(__file__).resolve().parents[1] / "examples/garmentRawNative.ozoo")
        def wiring(g):
            return {(g.nodes[e.source].name, e.output, g.nodes[e.target].name, e.input) for e in g.edges}
        assert wiring(window.graph) == wiring(example)
        assert {n.name: n.params for n in window.graph.nodes.values()} == {n.name: n.params for n in example.nodes.values()}
    finally:
        window.dirty = False
        window.close()


def test_partial_front_opening_keeps_the_lower_seam_and_reindexes_neighbors():
    from asset_factory.garment_pattern import open_front

    panels = {}
    for name, reverse in (("left_ftorso", False), ("right_ftorso", True)):
        panels[name] = {"vertices": [[0., 0.], [0., 30.], [10., 30.]],
                        "edges": [{"endpoints": [1, 0] if reverse else [0, 1]}, {"endpoints": [1, 2]}]}
    neck = [{"panel": "left_ftorso", "edge": 1}, {"panel": "neck", "edge": 0}]
    join = [{"panel": name, "edge": 0} for name in panels]
    pattern = {"panels": panels, "stitches": [neck, join]}
    open_front(pattern, 8)
    assert neck[0]["edge"] == 2
    for side in join:
        panel = panels[side["panel"]]
        assert panel["vertices"][-1] == pytest.approx([0., 22.])
        edges = panel["edges"]
        joined = edges[side["edge"]]
        assert 0 in joined["endpoints"] and 3 in joined["endpoints"]
        opening, = (e for e in edges if e.get("label") == "placket_opening")
        assert set(opening["endpoints"]) == {1, 3}


def test_multiview_evidence_preserves_original_and_generated_roles(tmp_path, monkeypatch):
    import json
    from asset_factory.garment_evidence import VIEWS, prepare_evidence

    cases = tmp_path / "cases"
    cases.mkdir()
    Image.new("RGB", (24, 24), "white").save(cases / "sample.jpg")
    (cases / "index.json").write_text(json.dumps([{
        "id": "sample", "source_sha256": "fixture", "features": [], "width_height": 1,
        "preview": "sample.jpg", "raw": "sample.obj",
    }]))
    monkeypatch.setattr("asset_factory.garment_evidence.CASES", cases)
    ref = tmp_path / "reference.png"
    Image.new("RGB", (48, 48), "blue").save(ref)
    side = tmp_path / "side.png"
    Image.new("RGB", (48, 48), "red").save(side)
    atlas = Image.new("RGB", (90, 60))
    colors = ["#ff0000", "#00ff00", "#0000ff", "#ffff00", "#ff00ff", "#00ffff"]
    for i, color in enumerate(colors):
        x, y = i % 3 * 30, i // 3 * 30
        atlas.paste(color, (x, y, x+30, y+30))
    atlas_path = tmp_path / "atlas.png"
    atlas.save(atlas_path)
    details = [dict(source=2, feature="袋盖", box=[.25, .25, .75, .75]) for _ in range(3)]
    inputs = {"image": [str(ref), str(side)], "images": [str(atlas_path)], "boolean": True, "document": "schema",
              "object": {"details": details, "case_ids": ["sample"]}}
    result = prepare_evidence(inputs, tmp_path)
    out = Path(result["asset_files"]["path"])
    manifest = json.loads((out / "manifest.json").read_text())
    assert [Path(p).name for p in result["images"]] == [r["file"] for r in manifest["image_order"]]
    assert manifest["image_order"][0]["role"] == "user_reference"
    assert manifest["image_order"][-1]["id"] == "sample"
    with Image.open(out / "crop_1.png") as crop:
        assert crop.size == (24, 24) and crop.getpixel((0, 0))[:3] == (255, 0, 0)
    for name, value in zip((*VIEWS, "detail_1", "detail_2", "detail_3"), colors, strict=True):
        with Image.open(out / f"generated_{name}.png") as tile:
            assert tile.size == (30, 30) and bytes(tile.getpixel((0, 0))).hex() == value[1:]
    inputs["boolean"] = False
    assert "text_generated_design" in prepare_evidence(inputs, tmp_path)["document"]
    details[0]["box"] = [-.2, 0, .9, .8]
    with pytest.raises(ValueError, match="裁切框"):
        prepare_evidence(inputs, tmp_path)


def test_cases_have_corresponding_preview_and_measured_raw():
    import json
    from asset_factory.garment_evidence import CASES

    if not (CASES / "index.json").is_file():
        pytest.skip("requires the local case library")
    cases = json.loads((CASES / "index.json").read_text())
    assert len({c["id"] for c in cases}) >= 17
    for c in cases:
        assert c["raw"].lower().endswith(".obj") and c["faces"] > 0
        assert (CASES / (c["id"] + ".jpg")).is_file()
        assert c["width_height"] == pytest.approx(c["span_xyz"][0] / c["span_xyz"][1], abs=.00051)


def test_off_center_light_gutter_is_used_for_separate_views():
    from asset_factory.garment_evidence import atlas_grid

    sheet = Image.new("RGB", (600, 400), "#aaaaaa")
    sheet.paste("white", (0, 217, 600, 220))
    sheet.paste("white", (192, 0, 195, 400))
    cols, rows = atlas_grid(sheet)
    assert 192 <= cols[1] <= 195 and cols[2] == 400
    assert 217 <= rows[1] <= 220


def test_generated_part_materials_distinguish_pocket_from_flap():
    from asset_factory.garment_export import material_role

    assert [material_role(name) for name in ["right_ftorso", "sl_left_cuff_b", "left_collar_front",
            "wb_back", "thigh_side_pocket_wearer_left", "thigh_side_pocket_wearer_left_flap",
            "button_1", "placket"]] == ["fabric", "cuff", "collar", "waistband", "pocket", "flap", "button", "placket"]


def test_wrinkle_guides_select_one_visible_side_and_preserve_the_seam():
    import numpy as np
    import trimesh
    from asset_factory.garment_wrinkles import deform, read_guides

    # Two separate cloth sheets, one centimetre apart, opposite winding.
    x, y = np.meshgrid(np.linspace(-8, 8, 33), np.linspace(-8, 8, 33))
    sheet = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    ids = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (v.ravel() for v in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]))
    front = np.vstack((np.stack((a, b, d), axis=1), np.stack((a, d, c), axis=1)))
    points = np.vstack((sheet, sheet - [0, 0, 1]))
    faces = np.vstack((front, front[:, ::-1]+len(sheet)))
    surface = trimesh.Trimesh(points, faces, process=False)
    groups = ["left_ftorso"]*len(front) + ["left_btorso"]*len(front)
    guides = read_guides({"guides": [{"view": "front", "line": [[.15,.4],[.5,.5],[.85,.4]],
                                      "kind": "ridge", "width_cm": .8, "height_cm": .5}]})
    posed, audit = deform(surface, groups, guides, 1.)
    assert audit["self_intersecting_faces_after"] == 0
    assert audit["vertices_moved_over_0_1mm"] > 20
    assert posed[ids[16,16], 2] == pytest.approx(.5, abs=.02)
    assert np.array_equal(posed[len(sheet):], points[len(sheet):])
    assert np.array_equal(posed[ids[0]], points[ids[0]])
    assert np.array_equal(deform(surface, groups, guides, 0.)[0], points)
    assert np.array_equal(deform(surface, groups, [], 1.)[0], points)


def test_pattern_garment_has_one_planner_with_tripo_as_the_detail_provider():
    g=garment_raw_template()
    kinds=[n.kind for n in g.nodes.values()]
    assert kinds.count("ai_recognize")==1
    forbidden={"garment_wrinkles","garment_native_folds","garment_native_publish","garment_native_register"}
    assert not forbidden.intersection(kinds)
    tripo,= (n for n in g.nodes.values() if n.kind=="tripo")
    assert tripo.params["options"]["image-to-model"]["generate_parts"]
    edges={(g.nodes[e.source].kind,e.output,g.nodes[e.target].kind,e.input) for e in g.edges}
    assert ("ai_recognize","plan","garment_pattern","object") in edges
    assert ("ai_recognize","detail","garment_panel_jobs","object") in edges
    assert ("garment_panel_catalog","report","garment_panel_jobs","report") in edges
    assert ("garment_panel_assemble","model","garment_benchmark","model") in edges
    assert next(n for n in g.nodes.values() if n.kind=="garment_panel_assemble").params["preserve_pattern"]
    assert ("tripo","model","garment_panel_result","model") in edges
    assert ("garment_benchmark","exec","garment_pattern_apose","exec") in edges
    assert ("garment_pattern_apose","model","garment_clearance","model") in edges
    assert next(n for n in g.nodes.values() if n.kind=="garment_drape").params["fit_reference"]
    assert ("garment_clearance","model","mesh_preview","model") in edges


def test_waist_fold_continues_through_joined_bodice_center():
    import numpy as np
    import trimesh
    from asset_factory.garment_wrinkles import seam_weights

    x, y = np.meshgrid(np.arange(-5, 6), np.arange(-5, 6))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    ids = np.arange(x.size).reshape(x.shape)
    a, b, c, d = (v.ravel() for v in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]))
    faces = np.vstack((np.stack((a, b, d), axis=1), np.stack((a, d, c), axis=1)))
    surface = trimesh.Trimesh(points, faces, process=False)
    side = points[faces, 0].mean(1) < 0
    labels = np.where(side, "right_ftorso", "left_ftorso")
    weights = seam_weights(surface, labels, np.empty(0, dtype=int))
    assert weights[ids[5, 5]] == 1 and weights[ids[0, 5]] == 0


def test_opening_subdivision_uses_only_edges_on_the_rim():
    import numpy as np
    from asset_factory.garment_export import subdivide_cloth

    points = np.array([[0., 0., 0.], [2., 0., 0.], [2., 2., 0.], [0., 2., 0.]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    shift = np.array([3., 145., 5.])
    refined, children = subdivide_cloth(points, faces)
    moved, other = subdivide_cloth(points + shift, faces)
    assert np.allclose(refined[:4], [[.25, .25, 0], [1.75, .25, 0], [1.75, 1.75, 0], [.25, 1.75, 0]])
    assert np.allclose(moved, refined + shift)
    assert np.array_equal(children, other)
