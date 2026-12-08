from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from asset_factory.garment_native import jobs, publish, read_glb, reference


def test_independent_tripo_jobs_keep_cloud_triangles_uv_and_placement(tmp_path):
    photo = tmp_path / "source.png"
    Image.new("RGB", (64, 64), "white").save(photo)
    entries = [
        dict(
            id=key,
            source=1,
            outline=outline,
            height_ratio=0.5,
            center=[x, 0, 0],
            yaw_deg=0,
        )
        for key, x, outline in [
            ("left", -0.25, [[0, 0], [0.4, 0], [0.4, 1], [0, 1]]),
            ("right", 0.25, [[0.6, 0], [1, 0], [1, 1], [0.6, 1]]),
        ]
    ]
    plan = dict(
        mode="separate_parts",
        height_cm=100,
        reason="visible separate pieces",
        jobs=entries,
        infer_views=False,
        extra_views=[],
    )
    prepared = jobs({"images": [str(photo)], "object": plan}, tmp_path)
    items = []
    for entry in entries:
        key = entry["id"]
        folder = Path(prepared["asset_source"]["file_path"]) / key
        assert len(reference({"file_path": folder})["images"]) == 1
        native = trimesh.creation.box(extents=(1.0, 2.0, 1.0))
        native.visual = trimesh.visual.TextureVisuals(
            uv=np.zeros((len(native.vertices), 2))
        )
        source = tmp_path / (key + ".glb")
        native.export(source)
        items.append(
            {
                "element": str(folder),
                "state": "done",
                "nodes": {
                    "test": {
                        "kind": "tripo",
                        "result": {"model": {"task_id": key, "path": str(source)}},
                    }
                },
            }
        )
    result = publish({"object": plan, "work_items": list(reversed(items))}, tmp_path)
    doc, buf = read_glb(result["model"]["path"])
    report = result["report"]
    assert doc["materials"] == [{"name": "MaterialNone01"}, {"name": "MaterialNone02"}]
    assert [p["material"] for p in report["parts"]] == [
        m["name"] for m in doc["materials"]
    ]
    assert all(p["uv"] for p in report["parts"])
    assert report["triangles"] == 24
    for s in report["sources"]:
        _, source = read_glb(tmp_path / (s["id"] + ".glb"))
        assert buf[s["buffer_offset"] : s["buffer_offset"] + len(source)] == source
    scene = trimesh.load_scene(result["model"]["path"], process=False)
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        centers = trimesh.transform_points(
            scene.geometry[key].vertices, transform
        ).mean(0)
        assert np.isclose(centers[0], -0.25 if node.startswith("left/") else 0.25)


def test_real_back_view_uses_designated_source(tmp_path):
    images = []
    for i, color in enumerate(("green", "blue")):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (32, 32), color).save(path)
        images.append(str(path))
    task = {
        "id": "garment",
        "source": 1,
        "center": [0, 0, 0],
        "height_ratio": 1,
        "yaw_deg": 0,
    }
    plan = {
        "mode": "native_parts",
        "jobs": [task],
        "extra_views": [{"source": 2, "view": "back"}],
        "infer_views": False,
        "height_cm": 75,
    }
    jobs({"object": plan, "images": images}, tmp_path)
    value = reference({"file_path": tmp_path / "pieces/garment"})
    assert value["object"] == {"views": ["front", "back"], "infer": False}
    assert Image.open(value["images"][1]).getpixel((3, 3)) == (0, 0, 255, 255)


def test_sleeve_rotation_matches_angle_and_preserves_length():
    from asset_factory.garment_placement import place

    m = trimesh.creation.cylinder(radius=0.10, height=1.0)
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    plan = {
        "height_cm": 100,
        "mode": "separate_parts",
        "photo_frames": {
            "left": {"source": 1, "box": [0, 10, 20, 90], "top_x": 12},
            "body": {"source": 1, "box": [20, 0, 80, 100], "top_x": 50},
        },
    }
    job = dict(
        id="left",
        role="sleeve",
        region="sleeve_left",
        a_pose_angle_deg=35,
        yaw_deg=0,
        center=[0, 0, 0],
    )
    transform, info = place(m.scene(), plan, job, {})
    assert np.isclose(info["measured_angle_deg"], 35)
    assert info["cuff_m"][0] < info["shoulder_m"][0]
    assert np.allclose(np.linalg.svd(transform[:3, :3])[1], 0.8)


def test_native_fold_pass_preserves_uv_faces_and_blank_slot(tmp_path):
    from asset_factory.garment_native_folds import accessor, finish

    raw = trimesh.creation.icosphere(subdivisions=4)
    raw.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(raw.vertices), 2)))
    glb = tmp_path / "raw.glb"
    raw.export(glb)
    source = tmp_path / "input" / "body"
    source.mkdir(parents=True)
    job = {
        "id": "body",
        "center": [0, 0, 0],
        "yaw_deg": 0,
        "height_ratio": 1,
        "fold_guides": [
            {
                "view": "front",
                "kind": "ridge",
                "line": [[0.30, 0.48], [0.70, 0.53]],
                "width_cm": 2.0,
                "height_cm": 0.24,
            }
        ],
    }
    work = [
        {
            "element": str(source),
            "state": "done",
            "nodes": {
                "tripo": {
                    "kind": "tripo",
                    "result": {"model": {"path": str(glb), "task_id": "fixture"}},
                }
            },
        }
    ]
    original = publish(
        {
            "object": {"height_cm": 65, "mode": "native_parts", "jobs": [job]},
            "work_items": work,
        },
        tmp_path,
    )
    folder = tmp_path / "detail"
    folder.mkdir()
    detailed = finish(original, folder)
    assert detailed["report"]["folds"]["body"]["vertices_over_0_1mm"] > 0
    first, b1 = read_glb(original["model"]["path"])
    second, b2 = read_glb(detailed["model"]["path"])
    assert first["materials"] == second["materials"] == [{"name": "MaterialNone01"}]
    p, q = [d["meshes"][0]["primitives"][0] for d in (first, second)]
    assert p["attributes"]["TEXCOORD_0"] == q["attributes"]["TEXCOORD_0"]
    assert b2[: len(b1)] == b1
    assert np.array_equal(
        accessor(first, b1, p["indices"]), accessor(second, b2, q["indices"])
    )
    assert p["attributes"]["POSITION"] != q["attributes"]["POSITION"]


def test_single_sleeve_keeps_one_volumetric_duplicate_and_protects_flat_panels(
    tmp_path,
):
    from asset_factory.garment_placement import isolate_single_sleeve

    for label, thickness in (("tube", 0.16), ("sheet", 0.008)):
        scene = trimesh.Scene()
        for direction in (-1, 1):
            mesh = trimesh.creation.box(extents=[thickness, 1, 0.2])
            for _ in range(3):
                mesh = mesh.subdivide()
            mesh.apply_translation([direction * 0.15, 0, 0])
            scene.add_geometry(
                mesh, node_name=str(direction), geom_name=f"native_{direction}"
            )
        path = tmp_path / (label + ".glb")
        scene.export(path)
        doc, binary = read_glb(path)
        removed = isolate_single_sleeve(doc, binary)
        if label == "tube":
            assert removed["omitted_provider_meshes"] == ["native_-1"]
            assert len(doc["meshes"]) == 1
        else:
            assert removed is None
            assert len(doc["meshes"]) == 2


def test_whole_garment_template_has_one_photo_task_and_native_delivery(qt_app, tmp_path):
    from asset_factory.garment_pipeline import garment_native_template
    from asset_factory.graph import Graph
    from asset_factory.ui.main_window import MainWindow

    template = garment_native_template()
    saved = Graph.load(Path(__file__).resolve().parents[1] / "examples/garmentRawNative.ozoo")
    window = MainWindow(restoring=True)
    window.template_directory = tmp_path
    window.reset_project(Graph())
    try:
        window.template_buttons["garmentRawNative"].click()
        for g in (saved, template, window.graph):
            nodes = {n.kind: n for n in g.nodes.values()}
            assert g.name == "garmentRawNative"
            assert sum(n.kind == "ai_recognize" for n in g.nodes.values()) == 1
            assert sum(n.kind == "tripo" for n in g.nodes.values()) == 1
            assert nodes["garment_native_jobs"].params["whole_from_pattern"]
            assert nodes["garment_pattern"].params["sewing_reference"]
            assert not {"garment_panel_assemble", "garment_drape", "garment_flounce"} & nodes.keys()
            wiring = {(g.nodes[e.source].kind, e.output, g.nodes[e.target].kind, e.input) for e in g.edges}
            assert ("tripo", "model", "garment_panel_result", "model") in wiring
            assert ("foreach", "work_items", "garment_native_register", "work_items") in wiring
            assert ("garment_native_register", "model", "garment_benchmark", "model") in wiring
            assert ("garment_benchmark", "exec", "garment_clearance", "exec") in wiring
    finally:
        window.dirty = False
        window.close()


def test_whole_garment_uses_full_photo_with_identified_extra_views(tmp_path):
    import json

    photos = []
    for i, color in enumerate(("red", "green", "blue")):
        path = tmp_path / f"photo{i}.png"
        Image.new("RGB", (40, 80), color).save(path)
        photos.append(str(path))
    args = {"pattern_plan": {"body_length_cm": 75}, "images": photos,
            "object": {"source_views": ["back", "front", "unknown"]}}
    result = jobs(args, tmp_path, whole_from_pattern=True)
    assert len(result["object"]["jobs"]) == 1 and result["object"]["mode"] == "native_parts"
    prepared = reference({"file_path": Path(result["asset_source"]["file_path"]) / "garment"})
    assert prepared["object"] == {"views": ["front", "back"], "infer": False}
    assert [Image.open(p).getpixel((0, 0))[:3] for p in prepared["images"]] == [(0, 128, 0), (255, 0, 0)]


def test_native_pose_preserves_face_indices_uv_and_slots_on_a_moved_part(tmp_path):
    import json
    from asset_factory.garment_native_pose import pose
    from asset_factory.garment_native_folds import accessor

    # Encode a suspended trim close enough to its host to exercise actual displacement.
    host = trimesh.creation.box(extents=(1, 1, .12))
    pendant = trimesh.creation.box(extents=(.10, .70, .02))
    pendant.apply_translation((0, 0, .073))
    blank = trimesh.Scene()
    for label, mesh in (("body", host), ("pendant", pendant)):
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(mesh.vertices), 2)))
        blank.add_geometry(mesh, geom_name=label, node_name=label)
    raw = tmp_path / "source.glb"
    blank.export(raw)
    source = tmp_path / "inputs" / "garment"
    source.mkdir(parents=True)
    sewing = tmp_path / "sewn"
    sewing.mkdir()
    (sewing / "plan.json").write_text(json.dumps({"parameters": {"meta.upper": None}}))

    job = {"id": "garment", "source": 1, "height_ratio": 1, "center": [0, 0, 0], "yaw_deg": 0}
    prepared = publish({
        "object": {"jobs": [job], "height_cm": 100, "mode": "native_parts"},
        "work_items": [{"element": str(source), "state": "done", "nodes": {
            "provider": {"kind": "tripo", "result": {"model": {"path": str(raw), "task_id": "fixture"}}}}}],
        "asset_files": {"path": str(sewing), "primary_file": "plan.json"}
    }, tmp_path / "registered", rest_pose=True)
    dest = tmp_path / "pose"
    dest.mkdir()
    result = pose(prepared, {"parts": "仅吊坠", "gap_percent": 5., "pendant_group": ""}, dest)
    assert result["report"]["pose_moved_vertices"] > 0
    ref, original = read_glb(prepared["model"]["path"])
    posed, buf = read_glb(result["model"]["path"])
    assert ref["materials"] == posed["materials"] and original == buf[:len(original)]
    for old, new in zip(ref["meshes"], posed["meshes"], strict=True):
        for a, b in zip(old["primitives"], new["primitives"], strict=True):
            assert a["material"] == b["material"] and a["indices"] == b["indices"]
            np.testing.assert_array_equal(accessor(ref, original, a["attributes"]["TEXCOORD_0"]),
                                          accessor(posed, buf, b["attributes"]["TEXCOORD_0"]))
