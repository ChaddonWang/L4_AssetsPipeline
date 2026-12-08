import json
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from asset_factory.cloth_mesh import Face, Mesh, read_mesh, write_mesh
from asset_factory.foreach import asset_items
from asset_factory.garment_panels import assemble, collect, prepare


@pytest.mark.parametrize("preserve_pattern", [False, True])
def test_two_tripo_surfaces_join_with_independent_materials_and_shared_seam(
    tmp_path, preserve_pattern
):
    root = tmp_path / "garment"
    raw = root / "3d_raw"
    raw.mkdir(parents=True)
    (root / "Previews").mkdir()
    (root / "pattern").mkdir()
    x, y = np.meshgrid(np.arange(9.0), np.arange(7.0))
    points = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
    faces = []
    for j in range(6):
        for i in range(8):
            a = j * 9 + i
            for tri in ((a, a + 1, a + 9), (a + 1, a + 10, a + 9)):
                faces.append(
                    Face(
                        tri,
                        tri,
                        (0, 0, 0),
                        ("garment", "left" if i < 4 else "right", "fabric", "1"),
                    )
                )
    original = Mesh(
        points, faces, (points[:, :2] / 8).tolist(), [[0, 0, 1]], ("cloth.mtl",)
    )
    obj = raw / "shirt.obj"
    write_mesh(obj, original)
    (raw / "cloth.mtl").write_text("newmtl fabric\nKd 0.5 0.4 0.3\n")
    photo = root / "Previews/shirt.png"
    im = Image.new("RGBA", (100, 100), "#e76361")
    im.paste("#7788dd", (50, 0, 100, 100))
    im.save(photo)
    inputs = {
        "model": {"path": str(obj), "asset_id": "shirt"},
        "asset_files": {"path": str(root), "primary_file": "3d_raw/shirt.obj"},
        "images": [str(photo)],
        "report": {},
    }
    pieces = [
        {"panel": n, "source": 1, "view": "front", "box": b}
        for n, b in (("left", [0, 0, 0.5, 1]), ("right", [0.5, 0, 1, 1]))
    ]
    prepared = prepare(
        {
            **inputs,
            "object": {
                "mode": "panels",
                "pieces": pieces,
                "reason": "two fabric surfaces",
            },
        },
        tmp_path,
    )
    jobs = asset_items(prepared["asset_source"])
    assert len(jobs) == 2
    assert (Path(jobs[0]) / "reference.png").read_bytes() != (
        Path(jobs[1]) / "reference.png"
    ).read_bytes()
    work = []
    for i, job in enumerate(jobs):
        source = tmp_path / f"cloud{i}.glb"
        cloth = trimesh.creation.icosphere(subdivisions=2)
        cloth.apply_scale([0.1 + i * 0.1, 1, 0.8])
        cloth.export(source)
        work.append(
            {
                "state": "done",
                "element": job,
                "nodes": {
                    "cloud": {
                        "kind": "tripo",
                        "result": {"model": {"path": str(source), "task_id": str(i)}},
                    }
                },
            }
        )
    output = tmp_path / "assembly"
    output.mkdir()
    result = assemble(
        {**inputs, "object": prepared["object"], "work_items": list(reversed(work))},
        output,
        preserve_pattern=preserve_pattern,
    )
    model = read_mesh(result["model"]["path"])
    if preserve_pattern:
        assert len(model.points) == len(points)
        assert [(f.points, f.uv) for f in model.faces] == [
            (f.points, f.uv) for f in original.faces
        ]
        assert (raw / "shirt_panels.mtl").exists() is False
        library = Path(result["model"]["path"]).parent / model.libraries[0]
        assert library.read_text().split() == [
            "newmtl",
            "MaterialNone01",
            "newmtl",
            "MaterialNone02",
        ]
    else:
        assert len(model.points) > len(points)
    np.testing.assert_array_equal(
        model.points[np.flatnonzero(points[:, 0] == 4)], points[points[:, 0] == 4]
    )
    np.testing.assert_array_equal(model.uv[: len(original.uv)], original.uv)
    bundle = Path(result["asset_files"]["path"])
    report = json.loads((bundle / "pattern/tripo/panels.json").read_text())
    assert (
        report["intersecting_faces_after"] == report["intersecting_faces_before"] == 0
    )
    mats = {p["slot"] for p in report["panels"].values()}
    assert len(mats) == 2 and {f.labels[2] for f in model.faces} == mats
    for panel, group in report["panels"].items():
        assert group["moved_vertices"] > 0
        job = report["jobs"][group["source_job"]]
        assert job["panel"] == panel and (bundle / job["source_model"]).is_file()
        for first, last in group["face_ranges_zero_based"]:
            assert all(f.labels[1] == panel for f in model.faces[first : last + 1])
    for partial in (
        work[:1],
        [work[0], work[0]],
        [{**work[0], "state": "error"}, work[1]],
    ):
        with pytest.raises(ValueError):
            collect(prepared["object"], partial)


def test_occluded_panels_never_enter_the_paid_loop(tmp_path):
    mesh = Mesh(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 1.0]]),
        [],
        [],
        [],
    )
    for label, points in (("visible", (0, 1, 2)), ("hidden", (0, 1, 3))):
        mesh.faces.append(
            Face(points, (None,) * 3, (None,) * 3, ("test", label, "", "off"))
        )
    obj = tmp_path / "base.obj"
    write_mesh(obj, mesh)
    photo = tmp_path / "design.png"
    Image.new("RGB", (24, 24), "#c5c8cc").save(photo)
    pieces = [
        {"panel": label, "source": 1, "box": [0.0, 0.0, 1.0, 1.0], "detail": 0}
        for label in ("hidden", "visible")
    ]
    result = prepare(
        {
            "model": {"path": str(obj)},
            "images": [str(photo)],
            "report": {
                "panel_candidates": {
                    "hidden": {"front": 1, "back": 300},
                    "visible": {"front": 200, "back": 0},
                }
            },
            "object": {
                "mode": "panels",
                "source_views": ["front"],
                "pieces": pieces,
                "reason": "select visible parts",
            },
        },
        tmp_path,
    )
    assert [job["panel"] for job in result["object"]["jobs"]] == ["visible"]
    assert [job["panel"] for job in result["object"]["omitted"]] == ["hidden"]
    assert len(asset_items(result["asset_source"])) == 1


def test_pattern_loop_requires_the_matching_tripo_geometry_handoff():
    manifest = {"jobs": [{"id": "piece_0000"}], "requires_geometry_handoff": True}
    native = {"path": "tripo.glb", "task_id": "task-from-tripo"}
    item = {
        "element": "/test/piece_0000",
        "state": "done",
        "nodes": {"tripo": {"kind": "tripo", "result": {"model": native}}},
    }
    with pytest.raises(ValueError, match="缺少循环内"):
        collect(manifest, [item])
    handed_off = {**native, "tripo_geometry_receipt": {"task_id": native["task_id"]}}
    item["nodes"]["panel_result"] = {
        "kind": "garment_panel_result",
        "result": {"model": handed_off},
    }
    assert collect(manifest, [item]) == {"piece_0000": handed_off}
    handed_off["path"] = "another-panel.glb"
    with pytest.raises(ValueError, match="源网格不一致"):
        collect(manifest, [item])
