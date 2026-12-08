from pathlib import Path

import pytest

from asset_factory.engine import Executor, validate
from asset_factory.graph import Graph
from asset_factory.providers import APIConfig
from asset_factory.tripo import build_request


def test_tripo_chains_multiview_and_native_export(tmp_path, monkeypatch):
    graph = Graph()
    views = graph.add("tripo", operation="image-to-multiview", source="file_reference")
    model = graph.add("tripo", operation="multiview-to-model",
                      options={"multiview-to-model": {"model": "P2-20260801", "texture": False, "pbr": False}})
    export = graph.add("tripo", operation="convert", options={"convert": {"format": "FBX", "quad": True}})
    graph.connect(views.id, "task_id", model.id, "task_id")
    graph.connect(model.id, "model", export.id, "model")
    graph = Graph.from_dict(graph.to_dict())

    config = APIConfig(keys={"Tripo": "test"})
    executor = Executor(graph, config, tmp_path, demo=False)
    requests = []

    def request(provider, method, route, **kwargs):
        assert provider == "Tripo"
        if method == "POST":
            requests.append((route, kwargs["json"]))
            return {"data": {"task_id": route.rsplit("/", 1)[-1]}}
        operation = route.rsplit("/", 1)[-1]
        output = {
            "image-to-multiview": {"generate_multiview_image": {
                "left_view_url": "https://example.org/left.webp", "front_view_url": "https://example.org/front.png"
            }},
            "multiview-to-model": {"model_url": "https://example.org/mesh.glb"},
            "convert": {"model_url": "https://example.org/mesh.fbx?signature=example"},
        }[operation]
        return {"data": {"status": "success", "output": output, "credits_consumed": "10.25"}}

    def download(url, path):
        path.write_text(url)
        return str(path)

    monkeypatch.setattr(executor.providers, "request", request)
    monkeypatch.setattr(executor.providers, "download", download)
    results, _ = executor.run([export.id])
    assert requests == [
        ("/generation/image-to-multiview", {"input": "file_reference"}),
        ("/generation/multiview-to-model",
         {"inputs": [{"task_id": "image-to-multiview"}], "model": "P2-20260801", "texture": False, "pbr": False}),
        ("/models/convert", {"input": "multiview-to-model", "format": "FBX", "quad": True}),
    ]
    assert [Path(path).name for path in results[views.id]["images"]] == ["front_view.png", "left_view.webp"]
    assert Path(results[export.id]["file_path"]).suffix == ".fbx"
    assert results[export.id]["model"]["task_id"] == "convert"
    assert results[export.id]["billing"]["amount"] == .1025

    requests.clear()
    Executor(graph, config, tmp_path, demo=False).run([export.id])
    assert requests == []


def test_texture_maps_prompt_and_views_to_exclusive_native_modes():
    graph = Graph()
    node = graph.add("tripo", operation="texture")
    inputs = {"model": {"provider": "Tripo", "task_id": "model-id"}, "images": ["front.png", "left.png"]}
    _, _, body = build_request(node.params, inputs)
    assert body == {"input": "model-id", "texture_prompt": {
        "images": [{"front": Path("front.png")}, {"left": Path("left.png")}],
    }}
    _, _, body = build_request(node.params, {**inputs, "text": "Painted metal"})
    assert body["texture_prompt"] == {"text": "Painted metal", "style_image": Path("front.png")}


def test_tripo_preflight_requires_live_mode_and_valid_input():
    graph = Graph()
    node = graph.add("tripo", operation="retarget")
    order = graph.order([node.id])
    config = APIConfig(keys={"Tripo": "test"})
    with pytest.raises(ValueError, match="API 实时"):
        validate(graph, order, config, True)
    with pytest.raises(ValueError, match="任务 ID"):
        validate(graph, order, config, False)
    node.params.update(source="rig-task", options={"retarget": {"animations": ["preset:walk"] * 6}})
    with pytest.raises(ValueError, match="1–5"):
        validate(graph, order, config, False)


def test_p2_limits_and_incompatible_fields():
    from asset_factory.tripo import P2_MULTIVIEW_OPTIONS
    for change in ({"generate_parts": True}, {"smart_low_poly": True}, {"geometry_quality": "standard"},
                   {"face_limit": 150000}):
        params = {"operation": "multiview-to-model",
                  "options": {"multiview-to-model": {**P2_MULTIVIEW_OPTIONS, **change}}}
        with pytest.raises(ValueError, match="P2"):
            build_request(params, {"task_id": "four-views"})
