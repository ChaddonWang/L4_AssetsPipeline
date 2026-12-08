import base64
import io
from pathlib import Path
import threading

from PIL import Image
import pytest

from asset_factory.graph import Node
from asset_factory.providers import Providers, APIConfig


class Response:
    ok = True
    status_code = 200

    def __init__(self, data):
        self.data = data

    def json(self):
        return self.data


@pytest.fixture
def provider():
    return Providers(APIConfig(keys={k: "test-token" for k in ("OpenAI", "Claude", "Tripo", "Meshy")}), threading.Event())


@pytest.fixture
def image_path(tmp_path):
    path = tmp_path / "reference.bmp"
    Image.new("RGB", (32, 32), "red").save(path)
    return str(path)


def test_openai_images_switches_between_generate_and_edit(provider, image_path, tmp_path, monkeypatch):
    calls = []
    data = io.BytesIO()
    Image.new("RGB", (32, 32)).save(data, "PNG")
    payload = {"data": [{"b64_json": base64.b64encode(data.getvalue()).decode()}]}

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        return Response(payload)

    monkeypatch.setattr("asset_factory.providers.requests.request", request)
    params = Node("image_generate").params
    paths = provider.images(params, "soft cloth", [image_path], tmp_path)
    assert Path(paths[0]).is_file()
    assert calls[-1][1].endswith("/v1/images/edits")
    assert calls[-1][2]["files"][0][0] == "image[]"
    assert calls[-1][2]["data"]["prompt"] == "soft cloth"
    params["mode"] = "text"
    provider.images(params, "soft cloth", [image_path], tmp_path)
    assert calls[-1][1].endswith("/v1/images/generations")
    assert "files" not in calls[-1][2]


def test_claude_vision_produces_text_not_fake_images(provider, image_path, monkeypatch):
    calls = []

    def request(method, url, **kwargs):
        calls.append(kwargs)
        return Response({"content": [{"type": "text", "text": "woven linen cloth"}]})

    monkeypatch.setattr("asset_factory.providers.requests.request", request)
    output = provider.prompt(Node("prompt_ai").params, "describe this", [image_path])
    assert output == "woven linen cloth"
    assert calls[0]["json"]["messages"][0]["content"][0]["type"] == "image"
    assert "x-api-key" in calls[0]["headers"]
    assert "Authorization" not in calls[0]["headers"]


def test_deepseek_image_input_uses_flash_and_rejects_official_pro(provider, image_path, monkeypatch):
    from asset_factory.api_profiles import resolve_profile

    def request(name, method, path, *, json):
        assert (name, method, path) == ("DeepSeek", "POST", "/chat/completions")
        assert json["model"] == "deepseek-flash"
        assert json["messages"][0]["content"][0]["type"] == "image_url"
        return {"choices": [{"message": {"content": "linen"}}]}

    monkeypatch.setattr(provider, "request", request)
    medium = resolve_profile("prompt_ai", {"api_profile": "deepseek_medium", "instruction": "Describe"}, provider.config)
    high = resolve_profile("prompt_ai", {"api_profile": "deepseek_high", "instruction": "Describe"}, provider.config)
    assert provider.prompt(medium, "fabric", [image_path]) == "linen"
    with pytest.raises(ValueError, match="V4 Pro 仅支持文本输入"):
        provider.prompt(high, "fabric", [image_path])


def test_generic_tripo_node_migrates_to_v3_multiview(provider, image_path, tmp_path, monkeypatch):
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        if url.endswith("/files"):
            return Response({"code": 0, "data": {"file_token": "file_reference"}})
        if method == "POST":
            return Response({"code": 0, "data": {"task_id": "task-1"}})
        assert url.endswith("/v3/tasks/task-1")
        return Response({"code": 0, "data": {"status": "success", "output": {"model_url": "https://example.org/model.glb"}}})

    monkeypatch.setattr("asset_factory.providers.requests.request", request)
    monkeypatch.setattr(provider, "download", lambda url, path: str(path))
    params = Node("model_generate", params={"mode": "multi", "model": "v2.0-20240919", "texture": False}).params
    result = provider.model(params, "linen", [image_path, image_path], tmp_path)
    payload = next(k["json"] for method, url, k in calls if url.endswith("/generation/multiview-to-model"))
    assert payload["inputs"] == [{"front": "file_reference"}, {"left": "file_reference"}]
    assert payload["model"] == "v2.5-20250123"
    assert payload["texture"] is payload["pbr"] is False
    assert result["task_id"] == "task-1"


def test_meshy_text_runs_preview_then_refine(provider, tmp_path, monkeypatch):
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        if method == "POST":
            return Response({"result": "preview-1" if kwargs["json"]["mode"] == "preview" else "refine-2"})
        return Response({"status": "SUCCEEDED", "model_urls": {"glb": "https://example.org/model.glb"}})

    monkeypatch.setattr("asset_factory.providers.requests.request", request)
    monkeypatch.setattr(provider, "download", lambda url, path: str(path))
    params = Node("model_generate", params={"provider": "Meshy", "model": "meshy-7.1", "mode": "text"}).params
    result = provider.model(params, "a linen cloth", [], tmp_path)
    posts = [c[2]["json"] for c in calls if c[0] == "POST"]
    assert [p["mode"] for p in posts] == ["preview", "refine"]
    assert posts[1]["preview_task_id"] == "preview-1"
    assert result["task_id"] == "refine-2"


def test_meshy_image_uses_texture_prompt_and_compatible_pbr_model(provider, image_path, tmp_path, monkeypatch):
    calls = []

    def request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        if method == "POST":
            return Response({"result": "image-task"})
        return Response({"status": "SUCCEEDED", "model_urls": {"glb": "https://example.org/a.glb"}})

    monkeypatch.setattr("asset_factory.providers.requests.request", request)
    monkeypatch.setattr(provider, "download", lambda url, path: str(path))
    params = Node("model_generate", params={"provider": "Meshy", "model": "meshy-7.1"}).params
    provider.model(params, "natural linen", [image_path], tmp_path)
    payload = calls[0][2]["json"]
    assert payload["image_url"].startswith("data:image/png;base64,")
    assert payload["texture_prompt"] == "natural linen"
    assert payload["texture_model"] == "meshy-7"
    assert payload["enable_pbr"] is True


def test_failed_remote_task_does_not_poll_forever(provider, monkeypatch):
    monkeypatch.setattr(provider, "request", lambda *a, **k: {"status": "FAILED", "task_error": {"message": "unsupported object"}})
    with pytest.raises(ValueError, match="FAILED"):
        provider.wait_task("Meshy", "/v1/image-to-3d", "failed-task")


def test_api_keys_redacted_from_errors(provider):
    assert provider.config.redact("token=test-token") == "token=[REDACTED]"


def test_text_to_image_runs_sol_high_then_draws_and_caches(tmp_path, monkeypatch):
    from asset_factory.engine import Executor
    from asset_factory.graph import Graph

    graph = Graph()
    text = graph.add("text_input", text="红色亚麻桌布")
    image = graph.add("text_to_image", prompt="自然光", size="1536x1024", quality="high", count=2)
    graph.connect(text.id, "text", image.id, "text")
    graph = Graph.from_dict(graph.to_dict())
    config = APIConfig(keys={"OpenAI": "test"})
    executor = Executor(graph, config, tmp_path, demo=False)
    data = io.BytesIO()
    Image.new("RGB", (32, 32)).save(data, "PNG")
    drawing = {"b64_json": base64.b64encode(data.getvalue()).decode()}
    calls = []

    def request(provider, method, path, *, json):
        assert (provider, method) == ("OpenAI", "POST")
        calls.append((path, json))
        if path == "/responses":
            return {"output": [{"content": [{"type": "output_text", "text": "自然光照下的红色亚麻桌布"}]}],
                    "cost_usd": 0.01}
        return {"data": [drawing, drawing], "cost_usd": 0.04}

    monkeypatch.setattr(executor.providers, "request", request)
    results, _ = executor.run([image.id])
    assert [path for path, _ in calls] == ["/responses", "/images/generations"]
    prompt = calls[0][1]
    assert prompt["model"] == "gpt-6.2-sol" and prompt["reasoning"] == {"effort": "high"}
    assert prompt["input"][0]["content"][0]["text"].endswith("红色亚麻桌布\n自然光")
    assert calls[1][1] == {
        "model": "gpt-image-1.5", "prompt": "自然光照下的红色亚麻桌布",
        "n": 2, "size": "1536x1024", "quality": "high",
    }
    result = results[image.id]
    assert result["prompt"] == "自然光照下的红色亚麻桌布"
    assert len(result["images"]) == 2 and all(Path(path).is_file() for path in result["images"])
    assert result["billing"]["amount"] == 0.05

    second = Executor(graph, config, tmp_path, demo=False)
    monkeypatch.setattr(second.providers, "request", lambda *a, **k: pytest.fail("缓存命中时发送了 API 请求"))
    reused, _ = second.run([image.id])
    assert reused[image.id]["billing"]["amount"] == 0
    assert all(Path(path).is_file() for path in reused[image.id]["images"])


def test_text_to_image_blocks_limited_budget_before_spending_on_prompt(tmp_path, monkeypatch):
    from asset_factory.engine import Executor
    from asset_factory.graph import Graph

    graph = Graph()
    graph.budget_usd = 1.0
    node = graph.add("text_to_image", prompt="亚麻桌布", image_model="unpriced-model")
    executor = Executor(graph, APIConfig(keys={"OpenAI": "test"}), tmp_path, demo=False)
    monkeypatch.setattr(executor.providers, "request", lambda *a, **k: pytest.fail("预算拦截前已发送请求"))
    with pytest.raises(ValueError, match="无法估算请求上限"):
        executor.run([node.id])
