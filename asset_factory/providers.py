"""HTTP adapters. No network call is made unless live mode is explicitly selected."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from decimal import Decimal
import io
import json
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlparse

from PIL import Image, ImageOps
import requests

from .api_profiles import default_profiles
from .billing import counted_text_reservation, image_estimate, image_reservation, DIRECT_ENDPOINTS, text_estimate, text_reservation, usd
from .tripo import LEGACY_TRIPO_BASE, TASK_ID, TRIPO_BASE, VIEWS, build_request


class ProviderNetworkError(ValueError):
    pass


class Cancelled(Exception):
    pass


@dataclass
class APIConfig:
    keys: dict = field(default_factory=dict, repr=False)
    bases: dict = field(default_factory=lambda: {
        "OpenAI": "https://api.openai.com/v1",
        "Claude": "https://api.anthropic.com/v1",
        "DeepSeek": "https://api.deepseek.com/v1",
        "Tripo": TRIPO_BASE,
        "Meshy": "https://api.meshy.ai/openapi",
    })

    nucleus: dict = field(default_factory=dict, repr=False)
    profiles: dict = field(default_factory=default_profiles)

    def __post_init__(self):
        if self.bases.get("Tripo", "").rstrip("/") == LEGACY_TRIPO_BASE:
            self.bases = {**self.bases, "Tripo": TRIPO_BASE}

    def key(self, provider):
        env = {"OpenAI": "OPENAI_API_KEY", "Claude": "ANTHROPIC_API_KEY", "DeepSeek": "DEEPSEEK_API_KEY", "Tripo": "TRIPO_API_KEY", "Meshy": "MESHY_API_KEY"}
        key = self.keys.get(provider) or os.environ.get(env.get(provider, ""), "")
        if not key:
            raise ValueError(f"缺少 {provider} API Key，请打开 API 连接设置")
        return key

    def redact(self, message):
        result = str(message)
        for _, password in self.nucleus.values():
            if password:
                result = result.replace(password, "[REDACTED]")
        for provider in self.bases:
            try:
                key = self.key(provider)
            except ValueError:
                continue
            result = result.replace(key, "[REDACTED]")
        return result


def png_bytes(path):
    with Image.open(path) as im:
        im.seek(0)
        im = ImageOps.exif_transpose(im).convert("RGBA")
        im.thumbnail((2048, 2048))
        out = io.BytesIO()
        im.save(out, "PNG")
        data = out.getvalue()
    if len(data) > 20 * 1024 * 1024:
        raise ValueError(f"图片转换后超过 20 MB: {Path(path).name}")
    return data


def data_uri(path):
    return "data:image/png;base64," + base64.b64encode(png_bytes(path)).decode()


class Providers:
    def __init__(self, config, cancelled: threading.Event, log=lambda message: None, budget=None):
        self.config, self.cancelled, self.log = config, cancelled, log
        self.budget = budget
        self._billing = threading.local()
        self.reset_billing()

    def reset_billing(self, demo=False):
        self.finish_billing()
        self._billing.costs = []
        self._billing.estimated = False
        self._billing.blocked = False
        self._billing.demo = demo
        self._billing.pending_cost = None

    def finish_billing(self):
        token = getattr(self._billing, "reservation", None)
        if token is not None:
            self.budget.settle(token, None)
            self._billing.reservation = None

    def require_unlimited(self, label):
        if self.budget and self.budget.limit is not None:
            self.begin_billing(None, label)

    def begin_billing(self, ceiling=None, label="AI 请求"):
        from .billing import BudgetExceeded

        try:
            self._billing.reservation = self.budget.reserve(ceiling, label) if self.budget else None
        except BudgetExceeded:
            self._billing.blocked = True
            raise
        self._billing.pending_cost = len(self._billing.costs)
        self._billing.costs.append(None)

    @property
    def billing(self):
        # Missing monetary data is unknown, never a free API call. Multi-step
        # generation is only known when every billable step reports an amount.
        costs = getattr(self._billing, "costs", ())
        demo = getattr(self._billing, "demo", False)
        blocked = getattr(self._billing, "blocked", False)
        known = demo or blocked and not costs or bool(costs) and all(cost is not None for cost in costs)
        total = sum((cost for cost in costs if cost is not None), Decimal(0))
        result = {"amount": float(total) if known else None, "currency": "USD", "demo": demo}
        if getattr(self._billing, "estimated", False):
            result["estimated"] = True
        if blocked:
            result["blocked"] = True
        return result

    def record_billing(self, result, estimate=None):
        """Accept explicit USD amounts; token usage and provider credits are not dollars."""
        amount = result.get("cost_usd")
        for key in ("billing", "cost"):
            detail = result.get(key)
            if amount is None and isinstance(detail, dict):
                amount = detail.get("cost_usd")
                if amount is None and detail.get("currency") == "USD":
                    amount = detail.get("amount", detail.get("total_cost"))
        if amount is None and result.get("currency") == "USD":
            amount = result.get("cost", result.get("total_cost"))
        value = usd(amount)
        estimated = value is None and estimate is not None
        if estimated:
            value = estimate
            self._billing.estimated = True
        token = getattr(self._billing, "reservation", None)
        if token is not None:
            self._billing.reservation = None
            self.budget.settle(token, value, estimated)
        if self._billing.pending_cost is None:
            self._billing.costs.append(value)
        else:
            self._billing.costs[self._billing.pending_cost] = value
            self._billing.pending_cost = None

    def check(self):
        if self.cancelled.is_set():
            raise Cancelled("任务已停止；已提交的云端任务可能继续执行")

    def request(self, provider, method, path, **kwargs):
        self.check()
        base = self.config.bases[provider].rstrip("/")
        if urlparse(base).scheme != "https":
            raise ValueError("API 地址必须使用 HTTPS")
        key = self.config.key(provider)
        headers = {"Authorization": f"Bearer {key}"}
        if provider == "Claude":
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        try:
            response = requests.request(method, base + path, headers=headers, timeout=(15, 300), **kwargs)
            self.check()
            if not response.ok:
                # Provider error details help fix invalid model names without leaking credentials.
                try:
                    err = response.json().get("error", response.json().get("message", ""))
                    if isinstance(err, dict):
                        err = err.get("message", err.get("code", ""))
                except (ValueError, AttributeError):
                    err = "请检查服务状态、余额、模型权限和参数"
                raise ValueError(self.config.redact(f"{provider} HTTP {response.status_code}: {str(err)[:350]}"))
            payload = response.json()
            if provider == "Tripo" and payload.get("code", 0) != 0:
                detail = " · ".join(str(payload[key]) for key in ("code", "message", "suggestion", "request_id")
                                    if payload.get(key))
                raise ValueError(self.config.redact(f"Tripo: {detail}"))
            return payload
        except requests.RequestException as exc:
            raise ProviderNetworkError(f"{provider} 网络请求失败 ({type(exc).__name__})，可检查代理和网络连接") from None

    def download(self, url, destination):
        if urlparse(url).scheme not in ("http", "https"):
            raise ValueError("服务返回了无效的下载地址")
        self.check()
        destination = Path(destination)
        temp = destination.with_suffix(destination.suffix + ".part")
        try:
            with requests.get(url, timeout=(15, 60), stream=True) as response:
                response.raise_for_status()
                size = 0
                with temp.open("wb") as stream:
                    for chunk in response.iter_content(128 * 1024):
                        self.check()
                        size += len(chunk)
                        if size > 300 * 1024 * 1024:
                            raise ValueError("下载超过 300 MB 限制")
                        stream.write(chunk)
            temp.replace(destination)
        except Exception:
            temp.unlink(missing_ok=True)
            raise
        return str(destination)

    def text_request(self, provider, path, payload, prompt, images, max_output):
        model = payload["model"]
        base = self.config.bases[provider]
        ceiling = text_reservation(provider, base, model, prompt, images, max_output)
        if (ceiling is None and self.budget is not None and self.budget.limit is not None
                and images and provider=="OpenAI" and model=="gpt-6.2-sol"
                and base.rstrip("/")==DIRECT_ENDPOINTS["OpenAI"]):
            count = self.request(provider,"POST","/responses/input_tokens",
                                 json={"model":model,"input":payload["input"]}).get("input_tokens")
            if type(count) is not int or count<0:
                raise ValueError("Sol 输入计数无效，无法预留本次推理预算")
            # The count request contains the actual multimodal input. Also reserve
            # for the response schema and framing, and for the full reasoning/output cap.
            extra=len(json.dumps(payload.get("text",{}),ensure_ascii=False).encode())+1024
            ceiling=counted_text_reservation(provider,base,model,count+extra,max_output)
        self.begin_billing(ceiling, f"{provider} / {model}")
        try:
            result = self.request(provider, "POST", path, json=payload)
            self.record_billing(result, text_estimate(provider, base, model, result))
        finally:
            self.finish_billing()
        return result

    def prompt(self, params, text, images):
        content = []
        provider = params["provider"]
        max_output = params.get("max_tokens", 4096)
        prompt = params["instruction"] + "\n" + text
        if provider == "Claude":
            for path in images:
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": base64.b64encode(png_bytes(path)).decode()}})
            content.append({"type": "text", "text": prompt})
            self.begin_billing()
            result = self.request("Claude", "POST", "/messages", json={"model": params["model"], "max_tokens": params.get("max_tokens", 1024), "messages": [{"role": "user", "content": content}]})
            self.record_billing(result)
            output = "\n".join(c["text"] for c in result.get("content", []) if c.get("type") == "text")
        elif provider == "DeepSeek":
            if (images and params["model"] == "deepseek-v4-pro"
                    and urlparse(self.config.bases[provider]).hostname == "api.deepseek.com"):
                raise ValueError("DeepSeek V4 Pro 仅支持文本输入，请为图片输入选择 DeepSeek · 中等或快速模板")
            for path in images:
                content.append({"type": "image_url", "image_url": {"url": data_uri(path)}})
            content.append({"type": "text", "text": prompt})
            payload = {"model": params["model"], "messages": [{"role": "user", "content": content}],
                       "max_tokens": max_output}
            if params.get("effort"):
                payload["reasoning_effort"] = params["effort"]
            if params.get("json_output"):
                payload["response_format"] = {"type": "json_object"}
            result = self.text_request(provider, "/chat/completions", payload, prompt, images, max_output)
            output = next((choice.get("message", {}).get("content") for choice in result.get("choices", [])), "") or ""
        else:
            for path in images:
                content.append({"type": "input_image", "image_url": data_uri(path)})
            content.append({"type": "input_text", "text": prompt})
            payload = {"model": params["model"], "input": [{"role": "user", "content": content}],
                       "store": False, "max_output_tokens": max_output}
            if self.config.bases[provider].rstrip("/") == DIRECT_ENDPOINTS["OpenAI"]:
                payload["service_tier"] = "default"
            if params.get("effort"):
                payload["reasoning"] = {"effort": params["effort"]}
            if params.get("json_output"):
                payload["text"] = {"format": {"type": "json_object"}}
            if params.get("json_output") and (schema := params.get("response_schema")):
                payload["text"] = {"format":{"type":"json_schema","name":"node_result","strict":True,"schema":schema}}
                prompt += json.dumps(schema, ensure_ascii=False)
            result = self.text_request(provider, "/responses", payload, prompt, images, max_output)
            output = "\n".join(c["text"] for o in result.get("output", []) for c in o.get("content", []) if c.get("type") == "output_text")
        if not output.strip():
            raise ValueError(f"{provider} 没有返回提示词")
        return output

    def images(self, params, text, images, folder):
        mode = params["mode"]
        use_images = mode == "image" or (mode == "auto" and bool(images))
        if use_images and not images:
            raise ValueError("图生图模式需要连接图片输入")
        payload = {"model": params["model"], "prompt": text, "n": int(params["count"]), "size": params["size"], "quality": params["quality"]}
        endpoint = self.config.bases["OpenAI"]
        ceiling = image_reservation(endpoint, payload["model"], payload["size"], payload["quality"], payload["n"], text, images if use_images else [])
        files = [("image[]", (f"reference_{i}.png", png_bytes(p), "image/png")) for i, p in enumerate(images)] if use_images else []
        self.begin_billing(ceiling, "OpenAI 图片生成")
        try:
            if use_images:
                result = self.request("OpenAI", "POST", "/images/edits", data=payload, files=files)
            else:
                result = self.request("OpenAI", "POST", "/images/generations", json=payload)
            self.record_billing(result, image_estimate(endpoint, payload["model"], result))
        finally:
            self.finish_billing()
        paths = []
        for index, item in enumerate(result.get("data", [])):
            self.check()
            path = folder / f"image_{index + 1:02}.png"
            if item.get("b64_json"):
                path.write_bytes(base64.b64decode(item["b64_json"], validate=True))
            elif item.get("url"):
                self.download(item["url"], path)
            else:
                continue
            with Image.open(path) as im:
                im.verify()
            paths.append(str(path))
        if not paths:
            raise ValueError("OpenAI 未返回图片")
        return paths

    def wait_task(self, provider, endpoint, task_id):
        self.log(f"{provider} 已提交云端任务: {task_id}")
        start = time.monotonic()
        while time.monotonic() - start < 1800:
            self.check()
            try:
                result = self.request(provider, "GET", endpoint + "/" + task_id)
            except ProviderNetworkError:
                self.log(f"{provider} 查询中断，将继续查询已提交的任务 {task_id}")
                if self.cancelled.wait(5):
                    self.check()
                continue
            if provider == "Tripo":
                result = result["data"]
            status = result.get("status", "").upper()
            progress = result.get("progress", 0)
            self.log(f"{provider} · {status} · {progress}%")
            if status in ("SUCCESS", "SUCCEEDED"):
                self.record_task_billing(provider, result)
                return result
            if status in ("FAILED", "CANCELLED", "CANCELED", "BANNED", "EXPIRED") or (
                status == "UNKNOWN" and provider != "Tripo"
            ):
                self.record_task_billing(provider, result)
                error = result.get("error_message", result.get("task_error", result.get("error_msg", "")))
                raise ValueError(self.config.redact(f"{provider} 任务 {task_id}: {status} {error}"))
            if self.cancelled.wait(3):
                self.check()
        raise ValueError(f"{provider} 任务轮询超时（30 分钟），云端任务 ID: {task_id}")

    def record_task_billing(self, provider, result):
        credits = usd(result.get("credits_consumed")) if provider == "Tripo" else None
        if credits is not None:
            result = {**result, "cost_usd": credits * Decimal("0.01")}
        self.record_billing(result)

    def tripo_upload(self, path):
        path = Path(path)
        formats = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff", ".tif"}
        models = {".glb", ".gltf", ".fbx", ".obj", ".stl", ".3mf", ".usdz"}
        suffix = path.suffix.lower()
        if suffix not in formats | models:
            raise ValueError(f"Tripo 不支持此文件格式：{path.name}")
        if not path.is_file():
            raise ValueError(f"Tripo 文件不存在：{path}")
        size = path.stat().st_size
        if size == 0 or size > (20 if suffix in formats else 150) * 1024 * 1024:
            raise ValueError(f"Tripo 文件为空或超过大小限制：{path.name}")

        if suffix in formats:
            if suffix in (".png", ".jpg", ".jpeg"):
                with path.open("rb") as stream:
                    data = self.request("Tripo", "POST", "/files", files={
                        "file": (path.name, stream, mimetypes.guess_type(path)[0])})["data"]
            else:
                data = self.request("Tripo", "POST", "/files", files={
                    "file": (path.stem + ".png", png_bytes(path), "image/png")})["data"]
        elif size <= 50 * 1024 * 1024 and suffix not in (".3mf", ".usdz"):
            with path.open("rb") as stream:
                data = self.request("Tripo", "POST", "/files", files={
                    "file": (path.name, stream, mimetypes.guess_type(path)[0] or "application/octet-stream")})["data"]
        else:
            data = self.request("Tripo", "POST", "/files/presign", json={"format": suffix[1:]})["data"]
            url = data.get("presigned_url") or data.get("upload_url")
            if not isinstance(url, str) or urlparse(url).scheme != "https" or not data.get("file_token"):
                raise ValueError("Tripo 未返回完整的上传凭据")
            self.check()
            try:
                with path.open("rb") as stream:
                    response = requests.put(url, data=stream, headers={"Content-Type": "application/octet-stream"},
                                            timeout=(15, 300), allow_redirects=False)
                if not 200 <= response.status_code < 300:
                    raise ValueError(f"Tripo 文件上传失败（HTTP {response.status_code}）")
            except requests.RequestException as exc:
                raise ValueError(f"Tripo 文件上传失败 ({type(exc).__name__})") from None
            self.check()
        if not data.get("file_token"):
            raise ValueError("Tripo 未返回文件令牌")
        return data["file_token"]

    def tripo(self, params, inputs, folder):
        reference_plan = inputs.get("reference_plan")
        if reference_plan is not None:
            from .tripo import GARMENT_PART_OPTIONS, native_options
            if params["operation"] != "image-to-model" or native_options(params) != GARMENT_PART_OPTIONS:
                raise ValueError("版片参考规划需要 Tripo 原生分件建模配置")
            images = inputs["images"]
            views = reference_plan["views"]
            if not views or views[0]!="front" or not set(views)<=set(("front","left","back","right")) or len(set(views))!=len(views) or len(views)!=len(images):
                raise ValueError("版片视图必须与输入图片逐一对应")
            if reference_plan["infer"] or len(views)>1:
                if reference_plan["infer"]:
                    if len(views)!=1:
                        raise ValueError("补视图只接受一张部件参考图")
                    sub=folder/"inferred_views"
                    sub.mkdir(exist_ok=True)
                    generated=self.tripo({**params,"operation":"image-to-multiview","options":{}},{"images":images},sub)
                    (sub/"source_task.txt").write_text(generated["task_id"])
                    inputs={"task_id":generated["task_id"]}
                params={**params,"operation":"multiview-to-model","options":{"multiview-to-model":GARMENT_PART_OPTIONS}}
        operation, route, body = build_request(params, inputs)
        if reference_plan and len(reference_plan["views"])>1:
            body["inputs"]=[{view:Path(image)} for view,image in zip(reference_plan["views"],inputs["images"],strict=True)]
        if operation.creates_task:
            from .tripo import GARMENT_DETAIL_OPTIONS, GARMENT_PART_OPTIONS, P2_MULTIVIEW_OPTIONS
            settings = {k:v for k,v in body.items() if k != "input"}
            # The pinned v3.1 image recipe costs 30 + 20 credits. Reserve 60.
            bounded = self.config.bases["Tripo"].rstrip("/") == TRIPO_BASE and (
                route == "/generation/image-to-model" and settings in (GARMENT_DETAIL_OPTIONS,GARMENT_PART_OPTIONS)
                or route == "/generation/multiview-to-model" and {k:v for k,v in settings.items() if k!="inputs"}==GARMENT_PART_OPTIONS
                or route == "/generation/image-to-multiview" and not settings)

            ceiling = (Decimal(".10") if route=="/generation/image-to-multiview" else Decimal(".60")) if bounded else None
            if (self.config.bases["Tripo"].rstrip("/") == TRIPO_BASE
                    and route in ("/generation/image-to-model", "/generation/multiview-to-model")
                    and settings.get("model") == P2_MULTIVIEW_OPTIONS["model"]
                    and settings.keys() <= P2_MULTIVIEW_OPTIONS.keys() | {
                        "inputs", "model_seed", "texture_seed", "texture_alignment", "orientation", "export_orientation"}
                    and settings.get("texture_quality", "standard") in ("standard", "fast", "detailed", "extreme")):
                ceiling = {"standard": Decimal("1.10"), "fast": Decimal("1.10"),
                           "detailed": Decimal("1.20"), "extreme": Decimal("1.30")}[settings.get("texture_quality", "standard")]
            if ceiling is None:
                self.require_unlimited(f"Tripo {operation.label}")

            uploads = {}

            def resolve(value):
                if isinstance(value, Path):
                    if value not in uploads:
                        uploads[value] = self.tripo_upload(value)
                    return uploads[value]
                if isinstance(value, dict):
                    return {key: resolve(item) for key, item in value.items()}
                if isinstance(value, list):
                    return [resolve(item) for item in value]
                return value

            payload = resolve(body)
            self.begin_billing(ceiling, f"Tripo {operation.label}")
            response = self.request("Tripo", "POST", route, json=payload)
            task_id = response.get("data", {}).get("task_id")
            if not isinstance(task_id, str) or not TASK_ID.fullmatch(task_id):
                raise ValueError("Tripo 未返回有效的云端任务 ID")
            task = self.wait_task("Tripo", "/tasks", task_id)
            return self.tripo_result(task_id, task, folder, operation.output, payload)

        self.begin_billing(Decimal(0), f"Tripo {operation.label}")
        self.record_billing({"cost_usd": 0})
        if operation.output == "file_token":
            token = self.tripo_upload(body["file"])
            return {"file_token": token, "report": {"file_token": token}}

        request_options = {"params": body} if operation.method == "GET" else {"json": body}
        data = self.request("Tripo", operation.method, route, **request_options)["data"]
        if operation.output == "query":
            return self.tripo_result(route.rsplit("/", 1)[-1], data, folder, "query", {})
        return {"report": data if isinstance(data, dict) else {"items": data}}

    def tripo_result(self, task_id, task, folder, output_type, payload):
        report = {**task, "task_id": task_id}
        result = {"task_id": task_id, "report": report}
        if output_type == "query" and str(task.get("status", "")).lower() not in ("success", "succeeded"):
            return result
        output = dict(task.get("output") or {})
        for field in ("generate_multiview_image", "edit_multiview_image"):
            if isinstance(views := output.get(field), dict):
                output.update(views)
        artifacts = {}
        downloaded = {}

        def download(field, fallback, *, optional=False):
            url = output.get(field)
            if isinstance(url, dict):
                url = url.get("url")
            if not isinstance(url, str) or not url:
                return None
            if url not in downloaded:
                suffix = Path(urlparse(url).path).suffix.lower()
                if not re.fullmatch(r"\.[a-z0-9]{1,8}", suffix):
                    suffix = fallback
                label = field.removesuffix("_url")
                try:
                    downloaded[url] = self.download(url, folder / (label + suffix))
                except (OSError, ValueError, requests.RequestException):
                    if not optional:
                        raise
                    self.log(f"Tripo 任务 {task_id} 的 {field} 下载失败，可通过查询任务重试")
                    return None
            artifacts[field] = downloaded[url]
            return artifacts[field]

        model = download("seg_model_url", ".glb")
        if not model:
            fallback = str(payload.get("format", payload.get("out_format", "glb"))).lower()
            if payload.get("quad") and "format" not in payload and "out_format" not in payload:
                fallback = "fbx"
            if output_type == "file_path":
                fallback = "splat"
            for field in ("model_url", "pbr_model_url", "model", "pbr_model", "base_model_url", "base_model"):
                if model := download(field, "." + fallback):
                    break
        if model:
            result["file_path"] = model
            if output_type != "file_path" and Path(model).suffix.lower() != ".splat":
                result["model"] = {"path": model, "provider": "Tripo", "task_id": output.get("seg_task_id") or task_id,
                                   "demo": False}

        views = [path for view in VIEWS if (path := download(view + "_view_url", ".png"))]
        image = download("generated_image_url", ".png") or download("image_url", ".png")
        depth = download("depth_image_url", ".png")
        extras = []
        for field, extension in (("mask_url", ".png"), ("uv_render_url", ".png"),
                                 ("rendered_image_url", ".png"), ("rendered_video_url", ".mp4")):
            if path := download(field, extension, optional=True):
                extras.append(path)
        images = views or [path for path in (image, depth) if path]
        if not images and output_type in ("images", "query"):
            images = [path for path in extras if Path(path).suffix != ".mp4"]
        if images:
            result["images"] = images
            result.setdefault("file_path", images[0])
        if artifacts:
            report["artifacts"] = artifacts
        required = {"model": "model", "views": "images", "images": "images", "file_path": "file_path"}.get(output_type)
        if required and required not in result:
            raise ValueError(f"Tripo 任务 {task_id} 已完成，但未返回预期的下载结果")
        return result

    def model(self, params, text, images, folder):
        mode = params["mode"]
        use_images = mode in ("image", "multi") or (mode == "auto" and bool(images))
        if use_images and not images:
            raise ValueError("图片生成模型需要连接图片")
        if mode == "multi" and len(images) > 4:
            raise ValueError("多视图模式最多允许 4 张同一物体的图片")
        if mode == "multi" and params["provider"] == "Tripo" and len(images) < 2:
            raise ValueError("Tripo 多视图模式至少需要 2 张图片，顺序为正面、左侧、背面、右侧")
        selected = images if mode == "multi" else images[int(params.get("image_index", 0)):int(params.get("image_index", 0)) + 1]
        if use_images and not selected:
            raise ValueError("参考图片序号超出范围")
        provider = params["provider"]
        if provider == "Tripo":
            operation = "multiview-to-model" if mode == "multi" else "image-to-model" if use_images else "text-to-model"
            model = params["model"]
            if model == "v2.0-20240919":
                model = "v2.5-20250123"
            if use_images and text:
                self.log("Tripo 图像模型以参考图为准")
            texture = bool(params["texture"])
            options = {"model": model, "texture": texture, "pbr": texture, "face_limit": int(params["polycount"])}
            return self.tripo({"operation": operation, "options": {operation: options}},
                              {"text": text, "images": selected}, folder)["model"]
        else:
            self.require_unlimited(f"{provider} 3D 生成")
            common = {"ai_model": params["model"], "target_polycount": int(params["polycount"]), "should_remesh": True}
            if use_images:
                endpoint = "/v1/multi-image-to-3d" if mode == "multi" else "/v1/image-to-3d"
                common.update(should_texture=bool(params["texture"]), enable_pbr=bool(params["texture"]))
                if params["texture"]:
                    # Explicit texture model supports both PBR and text guidance.
                    common["texture_model"] = "meshy-7"
                common.update({"image_urls": [data_uri(p) for p in selected]} if mode == "multi" else {"image_url": data_uri(selected[0])})
                if text and params["texture"]:
                    common["texture_prompt"] = text[:600]
            else:
                endpoint = "/v2/text-to-3d"
                if len(text) > 800:
                    raise ValueError("Meshy 文生 3D 的提示词不能超过 800 字符")
                common.update(mode="preview", prompt=text)
            self.begin_billing()
            task_id = self.request("Meshy", "POST", endpoint, json=common)["result"]
            result = self.wait_task("Meshy", endpoint, task_id)
            if not use_images and params["texture"]:
                self.begin_billing()
                task_id = self.request("Meshy", "POST", endpoint, json={"mode": "refine", "preview_task_id": task_id, "enable_pbr": True, "texture_model": "meshy-7"})["result"]
                result = self.wait_task("Meshy", endpoint, task_id)
            url = result.get("model_urls", {}).get("glb")
        if not url:
            raise ValueError(f"{provider} 任务已完成，但没有返回可下载的模型地址")
        path = self.download(url, folder / "model.glb")
        return {"path": path, "provider": provider, "task_id": task_id, "demo": False}
