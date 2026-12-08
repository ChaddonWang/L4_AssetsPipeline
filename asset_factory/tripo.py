"""Tripo v3 operations and the mapping from pipeline inputs to native payloads."""

from dataclasses import dataclass
import json
from pathlib import Path
import re

TRIPO_BASE = "https://openapi.tripo3d.ai/v3"
LEGACY_TRIPO_BASE = "https://api.tripo3d.ai/v2/openapi"
VIEWS = ("front", "left", "back", "right")
MODEL_VERSION = "v3.1-20260211"
GARMENT_DETAIL_OPTIONS = {"model": MODEL_VERSION, "texture": True, "pbr": True, "texture_quality": "detailed"}
GARMENT_PART_OPTIONS = {"model": MODEL_VERSION, "texture": False, "pbr": False, "generate_parts": True, "export_uv": True}
P2_MULTIVIEW_OPTIONS = {
    "model": "P2-20260801", "quad": False, "face_limit": 25000, "export_orientation": "+x",
    "texture": True, "pbr": True, "texture_quality": "standard",
    "texture_version": "v3.5-20260815", "delight": True, "export_uv": True, "auto_size": True,
}
TASK_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")
IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


@dataclass(frozen=True)
class Operation:
    label: str
    route: str
    source: str
    output: str
    fields: str = ""
    method: str = "POST"

    @property
    def creates_task(self):
        return self.route.startswith(("/generation/", "/models/", "/mesh/", "/animations/"))


MESH_FIELDS = (
    "model, face_limit, model_seed, texture_seed, texture, pbr, texture_quality, geometry_quality, "
    "texture_version, delight, auto_size, quad, smart_low_poly, generate_parts, export_uv, compress, export_orientation"
)
IMAGE_MESH_FIELDS = MESH_FIELDS + ", texture_alignment, orientation"
IMAGE_FIELDS = "model, size, quality, background, aspect_ratio, output_format, watermark, template"
OPERATIONS = {
    "text-to-model": Operation("文生 3D", "/generation/text-to-model", "prompt", "model",
                               MESH_FIELDS + ", negative_prompt, image_seed"),
    "image-to-model": Operation("单图转 3D", "/generation/image-to-model", "image", "model",
                                IMAGE_MESH_FIELDS + ", enable_image_autofix"),
    "multiview-to-model": Operation("多视图转 3D", "/generation/multiview-to-model", "views", "model",
                                    IMAGE_MESH_FIELDS),
    "text-to-image": Operation("文生图", "/generation/text-to-image", "prompt", "images", IMAGE_FIELDS),
    "image-to-image": Operation("图生图 / 图片编辑", "/generation/image-to-image", "images", "images", IMAGE_FIELDS),
    "image-to-multiview": Operation("生成多视图", "/generation/image-to-multiview", "image", "views"),
    "edit-multiview": Operation("编辑多视图", "/generation/edit-multiview", "task", "views", "prompts"),
    "image-to-splat": Operation("图转高斯泼溅", "/generation/image-to-splat", "image", "file_path", "model_seed"),
    "image-to-depth": Operation("图转深度图", "/generation/image-to-depth", "image", "images", "kind, process_res"),
    "import": Operation("导入模型", "/models/import", "asset", "model", "model"),
    "texture": Operation("生成 / 重绘贴图", "/models/texture", "asset", "model",
                         "model, texture, pbr, model_seed, texture_seed, texture_quality, texture_alignment, "
                         "texture_prompt, delight, part_names, compress, bake"),
    "segment": Operation("网格分割", "/mesh/segment", "asset", "model",
                         "model, segmentation_granularity, ref_image, split_by_connectivity"),
    "smartsegment": Operation("智能分割", "/mesh/smartsegment", "asset", "model",
                              "seg_type, granularity, hint, transform"),
    "complete": Operation("网格补全", "/mesh/complete", "task", "model",
                          "model, part_names, completion_mode"),
    "decimate": Operation("低模 / 重拓扑", "/mesh/decimate", "asset", "model",
                          "model, face_limit, quad, bake, part_names, smart_uv"),
    "uv": Operation("智能 UV", "/mesh/uv", "asset", "model", "model, export_orientation"),
    "rig-check": Operation("骨骼绑定预检", "/animations/rig-check", "asset", "report", "model"),
    "rig": Operation("自动骨骼绑定", "/animations/rig", "asset", "model", "model, rig_type, spec, out_format"),
    "retarget": Operation("动画重定向", "/animations/retarget", "task", "model",
                          "animation, animations, out_format, export_with_geometry, animate_in_place"),
    "convert": Operation("格式转换 / 导出", "/models/convert", "asset", "model",
                         "format, quad, force_symmetry, face_limit, flatten_bottom, flatten_bottom_threshold, "
                         "texture_size, texture_format, scale_factor, pivot_to_center_bottom, with_animation, "
                         "pack_uv, bake, part_names, export_vertex_colors, fbx_preset, export_orientation, animate_in_place"),
    "upload": Operation("上传文件", "/files", "upload", "file_token"),
    "query": Operation("查询任务 / 下载结果", "/tasks", "task", "query", "step", method="GET"),
    "list": Operation("批量查询任务", "/tasks/list", "batch", "report", "task_ids"),
    "balance": Operation("查询账户余额", "/account/balance", "", "report", method="GET"),
    "usage": Operation("查询使用记录", "/account/usage", "", "report", "limit, offset", method="GET"),
}

DEFAULT_OPTIONS = {
    "edit-multiview": {"prompts": [{"view": "front", "prompt": ""}]},
    "smartsegment": {"seg_type": "model"},
    "retarget": {"animations": ["preset:walk"]},
    "convert": {"format": "FBX"},
}
MODEL_OPERATIONS = {"text-to-model", "image-to-model", "multiview-to-model"}
EXPORT_FORMATS = ("GLTF", "USDZ", "FBX", "OBJ", "STL", "3MF")


def native_options(params):
    operation = params["operation"]
    stored = params["options"]
    if not isinstance(stored, dict):
        raise ValueError("Tripo 原生参数必须为 JSON 对象")
    options = stored.get(operation, DEFAULT_OPTIONS.get(operation, {}))
    if not isinstance(options, dict):
        raise ValueError("Tripo 原生参数必须为 JSON 对象")
    # Omit optional nulls. Preserve nulls nested in a native value.
    options = {key: value for key, value in options.items() if value is not None}
    try:
        json.dumps(options, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Tripo 原生参数必须为有效 JSON") from exc
    return options


def input_reference(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Tripo 输入需要文件、URL、文件令牌或任务 ID")
    value = value.strip()
    if value.startswith(("https://", "http://")) or TASK_ID.fullmatch(value):
        return value
    return Path(value).expanduser()


def build_request(params, inputs):
    """Return the native v3 payload. Path values are uploaded by the HTTP adapter."""
    key = params["operation"]
    operation = OPERATIONS.get(key)
    if operation is None:
        raise ValueError(f"未知的 Tripo 操作：{key}")
    body = native_options(params)
    if key in MODEL_OPERATIONS:
        body.setdefault("model", MODEL_VERSION)
        if body["model"] == "P2-20260801":
            unavailable = sorted({"generate_parts", "smart_low_poly", "geometry_quality"} & body.keys())
            if unavailable:
                raise ValueError("P2 原生低模不支持 " + ", ".join(unavailable) + "，请将这些字段设为服务默认值")
            limit = body.get("face_limit")
            maximum = 25000 if body.get("quad") else 50000
            if limit is not None and (type(limit) is not int or not 48 <= limit <= maximum):
                raise ValueError(f"P2 当前拓扑的面数上限须在 48–{maximum} 之间")

    if operation.source in ("prompt", "images") or key == "texture":
        parts = (inputs.get("text", ""), params.get("prompt", ""))
        prompt = "\n".join(value.strip() for value in parts if value and value.strip())
        if key == "texture" and prompt:
            texture_prompt = body.get("texture_prompt", {})
            if not isinstance(texture_prompt, dict):
                raise ValueError("Tripo texture_prompt 必须为 JSON 对象")
            body["texture_prompt"] = {**texture_prompt, "text": prompt}
        elif prompt:
            body["prompt"] = prompt
        needs_prompt = operation.source == "prompt" or key == "image-to-image" and not body.get("template")
        if needs_prompt and (not isinstance(body.get("prompt"), str) or not body["prompt"].strip()):
            raise ValueError("Tripo 需要提示词")

    source = params.get("source", "").strip()
    model = inputs.get("model") or {}
    task = inputs.get("task_id") or (model.get("task_id") if model.get("provider") == "Tripo" else None)
    token = inputs.get("file_token")
    file_path = inputs.get("file_path") or model.get("path")
    images = inputs.get("images", [])
    if operation.source in ("image", "images", "views"):
        if "input" not in body and "inputs" not in body:
            if operation.source == "views":
                if task or source:
                    body["inputs"] = [{"task_id": task or source}]
                elif 2 <= len(images) <= 4:
                    body["inputs"] = [{view: Path(image)} for view, image in zip(VIEWS, images)]
                else:
                    raise ValueError("Tripo 多视图需要 2–4 张图片（正、左、背、右）或多视图任务 ID")
            elif images:
                body["input"] = Path(images[0])
                if operation.source == "images" and len(images) > 1:
                    body["inputs"] = [Path(image) for image in images[1:]]
            elif task or token or file_path or source:
                body["input"] = input_reference(task or token or file_path or source)
            else:
                raise ValueError("Tripo 需要参考图片")
    elif operation.source == "task":
        reference = task or source or body.get("input")
        if not isinstance(reference, str) or not TASK_ID.fullmatch(reference):
            raise ValueError("Tripo 需要有效的上游任务 ID")
        body["input"] = reference
    elif operation.source == "asset":
        if key == "smartsegment" and body.setdefault("seg_type", "model") == "image" and images:
            reference = Path(images[0])
        elif key == "import":
            reference = token or file_path or source or body.get("input")
        else:
            reference = task or token or file_path or source or body.get("input")
        if not reference:
            raise ValueError("Tripo 需要模型、文件、URL、文件令牌或任务 ID")
        body["input"] = reference if isinstance(reference, Path) else input_reference(reference)
        if key == "texture" and images:
            texture_prompt = body.get("texture_prompt", {})
            if not isinstance(texture_prompt, dict):
                raise ValueError("Tripo texture_prompt 必须为 JSON 对象")
            texture_prompt = dict(texture_prompt)
            if texture_prompt.get("text"):
                texture_prompt.setdefault("style_image", Path(images[0]))
            elif not texture_prompt.keys() & {"image", "images"}:
                if len(images) == 1:
                    texture_prompt["image"] = Path(images[0])
                elif len(images) <= 4:
                    texture_prompt["images"] = [{view: Path(image)} for view, image in zip(VIEWS, images)]
                else:
                    raise ValueError("Tripo 贴图参考图最多支持 4 张")
            body["texture_prompt"] = texture_prompt
        if key == "segment" and images:
            body.setdefault("ref_image", Path(images[0]))
        if key == "smartsegment" and body["seg_type"] == "model":
            body.setdefault("transform", IDENTITY.copy())
    elif operation.source == "upload":
        if not (file_path or source or images):
            raise ValueError("Tripo 上传需要本地文件")
        body["file"] = Path(file_path or source or images[0]).expanduser()
    elif operation.source == "batch":
        ids = body.get("task_ids") or [part for part in re.split(r"[\s,，]+", task or source) if part]
        if not isinstance(ids, list) or not 1 <= len(ids) <= 100 or not all(
            isinstance(item, str) and TASK_ID.fullmatch(item) for item in ids
        ):
            raise ValueError("Tripo 批量查询需要 1–100 个任务 ID")
        body["task_ids"] = ids

    if key == "edit-multiview":
        rows = body.get("prompts")
        if not isinstance(rows, list) or not 1 <= len(rows) <= 4 or not all(
            isinstance(row, dict) and row.get("view") in VIEWS
            and isinstance(row.get("prompt"), str) and 0 < len(row["prompt"].strip()) <= 1024
            for row in rows
        ) or len({row["view"] for row in rows}) != len(rows):
            raise ValueError("Tripo 多视图编辑需要为 1–4 个不同视图填写非空 prompts")
    elif key == "retarget":
        animation, animations = body.get("animation"), body.get("animations")
        if animation and animations or not (
            isinstance(animation, str) and animation.strip()
            or isinstance(animations, list) and 1 <= len(animations) <= 5
            and all(isinstance(item, str) and item.strip() for item in animations)
        ):
            raise ValueError("Tripo 动画重定向需要一个 animation 或 1–5 个 animations")
    elif key == "convert" and body.get("format") not in EXPORT_FORMATS:
        raise ValueError("Tripo 转换格式须为 " + " / ".join(EXPORT_FORMATS))
    if key == "query":
        reference = body.pop("input")
        return operation, f"{operation.route}/{reference}", body
    return operation, operation.route, body


def preflight(params, upstream):
    hints = {name: f"upstream-{name}" for name in ("text", "task_id", "file_token", "file_path") if upstream.get(name)}
    if upstream.get("model"):
        hints["model"] = {"path": "upstream.glb"}
        if params["operation"] in ("edit-multiview", "complete", "retarget", "query", "list"):
            hints["model"].update(provider="Tripo", task_id="upstream-task")
    if count := upstream.get("images"):
        hints["images"] = ["upstream.png"] * count
    operation, _, _ = build_request(params, hints)
    available = {"report": True}
    if operation.creates_task or operation.output == "query":
        available["task_id"] = True
    if operation.output in ("images", "views", "query"):
        available["images"] = 4 if operation.output in ("views", "query") else 1
    if operation.output in ("model", "query"):
        available["model"] = True
    if operation.output in ("model", "file_path", "images", "views", "query"):
        available["file_path"] = True
    if operation.output == "file_token":
        available["file_token"] = True
    return available
