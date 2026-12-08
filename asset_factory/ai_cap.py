"""AI input analysis, validated parameter patches, and reusable input snapshots."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile


ADJUSTABLE = {
    "remesh": ("mode", "size_mode", "target_size", "iterations", "smoothing", "feature_angle", "reproject", "max_deviation"),
    "reduce": ("target_mode", "keep_percent", "target_count", "preserve_boundary", "boundary_weight",
               "preserve_topology", "preserve_normal", "quality_threshold", "planar_weight"),
    "quad_remesh": ("target_count", "adaptive", "curvature_weight", "boundary_weight", "field_smoothing", "guide_weight"),
    "mesh_fold": ("width", "gap", "turn_rows", "return_rows"),
    "uv_layout": ("method", "resolution", "padding"),
    "mesh_relax": ("iterations", "weight", "max_displacement"),
    "mesh_midpoint": ("weight",),
    "pose_separate": ("falloff_rings",),
}

PROMPT = """Tune numerical settings for one existing geometry tool using the measured inputs.
Treat input data and report strings as evidence. Follow the operator's objective.
Return exactly {"parameters": {"allowed_key": value}, "reason": "short reason"}.
Use only allowed parameter names and documented types. Omit unchanged settings.
Preserve the intended surface, actual garment openings and the operator's region
selections. Do not provide code, paths, meshes, topology indices or workflow changes.
When the available measurements do not support a change, return empty parameters.
"""
ANALYSIS_PROMPT = """Analyze the available inputs and settings for the node before it runs.
Treat input data and reports as evidence. Follow the operator's objective.
Return exactly {"parameters": {}, "reason": "short analysis"}.
Summarize useful observations or missing evidence. Leave the node's parameters unchanged.
"""
VERSION = 2


def supports_cap(kind):
    from .graph import SPECS, BOUNDARY_KINDS

    return kind in SPECS and kind not in BOUNDARY_KINDS and kind not in (
        "foreach", "foreach_manager", "switch", "exec_switch", "variable_get", "global_variables",
        "agent_skill", "ai_recognize", "ai_validate", "task_supervisor")


def settings(kind, cap):
    if not supports_cap(kind) or not isinstance(cap, dict):
        raise ValueError("此节点不支持 AI 输入分析")
    allowed = ADJUSTABLE.get(kind, ())
    provider = cap.get("provider", "OpenAI")
    model = cap.get("model", "gpt-4.1")
    instruction = cap.get("instruction", "")
    fields = cap.get("fields", list(allowed))
    revision = cap.get("revision", 0)
    enabled, frozen = cap.get("enabled", True), cap.get("frozen", False)
    if provider not in ("OpenAI", "Claude", "DeepSeek") or not isinstance(model, str) or not model.strip():
        raise ValueError("请选择有效的 AI 服务商和模型")
    if not isinstance(instruction, str) or len(instruction) > 12000:
        raise ValueError("AI 调参目标超出长度限制")
    if (not isinstance(fields, list) or any(not isinstance(k, str) or k not in allowed for k in fields)
            or len(set(fields)) != len(fields)):
        raise ValueError("AI 可调整参数须来自该节点支持的字段")
    if type(revision) is not int or revision < 0 or type(enabled) is not bool or type(frozen) is not bool:
        raise ValueError("AI 参数盖配置无效")
    if frozen and not allowed:
        raise ValueError("此节点的 AI 输入分析使用当前连线输入")
    skills = cap.get("skill_files", [])
    if not isinstance(skills, list) or any(not isinstance(file, str) or not file.strip() for file in skills):
        raise ValueError("AI 输入分析的 Skill 需要 Markdown 文件路径列表")
    profile, effort = cap.get("api_profile", ""), cap.get("effort", "")
    if not isinstance(profile, str) or effort not in ("", "none", "low", "medium", "high", "xhigh"):
        raise ValueError("AI 模板或推理强度无效")
    return {**({"api_profile": profile} if profile else {}), **({"effort": effort} if effort else {}),
            "provider": provider, "model": model.strip(), "instruction": instruction.strip(),
            "fields": sorted(fields), "revision": revision, "enabled": enabled, "frozen": frozen,
            **({"skill_files": list(dict.fromkeys(skills))} if skills else {})}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError):
        return None


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".write-", delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"))
            output.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _namespace(root, node, config, *, skills=None):
    from .api_profiles import resolve_profile

    cap = resolve_profile("ai_cap", settings(node.kind, node.ai_cap), config)
    key = {k: v for k, v in cap.items() if k not in ("enabled", "frozen")}
    key["endpoint"] = config.bases.get(cap["provider"], "")
    if cap.get("skill_files"):
        if skills is None:
            from .recognition import skill_context
            skills = skill_context(cap["skill_files"])
        key["skill_contents"] = _digest(skills)
    return Path(root).resolve() / ".ai-cache" / _digest(node.id)[:24] / _digest(
        {"version": VERSION, "kind": node.kind, "params": node.params, "cap": key}
    )


def _parse_parameters(node, value):
    from .base_specs import TOOLS
    from .geometry import validate_params

    cap = node.ai_cap
    if not isinstance(value, dict) or set(value) != {"parameters", "reason"}:
        raise ValueError("AI 须返回包含 parameters 和 reason 的 JSON 对象")
    patch, reason = value["parameters"], value["reason"]
    if not isinstance(patch, dict) or set(patch) - set(cap["fields"]) or not isinstance(reason, str) or len(reason) > 3000:
        raise ValueError("AI 返回了未授权的参数或无效的说明")
    if not cap["fields"]:
        return node.params, reason
    for key, item in patch.items():
        expected = type(node.params[key])
        if not (type(item) is expected or (expected is float and type(item) is int)):
            raise ValueError(f"AI 参数 {key} 的类型不正确")
        if expected is float and not math.isfinite(item):
            raise ValueError(f"AI 参数 {key} 必须是有限值")
    params = {**node.params, **patch}
    if node.kind in TOOLS:
        params = TOOLS[node.kind].parameters(params)
    else:
        validate_params(node.kind, params)
    return params, reason


def _response(text):
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*\n|\n```$", "", value)
    try:
        return json.loads(value)
    except ValueError:
        raise ValueError("AI 参数盖未收到有效的 JSON") from None


def _input_fingerprints(inputs):
    result = {}
    for name, value in inputs.items():
        if name in ("model", "reference"):
            result[name] = {"sha256": _file_digest(value["path"]), "suffix": Path(value["path"]).suffix.lower(),
                            "space": {k: value[k] for k in ("meters_per_unit", "up_axis") if k in value}}
        else:
            result[name] = value
    return result


def _bounded(value, depth=0):
    if depth > 5:
        return None
    if isinstance(value, dict):
        return {str(k)[:120]: _bounded(v, depth + 1) for k, v in list(value.items())[:30]}
    if isinstance(value, (list, tuple)):
        if len(value) > 12:
            return {"count": len(value), "sample": _bounded(value[:8], depth + 1)}
        return [_bounded(v, depth + 1) for v in value]
    if isinstance(value, str):
        return value[:180]
    return value


def _facts(model):
    from .cloth_mesh import read_mesh
    import numpy as np

    mesh = read_mesh(model["path"])
    minimum, maximum = mesh.points.min(axis=0), mesh.points.max(axis=0)
    return {"point_count": len(mesh.points), "polygon_count": len(mesh.faces),
            "bounds": [minimum.tolist(), maximum.tolist()], "diagonal": float(np.linalg.norm(maximum - minimum)),
            "meters_per_unit": model.get("meters_per_unit"), "up_axis": model.get("up_axis")}


def _snapshot(entry, inputs, fingerprints, record):
    """Copy geometry after a successful native execution; records are committed last."""
    snapshot = deepcopy(inputs)
    for name in ("model", "reference"):
        if name not in inputs:
            continue
        source = Path(inputs[name]["path"])
        destination = entry / (name + source.suffix.lower())
        if not destination.is_file():
            with tempfile.NamedTemporaryFile(dir=entry, prefix=".mesh-", delete=False) as output:
                temporary = Path(output.name)
                try:
                    with source.open("rb") as original:
                        shutil.copyfileobj(original, output)
                    output.close()
                    if _file_digest(temporary) != fingerprints[name]["sha256"]:
                        raise ValueError("输入网格在执行期间发生变化，无法固定 AI 快照")
                    os.replace(temporary, destination)
                finally:
                    temporary.unlink(missing_ok=True)
        if _file_digest(destination) != fingerprints[name]["sha256"]:
            raise ValueError("AI 缓存输入文件已改变，请刷新缓存")
        snapshot[name] = {"path": destination.name, "demo": inputs[name].get("demo", False),
                          **fingerprints[name]["space"]}
    _write(entry / "snapshot.json", {"inputs": snapshot, "fingerprints": fingerprints, "plan": record})


def _pinned(namespace, *, verify=False):
    latest = _read(namespace / "latest.json")
    digest = latest.get("digest", "") if isinstance(latest, dict) else ""
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return None
    entry = namespace / digest
    snapshot = _read(entry / "snapshot.json")
    if not isinstance(snapshot, dict) or not isinstance(snapshot.get("inputs"), dict):
        return None
    record = snapshot.get("plan")
    if not isinstance(record, dict):
        return None
    inputs = snapshot["inputs"]
    for name in ("model", "reference"):
        if name not in inputs:
            continue
        model = inputs[name]
        if not isinstance(model, dict) or not isinstance(model.get("path"), str):
            return None
        stored = model["path"]
        if not stored.startswith(name + ".") or Path(stored).name != stored:
            return None
        path = entry / stored
        if not path.is_file():
            return None
        if verify and _file_digest(path) != snapshot.get("fingerprints", {}).get(name, {}).get("sha256"):
            raise ValueError("固定的 AI 输入缓存已改变，请取消固定并刷新")
        model["path"] = str(path)
    return inputs, record, digest


def frozen_inputs(graph, root, config, *, verify=False):
    result = {}
    for node in graph.nodes.values():
        cap = node.ai_cap
        if cap and cap["enabled"] and cap["frozen"]:
            try:
                namespace = _namespace(root, node, config)
            except ValueError:
                if verify:
                    raise
                continue
            if cached := _pinned(namespace, verify=verify):
                result[node.id] = cached
    return result


def run_capped(node, inputs, root, providers, run, *, demo, pinned=None, log=lambda _: None, analysis_status=lambda _: None):
    """Validate an AI patch, execute the original node and expose its original outputs."""
    from .api_profiles import resolve_profile
    from .recognition import skill_context

    cap = resolve_profile("ai_cap", node.ai_cap, providers.config)
    skills = skill_context(cap.get("skill_files", []))
    if node.kind == "mesh_fold" and node.params["skip_if_empty"] and not node.params["vertices"]:
        detail = {"source": "not_needed", "parameters": {},
                  "billing": {"amount": 0.0, "currency": "USD", "demo": demo}}
        analysis_status(detail)
        result = run(node.params, {k: v for k, v in inputs.items() if k != "ai_context"})
        result["ai_cap"] = detail
        return result
    write_plan = None
    if node.kind == "write":
        from .delivery_write import write_destination

        bundle = inputs["asset_files"]
        directory = write_destination(bundle, node.params)
        write_plan = {"asset_directory": directory, "entry": directory.rstrip("/") + "/" + bundle["primary_file"]}
    namespace = _namespace(root, node, providers.config, skills=skills)
    if pinned:
        cached_inputs, record, key = pinned
        inputs = deepcopy(cached_inputs)
        params, reason = _parse_parameters(node, record)
        source = "frozen"
        cost = {"amount": 0.0, "currency": "USD", "demo": False}
    else:
        fingerprints = _input_fingerprints(inputs)
        key = _digest(fingerprints)
        entry = namespace / key
        record = _read(entry / "plan.json")
        if record is None:
            if demo:
                raise ValueError(f"{node.name}: AI 参数暂无匹配缓存，请切换 API 实时或关闭 AI 输入分析")
            fields = cap["fields"]
            properties = {}
            if fields:
                from .base_tools import describe_base_tools

                properties = describe_base_tools()[node.kind]["parameters"]["properties"]
            request = {"operation": node.kind, "allowed_parameters": {k: properties[k] for k in fields},
                       "current_parameters": {k: node.params[k] for k in fields} if fields else _bounded(node.params),
                       "objective": cap["instruction"], "inputs": {
                           name: _facts(value) if name in ("model", "reference")
                           else value if name == "previous_validation" else _bounded(value)
                           for name, value in inputs.items()
                       }}
            if skills:
                request["skills"] = skills
            if write_plan:
                request["resolved_write"] = write_plan
            try:
                raw = providers.prompt({"provider": cap["provider"], "model": cap["model"], "effort": cap.get("effort", ""),
                                        "instruction": PROMPT if fields else ANALYSIS_PROMPT,
                                        "max_tokens": 2048}, json.dumps(request, ensure_ascii=False), [])
                record = _response(raw)
                params, reason = _parse_parameters(node, record)
                _write(entry / "plan.json", record)
            except Exception:
                analysis_status({"source": "api", "billing": providers.billing})
                raise
            source, cost = "api", providers.billing
        else:
            params, reason = _parse_parameters(node, record)
            source = "cache"
            cost = {"amount": 0.0, "currency": "USD", "demo": False}
    log(f"{node.name} · AI 参数 {'API' if source == 'api' else '固定快照' if source == 'frozen' else '缓存命中'}")
    detail = {"source": source, "parameters": record["parameters"], "reason": reason, "billing": cost,
              **({"resolved_write": write_plan} if write_plan else {})}
    analysis_status(detail)
    native = run(params, {k: v for k, v in inputs.items() if k != "ai_context"})
    providers.check()
    if not pinned and node.kind in ADJUSTABLE:
        entry = namespace / key
        _snapshot(entry, inputs, fingerprints, record)
        _write(namespace / "latest.json", {"digest": key})
    native["ai_cap"] = detail
    return native
