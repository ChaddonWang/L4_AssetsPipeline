"""Preflight and dependency-based DAG execution, isolated from the GUI thread."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import replace
import json
from pathlib import Path
import re
import shutil
import threading
from datetime import datetime
from time import monotonic
from uuid import uuid4

from .graph import BRANCH_OUTPUTS, GATE_LANES, Graph, PATH_SWITCH_INPUTS, SPECS
from .foreach import asset_items
from .providers import APIConfig, Providers, Cancelled
from .sample import draw_sample, write_obj
from .geometry import KINDS as GEOMETRY_KINDS, validate_params, process_geometry
from .base_specs import TOOLS
from .billing import BudgetExceeded, RunBudget, billing_path_id
from .base_tools import run_base_tool, validate_tool
from .houdini_tools import select_backend
from .normalization import AI_KINDS, read_rules, run_normalization
from .ai_cap import run_capped, settings as cap_settings
from .result_cache import ResultCache, cache_root, planning_root, project_frozen_inputs
from .api_profiles import NODE_PROVIDERS, resolve_profile
from .recognition import SKILL_NODES, document_context, markdown, output_schema, parse_outputs, recognize, skill_context
from .stage_validation import (
    MAX_RETRY_ATTEMPTS, NORMAL_RETRY_ATTEMPTS, PREVIOUS_VALIDATION, REVIEW_AFTER_ATTEMPT,
    StageValidationFailed, VERDICT_FIELDS, evidence_fingerprint,
    execution_with_validation_loops, measured_progress, stage_verdict, validate_recovery_points,
)
from .task_supervision import PlanRejected, TaskSupervision, affected_nodes, evidence_check, supervisor_for
from .tripo import OPERATIONS as TRIPO_OPERATIONS, preflight as tripo_preflight


IMAGE_GENERATORS = ("image_generate", "text_to_image")
GENERATION_KINDS = ("prompt_ai", "model_generate", *IMAGE_GENERATORS)
IMAGE_PROMPT_INSTRUCTION = (
    "将用户描述整理为可直接用于生成图像的提示词。保留主题、构图、风格和限制。"
    "保留原语言和画面中要求逐字呈现的文字，不添加未经请求的元素。只输出提示词。"
)


def validate(graph, order, config, demo, pinned=(), runtime_results=None, *, cache=None):
    if not order:
        raise ValueError("产线为空，请先添加节点")
    available = {}
    execution_cache = {}
    for nid in order:
        if runtime_results == {}:
            enabled, _ = graph.execution_state(nid, runtime_results, execution_cache)
            if enabled is not True or any(
                dep not in available for dep in graph.dependencies(nid, pinned, runtime_results, execution_cache)
            ):
                continue
        n = graph.nodes[nid]
        p = graph.resolved_parameters(n)
        from .personal_paths import check_file_values
        check_file_values(p)
        p = resolve_profile(n.kind, p, config) if n.kind in NODE_PROVIDERS else p
        mounted_skills = skill_context(p["skill_files"]) if n.kind in SKILL_NODES else ""
        check_keys = n.kind in AI_KINDS and not demo and (cache is None or not cache.has_versions(nid))
        data_edges = [e for e in graph.edges if e.target == nid and not e.is_execution
                      and graph.active_edge(e, pinned, runtime_results)]
        connected = {e.input for e in data_edges if e.input != "ai_context" and not e.input.startswith("param_")}
        if nid in pinned:
            connected.update(set(pinned[nid][0]) - {"ai_context"})
        if n.ai_cap and n.ai_cap["enabled"]:
            cap = resolve_profile("ai_cap", cap_settings(n.kind, n.ai_cap), config)
            if cap.get("skill_files"):
                check_file_values(cap["skill_files"])
                skill_context(cap["skill_files"])
            connected_parameters = {e.input[6:] for e in data_edges if e.input.startswith("param_")}
            if connected_parameters.intersection(cap["fields"]):
                raise ValueError(f"{n.name}: 已连接的参数请从 AI 输入分析的允许修改字段中移除")
        if runtime_results and nid not in runtime_results:
            upstream = {}
            for edge in data_edges:
                value = runtime_results.get(edge.source, {}).get(edge.output)
                upstream[edge.input] = len(value or []) if edge.input == "images" else bool(value)
        else:
            upstream = {e.input: available[e.source].get(e.output, 0) for e in data_edges if not graph.is_feedback_edge(e)}
        if n.kind == "exec_gate":
            ports = {edge.input for edge in graph.edges if edge.target == nid and edge.is_execution}
            if ports != set(GATE_LANES):
                raise ValueError(f"{n.name}: 请分别接入 A 和 B 两路执行信号")
            available[nid] = {}
        elif n.kind in ("begin", "end", "exec_switch", "global_variables"):
            available[nid] = {}
        elif n.kind == "task_supervisor":
            supervisor_for(graph)
            available[nid] = {"report": True}
        elif n.kind == "foreach":
            if type(p["count"]) is not int or not 0 <= p["count"] <= 2147483647:
                raise ValueError(f"{n.name}: 次数必须是有效的非负整数")
            if "validation" in connected:
                available[nid] = {"work_items": True}
            elif "array" in connected:
                available[nid] = {"array_element": True, "array_index": True, "work_items": True}
            else:
                raise ValueError(f"{n.name}: 请连接资产数组或 AI 阶段校验")
        elif n.kind == "foreach_manager":
            if "work_items" not in connected:
                raise ValueError(f"{n.name}: 请连接 ForEach 的 Work Items")
            available[nid] = {}
        elif n.kind == "null":
            if "in" not in connected:
                raise ValueError(f"{n.name}: 请连接 Null 的数据输入")
            available[nid] = {"out": True}
        elif n.kind == "image_input":
            from PIL import Image
            for path in p["files"]:
                if not Path(path).is_file():
                    raise ValueError(f"图片不存在: {path}")
                with Image.open(path) as im:
                    im.verify()
            available[nid] = {"images": len(p["files"])}
        elif n.kind == "text_input":
            available[nid] = {"text": bool(p["text"].strip())}
        elif n.kind == "file_path":
            if not p["file_path"].strip() or not Path(p["file_path"]).expanduser().exists():
                raise ValueError("File Path: 请选择存在的本地文件或目录")
            available[nid] = {"file_path": True}
        elif n.kind == "agent_skill":
            markdown(p["file"])
            available[nid] = {"document": True}
        elif n.kind == "variable_get":
            binding = graph.variable_binding(n)
            source = (runtime_results or available)[binding["source"]]
            value = source.get(binding["output"], True)
            available[nid] = {"value": len(value) if isinstance(value, list) else value}
        elif n.kind == "switch":
            if not connected & {"true", "false"} and not any(
                e.target == nid and e.input in ("true", "false") for e in graph.edges
            ):
                raise ValueError(f"{n.name}: 请至少连接一条值输入")
            available[nid] = {"value": True}
        elif n.kind == "ai_validate":
            if "report" not in connected or ("document" not in connected and not p["instruction"].strip() and not mounted_skills):
                raise ValueError(f"{n.name}: 请连接检查报告及 Markdown 校验标准，或填写校验要求")
            validate_recovery_points(graph, n)
            if demo:
                if p["offline_verdict"] is None:
                    raise ValueError(f"{n.name}: 请切换至 API 实时，或配置离线校验样例")
                parse_outputs(p["offline_verdict"], VERDICT_FIELDS)
            else:
                if p["provider"] not in NODE_PROVIDERS[n.kind] or not p["model"].strip():
                    raise ValueError(f"{n.name}: 请选择有效的 AI 服务商和模型")
                if check_keys:
                    config.key(p["provider"])
            available[nid] = {"validation": True}
        elif n.kind == "ai_recognize":
            fields = output_schema(p["outputs"])
            if not fields:
                raise ValueError(f"{n.name}: 请定义输出")
            if not connected and not p["instruction"].strip() and not mounted_skills:
                raise ValueError(f"{n.name}: 请添加提示词或输入")
            if demo:
                if p["offline_outputs"] is None:
                    raise ValueError(f"{n.name}: 请切换 API 实时模式，或配置显式离线样例")
                parse_outputs(p["offline_outputs"], fields)
            else:
                if p["provider"] not in NODE_PROVIDERS[n.kind] or not p["model"].strip():
                    raise ValueError(f"{n.name}: 请选择有效的 AI 服务商和模型")
                if check_keys:
                    config.key(p["provider"])
            available[nid] = dict.fromkeys(n.output_ports, True)
        elif n.kind == "path_switch":
            port = PATH_SWITCH_INPUTS.get(p["source"])
            if port is None:
                raise ValueError(f"{n.name}: 请选择有效的输入链路编号（0–{len(PATH_SWITCH_INPUTS) - 1}）")
            if port not in connected:
                raise ValueError(f"{n.name}: 请连接 {port} 输入")
            available[nid] = {"asset_source": True}
        elif n.kind == "tripo":
            if demo:
                raise ValueError(f"{n.name}: 请切换到 API 实时模式")
            try:
                available[nid] = tripo_preflight(p, upstream)
            except ValueError as exc:
                raise ValueError(f"{n.name}: {exc}") from exc
            if check_keys:
                config.key("Tripo")
        elif n.kind in GENERATION_KINDS:
            has_context = n.kind == "prompt_ai" and ("document" in connected or bool(mounted_skills))
            if n.kind != "text_to_image" and not ({"text", "images"} & connected) and not p.get("prompt") and not has_context:
                raise ValueError(f"{n.name}: 请连接文本或图片提示词")
            if n.kind in IMAGE_GENERATORS and not 1 <= int(p["count"]) <= 4:
                raise ValueError("单次图片数量须为 1–4")
            if p.get("mode") in ("image", "multi") and "images" not in connected:
                raise ValueError(f"{n.name}: 图像模式需要连接图片输入")
            text = upstream.get("text", False) or bool(p.get("prompt", "").strip()) or has_context
            images = upstream.get("images", 0)
            mode = p.get("mode", "auto")
            image_mode = mode in ("image", "multi") or (mode == "auto" and images)
            if not text and not images:
                message = "请填写提示词或连接文本输入" if n.kind == "text_to_image" else "提示词与参考图均为空"
                raise ValueError(f"{n.name}: {message}")
            if n.kind != "prompt_ai" and not image_mode and not text:
                raise ValueError(f"{n.name}: 文本模式需要非空的文字提示词")
            if mode in ("image", "multi") and not images:
                raise ValueError(f"{n.name}: 参考图片为空")
            if n.kind == "model_generate" and image_mode:
                if mode == "multi":
                    minimum = 2 if p["provider"] == "Tripo" else 1
                    if not minimum <= images <= 4:
                        raise ValueError(f"{p['provider']} 多视图模式需要 {minimum}–4 张图片")
                elif not 0 <= int(p.get("image_index", 0)) < images:
                    raise ValueError(f"{n.name}: 参考图片序号超出范围")
            if not p["model"].strip():
                raise ValueError(f"{n.name}: 模型 ID 不能为空")
            if p["provider"] not in NODE_PROVIDERS[n.kind]:
                raise ValueError(f"{n.name}: 不支持的服务商")
            if n.kind == "text_to_image" and not p["image_model"].strip():
                raise ValueError(f"{n.name}: 图片模型 ID 不能为空")
            if check_keys:
                config.key(p["provider"])
                if n.kind == "text_to_image" and p["provider"] != "OpenAI":
                    config.key("OpenAI")
            if n.kind in IMAGE_GENERATORS:
                available[nid] = {"images": int(p["count"])}
            else:
                available[nid] = {"text" if n.kind == "prompt_ai" else "model": True}
        elif n.kind == "model_input":
            if p.get("source_mode", "node") == "file":
                if not p.get("file") or not Path(p["file"]).is_file():
                    raise ValueError("美术资产引用: 请选择存在的模型文件")
                if Path(p["file"]).suffix.lower() not in (".obj", ".glb", ".ply", ".stl", ".off"):
                    raise ValueError("模型文件须为 OBJ / GLB / PLY / STL / OFF")
            elif p.get("source_mode", "node") != "node":
                raise ValueError("美术资产引用: 无效的来源模式")
            elif not p["source_node"]:
                raise ValueError("美术资产引用: 请选择来源模型节点")
            available[nid] = {"model": True}
        elif n.kind == "asset_normalize":
            read_rules(p)
            if demo:
                raise ValueError("资产归一化必须调用 AI，请切换到 API 实时模式")
            if p["provider"] not in NODE_PROVIDERS[n.kind] or not p["model"].strip():
                raise ValueError("请选择有效的归一化 AI 服务商和模型")
            if check_keys:
                config.key(p["provider"])
            sources = {"target_file_path", "asset_source"} & connected
            if len(sources) > 1:
                raise ValueError("资产归一化只能连接一个资产来源")
            if not sources and not p["target_file_path"].strip():
                raise ValueError("资产归一化需要 target file path")
            available[nid] = {"asset_files": True, "report": True}
        elif n.kind in TOOLS:
            validate_tool(n.kind, dict.fromkeys(connected), p)
            available[nid] = dict.fromkeys(TOOLS[n.kind].outputs, True)
        elif n.kind in ("omniLibPreview", "mesh_preview"):
            available[nid] = {}
        elif n.kind in GEOMETRY_KINDS:
            if "model" not in connected:
                raise ValueError(f"{n.name}: 缺少 model 输入")
            validate_params(n.kind, p)
            from importlib.util import find_spec
            backend = "pymeshlab" if n.kind in ("remesh", "reduce", "polyhole") else "tetgen" if n.kind == "tetmesh" else "coacd"
            if find_spec(backend) is None:
                raise ValueError(f"缺少 {backend}，请重新运行项目启动脚本安装几何依赖（Linux: run.sh，Windows: run.bat）")
            available[nid] = {"model": True}
        elif n.kind in ("surface_physics", "export_asset"):
            required = "model" if n.kind == "surface_physics" else "asset"
            if required not in connected:
                raise ValueError(f"{n.name}: 缺少 {required} 输入")
            if n.kind == "surface_physics":
                if any(not float(p[k]) > 0 for k in ("density", "thickness", "young_modulus", "scale")):
                    raise ValueError("密度、厚度、杨氏模量和尺度必须大于零")
                if not 0 <= float(p["poisson_ratio"]) < .5 or not 0 <= float(p["damping"]) <= 1 or not 0 <= float(p["friction"]) <= 2:
                    raise ValueError("物理参数超出允许范围")
            available[nid] = {"asset" if n.kind == "surface_physics" else "package": True}
    return set(available)


def export_package(asset, params, folder):
    """Generic USD mesh with namespaced metadata, not a simulator schema."""
    import trimesh
    import numpy as np
    name = re.sub(r"[^a-zA-Z0-9_-]", "_", params["asset_name"]).strip("_") or "surface_asset"
    source = Path(asset["model"]["path"])
    folder = folder / name
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, folder / ("source" + source.suffix))
    physical = asset["physics"]
    manifest = {"schema": "1011USD/asset/1", "asset_name": name, "category": "deformable_surface", "units": "SI (m, kg, s)",
                "physics": physical, "simulation_ready": False,
                "note": "Physical parameters are authoring metadata. A target-solver adapter, topology validation and calibration are required before simulation.",
                "model": "source" + source.suffix, "provenance": asset["model"]}
    model = asset["model"]
    if model.get("volume_path"):
        import meshio
        volume = meshio.read(model["volume_path"])
        volume.points *= physical["scale"]
        meshio.write(folder / "volume.vtu", volume)
        tetrahedra = volume.get_cells_type("tetra")
        np.savez_compressed(folder / "volume.npz", points=volume.points, tetrahedra=tetrahedra)
        manifest["tetrahedral_mesh"] = {"path": "volume.vtu", "data": "volume.npz", "cells": len(tetrahedra), "units": "m"}
    if model.get("convex_parts"):
        parts = folder / "convex_parts"
        parts.mkdir(exist_ok=True)
        names = []
        for index, path in enumerate(model["convex_parts"]):
            name = f"hull_{index:03}.obj"
            # Collision parts and USD surface must use the same SI coordinates.
            hull = trimesh.load(path, force="mesh", process=False)
            hull.apply_scale(physical["scale"])
            hull.export(parts / name)
            names.append(f"convex_parts/{name}")
        manifest["collision_meshes"] = {"algorithm": "CoACD", "parts": names, "units": "m"}
    (folder / "asset.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    if params["format"] == "USD + JSON":
        mesh = trimesh.load(source, force="mesh", process=False)
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError("模型没有可导出的三角网格")
        points = np.asarray(mesh.vertices) * physical["scale"]
        faces = np.asarray(mesh.faces)
        coordinates = ",\n        ".join(f"({x:.7g}, {y:.7g}, {z:.7g})" for x, y, z in points)
        indices = ", ".join(str(int(i)) for i in faces.ravel())
        counts = ", ".join("3" for _ in faces)
        attrs = "\n".join(f"        custom double assetFactory:{k} = {float(v):.9g}" for k, v in physical.items() if isinstance(v, (int, float)))
        usd = f'''#usda 1.0
(
    defaultPrim = "Asset"
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "Asset" {{
    custom string assetFactory:category = "deformable_surface"
    custom bool assetFactory:simulationReady = false
    def Mesh "Surface" {{
        uniform token subdivisionScheme = "none"
        bool doubleSided = true
        point3f[] points = [
        {coordinates}
        ]
        int[] faceVertexCounts = [{counts}]
        int[] faceVertexIndices = [{indices}]
{attrs}
    }}
}}
'''
        (folder / "asset.usda").write_text(usd, encoding="utf-8")
    return str(folder)


class Executor:
    def __init__(self, graph: Graph, config: APIConfig, output: Path, demo=True, cancelled=None, status=None, log=None,
                 budget_status=None, *, project_file=None, preview_step=None):
        self.graph, self.config, self.demo = graph, config, demo
        self.output = Path(output).resolve()
        self.cancelled = cancelled or threading.Event()
        self.status = status or (lambda nid, state, result: None)
        self.log = log or (lambda message: None)
        self.providers = Providers(config, self.cancelled, self.log)
        self.budget_status = budget_status or (lambda _: None)
        self.preview_step = preview_step
        self.project_file = str(Path(project_file).resolve()) if project_file else None
        self.cache_root = cache_root(self.project_file, self.output)
        self.cache = ResultCache(self.cache_root, demo=demo, config=config)
        self._analysis = threading.local()
        self.supervision = None

    def run(self, targets=None):
        self.run_dir = None
        self.supervision = None
        run_id = uuid4().hex
        identity = self.graph.billing_id or (billing_path_id(self.project_file) if self.project_file else None)

        def record(summary, *, finished=False):
            summary = {**summary, "run_id": run_id, "finished": finished}
            if self.run_dir is not None:
                owner = {"billing_id": identity} if identity else {}
                if self.project_file:
                    owner["project_file"] = self.project_file
                ledger = self.run_dir / "billing.json"
                staging = ledger.with_suffix(".tmp")
                self._write_result(staging, {**summary, **owner})
                staging.replace(ledger)
            self.budget_status(summary)

        campaign = None
        limit = self.graph.budget_usd
        hinged_visual = any(n.kind == "furniture_publish" and n.params.get("surface_mode") == "placeholder"
                            for n in self.graph.nodes.values())
        if not self.demo and (hinged_visual or any(n.kind in ("garment_reference", "garment_tripo_export", "garment_design_input")
                                                    for n in self.graph.nodes.values())):
            from .garment_budget import GarmentCampaign, item_key
            campaign = GarmentCampaign()
            key = ("hinged:" if hinged_visual else "") + item_key(self.graph)
            detail_only = all(n.kind in {"begin","end","tripo","image_input","mesh_preview","garment_tripo_export","garment_clearance"} for n in self.graph.nodes.values())
            if detail_only:
                key = "tripo:" + key
            limit = campaign.open(run_id, key, limit, per_item=not detail_only)
        budget = RunBudget(limit, record)
        self.providers.budget = budget
        record(budget.snapshot())
        try:
            return self._run(targets)
        finally:
            if campaign is not None:
                campaign.close(run_id, budget.snapshot())
            if self.run_dir is not None:
                record(budget.snapshot(), finished=True)
                self.log(f"费用记录 · {self.run_dir / 'billing.json'}")

    def _run(self, targets):
        targets = None if targets is None else list(targets)
        pinned = project_frozen_inputs(self.graph, self.cache_root, self.output, self.config, verify=True)
        order, bodies, validation_loops = execution_with_validation_loops(self.graph, targets, pinned)
        supervisor = supervisor_for(self.graph) if any(self.graph.nodes[nid].kind == "task_supervisor" for nid in order) else None
        preflight = order if bodies or validation_loops else self.graph.order(targets, pinned, {})
        prevalidated = validate(self.graph, preflight, self.config, self.demo, pinned, {}, cache=self.cache)
        run_dir = self.output / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run_dir = run_dir
        if supervisor:
            self.supervision = TaskSupervision(supervisor, self.graph, run_dir, self.log)
        (run_dir / "pipeline.json").write_text(json.dumps(self.graph.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        results = {}
        skipped = set()
        failed_gates = {}
        blocked = set()
        owners = {member: loop for loop, body in bodies.items() for member in body}
        reviewers = {member: controller for controller, loop in validation_loops.items() for member in loop.owned(controller)}
        if supervisor:
            planner = self.supervision.planner.id
            if any(nid in owners or nid in reviewers or nid in pinned for nid in (planner, supervisor.id)):
                raise ValueError("全局监督和 AI 任务规划需要位于外层执行范围")
            if planner not in order or planner not in self.graph.order([supervisor.id], pinned):
                raise ValueError("AI 任务规划必须在监督节点的上游")

        def outer(nid):
            nid = reviewers.get(nid, nid)
            return owners.get(nid, nid)

        executable = [nid for nid in order if outer(nid) == nid]
        outer_reviews = validation_loops.keys() - owners.keys()
        begin = next(n.id for n in self.graph.nodes.values() if n.kind == "begin")
        end = next(n.id for n in self.graph.nodes.values() if n.kind == "end")
        if end in executable:
            upstream = {dep for nid in self.graph.nodes if nid not in (begin, end)
                        for dep in self.graph.dependencies(nid)}
            roots = [nid for nid in executable if nid not in upstream and nid not in (begin, end)]
            roots.extend(outer(member) for member in order if outer(member) != member and member not in upstream)
            roots = list(dict.fromkeys(roots))
        else:
            roots = list(dict.fromkeys(outer(nid) for nid in targets))

        def dependencies(nid, execution_cache):
            if nid == end:
                declared = (outer(dep) for dep in self.graph.dependencies(end, pinned, results, execution_cache))
                return list(dict.fromkeys((begin, *roots, *declared)))
            if nid in validation_loops:
                deps = validation_loops[nid].external
            else:
                deps = self.graph.dependencies(nid, pinned, results, execution_cache)
            if nid in bodies:
                # A loop may consume values from the outer graph in each iteration.
                deps.extend(dep for member in bodies[nid] for dep in self.graph.dependencies(member, pinned)
                            if owners.get(dep) != nid and dep != nid)
            return [begin, *(outer(dep) for dep in deps)] if nid != begin else deps

        def run_node(nid, completed):
            self.providers.check()
            node = self.graph.nodes[nid]
            folder = self.supervision.folder(nid) if self.supervision else run_dir / nid
            folder.mkdir(parents=True)
            if self.supervision and (nid in bodies or (nid in validation_loops and validation_loops[nid].gate != nid)):
                self.supervision.record(nid, "execute", folder)
            self._analysis.result = None
            self.providers.reset_billing(demo=self.demo)
            self.status(nid, "running", None)
            try:
                approved = {}
                if nid not in prevalidated and nid not in validation_loops:
                    validate(self.graph, [nid], self.config, self.demo, pinned, completed, cache=self.cache)
                if nid in validation_loops:
                    result, approved = self._run_review(node, validation_loops[nid], completed, folder, prevalidated)
                elif nid in bodies:
                    inputs = self.graph.inputs(nid, completed, pinned)
                    reviews = {gate: validation_loops[gate] for gate in bodies[nid] if gate in validation_loops}
                    result = self._run_foreach(node, bodies[nid], inputs, completed, folder, prevalidated, reviews)
                else:
                    inputs = self.graph.inputs(nid, completed, pinned)
                    result = self._run_step(node, inputs, completed, folder, pinned.get(nid))
                if result is None:
                    self.status(nid, "skipped", None)
                    return None
                self.status(nid, self.completion_state(result), result)
                self.log(f"✓ {node.name}")
                return {**approved, nid: result}
            except Exception as exc:
                state = "cancelled" if self.cancelled.is_set() or isinstance(exc, Cancelled) else "error"
                result = self._error_result(node, exc)
                message = self.config.redact(str(exc))
                self.status(nid, state, result)
                self.log(f"{node.name} · {message}")
                self._write_result(folder / "failure.json", {"state": state, "error": message, **(result or {})})
                raise

        self.log(f"{'演示' if self.demo else 'API'} 执行 · {len(order)} 个节点 · 输出: {run_dir}")
        max_workers = 4

        def execute_pass(workers):
            running = {}
            while True:
                self.providers.check()
                ready = []
                seen = set()
                execution_cache = {gate: (True, ()) if gate in results else (False, ()) if gate in skipped
                                   else (None, (gate,)) for gate in outer_reviews}
                execution_cache.update({validation_loops[owner].gate: execution_cache[owner] for owner in outer_reviews})

                def require(nid):
                    nid = outer(nid)
                    if nid in seen or nid in results or nid in skipped or nid in running or nid in failed_gates:
                        return
                    seen.add(nid)
                    if nid in blocked:
                        for dep in dependencies(nid, execution_cache):
                            require(dep)
                        return
                    enabled, pending = (True, ()) if nid in outer_reviews else self.graph.execution_state(
                        nid, results, execution_cache
                    )
                    if enabled is False:
                        skipped.add(nid)
                        self.status(nid, "skipped", None)
                        return
                    deps = tuple(map(outer, pending)) or dependencies(nid, execution_cache)
                    for dep in deps:
                        require(dep)
                    if any(dep in failed_gates or dep in blocked for dep in deps):
                        blocked.add(nid)
                        self.status(nid, "skipped", None)
                    elif not pending and all(dep in results or dep in skipped for dep in deps):
                        ready.append(nid)

                for nid in ([end] if end in executable else roots):
                    require(nid)
                # Preserve the previous ForEach contract: finish remaining independent
                # work, report failed items, and still record the End marker.
                for nid in ready[:max_workers - len(running)]:
                    running[nid] = workers.submit(run_node, nid, results.copy())
                if not running:
                    required_roots = [end] if end in executable else roots
                    if any(nid not in results and nid not in skipped and nid not in blocked and nid not in failed_gates
                           for nid in required_roots):
                        raise ValueError("产线存在未完成的执行依赖")
                    break
                finished, _ = wait(running.values(), return_when=FIRST_COMPLETED)
                for nid, future in list(running.items()):
                    if future in finished:
                        try:
                            completed = future.result()
                            if completed is None:
                                skipped.add(nid)
                                if nid in outer_reviews:
                                    blocked.add(nid)
                            else:
                                results.update(completed)
                        except (StageValidationFailed, PlanRejected) as error:
                            failed_gates[nid] = error
                        except Exception as error:
                            if not self.supervision or isinstance(error, (Cancelled, BudgetExceeded)):
                                raise
                            failed_gates[nid] = error
                        del running[nid]

        with ThreadPoolExecutor(max_workers=max_workers) as workers:
            while True:
                execute_pass(workers)
                if not failed_gates:
                    break
                if not self.supervision:
                    raise ValueError("\n".join(str(failed_gates[nid]) for nid in order if nid in failed_gates))
                self._resume_supervised(results, failed_gates, blocked, skipped, pinned, reviewers, owners)
        failed_items = sum(results[nid]["failed_count"] for nid in bodies if nid in results)
        if failed_items:
            raise ValueError(f"ForEach 已处理全部循环项，其中 {failed_items} 项失败。详情见 ForEach Manager。")
        for nid in executable:
            if nid not in results and nid not in skipped:
                self.status(nid, "skipped", None)
        for owner in outer_reviews & skipped:
            for nid in validation_loops[owner].owned(owner):
                self.status(nid, "skipped", None)
        return {nid: results[nid] for nid in order if nid in results}, str(run_dir)

    def _resume_supervised(self, results, failed, blocked, skipped, pinned, reviewers, owners):
        supervision = self.supervision
        planner = supervision.planner
        guard = supervision.node
        feedback = supervision.feedback(failed, results, blocked, skipped,
                                        {nid for nid, n in self.graph.nodes.items() if n.kind == "ai_validate"})
        if planner.id not in results or any(not isinstance(error, (StageValidationFailed, PlanRejected))
                                            for error in failed.values()):
            raise ValueError("\n".join(str(error) for error in failed.values()))
        self.log(f"全局监督 · 证据已回传 AI 任务规划 · {len(failed)} 个失败节点 · failure_{supervision.revision:02d}.json")
        self.status(guard.id, "running", {"report": {"status": "replanning", "failure_count": len(failed)}})
        self.status(planner.id, "running", None)
        try:
            after, changes, reason = supervision.replan(feedback, results, self.providers, self.demo)
            dirty = affected_nodes(self.graph, planner.id, changes.keys(), pinned, reviewers, owners)
            if failed.keys() - dirty:
                raise ValueError("修订字段未覆盖所有失败入口，停止自动续跑")
        except Exception:
            self.status(planner.id, "error", self._error_result(planner))
            self.status(guard.id, "error", {"report": {"status": "replanning_stopped"}})
            raise
        retained = [nid for nid in results if nid not in dirty and nid != planner.id]
        supervision.accept(after, changes, reason, retained, dirty)
        for nid in dirty:
            results.pop(nid, None)
        results[planner.id] = after
        self.status(planner.id, "done", after)
        failed.clear()
        blocked.clear()
        skipped.clear()

    def _run_step(self, node, inputs, results, folder, pinned=None):
        if self.supervision:
            self.supervision.record(node.id, "execute", folder)
        started = monotonic()
        result = self.execute_node(node, inputs, results, folder, pinned)
        self.providers.check()
        self._write_result(folder / "result.json", result)
        if node.kind == "ai_validate" and not result["validation"]["passed"]:
            raise StageValidationFailed(node, result)
        if node.kind == "task_supervisor" and not result["report"]["passed"]:
            raise PlanRejected(node, result)
        if self.preview_step and result is not None:
            self.preview_step(node.id, result, inputs, started, monotonic())
        return result

    @staticmethod
    def _write_result(path, result):
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def completion_state(result):
        details = (result, *(result.get(key) for key in ("model", "report", "asset_files", "ai_cap")))
        if any(isinstance(value, dict) and (value.get("warning") or value.get("warnings")) for value in details):
            return "warning"
        return "done"

    def _error_result(self, node, error=None):
        if isinstance(error, (StageValidationFailed, PlanRejected)):
            return error.result
        self.providers.finish_billing()
        result = {"billing": self.providers.billing} if node.kind in AI_KINDS else {}
        detail = getattr(self._analysis, "result", None)
        if detail is not None:
            result["ai_cap"] = detail
        return result or None

    @staticmethod
    def _review_items(result):
        return [{**attempt, "index": attempt["number"] - 1, "element": f"第 {attempt['number']} 轮",
                 "state": "done" if attempt["validation"]["passed"] else "error"}
                for attempt in result.get("validation_loop", {}).get("attempts", ())]

    def _run_review(self, node, loop, results, folder, prevalidated, *, publish=True):
        gate = self.graph.nodes[loop.gate]
        if self.graph.execution_state(node.id, results)[0] is False:
            self.status(gate.id, "skipped", None)
            return None, {}
        if loop.gate == node.id:
            return self._run_validation_loop(node, loop, results, folder, prevalidated, publish=publish)
        self.status(gate.id, "running", None)
        try:
            result, approved = self._run_validation_loop(gate, loop, results, folder, prevalidated,
                                                         publish=publish, controller=node)
        except StageValidationFailed as exc:
            self.status(gate.id, "error", exc.result if publish else None)
            for nid in loop.relays:
                self.status(nid, "error", {"out": exc.result["validation"]} if publish else None)
            exc.result = {**exc.result, "work_items": self._review_items(exc.result)}
            self._write_result(folder / "result.json", exc.result)
            raise
        except Exception:
            self.status(gate.id, "cancelled" if self.cancelled.is_set() else "error", None)
            raise
        if result is None:
            self.status(gate.id, "skipped", None)
            return None, {}
        self.status(gate.id, "done", result if publish else None)
        routed = {nid: {"out": result["validation"]} for nid in loop.relays}
        for nid, value in routed.items():
            self.status(nid, "done", value if publish else None)
        summary = {"validation_loop": result["validation_loop"], "work_items": self._review_items(result)}
        self._write_result(folder / "result.json", summary)
        return summary, {**approved, gate.id: result, **routed}

    def _run_validation_loop(self, gate, loop, results, folder, prevalidated, *, publish=True, controller=None):
        scope = dict(results)
        members = set(loop.members)
        attempts = []
        previous, fingerprint = None, None
        limit = loop.limit
        adaptive = gate.params["continue_on_progress"]
        ceiling = min(MAX_RETRY_ATTEMPTS, max(limit, NORMAL_RETRY_ATTEMPTS) if adaptive else limit)
        top_level = self.supervision and folder == self.supervision.folder((controller or gate).id)
        history = self.supervision.history.setdefault(gate.id, []) if top_level else []
        if len(history) >= ceiling:
            result = {"validation": {**history[-1]["validation"], "passed": False}, "validation_loop": {
                "attempts": history[:], "stop_reason": "累计校验轮数已达到上限"}}
            self._write_result(folder / "result.json", result)
            raise ValueError(f"{gate.name} · 累计校验轮数已达到上限")
        gate = replace(gate, params={**gate.params, "retry_attempts": limit})
        working_nodes = set()
        failed_node = None
        try:
            for number in range(len(history) + 1, ceiling + 1):
                self.providers.check()
                directory = folder / f"attempt_{number:02d}"
                directory.mkdir()
                round_label = f"{number}（实测改善延长）" if number > limit else f"{number}/{limit}"
                self.log(f"{controller.name if controller else gate.name} · 校验轮次 {round_label}")
                if previous is not None:
                    for nid in loop.retries[previous["repair_key"]]:
                        scope.pop(nid, None)
                    self._write_result(directory / "previous_validation.json", previous)
                visited, used = set(), set()

                def execute_required(nid):
                    nonlocal failed_node
                    if (nid != gate.id and nid not in members) or nid in visited:
                        return None
                    visited.add(nid)
                    self.providers.check()
                    enabled, pending = self.graph.execution_state(nid, scope)
                    for switch in pending:
                        execute_required(switch)
                    if pending:
                        enabled, _ = self.graph.execution_state(nid, scope)
                    if enabled is False:
                        return None
                    for dep in self.graph.dependencies(nid, (), scope):
                        execute_required(dep)
                    if nid in members:
                        used.add(nid)
                    if nid != gate.id and nid in scope:
                        return scope[nid]
                    failed_node = nid
                    node = gate if nid == gate.id else self.graph.nodes[nid]
                    inputs = self.graph.inputs(nid, scope)
                    if nid not in prevalidated:
                        validate(self.graph, [nid], self.config, self.demo, runtime_results=scope, cache=self.cache)
                    if previous is not None:
                        inputs[PREVIOUS_VALIDATION] = previous
                        if nid == previous["repair_node"] and node.kind == "ai_recognize" and node.params.get("retain_previous_plan"):
                            inputs["planning_feedback"] = {"previous_plan": {
                                key: current[nid][key] for key in node.params["outputs"]
                            }}
                    if nid != gate.id:
                        working_nodes.add(nid)
                        self.status(nid, "running", None)
                    self._analysis.result = None
                    self.providers.reset_billing(demo=self.demo)
                    step = directory / nid
                    step.mkdir()
                    result = self._run_step(node, inputs, scope, step)
                    failed_node = None
                    if nid != gate.id:
                        scope[nid] = result
                    return result

                try:
                    result = execute_required(gate.id)
                except StageValidationFailed as error:
                    result = error.result
                if result is None:
                    return None, {}
                verdict = result["validation"]
                last_verdict = history[-1]["validation"] if history else {}
                improved = measured_progress(last_verdict.get("repair_measurements"), verdict.get("repair_measurements"))
                attempt = {"number": number, "validation": verdict, "directory": str(directory),
                           "billing": result.get("billing"), "measured_improvement": improved}
                if number >= REVIEW_AFTER_ATTEMPT and not verdict["passed"]:
                    assessment = "原生指标改善且无新增问题" if improved else "未检测到持续改善"
                    attempt["strategy_assessment"] = assessment
                    self.log(f"{gate.name} · 第 {number} 轮策略评估：{assessment}")
                attempts.append(attempt)
                history.append(attempt)
                self._write_result(directory / "validation.json", attempt)
                if controller and publish:
                    self.status(controller.id, "running", {"work_items": self._review_items({"validation_loop": {"attempts": attempts}})})
                    for nid in loop.relays:
                        self.status(nid, "running", {"out": verdict})
                current = {nid: scope[nid] for nid in used}
                if verdict["passed"]:
                    result["validation_loop"] = {"attempts": attempts, "stop_reason": "校验通过"}
                    self._write_result(folder / "result.json", result)
                    for nid in loop.members:
                        value = current.get(nid)
                        self.status(nid, self.completion_state(value) if value is not None else "skipped",
                                    value if publish else None)
                    working_nodes.clear()
                    return result, current

                details = {"attempts": list(attempts)}
                self._write_result(folder / "attempts.json", details)
                self.status(gate.id, "running", {"validation_loop": details})
                if number >= ceiling:
                    stop = "已达到最大校验轮数"
                elif not improved and (number >= REVIEW_AFTER_ATTEMPT or (adaptive and number >= limit)):
                    stop = "未检测到持续改善，停止当前修复策略"
                elif number >= limit and not adaptive:
                    stop = "已达到设定校验轮数"
                elif verdict["repair_key"] not in loop.retries:
                    stop = "需要补充证据" if verdict["status"] == "needs_evidence" else "未指定可执行的修复入口"
                else:
                    evidence = self.graph.inputs(gate.id, scope)
                    signature = evidence_fingerprint([current, evidence], self.run_dir)
                    stop = "连续两轮产物与检测证据相同" if signature == fingerprint else ""
                    fingerprint = signature
                if stop:
                    result["validation_loop"] = {**details, "stop_reason": stop}
                    self._write_result(folder / "result.json", result)
                    raise StageValidationFailed(gate, result)
                previous = verdict
                if adaptive:
                    previous = {**verdict, "recent_attempts": [
                        {"number": item["number"], "findings": item["validation"]["findings"][:3],
                         "measurements": item["validation"]["repair_measurements"]}
                        for item in attempts[-3:]
                    ]}
        finally:
            for nid in working_nodes:
                state = "cancelled" if self.cancelled.is_set() else "error" if nid == failed_node else "skipped"
                self.status(nid, state, None)

    def _run_foreach(self, loop, body, inputs, results, folder, prevalidated, reviews):
        sources = asset_items(inputs["array"])
        count = loop.params["count"]
        if count:
            sources = sources[:count]
        pending_steps = {nid: {"name": self.graph.nodes[nid].name, "kind": self.graph.nodes[nid].kind,
                               "parameters": dict(self.graph.nodes[nid].params), "state": "idle"}
                         for nid in body}
        items = [{"index": index, "element": source, "state": "idle",
                  "directory": str(folder / f"item_{index:04d}"), "nodes": pending_steps}
                 for index, source in enumerate(sources)]
        states = {}
        reviewers = {nid: owner for owner, review in reviews.items() for nid in review.owned(owner)}
        self.status(loop.id, "running", {"work_items": list(items)})
        try:
            for index, source in enumerate(sources):
                self.providers.check()
                item = {**items[index], "state": "running"}
                directory = Path(item["directory"])
                directory.mkdir()
                label = f"{loop.name} [{index + 1}/{len(items)}]"
                self.log(f"{label} {source}")
                scope = {**results, loop.id: {"array_element": source, "array_index": index}}
                steps = dict(pending_steps)

                def update_item(state, **details):
                    items[index] = {**item, "state": state, "nodes": dict(steps), **details}
                    self.status(loop.id, "running", {"work_items": list(items)})

                update_item("running")
                try:
                    members = set(body)
                    skipped = set()
                    blocked = set()
                    upstream = {dep for member in body for dep in self.graph.dependencies(member)}
                    review_cache = {nid: (None, (owner,)) for owner, review in reviews.items()
                                    for nid in {owner, review.gate}}

                    def execute_required(nid):
                        nid = reviewers.get(nid, nid)
                        if nid in scope or nid in skipped or nid not in members:
                            return
                        self.providers.check()
                        cache = dict(review_cache)
                        enabled, pending = (True, ()) if nid in reviews else self.graph.execution_state(nid, scope, cache)
                        for switch in pending:
                            execute_required(switch)
                        if pending:
                            enabled, _ = self.graph.execution_state(nid, scope, dict(review_cache))
                        if enabled is False:
                            skipped.add(nid)
                            steps[nid] = {**steps[nid], "state": "skipped"}
                            states.setdefault(nid, ("skipped", None))
                            return
                        review = reviews.get(nid)
                        deps = review.external if review else self.graph.dependencies(nid, (), scope)
                        for dep in deps:
                            execute_required(dep)
                        if any(reviewers.get(dep, dep) in blocked for dep in deps):
                            blocked.add(nid)
                            skipped.add(nid)
                            steps[nid] = {**steps[nid], "state": "skipped"}
                            states.setdefault(nid, ("skipped", None))
                            if review:
                                review_cache[nid] = (False, ())
                                review_cache[review.gate] = (False, ())
                            return
                        accepted = self._run_iteration_step(
                            nid, scope, directory, steps, states, update_item, prevalidated, review
                        )
                        if not accepted:
                            skipped.add(nid)
                            if review:
                                blocked.add(nid)
                        if review:
                            review_cache[nid] = (accepted, ())
                            review_cache[review.gate] = (accepted, ())

                    for nid in body:
                        if nid not in upstream:
                            execute_required(nid)
                    update_item("done")
                except Exception as exc:
                    state = "cancelled" if self.cancelled.is_set() or isinstance(exc, Cancelled) else "error"
                    message = self.config.redact(str(exc))
                    update_item(state, error=message)
                    self.log(f"{label} {message}")
                    self.providers.check()
                    if isinstance(exc, (Cancelled, BudgetExceeded)):
                        raise
                finally:
                    self._write_result(directory / "work_item.json", items[index])
        finally:
            summary = {"work_items": list(items), "failed_count": sum(item["state"] == "error" for item in items)}
            self._write_result(folder / "result.json", summary)
            for nid, (state, result) in states.items():
                self.status(nid, state, result)
        return summary

    def _run_iteration_step(self, nid, scope, directory, steps, states, update_item, prevalidated, review=None):
        node = self.graph.nodes[nid]
        inputs = {} if review else self.graph.inputs(nid, scope)
        step = {**steps[nid], "inputs": inputs}
        steps[nid] = {**step, "state": "running"}
        update_item("running")
        self._analysis.result = None
        self.providers.reset_billing(demo=self.demo)
        self.status(nid, "running", None)
        step_dir = directory / nid
        try:
            if nid not in prevalidated and not review:
                validate(self.graph, [nid], self.config, self.demo, runtime_results=scope, cache=self.cache)
            step_dir.mkdir()
            if review:
                result, approved = self._run_review(node, review, scope, step_dir, prevalidated, publish=False)
                scope.update(approved)
                for member in review.owned(nid):
                    if member in approved:
                        steps[member] = {**steps[member], "state": self.completion_state(approved[member]),
                                         "result": approved[member]}
                    else:
                        steps[member] = {**steps[member], "state": "skipped"}
            else:
                result = self._run_step(node, inputs, scope, step_dir)
        except Exception as exc:
            state = "cancelled" if self.cancelled.is_set() or isinstance(exc, Cancelled) else "error"
            result = self._error_result(node, exc)
            steps[nid] = {**step, "state": state, "result": result}
            states[nid] = state, result
            self.status(nid, state, result)
            raise
        if result is None:
            steps[nid] = {**step, "state": "skipped"}
            states.setdefault(nid, ("skipped", None))
            self.status(nid, "skipped", None)
            return False
        scope[nid] = result
        state = self.completion_state(result)
        steps[nid] = {**step, "state": state, "result": result}
        if states.get(nid, (None,))[0] != "error":
            states[nid] = state, None
        self.status(nid, state, None)
        return True

    def execute_node(self, node, inputs, results, folder, pinned=None):
        params = self.graph.resolved_parameters(node)
        if params is not node.params:
            node = replace(node, params=params)
        if node.kind in NODE_PROVIDERS:
            node = replace(node, params=resolve_profile(node.kind, node.params, self.config))
        parameters = {key[6:]: value for key, value in inputs.items() if key.startswith("param_")}
        inputs = {key: value for key, value in inputs.items() if not key.startswith("param_")}
        if node.kind in SKILL_NODES and node.params["skill_files"]:
            inputs["agent_skill_text"] = skill_context(node.params["skill_files"])
        if parameters:
            node = replace(node, params={**node.params, **parameters})
            if node.kind in TOOLS and any(
                edge.source == node.id and edge.output == "report"
                and self.graph.nodes[edge.target].kind == "ai_validate"
                for edge in self.graph.edges
            ):
                try:
                    TOOLS[node.kind].parameters(node.params)
                except ValueError as exc:
                    return {"report": {"passed": False, "stage": node.kind,
                                       "failure": str(exc), "attempted_parameters": parameters}}
        if node.ai_cap and node.ai_cap["enabled"]:
            self.providers.reset_billing(demo=self.demo)

            def analysis_status(detail):
                self._analysis.result = detail
                self.status(node.id, "running", {"ai_cap": detail})

            return run_capped(node, inputs, planning_root(self.cache_root, self.output, node.id), self.providers,
                              lambda p, native_inputs: self._execute_native(replace(node, params=p), native_inputs, results, folder),
                              demo=self.demo, pinned=pinned, log=self.log, analysis_status=analysis_status)
        if node.ai_cap:
            detail = {"source": "bypass", "parameters": {}}
            self._analysis.result = detail
            self.status(node.id, "running", {"ai_cap": detail})
            self.log(f"{node.name} · 已旁路 AI 输入分析")
            return {**self._execute_native(node, inputs, results, folder), "ai_cap": detail}
        return self._execute_native(node, inputs, results, folder)

    def _execute_native(self, node, inputs, results, folder):
        is_ai = node.kind in AI_KINDS
        if is_ai:
            self.providers.reset_billing(demo=self.demo)
        elif PREVIOUS_VALIDATION in inputs and node.kind != "mesh_collar_flow":
            inputs = {key: value for key, value in inputs.items() if key != PREVIOUS_VALIDATION}
        hit = False
        iterations = {nid: {"source": value["array_element"], "index": value["array_index"]}
                      for nid, value in results.items() if self.graph.nodes[nid].kind == "foreach"
                      and "array_element" in value and "array_index" in value}

        # Paid panel models depend on the image bytes and native options. The
        # ForEach element directory is recreated under a new run on each retry.
        if node.kind == "tripo" and any(n.kind in ("garment_panel_jobs","garment_native_jobs") for n in self.graph.nodes.values()):
            iterations = {}

        def cached(evidence, compute):
            nonlocal hit

            def completed():
                if is_ai and not self.demo:
                    self.config.key(node.provider)
                result = compute()
                self.providers.check()
                return result
            result, hit = self.cache.resolve(node, {"input": evidence, "iterations": iterations}, folder, completed)
            return result

        kind = node.kind
        backend = select_backend(kind, node.params, self.log)
        backend_options = {"backend": backend} if backend else {}
        compute = lambda: self._execute_node(node, inputs, results, folder, **backend_options)
        if kind == "asset_normalize" and not self.demo:
            result = run_normalization(node.params, inputs, folder, self.providers, self.cancelled, self.log, cached=cached)
        elif kind == "mesh_import":
            evidence = self.mesh_import_evidence(node.params, inputs, folder)
            result = cached(evidence, compute) if evidence is not None else compute()
        elif kind == "tripo" and not TRIPO_OPERATIONS[node.params["operation"]].creates_task:
            result = compute()
        elif is_ai or kind in GEOMETRY_KINDS or kind in TOOLS and kind not in (
            "omniPath", "cloth_export", "deformable_surface_check",
            "usd_asset_convert", "surface_physx", "usd_delivery_readback", "write"
        ):
            evidence = inputs
            if kind == "ai_validate":
                names = {key: self.graph.nodes[nid].name for key, nid in node.params["recovery_points"].items()}
                evidence = {**inputs, "recovery_names": names}
            if backend:
                evidence = {"inputs": evidence, "geometry_backend": backend}
            result = cached(evidence, compute)
        else:
            result = compute()
        if hit:
            self.log(f"{node.name} · 缓存命中")
        if is_ai:
            result["billing"] = {"amount": 0, "currency": "USD", "demo": self.demo} if hit else self.providers.billing
        return result

    def mesh_import_evidence(self, params, inputs, folder):
        from .cloth_source import local_raw
        from .nucleus import authority
        from .tool_worker import run_worker

        source = inputs.get("asset_source", inputs)
        if "asset_files" in source:
            return source
        if location := source.get("omni_path"):
            credentials = self.config.nucleus.get(authority(location["uri"]))
            metadata = run_worker("mesh_source_signature", {"omni_path": location}, params, folder / "source_stat",
                                  credentials, self.cancelled, self.log)
            file = metadata.get("file", {})
            supported = Path(metadata["uri"]).suffix.lower() in (".obj", ".fbx")
            return {"source": metadata} if supported and "modified" in file and "size" in file else None
        path = Path(source.get("file_path", params["file"])).expanduser().resolve()
        if params["raw_asset"]:
            path, _ = local_raw(path, params["relative_file"])
        return {"file": str(path)} if path.suffix.lower() in (".obj", ".fbx") else None

    def _execute_node(self, node, inputs, results, folder, *, backend=None):
        p = node.params
        kind = node.kind
        if kind in ("begin", "end", "foreach", "exec_gate", "global_variables"):
            return {}
        if kind == "image_input":
            return {"images": list(p["files"])}
        if kind == "text_input":
            return {"text": p["text"]}
        if kind == "file_path":
            return {"file_path": str(Path(p["file_path"]).expanduser().resolve())}
        if kind == "agent_skill":
            return {"document": markdown(p["file"])}
        if kind == "variable_get":
            binding = self.graph.variable_binding(node)
            return {"value": results[binding["source"]][binding["output"]]}
        if kind == "switch":
            return {"value": inputs.get(self.graph.switch_selection(node, results))}
        if kind == "exec_switch":
            return {"branch": BRANCH_OUTPUTS[self.graph.switch_selection(node, results)]}
        if kind == "ai_validate":
            return stage_verdict(node, inputs, self.providers, self.demo, self.graph)
        if kind == "task_supervisor":
            return evidence_check(node, inputs)
        if kind == "ai_recognize":
            return recognize(p, inputs, self.providers, self.demo)
        if kind == "path_switch":
            port = PATH_SWITCH_INPUTS[p["source"]]
            return {"asset_source": {port: inputs[port]}}
        if kind == "foreach_manager":
            return {"work_items": inputs["work_items"]}
        if kind == "null":
            return {"out": inputs["in"]}
        if kind == "asset_normalize":
            if self.demo:
                raise ValueError("资产归一化必须调用 AI，请切换到 API 实时模式")
            return run_normalization(p, inputs, folder, self.providers, self.cancelled, self.log)
        if kind == "tripo":
            if self.demo:
                raise ValueError("Tripo 需要 API 实时模式")
            from .tripo import GARMENT_DETAIL_OPTIONS, GARMENT_PART_OPTIONS, P2_MULTIVIEW_OPTIONS, native_options
            options = native_options(p)
            garment = (p["operation"] == "image-to-model" and options in (GARMENT_DETAIL_OPTIONS, GARMENT_PART_OPTIONS)
                       and any(n.kind in ("garment_reference","garment_design_input","furniture_raw_study") for n in self.graph.nodes.values()))
            atlas_part = (p["operation"] in ("image-to-model", "multiview-to-model") and options.get("model") == P2_MULTIVIEW_OPTIONS["model"]
                          and options.get("texture_quality") == "standard"
                          and any(e.source == node.id and self.graph.nodes[e.target].kind == "hinge_parts_assemble"
                                  for e in self.graph.edges))
            if garment or atlas_part:
                from .garment_budget import GarmentCampaign, item_key
                campaign = GarmentCampaign()
                run = uuid4().hex
                reserve = 1.10 if atlas_part else .70 if inputs.get("reference_plan",{}).get("infer") else .60
                cap = campaign.open(run, "tripo:"+item_key(self.graph), reserve, per_item=False)
                budget = RunBudget(cap)
                provider = Providers(self.config, self.cancelled, self.log, budget)
                try:
                    return provider.tripo(p, inputs, folder)
                finally:
                    provider.finish_billing()
                    summary = budget.snapshot()
                    campaign.close(run, summary)
                    self._write_result(folder/"tripo_billing.json", summary)
                    self.providers.record_billing({"billing":provider.billing})
            return self.providers.tripo(p, inputs, folder)
        if kind in GENERATION_KINDS:
            text = "\n".join(filter(None, [inputs.get("text", ""), p.get("prompt", "")])).strip()
            if kind == "prompt_ai" and (context := document_context(inputs)):
                text = "\n\n".join(filter(None, (text, context)))
            images = inputs.get("images", [])
            if not text and not images:
                raise ValueError(f"{node.name}: 提示词与参考图均为空")
            if PREVIOUS_VALIDATION in inputs:
                feedback = json.dumps(inputs[PREVIOUS_VALIDATION], ensure_ascii=False)
                text += "\n\n上一轮 AI 校验反馈（用于本轮修复）\n" + feedback
            if self.demo:
                # Cancellation remains responsive during procedural example generation.
                if self.cancelled.wait(.45):
                    self.providers.check()
                self.log("演示模式：使用程序生成的示例，不调用外部 API")
                if kind == "prompt_ai":
                    return {"text": text or "Terracotta woven linen draped over a cube, isolated asset, realistic fabric folds."}
                if kind in IMAGE_GENERATORS:
                    paths = []
                    for i in range(int(p["count"])):
                        self.providers.check()
                        path = folder / f"demo_image_{i+1:02}.png"
                        draw_sample(path, i)
                        paths.append(str(path))
                    return {"images": paths, "demo": True}
                path = folder / "demo_cloth.obj"
                write_obj(path)
                return {"model": {"path": str(path), "provider": "Procedural demo", "demo": True}}
            if kind == "prompt_ai":
                return {"text": self.providers.prompt(p, text, images)}
            if kind == "text_to_image":
                self.config.key("OpenAI")
                # For an unpriced image route, stop before spending on prompt preparation.
                if self.providers.budget and self.providers.budget.limit is not None:
                    from .billing import image_reservation
                    if image_reservation(self.config.bases["OpenAI"], p["image_model"], p["size"], p["quality"], p["count"], "", []) is None:
                        self.providers.require_unlimited("OpenAI 图片生成")
                prompt = self.providers.prompt({**p, "instruction": IMAGE_PROMPT_INSTRUCTION}, text, []).strip()
                image_params = {"model": p["image_model"], "mode": "text", "count": p["count"],
                                "size": p["size"], "quality": p["quality"]}
                return {"images": self.providers.images(image_params, prompt, [], folder), "prompt": prompt}
            if kind == "image_generate":
                return {"images": self.providers.images(p, text or "Create an isolated 3D asset reference of the object in the input images.", images, folder)}
            return {"model": self.providers.model(p, text, images, folder)}
        if kind == "model_input":
            if p.get("source_mode", "node") == "file":
                return {"model": {"path": str(Path(p["file"]).resolve()), "provider": "Local file", "demo": False}}
            return {"model": results[p["source_node"]]["model"]}
        backend_options = {"backend": backend} if backend else {}
        if kind in GEOMETRY_KINDS:
            return {"model": process_geometry(kind, inputs["model"], p, folder, self.cancelled, self.log, **backend_options)}
        if kind in TOOLS:
            repair = kind == "mesh_collar_flow" and PREVIOUS_VALIDATION in inputs
            if repair:
                inputs = {key: value for key, value in inputs.items() if key != PREVIOUS_VALIDATION}
            return run_base_tool(kind, inputs, p, folder, cancelled=self.cancelled, log=self.log,
                                 nucleus_credentials=self.config.nucleus, repair=repair, **backend_options)
        if kind == "omniLibPreview":
            location = inputs.get("omni_path")
            return {"preview_uri": location["uri"]} if location else {}
        if kind == "mesh_preview":
            return {}
        if kind == "surface_physics":
            return {"asset": {"model": inputs["model"], "category": "deformable_surface", "physics": dict(p)}}
        if kind == "export_asset":
            return {"package": export_package(inputs["asset"], p, folder)}
        raise ValueError(f"不支持的节点: {kind}")
