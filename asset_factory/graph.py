"""Serializable, typed DAG. This module deliberately has no Qt dependency."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import copy
import json
from pathlib import Path
import re
import uuid

from .base_specs import CLOTH_EXPORT_FORMATS, CLOTH_EXPORT_OPTIONAL, TOOLS, migrate_mesh_parameters
from .billing import billing_path_id, usd
from .ai_cap import settings as cap_settings
from .nucleus import normalize_uri
from .recognition import OUTPUT_TYPES, SKILL_NODES, output_schema, workflow_skill_path
from .tripo import OPERATIONS, input_reference


DEFAULT_IMAGE_MODEL = "gpt-image-1.5"
IMAGE_DEFAULTS = {"count": 1, "size": "1024x1024", "quality": "medium", "prompt": ""}
CATEGORIES = ("deformable", "rigid", "particle")
PROJECT_SUFFIX = ".ozoo"
LEGACY_PROJECT_SUFFIX = ".1011"
PARAMETER_TYPES = {kind: name for name, kind in OUTPUT_TYPES.items() if isinstance(kind, type)}
PARAMETER_TYPES[float] = "number"
VARIABLE_TYPES = frozenset({"model", "report", "document", "image", *OUTPUT_TYPES})
NULL_TYPES = VARIABLE_TYPES | {"omni_path", "file_path", "asset_files", "asset_source", "asset", "package", "work_items"}
GLOBAL_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def parameter_reference(value):
    return value[1:] if isinstance(value, str) and value.startswith("@") and GLOBAL_NAME.fullmatch(value[1:]) else None

PATH_SWITCH_INPUTS = {0: "file_path", 1: "omni_path"}
BOUNDARY_KINDS = frozenset({"begin", "end"})
LOOP_OUTPUTS = frozenset({"exec", "array_element", "array_index"})
BRANCH_OUTPUTS = {"true": "exec_true", "false": "exec_false"}
GATE_LANES = ("exec_a", "exec_b")
EXECUTION_INPUTS = frozenset({"exec", *GATE_LANES})
EXECUTION_OUTPUTS = frozenset({"exec", "completed", *GATE_LANES, *BRANCH_OUTPUTS.values()})
VIEW_BINDINGS = {
    "foreach_manager": ("work_items", "foreach"),
    "omniLibPreview": ("omni_path", "omniPath"),
    "mesh_preview": ("model", None),
}


def view_output(owner, viewer_kind, output=None):
    port, owner_kind = VIEW_BINDINGS[viewer_kind]
    if owner_kind is not None:
        return port if owner.kind == owner_kind and output in (None, port) else None
    if owner.kind == "tripo" and not model_source(owner):
        return None
    return next((name for name, datatype in owner.output_ports.items()
                 if datatype == "model" and output in (None, name)), None)


def model_source(node):
    if node.kind == "model_generate":
        return True
    if node.kind == "tripo":
        operation = OPERATIONS.get(node.params["operation"])
        return operation is not None and operation.output in ("model", "query")
    return False


@dataclass(frozen=True)
class NodeSpec:
    title: str
    subtitle: str
    color: str
    icon: str
    stage: str
    inputs: dict[str, str]
    outputs: dict[str, str]
    defaults: dict
    executable: bool = True
    execution_input: bool = True
    execution_output: bool = True

    @property
    def input_ports(self):
        return {"exec": "exec", **self.inputs} if self.executable and self.execution_input else dict(self.inputs)

    @property
    def output_ports(self):
        return {"exec": "exec", **self.outputs} if self.executable and self.execution_output else dict(self.outputs)


SPECS = {
    "begin": NodeSpec("Begin", "执行开始 · REQUIRED", "#86b99f", "▶", "control", {}, {}, {}, execution_input=False),
    "end": NodeSpec("End", "执行结束 · REQUIRED", "#cc8c83", "■", "control", {}, {}, {}, execution_output=False),
    "foreach": NodeSpec("ForEach", "循环执行", "#d0ad89", "↻", "control",
                        {"array": "asset_source", "validation": "report"},
                        {"completed": "exec", "array_element": "file_path", "array_index": "integer",
                         "work_items": "work_items"}, {"count": 0}),
    "foreach_manager": NodeSpec("ForEach Manager", "逐项任务检查", "#d0ad89", "▤", "control",
                                {"work_items": "work_items"}, {}, {}, executable=False),
    "null": NodeSpec("Null", "连线转接点", "#c7a467", "·", "control", {}, {}, {"datatype": "report"}, executable=False),
    "image_input": NodeSpec("图片输入", "IMAGE INPUT", "#72a9ce", "▧", "art", {}, {"images": "image"}, {"files": []}, executable=False),
    "text_input": NodeSpec("文本输入", "TEXT INPUT", "#b8a0db", "T", "art", {}, {"text": "text"}, {"text": "A soft terracotta linen cloth draped over a low cube, natural folds, woven fabric, isolated on a neutral background, studio lighting, no extra objects."}, executable=False),
    "file_path": NodeSpec("File Path 本地路径", "LOCAL FILE PATH", "#86b6ce", "▧", "physics", {}, {"file_path": "file_path"}, {"file_path": ""}, executable=False),
    "agent_skill": NodeSpec("AgentSkill 文件", "AGENT SKILL", "#b8a0db", "S", "art", {},
                            {"document": "document"}, {"file": ""}, executable=False),
    "ai_recognize": NodeSpec("AI 识别", "AI RECOGNITION / PLANNING", "#b8a0db", "✧", "art",
                             {"document": "document", "text": "text", "model": "model",
                              "images": "image", "report": "report"}, {"model": "model"},
                             {"provider": "OpenAI", "model": "gpt-6.2-sol", "api_profile": "sol_high",
                              "instruction": "", "effort": "", "outputs": {}, "offline_outputs": None}),
    "ai_validate": NodeSpec("AI 阶段校验", "AI SUPERVISION", "#78cbbb", "✓", "art",
                            {"report": "report", "secondary": "report", "provenance": "report", "construction": "report", "images": "image",
                             "document": "document", "text": "text"},
                            {"validation": "report"},
                            {"provider": "OpenAI", "model": "gpt-6.2-sol", "api_profile": "sol_medium",
                             "effort": "", "instruction": "", "recovery_points": {}, "retry_attempts": 1,
                             "continue_on_progress": False,
                             "report_checks": [], "offline_verdict": None}),
    "task_supervisor": NodeSpec("全局监督", "TASK SUPERVISION", "#e0ab72", "↻", "control",
                                {"report": "report", "required": "boolean", "requested": "array"},
                                {"report": "report"},
                                {"planner": "", "revisable": [], "retained_field": "", "max_revisions": 2}),
    "exec_switch": NodeSpec("Switch 执行分支", "BOOLEAN BRANCH", "#d0ad89", "⇄", "control",
                            {"condition": "boolean"}, {port: "exec" for port in BRANCH_OUTPUTS.values()},
                            {"condition": False}, execution_output=False),
    "exec_gate": NodeSpec("Gate 执行汇合", "EXECUTION GATE", "#86b99f", "⇥", "control",
                          dict.fromkeys(GATE_LANES, "exec"), dict.fromkeys(GATE_LANES, "exec"), {},
                          execution_input=False),
    "switch": NodeSpec("Switch 策略切换", "BOOLEAN SELECT", "#d0ad89", "⇄", "control",
                       {"condition": "boolean"}, {}, {"datatype": "model", "condition": False}, executable=False),
    "variable_get": NodeSpec("项目变量", "GET VARIABLE", "#b19bd1", "◇", "control", {}, {},
                             {"variable": "", "datatype": "text"}, executable=False),
    "global_variables": NodeSpec("全局变量", "PROJECT GLOBAL VARIABLES", "#b19bd1", "＠", "control",
                                 {}, {}, {"values": {}}, executable=False),
    "path_switch": NodeSpec("Switch", "ASSET SOURCE", "#d0ad89", "⇄", "physics",
                            {port: port for port in PATH_SWITCH_INPUTS.values()},
                            {"asset_source": "asset_source"}, {"source": 0}, executable=False),
    "prompt_ai": NodeSpec("AI 提示词", "PROMPT ASSISTANT", "#b8a0db", "✧", "art", {"text": "text", "images": "image", "document": "document"}, {"text": "text"}, {"provider": "Claude", "model": "claude-sonnet-4-5", "effort": "", "instruction": "Describe the object as a precise English prompt for 3D asset generation. Preserve material, shape and scale. Return only the prompt."}),
    "image_generate": NodeSpec("图片生成", "IMAGE GENERATION", "#cdab68", "✧", "art",
                               {"text": "text", "images": "image"}, {"images": "image"},
                               {"provider": "OpenAI", "model": DEFAULT_IMAGE_MODEL, "mode": "auto", **IMAGE_DEFAULTS}),
    "text_to_image": NodeSpec("文生图", "TEXT TO IMAGE", "#cdab68", "✧", "art",
                               {"text": "text"}, {"images": "image"},
                               {"provider": "OpenAI", "model": "gpt-6.2-sol", "api_profile": "sol_high",
                                "effort": "high", "image_model": DEFAULT_IMAGE_MODEL, **IMAGE_DEFAULTS}),
    "model_generate": NodeSpec("3D 模型生成", "3D GENERATION", "#7eb4a1", "⬡", "art", {"text": "text", "images": "image"}, {"model": "model"}, {"provider": "Tripo", "model": "v2.5-20250123", "mode": "auto", "texture": True, "polycount": 30000, "prompt": "", "image_index": 0}),
    "tripo": NodeSpec("Tripo", "TRIPO OPENAPI V3", "#85b9a7", "⬡", "art",
                      {"text": "text", "images": "image", "model": "model", "task_id": "text",
                       "file_token": "text", "file_path": "file_path","reference_plan":"object"},
                      {"images": "image", "model": "model", "task_id": "text", "file_path": "file_path",
                       "file_token": "text", "report": "report"},
                      {"operation": "text-to-model", "prompt": "", "source": "", "options": {}}),
    "model_input": NodeSpec("美术资产引用", "ASSET BRIDGE", "#7eb4a1", "⬡", "physics", {}, {"model": "model"}, {"source_node": "", "source_mode": "node", "file": ""}, executable=False),
    "asset_normalize": NodeSpec("AI 资产归一化", "ASSET NORMALIZATION", "#c4a2d9", "✧", "physics",
                                {"target_file_path": "file_path", "asset_source": "asset_source"},
                                {"asset_files": "asset_files", "report": "report"},
                                {"target_file_path": "", "preset": "deformablecloth", "rules_file": "", "provider": "OpenAI", "model": "gpt-4.1", "effort": ""}),
    "remesh": NodeSpec("Remesh 重网格", "ISOTROPIC REMESH", "#7eaebc", "△", "physics", {"model": "model"}, {"model": "model"}, {"mode": "uniform", "size_mode": "relative", "target_size": 0.05, "iterations": 3, "smoothing": True, "feature_angle": 30.0, "reproject": True, "max_deviation": 0.01, "coarse_scale": 1.3}),
    "reduce": NodeSpec("Reduce 减面", "QUADRIC REDUCTION", "#93adcf", "▽", "physics", {"model": "model"}, {"model": "model"}, {"target_mode": "percentage", "keep_percent": 50.0, "target_count": 5000, "preserve_boundary": True, "boundary_weight": 1.0, "preserve_topology": True, "preserve_normal": True, "quality_threshold": 0.3, "planar_weight": 0.001}),
    "tetmesh": NodeSpec("TetMesh 四面体", "TETRAHEDRAL MESH", "#b49acb", "⬡", "physics", {"model": "model"}, {"model": "model"}, {"high_quality": True, "use_base_size": False, "base_size": 1.0, "use_max_scale": True, "max_tet_scale": 0.2, "radius_edge_ratio": 2.0, "min_dihedral": 5.0, "allow_surface_modification": True, "optimization": 3, "steiner_limit": 100000}),
    "coacd": NodeSpec("CoACD 凸分解", "COLLISION DECOMPOSITION", "#c8a26d", "◇", "physics", {"model": "model"}, {"model": "model"}, {"threshold": 0.05, "max_convex_hull": 32, "preprocess_mode": "auto", "preprocess_resolution": 50, "resolution": 2000, "mcts_nodes": 20, "mcts_iterations": 150, "mcts_max_depth": 3, "pca": False, "merge": True, "max_ch_vertex": 256, "seed": 0}),
    "polyhole": NodeSpec("PolyHole 补面", "POLYGON HOLE FILL", "#94b99c", "▱", "physics", {"model": "model"}, {"model": "model"}, {"max_hole_edges": 100, "prevent_self_intersection": True, "refine": False, "refine_edge_percent": 3.0}),
    "surface_physics": NodeSpec("可变形表面", "DEFORMABLE SURFACE", "#d08f74", "≈", "physics", {"model": "model"}, {"asset": "asset"}, {"preset": "Linen", "density": 250.0, "thickness": 0.001, "young_modulus": 500000.0, "poisson_ratio": 0.3, "friction": 0.5, "damping": 0.05, "scale": 1.0}),
    "export_asset": NodeSpec("资产打包", "ASSET PACKAGE", "#83a7bd", "↗", "physics", {"asset": "asset"}, {"package": "package"}, {"asset_name": "linen_surface", "format": "USD + JSON"}),
    "omniLibPreview": NodeSpec("OmniLibPreview", "NUCLEUS MESH PREVIEW", "#79afc3", "▧", "physics",
                               {"omni_path": "omni_path"}, {}, {}, executable=False),
    "mesh_preview": NodeSpec("3D Preview", "GEOMETRY PREVIEW", "#7cb19c", "▧", "physics",
                             {"model": "model"}, {}, {}, executable=False),
}

for kind, tool in TOOLS.items():
    SPECS[kind] = NodeSpec(
        tool.title, tool.subtitle, "#79afc3" if kind == "omniPath" else "#84b6a0",
        "↳" if kind == "omniPath" else "◇", "art" if kind.startswith("furniture_") else "physics",
        {name: "model" if kind == "hinge_parts_assemble" and name != "file_path" else "object" if name in ("pattern_plan","mechanism_plan") else "image" if name in ("images","closed_image","open_image") else "report" if name == "attachment" else "model" if name == "reference" or kind == "cloth_export" else "report" if name == "selection" else name for name in tool.inputs},
        {name: "array" if name == "pairs" else "image" if name == "images" else name for name in tool.outputs}, tool.defaults,
        executable=kind not in ("omniPath", "mesh_import"),
    )

NODE_DESCRIPTIONS = {
    "begin": "启动整条产线，将执行信号发送到下游。",
    "end": "等待当前产线的有效分支完成，标记整次运行结束。",
    "foreach": "逐项执行循环体，也可按校验结果重试并记录每轮任务。",
    "foreach_manager": "查看循环中每项任务的状态、输入和结果。",
    "null": "转接指定类型的数据，便于整理画布上的连线。",
    "image_input": "读取本地参考图片，供下游识别或生成。",
    "text_input": "向下游提供手动输入的文本或提示词。",
    "file_path": "向下游提供本机文件或目录的路径。",
    "agent_skill": "读取选定的技能 Markdown，可连到 AI 节点的文档输入。",
    "ai_recognize": "根据文档、图像、几何和报告生成配置好的结构化输出。",
    "ai_validate": "按检查项和文档复核阶段结果，决定放行或进入修复。",
    "exec_switch": "根据布尔条件只触发对应的执行分支。",
    "exec_gate": "「两路完成」等待 A 和 B 结束。「A 独立」与「B 独立」分别放行对应分支。",
    "task_supervisor": "把本轮失败证据回传给指定的 AI 任务规划，复用未受修订影响的结果并原位续跑。",
    "switch": "根据布尔条件从两个同类型的数据输入中选择一个。",
    "variable_get": "引用项目变量并输出它当前绑定的值。",
    "global_variables": "定义项目中的文本和路径值。文本参数填入 @变量名即可引用。",
    "path_switch": "从本机路径和 Nucleus 路径中选择一个资产来源。",
    "prompt_ai": "结合文本或参考图整理下游生成所需的提示词。",
    "image_generate": "按提示词和可选参考图生成图像。",
    "text_to_image": "用提示词模型整理文本，再由 OpenAI 图片模型生成图像。可在节点中填写提示词或连接上游文本。",
    "model_generate": "根据文本或参考图生成三维资产，可同时生成 PBR 材质。",
    "tripo": "调用 Tripo OpenAPI，生成图片或 3D 资产，编辑网格、设置贴图和动画并导出。连接任务 ID 可复用云端结果。",
    "model_input": "引用已有的生成结果或本地模型，供几何处理使用。",
    "asset_normalize": "按选定规则整理资产文件并生成目录大纲和检查报告。",
    "remesh": "以目标边长和曲率约束重新分布三角网格。",
    "reduce": "将网格简化到目标面数，可保留边界、拓扑和法线。",
    "tetmesh": "将闭合表面填充为四面体体网格，支持剖切检查内部结构。",
    "coacd": "将模型拆分成多个凸体，用于构建碰撞几何。",
    "polyhole": "修补符合边数限制的边界孔洞，可细化新增补片。",
    "surface_physics": "为表面模型设置密度、厚度、弹性和摩擦等仿真参数。",
    "export_asset": "将几何和物理配置打包为所选的交付格式。",
    "omniLibPreview": "查看 OmniPath 目录中的 FBX 和 OBJ 网格。",
    "mesh_preview": "在 3D 视口查看所连接的几何，可固定或设为参考。",
    **{kind: tool.description for kind, tool in TOOLS.items()},
}

PRESETS = {
    "Linen": {"density": 250.0, "thickness": 0.001, "young_modulus": 500000.0, "poisson_ratio": 0.3, "friction": 0.5, "damping": 0.05},
    "Cotton": {"density": 200.0, "thickness": 0.0008, "young_modulus": 200000.0, "poisson_ratio": 0.3, "friction": 0.6, "damping": 0.08},
    "Silk": {"density": 150.0, "thickness": 0.0003, "young_modulus": 100000.0, "poisson_ratio": 0.25, "friction": 0.3, "damping": 0.03},
    "Rubber sheet": {"density": 1100.0, "thickness": 0.003, "young_modulus": 1000000.0, "poisson_ratio": 0.45, "friction": 0.8, "damping": 0.12},
}


@dataclass
class Node:
    kind: str
    x: float = 0
    y: float = 0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    name: str = ""
    params: dict = field(default_factory=dict)
    ai_cap: dict | None = None
    parameter_ports: list[str] = field(default_factory=list)
    execute_import: bool = False

    def __post_init__(self):
        if self.kind == "markdown_input":
            self.kind = "agent_skill"
            if self.name == "Markdown 文档":
                self.name = ""
        elif self.kind in CLOTH_EXPORT_FORMATS:
            self.params = {**self.params, "format": CLOTH_EXPORT_FORMATS[self.kind]}
            self.kind = "cloth_export"
        if self.kind not in SPECS:
            raise ValueError(f"未知节点类型: {self.kind}")
        self.name = self.name or SPECS[self.kind].title
        self.params = migrate_mesh_parameters(self.kind, {**copy.deepcopy(SPECS[self.kind].defaults), **self.params})
        if self.kind in SKILL_NODES:
            files = self.params.setdefault("skill_files", [])
            if not isinstance(files, list) or any(not isinstance(file, str) or not file.strip() for file in files):
                raise ValueError("AgentSkill 需要 Markdown 文件路径列表")
        if self.kind == "ai_recognize":
            output_schema(self.params["outputs"])
        if self.kind in ("switch", "exec_switch") and type(self.params["condition"]) is not bool:
            raise ValueError("Switch 的默认条件需要布尔值")
        if self.kind in ("switch", "variable_get") and self.params["datatype"] not in VARIABLE_TYPES:
            raise ValueError("无效的变量或 Switch 类型")
        if self.kind == "null" and self.params["datatype"] not in NULL_TYPES:
            raise ValueError("无效的 Null 转接数据类型")
        if not set(self.parameter_ports) <= self.connectable_parameters.keys():
            raise ValueError("存在不支持的参数端口")
        if self.kind == "path_switch":
            self.params["source"] = {"local": 0, "nucleus": 1}.get(self.params["source"], self.params["source"])
        if self.kind == "omniPath":
            uri = self.params["uri"]
            self.params = {"uri": uri if parameter_reference(uri) else normalize_uri(uri, allow_empty=True)}
        if self.kind == "foreach":
            self.params.pop("mode", None)
        if self.ai_cap is not None:
            self.ai_cap = cap_settings(self.kind, self.ai_cap)

    def set_recovery_points(self, points):
        removed = self.params["recovery_points"].keys() - points.keys()
        self.params["recovery_points"] = points
        checks = self.params["report_checks"]
        if isinstance(checks, list):
            for check in checks:
                if isinstance(check, dict) and isinstance(repair := check.get("repair"), str) and repair in removed:
                    check["repair"] = ""

    @property
    def connectable_parameters(self):
        if self.kind in ("omniPath", "mesh_import"):
            return {}
        if self.kind not in TOOLS and self.kind not in ("remesh", "reduce", "polyhole", "tetmesh", "coacd"):
            return {}
        return {name: PARAMETER_TYPES[type(value)] for name, value in SPECS[self.kind].defaults.items()
                if type(value) in PARAMETER_TYPES and (self.kind, name) != ("cloth_export", "format")}

    @property
    def provider(self):
        return "Tripo" if self.kind == "tripo" else self.params.get("provider")

    @property
    def spec(self):
        spec = SPECS[self.kind]
        return replace(spec, executable=True) if self.kind == "mesh_import" and self.execute_import else spec

    @property
    def input_ports(self):
        ports = self.spec.input_ports
        if self.ai_cap is not None:
            ports["ai_context"] = "report"
        if self.kind == "switch":
            ports.update(true=self.params["datatype"], false=self.params["datatype"])
        if self.kind == "null":
            ports["in"] = self.params["datatype"]
        ports.update({f"param_{key}": self.connectable_parameters[key] for key in self.parameter_ports})
        return ports

    @property
    def output_ports(self):
        ports = self.spec.output_ports
        if self.kind == "ai_recognize":
            ports.update(output_schema(self.params["outputs"]))
        if self.kind in ("switch", "variable_get"):
            ports["value"] = self.params["datatype"]
        if self.kind == "null":
            ports["out"] = self.params["datatype"]
        return ports


@dataclass(frozen=True)
class Edge:
    source: str
    output: str
    target: str
    input: str

    @property
    def is_execution(self):
        return self.output in EXECUTION_OUTPUTS and self.input in EXECUTION_INPUTS


class Graph:
    def __init__(self, name="Untitled pipeline"):
        self.name = name
        self.category = "deformable"
        self.budget_usd: float | None = None
        self.billing_id: str | None = uuid.uuid4().hex
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.variables: dict[str, dict[str, str]] = {}
        self.groups: dict[str, dict] = {}
        self.mesh_reference: str | None = None
        self.ensure_boundaries()

    def ensure_boundaries(self):
        """Every pipeline owns exactly one persistent Begin and End."""
        ordinary = [node for node in self.nodes.values() if node.kind not in BOUNDARY_KINDS]
        for kind in ("begin", "end"):
            matches = [node for node in self.nodes.values() if node.kind == kind]
            if len(matches) > 1:
                raise ValueError(f"产线只能有一个 {SPECS[kind].title} 节点")
            if matches:
                continue
            x = (min(n.x for n in ordinary) - 340 if kind == "begin" else max(n.x for n in ordinary) + 340) if ordinary else (-340 if kind == "begin" else 340)
            nid = kind
            while nid in self.nodes:
                nid = "_" + nid
            self.nodes[nid] = Node(kind, x, min((n.y for n in ordinary), default=0), id=nid)

    def add(self, kind, x=0, y=0, **params):
        if kind in BOUNDARY_KINDS and any(n.kind == kind for n in self.nodes.values()):
            raise ValueError(f"{SPECS[kind].title} 是必需节点，不能重复添加")
        if kind in ("prompt_ai", "asset_normalize") and not {"provider", "model", "api_profile"} & params.keys():
            params["api_profile"] = "sol_medium"
        node = Node(kind, x, y, params=params)
        self.nodes[node.id] = node
        return node

    def connect(self, source, output, target, input, *, replace=False, move=None):
        if source == target:
            raise ValueError("不能连接节点自身")
        if source not in self.nodes or target not in self.nodes:
            raise ValueError("连接引用了不存在的节点")
        a, b = self.nodes[source].output_ports, self.nodes[target].input_ports
        if output not in a or input not in b:
            raise ValueError("端口不存在")
        if a[output] != b[input]:
            raise ValueError("端口类型不匹配")
        if move is not None and (move not in self.edges or (move.source, move.output) != (source, output)):
            raise ValueError("原连线已改变")
        edge = Edge(source, output, target, input)
        if edge in self.edges and (move is None or move == edge):
            return
        conflicts = [] if edge.is_execution and self.nodes[target].kind != "exec_gate" else [
            e for e in self.edges if e.target == target and e.input == input
        ]
        error = "输入端口已有连接，请先删除原连线"
        if conflicts and not replace:
            raise ValueError(error)
        original = self.edges
        self.edges = [e for e in original if e not in conflicts and e != move] + [edge]
        try:
            self.order()
        except ValueError:
            self.edges = original
            raise

    def insert_null(self, edge, x, y):
        if edge not in self.edges or edge.is_execution:
            raise ValueError("请在数据线上添加 Null")
        dot = self.add("null", x, y, datatype=self.nodes[edge.source].output_ports[edge.output])
        original = self.edges
        try:
            self.connect(edge.source, edge.output, dot.id, "in")
            self.connect(dot.id, "out", edge.target, edge.input, replace=True)
        except ValueError:
            self.edges = original
            del self.nodes[dot.id]
            raise
        for group in self.groups.values():
            if edge.source in group["members"] and edge.target in group["members"]:
                group["members"].append(dot.id)
                break
        return dot

    def define_variable(self, name, source, output):
        if not name.strip() or name in self.variables:
            raise ValueError("项目变量名称为空或已存在")
        node = self.nodes.get(source)
        datatype = node.output_ports.get(output) if node else None
        if datatype not in VARIABLE_TYPES:
            raise ValueError("请选择有效的数据输出")
        self.variables[name] = {"source": source, "output": output, "datatype": datatype}

    def global_values(self):
        values = {}
        for node in self.nodes.values():
            if node.kind != "global_variables":
                continue
            definitions = node.params["values"]
            if not isinstance(definitions, dict):
                raise ValueError(f"{node.name}: 全局变量须为名称到文本的 JSON 对象")
            for name, value in definitions.items():
                if not isinstance(name, str) or not GLOBAL_NAME.fullmatch(name) or not isinstance(value, str):
                    raise ValueError(f"{node.name}: 全局变量需要有效名称和文本值，可引用 @变量名")
                if name in values or name in self.variables:
                    raise ValueError(f"项目变量重名: @{name}")
                values[name] = value
        return values

    def resolved_parameters(self, node):
        if node.kind == "global_variables":
            self.global_values()
            return node.params
        if node.kind == "variable_get":
            return node.params
        references = {key: name for key, value in node.params.items() if (name := parameter_reference(value))}
        if not references:
            return node.params
        definitions = self.global_values()
        resolved = dict(node.params)
        for key, name in references.items():
            if not isinstance(node.spec.defaults.get(key), str):
                raise ValueError(f"{node.name} · {key}: 当前 @变量引用支持文本和路径参数")
            seen = set()
            while name:
                if name in seen:
                    raise ValueError(f"{node.name} · {key}: 全局变量 @{name} 形成循环引用")
                if name not in definitions:
                    raise ValueError(f"{node.name} · {key}: 未定义全局变量 @{name}")
                seen.add(name)
                resolved[key] = definitions[name]
                name = parameter_reference(resolved[key])
        return resolved

    def add_variable_reference(self, name, x=0, y=0):
        node = self.add("variable_get", x, y, variable=name, datatype=self.variables[name]["datatype"])
        node.name = name
        return node

    def remove_variable(self, name):
        del self.variables[name]
        for node in list(self.nodes.values()):
            if node.kind == "variable_get" and node.params["variable"] == name:
                self.remove(node.id)

    def variable_binding(self, node):
        binding = self.variables.get(node.params["variable"])
        if binding is None or binding["datatype"] != node.params["datatype"]:
            raise ValueError(f"{node.name}: 项目变量不存在或类型已更改")
        return binding

    def set_group(self, title, color, members, group_id=None):
        ids = list(dict.fromkeys(members))
        if not title.strip() or not re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            raise ValueError("节点组需要名称和有效的底色")
        if not ids or any(nid not in self.nodes for nid in ids):
            raise ValueError("请选择节点作为组成员")
        group_id = group_id or uuid.uuid4().hex[:10]
        for key, group in list(self.groups.items()):
            if key != group_id:
                group["members"] = [nid for nid in group["members"] if nid not in ids]
                if not group["members"]:
                    del self.groups[key]
        self.groups[group_id] = {"title": title.strip(), "color": color.lower(), "members": ids}
        return group_id

    def switch_selection(self, node, results):
        edge = next((e for e in self.edges if e.target == node.id and e.input == "condition"), None)
        if edge is not None:
            if results is None or edge.source not in results:
                return None
            value = results[edge.source].get(edge.output)
        else:
            value = node.params["condition"]
        if type(value) is not bool:
            raise ValueError(f"{node.name}: condition 需要布尔值")
        return "true" if value else "false"

    def remove(self, node_id):
        if node_id in self.nodes and self.nodes[node_id].kind in BOUNDARY_KINDS:
            return False
        for name, variable in list(self.variables.items()):
            if variable["source"] == node_id:
                self.remove_variable(name)
        self.nodes.pop(node_id, None)
        if node_id == self.mesh_reference:
            self.mesh_reference = None
        for group_id, group in list(self.groups.items()):
            if node_id in group["members"]:
                group["members"].remove(node_id)
            if not group["members"]:
                del self.groups[group_id]
        for node in self.nodes.values():
            if node.kind == "ai_validate":
                node.set_recovery_points({key: nid for key, nid in node.params["recovery_points"].items()
                                          if nid != node_id})
        self.edges = [e for e in self.edges if e.source != node_id and e.target != node_id]
        for node in self.nodes.values():
            if node.kind == "model_input" and node.params["source_node"] == node_id:
                node.params["source_node"] = ""
        return True

    def execution_state(self, node_id, results, cache=None):
        """Return (enabled, pending switches) for the node's execution paths."""
        if cache is None:
            cache = {}
        if node_id not in cache:
            incoming = [edge for edge in self.edges if edge.is_execution and edge.target == node_id]
            if self.nodes[node_id].kind in VIEW_BINDINGS:
                port = VIEW_BINDINGS[self.nodes[node_id].kind][0]
                owner = next((e.source for e in self.edges if e.target == node_id and e.input == port), None)
                if owner is not None:
                    cache[node_id] = self.execution_state(owner, results, cache)
                    return cache[node_id]
            if not incoming or self.nodes[node_id].kind == "end":
                cache[node_id] = (True, ())
            else:
                states = [self.execution_edge_state(edge, results, cache) for edge in incoming]
                pending = tuple(dict.fromkeys(switch for _, switches in states for switch in switches))
                if self.nodes[node_id].kind == "exec_gate":
                    # An inactive input cannot fulfill the two-lane barrier.
                    cache[node_id] = ((False, ()) if any(state is False for state, _ in states)
                                      else (None if pending else True, pending))
                else:
                    cache[node_id] = (None if pending else any(state for state, _ in states), pending)
        return cache[node_id]

    def execution_source(self, edge):
        """Follow an independent Gate output to its paired execution input."""
        seen = set()
        while edge.output in GATE_LANES and self.nodes[edge.source].kind == "exec_gate":
            lane = (edge.source, edge.output)
            if lane in seen:
                raise ValueError("Gate 独立执行通道形成循环")
            seen.add(lane)
            incoming = next((e for e in self.edges if (e.target, e.input) == lane and e.is_execution), None)
            if incoming is None:
                break
            edge = incoming
        return edge

    def execution_edge_state(self, edge, results, cache=None):
        edge = self.execution_source(edge)
        state, pending = self.execution_state(edge.source, results, cache)
        if state is True and edge.output in BRANCH_OUTPUTS.values():
            selection = results.get(edge.source, {}).get("branch")
            if selection is None:
                return None, (edge.source,)
            return selection == edge.output, ()
        return state, pending

    def active_edge(self, edge, pinned=(), results=None, execution_cache=None):
        if edge.target in pinned or edge.target not in self.nodes:
            return False
        if results is not None and edge.is_execution:
            state, _ = self.execution_edge_state(edge, results, execution_cache)
            return state is not False
        target = self.nodes[edge.target]
        if edge.input == "ai_context":
            return bool(target.ai_cap and target.ai_cap["enabled"])
        if target.kind == "switch" and edge.input in ("true", "false"):
            selected = self.switch_selection(target, results)
            return (selected is None and results is None) or edge.input == selected
        if target.kind == "path_switch":
            return edge.input == PATH_SWITCH_INPUTS.get(target.params["source"])
        return True

    def attach_view(self, owner, viewer):
        kind = self.nodes[viewer].kind
        port, _ = VIEW_BINDINGS[kind]
        output = view_output(self.nodes[owner], kind)
        if output is None:
            raise ValueError("预览节点需要匹配的数据源")
        self.connect(owner, output, viewer, port, replace=True)

    def view_bindings(self):
        """The data link identifies the node that owns each attached viewer."""
        for edge in self.edges:
            target = self.nodes[edge.target]
            binding = VIEW_BINDINGS.get(target.kind)
            if binding and edge.input == binding[0] and view_output(self.nodes[edge.source], target.kind, edge.output):
                yield edge.source, edge.target

    def is_feedback_edge(self, edge):
        return (edge.input == "validation" and self.nodes[edge.target].kind == "foreach"
                and any(e.source == edge.target and e.output == "exec" for e in self.edges))

    def dependencies(self, node_id, pinned=None, results=None, execution_cache=None):
        if pinned is not None and node_id in pinned:
            return []
        deps = [(self.execution_source(e) if e.is_execution else e).source
                for e in self.edges if e.target == node_id and not self.is_feedback_edge(e)
                and (pinned is None or self.active_edge(e, pinned, results, execution_cache))]
        node = self.nodes[node_id]
        if node.kind == "variable_get":
            deps.append(self.variable_binding(node)["source"])
        if node.kind == "model_input" and node.params.get("source_mode", "node") == "node" and node.params["source_node"]:
            dep = node.params["source_node"]
            if dep not in self.nodes or not model_source(self.nodes[dep]):
                raise ValueError(f"{node.name}: 请选择有效的 3D 模型节点")
            deps.append(dep)
        return deps

    def order(self, targets=None, pinned=None, results=None):
        self.ensure_boundaries()
        begin = next(n.id for n in self.nodes.values() if n.kind == "begin")
        end = next(n.id for n in self.nodes.values() if n.kind == "end")
        requested = None if targets is None else list(targets)
        if requested is not None and any(nid not in self.nodes for nid in requested):
            raise ValueError("目标节点不存在")
        complete = requested is None or end in requested
        ordinary = [nid for nid in self.nodes if nid not in (begin, end)]
        ordered, visited, active = [], set(), set()

        def visit(nid):
            if nid not in self.nodes:
                raise ValueError("目标节点不存在")
            if nid in active:
                raise ValueError("连接会产生循环依赖")
            if nid in visited:
                return
            active.add(nid)
            for dep in self.dependencies(nid, pinned, results):
                visit(dep)
            active.remove(nid)
            visited.add(nid)
            ordered.append(nid)

        if complete and pinned is not None:
            # Boundary markers must not revive ancestors pruned by a frozen node.
            ancestors = {dep for nid in ordinary for dep in self.dependencies(nid)}
            visit(begin)
            for nid in ordinary:
                if nid not in ancestors:
                    visit(nid)
            visited.add(end)
            return [nid for nid in self.order() if nid in visited]
        if complete or requested:
            visit(begin)
        for nid in (ordinary if complete else requested):
            visit(nid)
        if complete:
            visit(end)
        return ordered

    def inputs(self, node_id, results, pinned=()):
        inputs = {}
        optional = CLOTH_EXPORT_OPTIONAL if self.nodes[node_id].kind == "cloth_export" else set()
        for edge in self.edges:
            if (edge.target != node_id or edge.is_execution or self.is_feedback_edge(edge)
                    or not self.active_edge(edge, pinned, results)):
                continue
            values = results.get(edge.source, {})
            if edge.input in optional and values.get(edge.output) is None:
                continue
            if edge.output not in values:
                raise ValueError(f"{self.nodes[node_id].name}: 上游未提供 {edge.output}")
            inputs[edge.input] = values[edge.output]
        return inputs

    def to_dict(self):
        self.ensure_boundaries()
        nodes = []
        for node in self.nodes.values():
            data = asdict(node)
            if not node.parameter_ports:
                data.pop("parameter_ports")
            if not node.execute_import:
                data.pop("execute_import")
            if node.ai_cap is None:
                data.pop("ai_cap")
            if node.kind == "omniPath":
                uri = node.params["uri"]
                data["params"] = {"uri": uri if parameter_reference(uri) else normalize_uri(uri, allow_empty=True)}
            if node.kind == "ai_validate" and type(node.params["retry_attempts"]) is int and node.params["retry_attempts"] == 1:
                data["params"].pop("retry_attempts")
            if node.kind == "ai_validate" and node.params["continue_on_progress"] is False:
                data["params"].pop("continue_on_progress")
            if node.kind in SKILL_NODES and node.params["skill_files"] == []:
                data["params"].pop("skill_files")
            nodes.append(data)
        return {"schema": "1011USD/1", "name": self.name, "category": self.category,
                "nodes": nodes, "edges": [asdict(e) for e in self.edges],
                **({"variables": copy.deepcopy(self.variables)} if self.variables else {}),
                **({"billing_id": self.billing_id} if self.billing_id else {}),
                **({"budget_usd": self.budget_usd} if self.budget_usd is not None else {}),
                **({"mesh_reference": self.mesh_reference} if self.mesh_reference is not None else {}),
                **({"groups": copy.deepcopy(self.groups)} if self.groups else {})}

    def migrate_execution_edges(self, edges):
        """Contract obsolete execution pins on data sources in saved sessions.

        An old processing A -> data source -> processing B chain becomes A -> B.
        Execution lines starting or ending at a data-only source are discarded.
        """
        next_execution = {}
        for edge in edges:
            if edge.source not in self.nodes or edge.target not in self.nodes:
                raise ValueError("连接引用了不存在的节点")
            if edge.is_execution:
                next_execution.setdefault(edge.source, []).append(edge)

        def destinations(target, port, seen):
            if target in seen:
                raise ValueError("连接会产生循环依赖")
            if self.nodes[target].spec.executable:
                yield target, port
            else:
                for successor in next_execution.get(target, ()):
                    yield from destinations(successor.target, successor.input, seen | {target})

        for node in next_execution:
            if not self.nodes[node].spec.executable:
                list(destinations(node, "exec", set()))
        migrated = []
        for edge in edges:
            if not edge.is_execution:
                migrated.append(edge)
            elif self.nodes[edge.source].spec.executable:
                migrated.extend(Edge(edge.source, edge.output, target, port)
                                for target, port in destinations(edge.target, edge.input, {edge.source}))
        return migrated

    @classmethod
    def from_dict(cls, data, *, project_file=None):
        if data.get("schema") != "1011USD/1":
            raise ValueError("不支持的项目格式")
        graph = cls(data["name"])
        billing_id = data.get("billing_id")
        graph.billing_id = billing_id if isinstance(billing_id, str) and re.fullmatch(r"[0-9a-f]{32}", billing_id) else None
        if graph.billing_id is None and project_file:
            graph.billing_id = billing_path_id(project_file)
        limit = data.get("budget_usd")
        if limit is not None:
            amount = usd(limit)
            if amount is None or amount > 100000:
                raise ValueError("单次预算须在 $0–$100000 之间")
            graph.budget_usd = float(amount)
        graph.nodes.clear()
        category = data.get("category", "deformable_surface")
        legacy_layout = category == "deformable_surface"
        graph.category = "deformable" if legacy_layout else category
        if category == "partical":
            graph.category = "particle"
        if graph.category not in CATEGORIES:
            raise ValueError(f"未知资产类别: {category}")
        for raw in data["nodes"]:
            node = Node(**raw)
            if node.id in graph.nodes:
                raise ValueError("重复的节点 ID")
            graph.nodes[node.id] = node
        reference = data.get("mesh_reference")
        if isinstance(reference, str) and reference in graph.nodes and graph.nodes[reference].kind == "mesh_preview":
            graph.mesh_reference = reference
        for group_id, group in data.get("groups", {}).items():
            graph.set_group(group["title"], group["color"], group["members"], group_id)
        for name, binding in data.get("variables", {}).items():
            graph.define_variable(name, binding["source"], binding["output"])
            if graph.variables[name] != binding:
                raise ValueError(f"{name}: 项目变量类型与定义不符")
        if legacy_layout:
            art = [node for node in graph.nodes.values() if SPECS[node.kind].stage == "art"]
            physics = [node for node in graph.nodes.values() if SPECS[node.kind].stage == "physics"]
            if art and physics:
                # The two old canvases could place nodes at the same coordinates.
                offset = max(node.y for node in art) + 310 - min(node.y for node in physics)
                if offset > 0:
                    for node in physics:
                        node.y += offset
        graph.ensure_boundaries()
        edges = [Edge(**raw) for raw in data["edges"]]
        if any(edge.input == "single" for edge in edges):
            from .normalization_pipeline import migrate_single_input
            edges = migrate_single_input(graph, edges)
        for edge in graph.migrate_execution_edges(edges):
            graph.connect(edge.source, edge.output, edge.target, edge.input)
        graph.order()
        return graph

    def save(self, path):
        from .personal_paths import asset_path, check_file_values
        path = asset_path(path)
        for node in self.nodes.values():
            check_file_values(node.params)
        data = self.to_dict()
        # Store input references relative to project location for portable folders.
        import os
        def relative(value):
            if parameter_reference(value) or value.startswith("omniverse://"):
                return value
            source = Path(os.path.abspath(value))
            if os.path.normcase(source.anchor) != os.path.normcase(path.anchor):
                return source.as_posix()
            return Path(os.path.relpath(source, path.parent)).as_posix()

        for node in data["nodes"]:
            if node.get("ai_cap", {}).get("skill_files"):
                node["ai_cap"]["skill_files"] = [relative(p) for p in node["ai_cap"]["skill_files"]]
            if node["kind"] in SKILL_NODES and "skill_files" in node["params"]:
                node["params"]["skill_files"] = [relative(p) for p in node["params"]["skill_files"]]
            if node["kind"] == "image_input":
                node["params"]["files"] = [relative(p) for p in node["params"]["files"]]
            elif node["kind"] in ("model_input", "mesh_import", "agent_skill") and node["params"].get("file"):
                node["params"]["file"] = relative(node["params"]["file"])
            elif node["kind"] == "asset_normalize":
                for key in ("target_file_path", "rules_file"):
                    value = node["params"].get(key)
                    if value and not value.startswith("omniverse://"):
                        node["params"][key] = relative(value)
            elif node["kind"] == "file_path" and node["params"].get("file_path"):
                node["params"]["file_path"] = relative(node["params"]["file_path"])
            elif node["kind"] == "tripo" and (source := node["params"].get("source")):
                operation = OPERATIONS.get(node["params"]["operation"])
                if operation and operation.source in ("upload", "image", "images", "asset") and (
                    operation.source == "upload" or isinstance(input_reference(source), Path)
                ):
                    node["params"]["source"] = relative(source)
            elif node["kind"] == "write" and node["params"].get("destination"):
                node["params"]["destination"] = relative(node["params"]["destination"])
            elif node["kind"] == "cloth_export" and node["params"].get("texture_directory"):
                node["params"]["texture_directory"] = relative(node["params"]["texture_directory"])
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)

    @classmethod
    def load(cls, path):
        from .foreach import validation_routes
        from .stage_validation import MAX_RETRY_ATTEMPTS, NORMAL_RETRY_ATTEMPTS

        path = Path(path).resolve()
        graph = cls.from_dict(json.loads(path.read_text(encoding="utf-8")), project_file=path)
        controllers = {gate: graph.nodes[controller] for controller, (gate, _) in validation_routes(graph).items()}

        def absolute(value):
            return value if parameter_reference(value) or value.startswith("omniverse://") else str((path.parent / value).resolve())

        def skill_path(value):
            return str(workflow_skill_path(absolute(value)))

        for node in graph.nodes.values():
            if node.kind == "ai_validate":
                review = controllers.get(node.id, node)
                field = "count" if review is not node else "retry_attempts"
                limit = review.params[field]
                ceiling = MAX_RETRY_ATTEMPTS if node.params["continue_on_progress"] else NORMAL_RETRY_ATTEMPTS
                if type(limit) is int and ceiling < limit <= 10:
                    review.params[field] = ceiling
            if node.ai_cap and node.ai_cap.get("skill_files"):
                node.ai_cap["skill_files"] = [skill_path(p) for p in node.ai_cap["skill_files"]]
            if node.kind in SKILL_NODES:
                node.params["skill_files"] = [skill_path(p) for p in node.params["skill_files"]]
            if node.kind == "image_input":
                node.params["files"] = [str((path.parent / p).resolve()) for p in node.params["files"]]
            elif node.kind == "agent_skill" and node.params.get("file"):
                node.params["file"] = skill_path(node.params["file"])
            elif node.kind in ("model_input", "mesh_import") and node.params.get("file"):
                node.params["file"] = absolute(node.params["file"])
            elif node.kind == "asset_normalize":
                for key in ("target_file_path", "rules_file"):
                    value = node.params.get(key)
                    if value and not value.startswith("omniverse://"):
                        resolved = absolute(value)
                        node.params[key] = str(workflow_skill_path(resolved)) if key == "rules_file" else resolved
            elif node.kind == "file_path" and node.params.get("file_path"):
                node.params["file_path"] = absolute(node.params["file_path"])
            elif node.kind == "tripo" and (source := node.params.get("source")):
                operation = OPERATIONS.get(node.params["operation"])
                if operation and operation.source in ("upload", "image", "images", "asset") and (
                    operation.source == "upload" or isinstance(input_reference(source), Path)
                ):
                    node.params["source"] = absolute(source)
            elif node.kind == "write" and node.params.get("destination"):
                node.params["destination"] = absolute(node.params["destination"])
            elif node.kind == "cloth_export" and node.params.get("texture_directory"):
                node.params["texture_directory"] = absolute(node.params["texture_directory"])
        return graph


def demo_graph():
    from .sample import ensure_samples
    images, _ = ensure_samples()
    g = Graph("Linen study / 亚麻表面资产")
    image = g.add("image_input", 0, 25, files=[str(p) for p in images])
    text = g.add("text_input", 0, 323)
    gen = g.add("image_generate", 330, 95)
    model = g.add("model_generate", 660, 95)
    g.connect(image.id, "images", gen.id, "images")
    g.connect(text.id, "text", gen.id, "text")
    g.connect(gen.id, "images", model.id, "images")
    g.connect(text.id, "text", model.id, "text")
    g.connect(gen.id, "exec", model.id, "exec")
    bridge = g.add("model_input", 330, 400, source_node=model.id)
    physics = g.add("surface_physics", 660, 400)
    export = g.add("export_asset", 990, 400)
    g.connect(bridge.id, "model", physics.id, "model")
    g.connect(physics.id, "asset", export.id, "asset")
    g.connect(physics.id, "exec", export.id, "exec")
    g.nodes["end"].x = 1330
    return g
