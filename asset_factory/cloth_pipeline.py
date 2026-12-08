"""Pre-SimReady cloth workflows for the app and the manual example."""
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from .ai_cap import settings
from .base_specs import DEFAULT_OMNI_PATH
from .graph import BOUNDARY_KINDS, Graph
from .recognition import cloth_skill_root

PRODUCTION_NAME = "cloth"
CLOTH_REFERENCES = Path("cloth-mesh-processing/references")
TOPOLOGY = CLOTH_REFERENCES / "topology-and-folds.md"
UV_VALIDATION = CLOTH_REFERENCES / "uv-and-validation.md"
STAGE_SKILLS = {
    "AI · 材料分层与版片识别": (TOPOLOGY,),
    "AI · Sim 基面与开口": (TOPOLOGY,),
    "AI · Visual 基面与开口": (TOPOLOGY,),
    "AI · 逐边段内折制作": (TOPOLOGY, Path("cloth-fold-sections/SKILL.md")),
    "AI · 材料缝与内折 UV": (UV_VALIDATION,),
    "AI · High 细分与保形": (UV_VALIDATION, Path("cloth-high-subdivision/SKILL.md")),
    "AI · 分离姿态与软连接选区": (CLOTH_REFERENCES / "bindpose.md",),
}


def cloth_template():
    graph = Graph.load(Path(__file__).parent / "resources" / "cloth" / "cloth.ozoo")
    graph.billing_id = uuid4().hex
    skills = cloth_skill_root()
    ids = {nid: nid if node.kind in BOUNDARY_KINDS else uuid4().hex[:10] for nid, node in graph.nodes.items()}
    for nid, node in graph.nodes.items():
        node.id = ids[nid]
        if node.kind == "ai_validate":
            node.params["recovery_points"] = {name: ids[target] for name, target in node.params["recovery_points"].items()}
        if node.kind == "task_supervisor":
            node.params["planner"] = ids[node.params["planner"]]
        for reference in STAGE_SKILLS.get(node.name, ()):
            path = skills / reference
            if path.is_file() and str(path) not in node.params["skill_files"]:
                node.params["skill_files"].append(str(path))
    graph.nodes = {node.id: node for node in graph.nodes.values()}
    if graph.mesh_reference:
        graph.mesh_reference = ids[graph.mesh_reference]
    graph.edges = [replace(edge, source=ids[edge.source], target=ids[edge.target]) for edge in graph.edges]
    for group in graph.groups.values():
        group["members"] = [ids[nid] for nid in group["members"]]
    return graph


def cloth_production(source="", *, remote=False):
    graph = Graph(PRODUCTION_NAME)
    local = graph.add("file_path", -330, 214, file_path="" if remote else source)
    nucleus = graph.add("omniPath", -330, 472, uri=(source or DEFAULT_OMNI_PATH) if remote else DEFAULT_OMNI_PATH)
    switch = graph.add("path_switch", 0, 370, source=1 if remote else 0)
    raw = graph.add("mesh_import", 330, 370, raw_asset=True)
    raw.name = "从 3d_raw 导入原始网格"
    graph.connect(local.id, "file_path", switch.id, "file_path")
    graph.connect(nucleus.id, "omni_path", switch.id, "omni_path")
    graph.connect(switch.id, "asset_source", raw.id, "asset_source")

    def stage(previous, kind, title, column, row, **params):
        node = graph.add(kind, column * 330, row, **params)
        node.name = title
        graph.connect(previous.id, "model", node.id, "model")
        return node

    def cap(node, predecessor, context, fields, objective):
        node.ai_cap = settings(node.kind, {"fields": fields, "instruction": objective})
        graph.connect(predecessor.id, "exec", node.id, "exec")
        graph.connect(context.id, "report", node.id, "ai_context")

    inventory = stage(raw, "mesh_inspect", "原模型 · 版片与边界证据", 2, 370)
    sim_faces = stage(inventory, "mesh_extract", "Sim · 选取模拟布层", 3, 0, keep_all_if_empty=True)
    sim_sew = stage(sim_faces, "mesh_sew", "Sim · 缝合已确认边界", 4, 0, skip_if_empty=True)
    middle = stage(sim_sew, "mesh_midpoint", "Sim · 构造中面", 5, 0)
    sim_basis = stage(middle, "mesh_inspect", "Sim · 基面检查", 6, 0, require_valid_surface=True)
    remesh = stage(sim_basis, "remesh", "Sim · 三角重网格", 7, 0, target_size=.035)
    cap(remesh, sim_basis, sim_basis, ["target_size", "iterations", "feature_angle", "max_deviation"],
        "依据模型厘米尺寸和已确认边界，生成近均匀三角网格。控制长细面和表面偏差，保留穿衣开口及模拟所需轮廓。相对边长以包围盒对角线为 1。")
    sim = stage(remesh, "mesh_orient", "Sim · 统一朝外绕序", 8, 0)
    bind_sim = stage(sim, "pose_separate", "Bind · Sim 分离姿态（可选）", 9, -380, skip_if_empty=True)
    sim_pair = stage(bind_sim, "topology_compare", "Bind · Sim 点序校验", 10, -380)
    graph.connect(sim.id, "model", sim_pair.id, "reference")

    vis_faces = stage(inventory, "mesh_extract", "Visual · 选取外观版片", 3, 760, keep_all_if_empty=True)
    vis_sew = stage(vis_faces, "mesh_sew", "Visual · 缝合已确认边界", 4, 760, skip_if_empty=True)
    vis_basis = stage(vis_sew, "mesh_inspect", "Visual · 基面检查", 5, 760, require_valid_surface=True)
    quad = stage(vis_basis, "quad_remesh", "Visual · 四边面重拓扑", 6, 760, target_count=2800)
    cap(quad, vis_basis, vis_basis, ["target_count", "adaptive", "curvature_weight", "boundary_weight", "field_smoothing"],
        "按当前模型尺度及曲率控制四边面数量和尺寸过渡，优先保留自由边、已有折返及版片形状。使用现有材料方向，不强制对称。")
    outside = stage(quad, "mesh_orient", "Visual · 统一朝外绕序", 7, 760)
    boundaries = stage(outside, "mesh_inspect", "Visual · 检查可内折边界", 8, 760)
    fold = stage(boundaries, "mesh_fold", "Visual · 指定边缘内折（可选）", 9, 760,
                 width=.5, gap=.12, skip_if_empty=True)
    cap(fold, boundaries, boundaries, ["width", "gap", "turn_rows", "return_rows"],
        "输入尺度为厘米。仅在操作者指定的真实自由边上设置圆角内折，结合相邻层间隙调整宽度、间隙与环数。")
    unwrap = stage(fold, "uv_layout", "Visual · 版片缝与 UV 展开", 10, 760, allow_natural_boundary=True)
    cap(unwrap, fold, fold, ["method", "padding"], "遵守已确认的材料缝与内折切缝，选择展开方法及岛间像素间距。")
    low = stage(unwrap, "uv_inspect", "Low · UV 验收", 11, 760)
    high_mesh = stage(low, "mesh_subdivide", "High · Catmull–Clark 一次", 12, 760)
    high = stage(high_mesh, "uv_inspect", "High · UV 验收", 13, 760)
    bind_high = stage(high, "pose_separate", "Bind · High 分离姿态（可选）", 14, 1100, skip_if_empty=True)
    high_pair = stage(bind_high, "topology_compare", "Bind · High 点序校验", 15, 1100)
    graph.connect(high.id, "model", high_pair.id, "reference")

    output = graph.add("cloth_export", 16 * 330, 350, format="fbx")
    graph.connect(raw.id, "model", output.id, "raw")
    for role, node in (("sim", sim), ("low", low), ("high", high), ("bind_sim", sim_pair), ("bind_high", high_pair)):
        graph.connect(node.id, "model", output.id, role)
    return graph
