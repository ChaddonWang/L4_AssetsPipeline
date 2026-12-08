"""Project and node scope for the cloth workbench."""

from pathlib import Path

from .base_specs import BASE_TOOLS
from .graph import BOUNDARY_KINDS, Graph, VIEW_BINDINGS


CLOTH_NODES = BOUNDARY_KINDS | set(VIEW_BINDINGS) | {
    "image_input", "text_input", "file_path", "omniPath", "path_switch", "global_variables",
    "prompt_ai", "ai_recognize", "ai_validate", "image_generate", "text_to_image", "tripo",
    "asset_normalize", "agent_skill", "task_supervisor", "switch", "exec_switch", "exec_gate",
    "foreach", "null", "variable_get", "model_input", "surface_physics",
    "deformable_surface_check", "surface_physx", "usd_asset_convert", "usd_delivery_readback",
    "polyhole", "pose_separate", "quad_remesh", "reduce", "remesh", "topology_compare",
    "uv_inspect", "uv_layout", "uv_transfer", "write",
} | {kind for kind in BASE_TOOLS if kind.startswith(("garment_", "cloth_", "mesh_"))}
CLOTH_NODES -= {"garment_evidence"}


def check_project(graph):
    unsupported = sorted({node.kind for node in graph.nodes.values()} - CLOTH_NODES)
    if graph.category != "deformable" or unsupported:
        details = "、".join(unsupported) or graph.category
        raise ValueError(f"当前版本只支持布料项目。超出范围：{details}")


def demo():
    graph = Graph("布料网格 · 离线示例")
    mesh = graph.add("mesh_import", 340, 0, file=str(Path(__file__).parent / "resources/linen_sample.obj"))
    inspect = graph.add("mesh_inspect", 680, 0)
    preview = graph.add("mesh_preview", 1020, 0)
    graph.connect(mesh.id, "model", inspect.id, "model")
    graph.connect(inspect.id, "model", preview.id, "model")
    return graph
