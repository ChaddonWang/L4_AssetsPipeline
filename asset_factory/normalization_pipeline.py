"""Single-asset and batch lanes that reuse the raw intake node types."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from .graph import Edge, Graph

NORMALIZATION_NAME = "NormalizeResource"


def add_intake(graph, x, y):
    normalizer = graph.add("asset_normalize", x, y)
    importer = graph.add("mesh_import", x + 340, y)
    graph.connect(normalizer.id, "asset_files", importer.id, "asset_files")
    return normalizer


def normalization_pipeline(*, include_batch=True):
    graph = Graph(NORMALIZATION_NAME)
    sample = Path(__file__).parent / "resources" / "linen_sample.obj"
    local = graph.add("file_path", 0, 0, file_path=str(sample))
    remote = graph.add("omniPath", 0, 185)
    single = graph.add("path_switch", 340, 0, source=0)
    single.name = "单资产来源"
    graph.connect(local.id, "file_path", single.id, "file_path")
    graph.connect(remote.id, "omni_path", single.id, "omni_path")
    normalizer = add_intake(graph, 680, 0)
    graph.connect(single.id, "asset_source", normalizer.id, "asset_source")

    if not include_batch:
        return graph
    website = graph.add("omniPath", 0, 420)
    collection = graph.add("file_path", 0, 605)
    batch = graph.add("path_switch", 340, 420, source=0)
    batch.name = "批量资产目录"
    graph.connect(website.id, "omni_path", batch.id, "omni_path")
    graph.connect(collection.id, "file_path", batch.id, "file_path")

    loop = graph.add("foreach", 680, 420)
    manager = graph.add("foreach_manager", 680, 650)
    graph.connect(batch.id, "asset_source", loop.id, "array")
    normalizer = add_intake(graph, 1020, 420)
    graph.connect(loop.id, "exec", normalizer.id, "exec")
    graph.connect(loop.id, "array_element", normalizer.id, "target_file_path")
    graph.connect(loop.id, "work_items", manager.id, "work_items")
    return graph


def migrate_single_input(graph, edges):
    """Move an older NormalizeResource template's Single Asset route above its loop."""
    arrays = {edge.target: edge.source for edge in edges if edge.input == "array"}
    migrated = []
    for edge in edges:
        if edge.input != "single" or graph.nodes[edge.target].kind != "foreach":
            migrated.append(edge)
            continue
        loop = graph.nodes[edge.target]
        batch = graph.nodes.get(arrays.get(loop.id))
        if batch is None:
            migrated.append(replace(edge, input="array"))
            continue
        single = graph.nodes[edge.source]
        for body in edges:
            if (body.source, body.output, body.input) != (loop.id, "array_element", "target_file_path"):
                continue
            normalizer = graph.nodes[body.target]
            if normalizer.kind != "asset_normalize":
                continue
            clone = copy_for_single(graph, normalizer, single.x + 340, single.y)
            migrated.append(Edge(single.id, edge.output, clone.id, "asset_source"))
            loop.y = normalizer.y = batch.y
            for output in edges:
                if output.source == normalizer.id and output.output == "asset_files":
                    importer = graph.nodes[output.target]
                    if importer.kind == "mesh_import":
                        imported = copy_for_single(graph, importer, clone.x + 340, clone.y)
                        migrated.append(replace(output, source=clone.id, target=imported.id))
                        importer.y = batch.y
    return migrated


def copy_for_single(graph, node, x, y):
    nid = node.id + "_single"
    while nid in graph.nodes:
        nid += "_"
    clone = replace(deepcopy(node), id=nid, x=x, y=y)
    graph.nodes[nid] = clone
    return clone
