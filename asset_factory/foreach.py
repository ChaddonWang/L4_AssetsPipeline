"""Loop scope planning and source enumeration for ForEach."""
from pathlib import Path
from urllib.parse import quote

from .graph import BOUNDARY_KINDS, LOOP_OUTPUTS
from .normalization import MESH_SUFFIXES, asset_target
from .normalization_io import SIDE_DIRECTORIES


def validation_sources(graph):
    return {edge.target: edge.source for edge in graph.edges
            if edge.input == "validation" and graph.nodes[edge.target].kind == "foreach"}


def validation_routes(graph):
    incoming = {edge.target: edge for edge in graph.edges if edge.input == "in" and graph.nodes[edge.target].kind == "null"}
    routes = {}
    for controller, source in validation_sources(graph).items():
        relays = []
        while graph.nodes[source].kind == "null" and source in incoming:
            relays.append(source)
            source = incoming[source].source
        routes[controller] = (source, tuple(reversed(relays)))
    return routes


def execution_plan(graph, targets=None, pinned=(), *, stop_at=None):
    """Return a flat preflight order and the nodes to repeat for each loop."""
    requested = graph.order(targets, pinned)
    reviews = validation_sources(graph)
    loops = [nid for nid, node in graph.nodes.items() if node.kind == "foreach" and nid not in reviews]
    if not loops:
        return requested, {}

    downstream = {}
    for edge in graph.edges:
        if graph.active_edge(edge) and not graph.is_feedback_edge(edge):
            downstream.setdefault(edge.source, []).append((edge.output, edge.target))
    for node in graph.nodes.values():
        if node.kind == "variable_get":
            binding = graph.variable_binding(node)
            downstream.setdefault(binding["source"], []).append((binding["output"], node.id))
        if node.kind == "model_input" and node.params["source_mode"] == "node" and node.params["source_node"]:
            downstream.setdefault(node.params["source_node"], []).append(("model", node.id))

    topological = graph.order()
    bodies, owners = {}, {}
    for loop in loops:
        pending = [target for port, target in downstream.get(loop, ()) if port in LOOP_OUTPUTS]
        members = set()
        while pending:
            nid = pending.pop()
            if nid in members:
                continue
            if graph.nodes[nid].kind in BOUNDARY_KINDS | {"foreach", "foreach_manager"}:
                raise ValueError("循环体不能包含 Begin、End 或 ForEach 控制节点，请使用 Completed 连接后续流程")
            if owners.setdefault(nid, loop) != loop:
                raise ValueError("一个节点只能属于一个 ForEach 循环体")
            members.add(nid)
            pending.extend(target for _, target in downstream.get(nid, ()))
        selected_members = members & set(requested) if stop_at in members else members
        bodies[loop] = [nid for nid in topological if nid in selected_members]
        if any(port not in LOOP_OUTPUTS and target in members for port, target in downstream.get(loop, ())):
            raise ValueError("循环体不能读取本次循环的 Completed 或 Work Items")

    ordered, visited, visiting = [], set(), set()

    def visit(nid):
        nid = owners.get(nid, nid)
        if nid in visiting:
            raise ValueError("ForEach 循环体依赖循环结束后的节点")
        if nid in visited:
            return
        visiting.add(nid)
        for dep in graph.dependencies(nid, pinned):
            visit(dep)
        if nid in bodies:
            for member in bodies[nid]:
                if graph.nodes[member].ai_cap and graph.nodes[member].ai_cap["frozen"]:
                    raise ValueError("ForEach 循环体使用每轮的输入，请取消固定 AI 输入")
                for dep in graph.dependencies(member, pinned):
                    if dep != nid and owners.get(dep) != nid:
                        visit(dep)
        visiting.remove(nid)
        visited.add(nid)
        ordered.append(nid)
        ordered.extend(bodies.get(nid, ()))

    for nid in requested:
        visit(nid)
    return ordered, {nid: bodies[nid] for nid in ordered if nid in bodies}


def asset_items(source):
    """One collection child per work item, in stable name order."""
    remote = source.get("omni_path")
    target = asset_target(source)
    if remote:
        target = target.rstrip("/")
        if not remote["directory"]:
            return [target]
        entries = [(row["name"], row["directory"]) for row in remote["entries"]]
    else:
        root = Path(target)
        if root.is_file():
            return [target]
        if not root.is_dir():
            raise ValueError("ForEach 批量输入需要资产目录")
        entries = [(path.name, path.is_dir()) for path in root.iterdir()
                   if not path.is_symlink() and (path.is_dir() or path.is_file())]

    items = []
    for name, directory in sorted(entries, key=lambda row: (row[0].casefold(), row[0])):
        if not name or name.startswith(".") or "/" in name or "\\" in name:
            continue
        if directory:
            if name.casefold() in SIDE_DIRECTORIES | {"previews", "3d_raw"}:
                continue
        elif Path(name).suffix.lower() not in MESH_SUFFIXES:
            continue
        items.append(target + "/" + quote(name, safe="") if remote else str(root / name))
    return items
