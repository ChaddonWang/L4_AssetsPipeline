"""Pipeline templates and reference remapping for canvas insertion."""

from dataclasses import replace
from hashlib import sha256
import json
from uuid import uuid4

from .furniture_pipeline import MESH_GENERATE_TEMPLATE, mesh_generate_template  # public template factory
from .graph import BOUNDARY_KINDS, PROJECT_SUFFIX, parameter_reference


def template_path(directory, name):
    return directory / (sha256(name.encode("utf-8")).hexdigest() + PROJECT_SUFFIX)


def saved_template_names(directory):
    names = []
    for path in directory.glob(f"*{PROJECT_SUFFIX}"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        name = data.get("name") if isinstance(data, dict) else None
        if isinstance(name, str) and template_path(directory, name) == path:
            names.append(name)
    return sorted(names, key=str.casefold)


def _variable_names(graph):
    names = set(graph.variables)
    for node in graph.nodes.values():
        if node.kind == "global_variables" and isinstance(node.params["values"], dict):
            names.update(node.params["values"])
    return names


def prepare_template(fragment, destination):
    """Give each inserted copy its own node IDs and resolve variable name collisions."""
    ids = {nid: nid if node.kind in BOUNDARY_KINDS else uuid4().hex[:10]
           for nid, node in fragment.nodes.items()}
    names = _variable_names(fragment)
    existing = _variable_names(destination)
    used = names | existing
    renamed = {}
    for name in sorted(names & existing):
        suffix = 2
        while f"{name}_{suffix}" in used:
            suffix += 1
        renamed[name] = f"{name}_{suffix}"
        used.add(renamed[name])

    def rename_reference(value):
        name = parameter_reference(value)
        return f"@{renamed[name]}" if name in renamed else value

    for node in fragment.nodes.values():
        node.id = ids[node.id]
        p = node.params
        if node.kind == "variable_get":
            p["variable"] = renamed.get(p["variable"], p["variable"])
        else:
            node.params = p = {key: rename_reference(value) for key, value in p.items()}
        if node.kind == "global_variables" and isinstance(p["values"], dict):
            p["values"] = {renamed.get(name, name): rename_reference(value) for name, value in p["values"].items()}
        elif node.kind == "model_input":
            p["source_node"] = ids.get(p["source_node"], p["source_node"])
        elif node.kind == "task_supervisor":
            p["planner"] = ids.get(p["planner"], p["planner"])
        elif node.kind == "ai_validate":
            p["recovery_points"] = {name: ids.get(target, target) for name, target in p["recovery_points"].items()}

    fragment.nodes = {node.id: node for node in fragment.nodes.values()}
    fragment.edges = [replace(edge, source=ids[edge.source], target=ids[edge.target]) for edge in fragment.edges]
    fragment.mesh_reference = ids.get(fragment.mesh_reference)
    for group in fragment.groups.values():
        group["members"] = [ids[nid] for nid in group["members"]]
    fragment.variables = {renamed.get(name, name): {**binding, "source": ids[binding["source"]]}
                          for name, binding in fragment.variables.items()}
