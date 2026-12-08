from copy import deepcopy

from ..graph import BOUNDARY_KINDS, CATEGORIES, Edge
from ..recognition import SKILL_NODES, output_schema
from ..ai_cap import settings as cap_settings
from .registry import command, workspace_path


def resolve(graph, target):
    if target in graph.nodes:
        return graph.nodes[target]
    found = [
        n
        for n in graph.nodes.values()
        if n.name == target or n.id == target.lstrip("#")
    ]
    if len(found) != 1:
        raise ValueError(
            f"节点引用不唯一或不存在：{target}；候选 {[n.id for n in found]}"
        )
    return found[0]


def validate_params(node, params):
    for key, value in params.items():
        if key not in node.params:
            raise ValueError(f"未知参数 {key}")
        default = node.spec.defaults.get(key)
        if default is not None and type(default) in (str, bool, int, float, list, dict):
            if type(value) != type(default) and not (
                type(default) is float and type(value) is int
            ):
                raise ValueError(f"{key} 需要 {type(default).__name__}")


@command("node.create", "edit", graph=True)
def create(g, kind: str, name: str = "", params: dict = {}, x: float = 0, y: float = 0):
    """添加指定类型的节点，返回新节点 ID。"""
    n = g.add(kind, x, y)
    validate_params(n, params)
    n.params.update(params)
    n.name = name or n.name
    return n.id


@command("node.set", "edit", graph=True)
def set_params(g, target: str, params: dict):
    """按照节点参数名批量设置参数。"""
    n = resolve(g, target)
    validate_params(n, params)
    n.params.update(params)
    return n.id


@command("node.rename", "edit", graph=True)
def rename(g, target: str, name: str):
    if not name.strip():
        raise ValueError("节点名不能为空")
    resolve(g, target).name = name


@command("node.move", "edit", graph=True)
def move(g, target: str, x: float, y: float):
    n = resolve(g, target)
    n.x, n.y = x, y


@command("node.delete", "edit", graph=True)
def delete(g, target: str):
    if not g.remove(resolve(g, target).id):
        raise ValueError("必须保留 Begin 和 End")


@command("node.duplicate", "edit", graph=True)
def duplicate(g, targets: list):
    """复制节点及选中节点之间的连线。"""
    mapping = {}
    for ref in targets:
        n = resolve(g, ref)
        if n.kind in BOUNDARY_KINDS:
            raise ValueError("不能复制边界节点")
        clone = deepcopy(n)
        clone.id = g.add(n.kind).id
        clone.x += 50
        clone.y += 50
        g.nodes[clone.id] = clone
        mapping[n.id] = clone.id
    for edge in list(g.edges):
        if edge.source in mapping and edge.target in mapping:
            g.connect(
                mapping[edge.source], edge.output, mapping[edge.target], edge.input
            )
    return mapping


@command("edge.connect", "edit", graph=True)
def connect(
    g, source: str, output: str, target: str, input: str, replace: bool = False
):
    g.connect(
        resolve(g, source).id, output, resolve(g, target).id, input, replace=replace
    )


@command("edge.replace", "edit", graph=True)
def replace_edge(g, source: str, output: str, target: str, input: str):
    connect(g, source, output, target, input, True)


def edge_for(g, source, output, target, input):
    return Edge(resolve(g, source).id, output, resolve(g, target).id, input)


@command("edge.disconnect", "edit", graph=True)
def disconnect(g, source: str, output: str, target: str, input: str):
    g.edges.remove(edge_for(g, source, output, target, input))


@command("edge.insert_null", "edit", graph=True)
def insert_null(
    g, source: str, output: str, target: str, input: str, x: float = 0, y: float = 0
):
    return g.insert_null(edge_for(g, source, output, target, input), x, y).id


@command("group.set", "edit", graph=True)
def group(g, title: str, members: list, color: str = "#70614e", group_id: str = ""):
    return g.set_group(
        title, color, [resolve(g, r).id for r in members], group_id or None
    )


@command("group.remove", "edit", graph=True)
def remove_group(g, group_id: str):
    del g.groups[group_id]


@command("group.move", "edit", graph=True)
def move_group(g, group_id: str, dx: float, dy: float):
    for nid in g.groups[group_id]["members"]:
        g.nodes[nid].x += dx
        g.nodes[nid].y += dy


@command("variable.define", "edit", graph=True)
def define(g, name: str, source: str, output: str):
    g.define_variable(name, resolve(g, source).id, output)


@command("variable.remove", "edit", graph=True)
def remove_var(g, name: str):
    g.remove_variable(name)


@command("variable.reference", "edit", graph=True)
def reference(g, name: str, x: float = 0, y: float = 0):
    return g.add_variable_reference(name, x, y).id


@command("variable.set_global", "edit", graph=True)
def global_value(g, target: str, values: dict):
    n = resolve(g, target)
    if n.kind != "global_variables":
        raise ValueError("请选择全局变量节点")
    n.params["values"] = values
    g.global_values()


@command("node.set_param_ports", "edit", graph=True)
def ports(g, target: str, ports: list):
    resolve(g, target).parameter_ports = list(ports)


@command("node.set_contract", "edit", graph=True)
def contract(g, target: str, outputs: dict):
    output_schema(outputs)
    set_params(g, target, {"outputs": outputs})


@command("node.set_profile", "edit", graph=True)
def profile(g, target: str, profile: str):
    n = resolve(g, target)
    from ..api_profiles import NODE_PROVIDERS

    if n.kind not in NODE_PROVIDERS:
        raise ValueError("节点不支持模型模板")
    n.params["api_profile"] = profile


@command("node.set_analysis", "edit", graph=True)
def analysis(g, target: str, settings: dict | None):
    n = resolve(g, target)
    n.ai_cap = cap_settings(n.kind, settings) if settings is not None else None


@command("node.set_recovery", "edit", graph=True)
def recovery(g, target: str, points: dict):
    n = resolve(g, target)
    if n.kind != "ai_validate":
        raise ValueError("请选择阶段校验节点")
    n.set_recovery_points({key: resolve(g, ref).id for key, ref in points.items()})


@command("node.bind_view", "edit", graph=True)
def bind(g, source: str, target: str):
    g.attach_view(resolve(g, source).id, resolve(g, target).id)


@command("skill.attach", "edit", graph=True)
def attach(g, target: str, path: str):
    n = resolve(g, target)
    source = workspace_path(path)
    if (
        n.kind not in SKILL_NODES
        or not source.is_file()
        or source.suffix.lower() != ".md"
    ):
        raise ValueError("需要支持技能的 AI 节点和 Markdown 文件")
    files = n.params.setdefault("skill_files", [])
    if str(source) not in files:
        files.append(str(source))


@command("skill.detach", "edit", graph=True)
def detach(g, target: str, path: str):
    resolve(g, target).params["skill_files"].remove(str(workspace_path(path)))


@command("project.set_category", "edit", graph=True)
def category(g, category: str):
    if category not in CATEGORIES:
        raise ValueError(str(CATEGORIES))
    g.category = category


@command("billing.set_run_budget", "edit", graph=True)
def budget(g, amount: float | None):
    if amount is not None and not 0 <= amount <= 100000:
        raise ValueError("预算超出范围")
    g.budget_usd = amount
