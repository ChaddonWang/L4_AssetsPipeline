from dataclasses import asdict
from pathlib import Path
import json

from ..base_tools import describe_base_tools
from ..branding import PRODUCT_NAME
from ..graph import Graph, Node, SPECS
from ..engine import validate
from ..normalization import AI_KINDS
from ..stage_validation import execution_with_validation_loops
from ..result_cache import ResultCache, cache_root, save_project_cache
from .graph_ops import resolve
from .registry import command, ControlError, OPERATIONS, workspace_path


@command("app.status")
def status(s):
    w = s.window
    return {"name": "1011USD", "project": w.path, "dirty": w.dirty, "running": w.busy}


@command("app.capabilities")
def capabilities(s):
    return [op.spec(key) for key, op in OPERATIONS.items()]


@command("app.describe")
def describe(s, operation: str):
    return OPERATIONS[operation].spec(operation)


@command("project.inspect")
def project(s):
    w = s.window
    return {
        **status(s),
        "name": w.graph.name,
        "category": w.graph.category,
        "output": str(w.output_dir),
    }


@command("project.open", "edit")
def open_project(s, path: str):
    p = workspace_path(path)
    if p.suffix.lower() not in (".1011", ".ozoo"):
        raise ValueError("请选择工作台项目文件")
    s.window.project_pages.open_path(p)
    return project(s)


@command("project.new", "edit")
def new(s, name: str = "Untitled pipeline"):
    s.window.project_pages.add(Graph(name))
    return project(s)


@command("project.load_demo", "edit")
def demo(s):
    s.window.load_demo()
    return project(s)


@command("project.save_as", "edit")
def save_as(s, path: str):
    w = s.window
    p = workspace_path(path).with_suffix(".ozoo")
    if w.project_pages.contains_other_path(p):
        raise ControlError("PROJECT_OPEN", f"「{p.name}」已在另一个项目标签页中打开")
    if p.exists() and str(p) != w.path:
        s.approval("project.save_as", str(p), f"覆盖已有项目 {p}？")
    save_project_cache(w.graph, w.project_cache_roots(), cache_root(p, w.output_dir))
    w.graph.save(p)
    previous = w.path
    w.path, w.dirty = str(p), False
    if w.assistant is not None:
        w.assistant.saved_project(previous)
    w.update_project_title()
    w.refresh_project_cost()
    return str(p)


@command("project.save", "edit")
def save(s):
    if not s.window.path:
        raise ValueError("新项目请使用 project.save_as 并指定文件名")
    return save_as(s, s.window.path)


@command("project.set_output", "edit")
def output_dir(s, path: str):
    p = workspace_path(path)
    p.mkdir(parents=True, exist_ok=True)
    s.window.output_dir = p
    s.window.settings.setValue("output_dir", str(p))
    s.window.refresh_project_cost()
    return str(p)


@command("library.list")
def library(s, query: str = ""):
    return [
        {"kind": k, "title": v.title, "description": v.subtitle}
        for k, v in SPECS.items()
        if query.casefold() in (k + " " + v.title + " " + v.subtitle).casefold()
    ]


@command("library.search")
def search(s, query: str):
    return library(s, query)


@command("library.describe")
def node_type(s, kind: str):
    if kind in SPECS:
        return asdict(SPECS[kind])
    node = Node(kind)
    spec = asdict(node.spec)
    if node.kind == "cloth_export":
        spec["defaults"]["format"] = node.params["format"]
    return spec


@command("library.templates")
def templates(s):
    from ..ui.main_window import PIPELINE_TEMPLATES

    return PIPELINE_TEMPLATES


@command("library.insert_template", "edit")
def insert_template(s, name: str):
    if name not in {n for group in templates(s).values() for n in group}:
        raise ValueError("未知产线模板")
    before = set(s.window.graph.nodes)
    s.window.add_template(name)
    return sorted(set(s.window.graph.nodes) - before)


@command("graph.get")
def graph(s):
    return s.window.graph.to_dict()


@command("graph.undo", "edit")
def undo(s):
    s.window.undo()
    return s.window.history_index


@command("graph.redo", "edit")
def redo(s):
    s.window.redo()
    return s.window.history_index


@command("graph.layout", "edit")
def layout(s):
    s.window.auto_layout()


@command("node.find")
def find(s, query: str = ""):
    return [
        {"id": n.id, "kind": n.kind, "name": n.name}
        for n in s.window.graph.nodes.values()
        if query.casefold() in (n.id + " " + n.name + " " + n.kind).casefold()
    ]


@command("node.get")
def node_get(s, target: str):
    w = s.window
    n = resolve(w.graph, target)
    return {
        **asdict(n),
        "inputs": n.input_ports,
        "outputs": n.output_ports,
        "state": w.states.get(n.id, "idle"),
        "result": w.results.get(n.id),
        "edges": [asdict(e) for e in w.graph.edges if n.id in (e.source, e.target)],
    }


@command("node.ports")
def node_ports(s, target: str):
    n = resolve(s.window.graph, target)
    return {"inputs": n.input_ports, "outputs": n.output_ports}


@command("edge.list")
def edges(s):
    return [asdict(e) for e in s.window.graph.edges]


@command("group.list")
def groups(s):
    return s.window.graph.groups


@command("group.get")
def group_get(s, group_id: str):
    return groups(s)[group_id]


@command("variable.list")
def variables(s):
    return {
        "bindings": s.window.graph.variables,
        "globals": s.window.graph.global_values(),
    }


@command("pipeline.get_mode")
def mode(s):
    return "demo" if s.window.mode.currentData() else "live"


@command("pipeline.set_mode", "edit")
def set_mode(s, mode: str):
    if mode not in ("demo", "live"):
        raise ValueError("mode 需要 demo 或 live")
    s.window.mode.setCurrentIndex(s.window.mode.findData(mode == "demo"))


@command("run.plan")
def plan(s, target: str = ""):
    w = s.window
    g = w.graph
    targets = [resolve(g, target).id] if target else None
    pinned = w.frozen_project_inputs(g)
    order, bodies, loops = execution_with_validation_loops(g, targets, pinned)
    demo = w.mode.currentData()
    candidates = set(order)
    for group in bodies.values():
        candidates.update(group)
    if loops:  # Nested validation scopes may contain a conditional external call.
        candidates.update(g.nodes)
    effects = [
        {"id": n.id, "kind": n.kind}
        for n in g.nodes.values()
        if n.id in candidates
        and (n.kind == "write" or (not demo and (n.kind in AI_KINDS or n.ai_cap)))
    ]
    try:
        validate(
            g,
            order if bodies or loops else g.order(targets, pinned, {}),
            w.config,
            demo,
            pinned,
            {},
            cache=ResultCache(
                cache_root(w.path, w.output_dir), demo=demo, config=w.config
            ),
        )
        error = None
    except (ValueError, RuntimeError, OSError) as exc:
        error = w.config.redact(str(exc))
    return {
        "target": targets,
        "order": order,
        "ready": not error,
        "error": error,
        "external_effects": effects,
        "budget_usd": g.budget_usd,
    }


@command("graph.validate")
def validate_graph(s, target: str = ""):
    return plan(s, target)


@command("run.start", "execute")
def start(s, target: str = "", request_id: str = ""):
    w = s.window
    if request_id and request_id in s.requests:
        old, rid = s.requests[request_id]
        if old != target:
            raise ValueError("request_id 已用于另一目标")
        return {"run_id": rid}
    if w.busy:
        raise ControlError("BUSY", "已有运行")
    w.commit(finish_input=True)
    p = plan(s, target)
    if not p["ready"]:
        raise ControlError("PREFLIGHT", p["error"])
    if p["external_effects"]:
        s.approval(
            "run.start",
            p,
            "本次运行可能调用付费服务或写出交付文件。\n"
            + json.dumps(p["external_effects"], ensure_ascii=False),
        )
    w.run_pipeline(p["target"])
    rid = s.active_run
    if not rid:
        raise ValueError("运行未启动")
    if request_id:
        s.requests[request_id] = target, rid
    return {"run_id": rid}


def record(s, run_id):
    rid = run_id or s.active_run
    if rid not in s.runs:
        raise ValueError("没有对应的运行记录")
    return s.runs[rid]


@command("run.status")
def run_status(s, run_id: str = ""):
    if not run_id and not s.active_run:
        return {"status": "idle"}
    r = record(s, run_id)
    return {
        **{k: v for k, v in r.items() if k not in ("nodes", "events")},
        "nodes": {k: v["state"] for k, v in r["nodes"].items()},
        "cursor": len(r["events"]),
    }


@command("run.list")
def runs(s):
    return [run_status(s, rid) for rid in s.runs]


@command("run.watch")
def watch(s, run_id: str = "", after: int = 0, limit: int = 100):
    r = record(s, run_id)
    events = r["events"][max(0, after) : max(0, after) + max(1, min(limit, 1000))]
    return {
        "events": events,
        "cursor": events[-1]["seq"] if events else after,
        "status": r["status"],
        "total": len(r["events"]),
    }


@command("run.cancel", "execute")
def cancel(s, run_id: str):
    if run_id != s.active_run or not s.window.busy:
        raise ValueError("运行已结束或 ID 不匹配")
    s.window.stop()
    return {"run_id": run_id, "status": "cancelling"}


@command("run.items")
def items(s, target: str, run_id: str = ""):
    n = resolve(s.window.graph, target)
    if n.kind == "foreach_manager":
        n = s.window.graph.nodes[
            next(
                e.source
                for e in s.window.graph.edges
                if e.target == n.id and e.input == "work_items"
            )
        ]
    result = (
        record(s, run_id)["nodes"].get(n.id, {}).get("result")
        if run_id
        else s.window.results.get(n.id)
    ) or {}
    return result.get("work_items", [])


@command("review.evidence")
def evidence(s, target: str, run_id: str = ""):
    if run_id and target in record(s, run_id)["nodes"]:
        return record(s, run_id)["nodes"][target]
    n = resolve(s.window.graph, target)
    return (
        record(s, run_id)["nodes"].get(n.id)
        if run_id
        else {
            "state": s.window.states.get(n.id, "idle"),
            "result": s.window.results.get(n.id),
        }
    )


@command("review.repair_plan")
def repair(s, target: str):
    n = resolve(s.window.graph, target)
    return {
        "recovery_points": n.params.get("recovery_points", {}),
        "evidence": evidence(s, n.id),
    }


@command("billing.get")
def billing(s):
    w = s.window
    return {
        "limit_usd": w.graph.budget_usd,
        "project": asdict(w.current_project_billing()),
        "last": w.last_billing,
    }


@command("log.read")
def log(s, lines: int = 80):
    return s.window.console.toPlainText().splitlines()[-max(1, min(lines, 1000)) :]


@command("output.list")
def outputs(s):
    w = s.window
    if not w.last_output:
        return []
    root = workspace_path(w.last_output)
    return [
        str(p.relative_to(root))
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.resolve().is_relative_to(root)
    ][:2000]


@command("output.read")
def read(s, path: str, offset: int = 0):
    """分页读取本次运行目录内的文本报告或日志。"""
    if not s.window.last_output:
        raise ValueError("当前项目尚无运行目录")
    root = workspace_path(s.window.last_output)
    p = workspace_path(root / path)
    if not p.is_relative_to(root) or p.suffix.lower() not in (
        ".json",
        ".jsonl",
        ".md",
        ".txt",
        ".log",
        ".csv",
        ".usda",
    ):
        raise ValueError("请选择运行目录内的文本产物")
    with p.open("rb") as f:
        f.seek(max(0, offset))
        chunk = f.read(24576)
        return {
            "text": chunk.decode("utf8", "replace"),
            "next_offset": f.tell(),
            "eof": f.tell() >= p.stat().st_size,
        }


@command("output.outline")
def outline(s):
    return s.window.preview.file_outline.outline


@command("ui.context")
def context(s):
    w = s.window
    return {
        "project": w.path,
        "selected": [
            i.node.id
            for i in w.scene.selectedItems()
            if hasattr(i, "node") and hasattr(i.node, "id")
        ],
        "focus": s.focus,
        "view": w.network_view.currentData(),
        "run_id": s.active_run,
    }


@command("ui.select", "view")
def select_node(s, target: str):
    n = resolve(s.window.graph, target)
    s.window.select_node(n.id)
    return n.id


@command("ui.focus", "view")
def focus(s, target: str):
    n = resolve(s.window.graph, target)
    s.window.focus_node(n.id)
    s.focus = n.id
    return n.id


@command("ui.clear_focus", "view")
def clear_focus(s):
    s.focus = None


@command("ui.fit", "view")
def fit(s):
    s.window.view.fit_nodes()


@command("ui.view", "view")
def view(s, mode: str):
    combo = s.window.network_view
    index = combo.findData(mode)
    if index < 0:
        raise ValueError(str([combo.itemData(i) for i in range(combo.count())]))
    combo.setCurrentIndex(index)


@command("preview.open", "view")
def preview(s, target: str):
    n = resolve(s.window.graph, target)
    s.window.focus_node(n.id)
    return n.id


@command("preview.pin", "view")
def pin(s, enabled: bool = True):
    s.window.pin_mesh_preview(enabled)
    return s.window.pinned_mesh_preview


@command("preview.reference", "edit")
def reference(s, target: str):
    n = resolve(s.window.graph, target)
    if n.kind != "mesh_preview":
        raise ValueError("需要 3D Preview 节点")
    if s.window.graph.mesh_reference != n.id:
        s.window.toggle_mesh_reference(n.id)
    return n.id


@command("preview.compare", "edit")
def compare(s, reference_target: str, target: str):
    a, b = (resolve(s.window.graph, v) for v in (reference_target, target))
    if a.kind != "mesh_preview" or b.kind != "mesh_preview" or a.id == b.id:
        raise ValueError("需要两个不同的 3D Preview 节点")
    reference(s, a.id)
    preview(s, b.id)
    return {
        "reference": a.id,
        "target": b.id,
        "loaded": s.window.preview.mesh_node_id == b.id,
    }


@command("preview.display", "view")
def display(
    s, wireframe: bool = False, perspective: bool = False, slice_percent: int = 100
):
    p = s.window.preview
    p.wireframe_button.setChecked(wireframe)
    p.perspective_button.setChecked(perspective)
    p.slice_slider.setValue(slice_percent)


@command("preview.camera", "view")
def camera(s, zoom: float = 1, reset: bool = False):
    p = s.window.preview
    if reset:
        p.mesh.reset_camera()
    if not 0.05 <= zoom <= 20:
        raise ValueError("zoom 超出范围")
    p.mesh.zoom_by(zoom)


@command("base.list")
def base_list(s):
    return list(describe_base_tools())


@command("base.describe")
def base_describe(s, kind: str):
    return describe_base_tools()[kind]


@command("provider.list")
def providers(s):
    return {
        k: provider_test(s, k)["credential_configured"] for k in s.window.config.bases
    }


@command("provider.profiles")
def profiles(s):
    return s.window.config.profiles


@command("nucleus.status")
def nucleus(s):
    return {"servers": sorted(s.window.config.nucleus)}


@command("cache.inspect")
def cache(s, target: str):
    from ..result_cache import node_slots

    n = resolve(s.window.graph, target)
    return {
        "node": n.id,
        "frozen": n.id in s.window.frozen_project_inputs(s.window.graph),
        "versions": [
            p.name
            for root in s.window.project_cache_roots()
            for slot in node_slots(root, n.id)
            if slot.is_dir()
            for p in slot.iterdir()
            if p.is_dir()
        ],
    }


@command("skill.list")
def skills(s):
    from ..recognition import project_skills

    return [str(p) for p in project_skills(Path.cwd())]


@command("app.instances")
def app_instances(s):
    from .transport import instances

    return instances()


@command("app.auto_reload", "view")
def automatic(s, enabled: bool):
    s.window.set_auto_reload(enabled)


@command("app.reload", "view")
def reload_app(s):
    from PySide6.QtCore import QTimer

    QTimer.singleShot(0, s.window.quick_reload)
    return "已请求快速重载"


@command("app.help")
def app_help(s):
    return {
        "cli": "1011usd ctl <域> <动作> --args '{...}'",
        "chat": "1011usd chat",
        "mcp": "1011usd mcp serve --stdio",
        "discovery": "app.capabilities",
    }


@command("app.close", "execute")
def close_app(s):
    from PySide6.QtCore import QTimer

    s.approval("app.close", s.project_id, f"关闭当前 {PRODUCT_NAME} 工作台？")
    QTimer.singleShot(100, s.window.close)


@command("project.recent")
def recent(s):
    return s.window.settings.value("control/recent", [], type=list)


@command("log.follow")
def log_follow(s, run_id: str = "", after: int = 0, limit: int = 100):
    page = watch(s, run_id, after, limit)
    page["events"] = [event for event in page["events"] if event["kind"] == "log"]
    return page


@command("review.get")
def review(s, target: str, run_id: str = ""):
    return evidence(s, target, run_id)


@command("ui.point", "view")
def point(s, target: str):
    return preview(s, target)


@command("ui.zoom", "view")
def zoom(s, factor: float):
    if not 0.1 <= factor <= 10:
        raise ValueError("缩放倍率需要在 0.1–10 之间")
    v = s.window.view
    at = v.viewport().rect().center()
    v.zoom_at(v.transform().m11() * factor, at, v.mapToScene(at))


@command("ui.pan", "view")
def pan(s, x: float, y: float):
    s.window.view.centerOn(x, y)


@command("ui.panel", "view")
def panel(s, name: str, visible: bool = True, width: int = 0):
    from PySide6.QtCore import Qt

    w = s.window
    docks = {"library": w.library_dock, "inspector": w.inspector_dock}
    dock = docks[name]
    dock.setVisible(visible)
    if width > 0:
        w.resizeDocks([dock], [width], Qt.Orientation.Horizontal)


@command("preview.bind", "edit", graph=True)
def bind_preview(g, source: str, target: str):
    g.attach_view(resolve(g, source).id, resolve(g, target).id)


@command("node.set_snapshot", "edit", graph=True)
def snapshot(g, target: str, enabled: bool):
    from ..ai_cap import settings

    n = resolve(g, target)
    if not n.ai_cap:
        raise ValueError("请先配置 AI 输入分析")
    n.ai_cap = settings(n.kind, {**n.ai_cap, "frozen": enabled})


@command("preview.refresh", "view")
def refresh_preview(s, target: str, raw: bool | None = None, angle: str = ""):
    n = resolve(s.window.graph, target)
    preview(s, n.id)
    if n.kind == "omniLibPreview":
        page = s.window.preview.nucleus.pages.get(n.id)
        if not page or not page.web or page.currentWidget() != page.web:
            raise ValueError("请等待 Nucleus 预览加载")
        scripts = ["document.getElementById('refresh')?.click()"]
        if raw is not None:
            scripts.append(
                "(()=>{const b=document.getElementById('show-raw');if(b && (b.getAttribute('aria-pressed')==='true')!=="
                + json.dumps(raw)
                + ") b.click()})()"
            )
        if angle:
            if angle not in ("front", "back", "left", "oblique"):
                raise ValueError("无效视角")
            scripts.append(
                f"""document.querySelector('[data-view="{angle}"]')?.click()"""
            )
        page.web.page().runJavaScript(";".join(scripts))
    else:
        s.window.update_mesh_preview(n)
    return "已请求刷新"


@command("preview.capture")
def capture(s):
    """返回当前资产预览页的 PNG，不捕获私人助手或整个窗口。"""
    from PySide6.QtCore import QByteArray, QBuffer, QIODevice
    import base64

    p = s.window.preview.tabs.currentWidget()
    if p is None:
        raise ValueError("无预览页签")
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    p.grab().save(buf, "PNG")
    return {"mimeType": "image/png", "data": base64.b64encode(bytes(data)).decode()}


@command("preview.playback", "view")
def playback(s, playing: bool):
    p = s.window.preview
    if not p.playback:
        raise ValueError("当前没有网格回放")
    if playing:
        p.mesh_timer.start()
    else:
        p.mesh_timer.stop()


@command("output.open", "view")
def open_output(s):
    if not s.window.last_output:
        raise ValueError("尚无运行输出")
    s.window.open_output()
    return s.window.last_output


@command("skill.inspect")
def inspect_skill(s, path: str):
    p = workspace_path(path)
    if str(p) not in skills(s):
        raise ValueError("请选择技能库内的条目")
    return p.read_text(encoding="utf8")[:16000]


@command("provider.open_credentials", "view")
def credentials(s):
    from PySide6.QtCore import QTimer

    QTimer.singleShot(0, s.window.connections)
    return "已打开本机凭据界面"


@command("provider.test")
def provider_test(s, provider: str):
    """只检查本机配置与已知端点。"""
    cfg = s.window.config
    if provider not in cfg.bases:
        raise ValueError("未知服务商")
    try:
        configured = bool(cfg.key(provider))
    except ValueError:
        configured = False
    return {
        "provider": provider,
        "credential_configured": configured,
        "endpoint_configured": bool(cfg.bases[provider]),
    }


@command("provider.save_profile", "edit")
def profile_save(
    s,
    profile_id: str,
    name: str,
    task: str,
    provider: str,
    model: str,
    effort: str = "",
):
    from ..api_profiles import TASK_PROVIDERS, EFFORTS, save_profiles

    if (
        provider not in TASK_PROVIDERS.get(task, ())
        or effort not in EFFORTS
        or not all((profile_id, name, model))
    ):
        raise ValueError("模板参数与所选服务不匹配")
    s.window.config.profiles[profile_id] = dict(
        name=name, task=task, provider=provider, model=model, effort=effort
    )
    save_profiles(s.window.settings, s.window.config.profiles)
    s.window.reload_scene()


@command("provider.remove_profile", "edit")
def profile_remove(s, profile_id: str):
    from ..api_profiles import save_profiles

    if any(
        profile_id in (n.params.get("api_profile"), (n.ai_cap or {}).get("api_profile"))
        for n in s.window.graph.nodes.values()
    ):
        raise ValueError("当前项目正在引用该模板")
    del s.window.config.profiles[profile_id]
    save_profiles(s.window.settings, s.window.config.profiles)
    s.window.reload_scene()


@command("nucleus.browse", "view")
def browse(s, uri: str):
    from ..nucleus import read_path

    return read_path(uri, s.window.config.nucleus)


@command("nucleus.open_login", "view")
def login(s, uri: str):
    from PySide6.QtCore import QTimer
    from ..nucleus import normalize_uri

    uri = normalize_uri(uri)
    QTimer.singleShot(0, lambda: s.window.nucleus_login(uri))
    return "已打开本机登录界面"


@command("delivery.plan")
def delivery_plan(s, target: str):
    n = resolve(s.window.graph, target)
    if n.kind != "write":
        raise ValueError("请选择 Write 节点")
    w = s.window
    params = w.graph.resolved_parameters(n)
    source = next(
        (e for e in w.graph.edges if e.target == n.id and e.input == "asset_files"),
        None,
    )
    bundle = w.results.get(source.source, {}).get(source.output, {}) if source else {}
    destination = params.get("destination")
    if bundle.get("primary_file"):
        from ..delivery_write import write_destination

        destination = write_destination(bundle, params)
    return {
        "destination": destination,
        "mode": params.get("mode"),
        "source": source.source if source else None,
        "primary": bundle.get("primary_file"),
        "entries": bundle.get("entries", []),
        "run_plan": plan(s, n.id),
    }


@command("delivery.write", "execute")
def delivery(s, target: str, request_id: str = ""):
    n = resolve(s.window.graph, target)
    if n.kind != "write":
        raise ValueError("请选择 Write 节点")
    return start(s, n.id, request_id)


@command("delivery.verify")
def verify(s, target: str):
    n = resolve(s.window.graph, target)
    result = s.window.results.get(n.id, {})
    report = result.get("report")
    if not report:
        raise ValueError("尚无交付报告")
    return {"report": report, "asset_files": result.get("asset_files")}


@command("cache.clear", "edit")
def clear_cache(s, target: str, direction: str = "node"):
    from ..result_cache import clear_node_cache, dependency_links, related_nodes

    w = s.window
    nid = resolve(w.graph, target).id
    if direction not in ("node", "upstream", "downstream"):
        raise ValueError("direction 需要 node、upstream 或 downstream")
    links = dependency_links(w.graph)
    for e in w.graph.edges:
        if e.output == "completed" and e.source in w.scene.loop_scopes:
            links[e.target].update(w.scene.loop_scopes[e.source])
    affected = {nid} if direction == "node" else related_nodes(links, nid, direction)
    if affected:
        s.approval(
            "cache.clear",
            sorted(affected),
            "删除这些节点的全部磁盘缓存版本？\n" + ", ".join(sorted(affected)),
        )
        clear_node_cache(w.project_cache_roots(), affected)
        for key in affected:
            w.results.pop(key, None)
            w.states.pop(key, None)
        w.reload_scene(nid)
    return sorted(affected)


@command("cache.invalidate", "edit")
def invalidate(s, target: str):
    n = resolve(s.window.graph, target)
    s.force_next.add(n.id)
    return {"force_next": sorted(s.force_next)}


@command("base.run", "execute")
def base_run(s, kind: str, inputs: dict, params: dict = {}):
    """在单独的后台任务中运行 BaseTool。返回 run_id，可查询、订阅和取消。"""
    from .standalone import launch

    return launch(s, kind, inputs, params)
