"""Deterministic local commands plus contextual Chinese shortcuts."""

import json
import re

HELP = (
    "可以说「看看当前产线」「这个节点为什么失败」「运行到 节点名」「给这个节点加一个预览」"
    "「把这个节点的 iterations 改为 5」「连接 #源.输出 到 #目标.输入」「撤销」「看日志」。"
    "所有工作台命令都支持 /域.动作 {JSON参数}。输入 /app.capabilities 可列出接口。"
)


def interpret(text, service):
    text = text.strip().rstrip("。？?")
    g = service.window.graph
    ctx = service.call("ui.context")["data"]
    target = ctx["focus"] or next(iter(ctx["selected"]), "")

    def node(ref):
        from ..control.graph_ops import resolve

        ref = ref.strip(" 「」“”")
        if ref in ("这个", "它", "当前", "选中", "此", "这个节点", ""):
            ref = target or ""
        return resolve(g, ref).id

    if text.startswith("/"):
        name, _, raw = text[1:].partition(" ")
        return name, json.loads(raw or "{}")
    if text in ("帮助", "help", "?", ""):
        return None, HELP
    if text.startswith("记住"):
        return None, "已记入本次私人会话。" if service.window.assistant.store.config[
            "remember"
        ] else "当前已关闭历史记录。"
    if text in (
        "撤销",
        "重做",
        "看预算",
        "保存项目",
        "停止产线",
        "运行",
        "运行产线",
        "开始运行",
    ):
        op = {
            "撤销": "graph.undo",
            "重做": "graph.redo",
            "看预算": "billing.get",
            "保存项目": "project.save",
            "停止产线": "run.cancel",
        }.get(text, "run.start")
        return op, {"run_id": ctx["run_id"] or ""} if op == "run.cancel" else {}
    if "日志" in text:
        return "log.read", {"lines": 40}
    if "进度" in text or "运行状态" in text:
        return "run.status", {}
    if (
        ("清单" in text or "列出" in text or "看" in text)
        and "输出" in text
        and not target
    ):
        return "output.list", {}
    if match := re.search(r"运行到\s*([^，,。？]+)", text):
        ref = match[1].split("需要")[0].split("要经过")[0].strip()
        return (
            "run.plan"
            if any(k in text for k in ("计划", "预检", "检查", "哪些", "先看"))
            else "run.start"
        ), {"target": node(ref)}
    if "预检" in text or "运行计划" in text:
        return "run.plan", {}
    if re.search(r"(创建|加|建|接).{0,8}预览", text):
        nid = node(target)
        for owner, viewer in g.view_bindings():
            if owner == nid and g.nodes[viewer].kind == "mesh_preview":
                return "preview.open", {"target": viewer}
        n = g.nodes[nid]
        return "graph.apply", {
            "steps": [
                {
                    "op": "node.create",
                    "args": {"kind": "mesh_preview", "x": n.x, "y": n.y + 160},
                },
                {"op": "node.bind_view", "args": {"source": nid, "target": "$0"}},
            ]
        }
    if match := re.fullmatch(
        r"(?:把|修改|改)\s*(.*?)\s*(?:的|参数\s+)\s*([\w]+)\s*(?:改为|设为|=)\s*(.+)",
        text,
    ):
        try:
            value = json.loads(match[3])
        except ValueError:
            value = match[3]
        return "node.set", {"target": node(match[1]), "params": {match[2]: value}}
    if match := re.fullmatch(
        r"(连接|断开)\s*(.+)\.([\w]+)\s+(?:到\s*)?(.+)\.([\w]+)", text
    ):
        return ("edge.connect" if match[1] == "连接" else "edge.disconnect"), {
            "source": node(match[2]),
            "output": match[3],
            "target": node(match[4]),
            "input": match[5],
        }
    if match := re.fullmatch(r"(?:新建|添加|创建)(?:节点)?\s*(\S+)(?:\s+(.+))?", text):
        return "node.create", {"kind": match[1], "name": match[2] or ""}
    if any(k in text for k in ("报错", "失败", "没过", "没通过", "出错")):
        return (
            ("review.evidence", {"target": node(target)})
            if target
            else ("log.read", {"lines": 40})
        )
    if "产线" in text or "有哪些节点" in text or text in ("看看", "看图"):
        return "node.find", {}
    if match := re.fullmatch(r"(?:看看|检查|定位|选中|固定焦点)\s*(.+)", text):
        return (
            "ui.focus"
            if text.startswith(("定位", "固定焦点"))
            else "ui.select"
            if text.startswith("选中")
            else "node.get"
        ), {"target": node(match[1])}
    if "这个节点" in text or "参数" in text:
        return "node.get", {"target": node(target)}
    return None, HELP


def render(name, data):
    if name == "node.find":
        return "\n".join(f"{n['name']}  #{n['id']}" for n in data) or "当前图没有节点。"
    if name == "log.read":
        return "\n".join(data) or "当前日志为空。"
    if name == "run.start":
        return "已启动产线，运行 ID 为 " + data["run_id"] + "。可以说「看进度」。"
    if name == "run.plan":
        return (
            f"计划处理 {len(data['order'])} 个节点。"
            + ("预检通过。" if data["ready"] else "预检未通过：" + str(data["error"]))
            + "\n"
            + " → ".join(data["order"])
        )
    if name == "review.evidence" and data and not data.get("result"):
        return "此节点目前没有已记录的校验结果。可先查看运行日志或预检该节点。"
    if data is None:
        return f"已完成 {name}。"
    return json.dumps(data, ensure_ascii=False, indent=2, default=str)[:24000]
