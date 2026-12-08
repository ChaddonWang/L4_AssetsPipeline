"""Desktop control CLI and newline-framed MCP stdio server."""

import argparse
import json
import sys
import time
from .transport import call, instances


def emit(value):
    print(json.dumps(value, ensure_ascii=False, default=str), flush=True)


def serve(instance):
    for stream in (sys.stdin, sys.stdout):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        request = {}
        try:
            request = json.loads(line)
            method = request["method"]
            if "id" not in request:
                continue
            params = request.get("params", {})
            if method == "initialize":
                offered = params.get("protocolVersion")
                known = ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25")
                result = {
                    "protocolVersion": offered if offered in known else known[-1],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "1011usd", "version": "1.0"},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                reply = call("_catalog", {}, instance)
                if not reply["ok"]:
                    raise ValueError(reply["error"]["message"])
                result = {"tools": reply["data"]}
            elif method == "tools/call":
                # Only registered public application tools cross the MCP boundary.
                domain, _, verb = params["name"].partition("_")
                if not domain or not verb:
                    raise ValueError("未知工具")
                reply = call(domain + "." + verb, params.get("arguments", {}), instance)
                result = {
                    "isError": not reply["ok"],
                    "content": [
                        {"type": "text", "text": json.dumps(reply, ensure_ascii=False)}
                    ],
                }
            else:
                emit(
                    {
                        "jsonrpc": "2.0",
                        "id": request["id"],
                        "error": {"code": -32601, "message": "Method not found"},
                    }
                )
                continue
            emit({"jsonrpc": "2.0", "id": request["id"], "result": result})
        except Exception as exc:
            emit(
                {
                    "jsonrpc": "2.0",
                    "id": request.get("id") if isinstance(request, dict) else None,
                    "error": {"code": -32602, "message": str(exc)},
                }
            )
    return 0


def literal(value):
    try:
        return json.loads(value)
    except ValueError:
        return value


def main(argv):
    parser = argparse.ArgumentParser(prog="1011usd " + argv[0])
    parser.add_argument("--instance", help="桌面实例 PID")
    if argv[0] == "mcp":
        parser.add_argument("serve", choices=["serve"])
        parser.add_argument("--stdio", action="store_true")
        return serve(parser.parse_args(argv[1:]).instance)
    if argv[0] == "chat":
        parser.add_argument("text", nargs="*")
        a = parser.parse_args(argv[1:])
        while True:
            try:
                text = " ".join(a.text) if a.text else input("你 > ")
            except (EOFError, KeyboardInterrupt):
                return 0
            if not text.strip():
                return 0
            reply = call("_chat", {"text": text}, a.instance)
            print(reply.get("data") if reply["ok"] else reply["error"]["message"])
            if a.text:
                return int(not reply["ok"])
    parser.add_argument("domain")
    parser.add_argument("verb")
    parser.add_argument("--args", default="{}", help="JSON 参数对象，支持嵌套或数组")
    parser.add_argument("--json", action="store_true")
    parser.add_argument(
        "--follow", action="store_true", help="持续输出 run.watch 事件，直至结束"
    )
    args, rest = parser.parse_known_args(argv[1:])
    op = args.domain + "." + args.verb.replace("-", "_")
    values = json.loads(args.args)
    if not isinstance(values, dict) or len(rest) % 2:
        parser.error("操作参数使用 --key value 或 --args '{...}'")
    fields = {}
    if rest and args.domain != "agent":
        desc = call("app.describe", {"operation": op}, args.instance)
        if not desc["ok"]:
            emit(desc)
            return 1
        fields = desc["data"]["inputSchema"]["properties"]
    for key, value in zip(rest[::2], rest[1::2]):
        if not key.startswith("--"):
            parser.error("参数名应以 -- 开头")
        field = key[2:].replace("-", "_")
        values[field] = (
            value if fields.get(field, {}).get("type") == "string" else literal(value)
        )
    if args.domain == "agent":
        if op == "agent.chat":
            reply = call("_chat", {"text": values["text"]}, args.instance)
        else:
            reply = call(
                "_personal",
                {"action": args.verb.replace("-", "_"), "values": values},
                args.instance,
            )
        emit(reply)
        return int(not reply["ok"])
    if op == "app.instances":
        emit(instances())
        return 0
    if args.follow and op not in ("run.watch", "log.follow"):
        parser.error("--follow 仅适用于 run watch 或 log follow")
    while True:
        reply = call(op, values, args.instance)
        if not args.follow or not reply["ok"]:
            emit(reply)
            return int(not reply["ok"])
        data = reply["data"]
        for event in data["events"]:
            emit(event)
        values["after"] = data["cursor"]
        if data["status"] != "running" and data["cursor"] >= data["total"]:
            return 0
        time.sleep(0.25)
