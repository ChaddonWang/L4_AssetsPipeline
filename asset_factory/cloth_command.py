"""Run the bundled production templates on a separate graph from the desktop."""

import argparse
import json
from pathlib import Path, PurePosixPath
import signal
import sys
from tempfile import TemporaryDirectory, mkdtemp
from threading import Event
from urllib.parse import unquote

from PySide6.QtCore import QSettings

from .api_profiles import NODE_PROVIDERS, resolve_profile, upgrade_profiles
from .base_tools import MESH_FORMATS
from .branding import CLOTH_SETTINGS
from .cloth_pipeline import cloth_template
from .cloth_source import local_raw, select_raw
from .credentials import keyring
from .delivery_write import destination_path
from .engine import Executor, validate
from .houdini_tools import select_backend
from .normalization import MESH_SUFFIXES
from .normalization_pipeline import normalization_pipeline
from .nucleus import authority, remote_file
from .personal_paths import asset_path
from .providers import APIConfig, Cancelled
from .recognition import skill_context
from .stage_validation import execution_with_validation_loops
from .surface_pipeline import surface_asset_template
from .surface_input import FORMATS as SURFACE_FORMATS
from .tool_worker import run_worker


def desktop_config():
    settings = QSettings("1011USD", CLOTH_SETTINGS)
    config = APIConfig()
    config.bases.pop("Meshy", None)
    try:
        profiles = json.loads(settings.value("api/profiles", "{}"))
        if isinstance(profiles, dict) and settings.contains("api/profiles"):
            config.profiles = upgrade_profiles(profiles, settings)
    except ValueError:
        pass
    for provider, base in config.bases.items():
        config.bases[provider] = settings.value("api/" + provider) or base
        try:
            if secret := keyring(provider, namespace=CLOTH_SETTINGS):
                config.keys[provider] = secret
        except RuntimeError:
            pass
    return config


def set_source(graph, source):
    switch = next(n for n in graph.nodes.values() if n.kind == "path_switch")
    remote = source.startswith("omniverse://")
    port = "omni_path" if remote else "file_path"
    edge = next(e for e in graph.edges if e.target == switch.id and e.input == port)
    graph.nodes[edge.source].params["uri" if remote else "file_path"] = source
    switch.params["source"] = int(remote)
    return switch


def raw_file_choice(names, asset_id, requested):
    candidates = [Path(name) for name in names if Path(name).suffix.lower() in MESH_FORMATS]
    if not requested and len(candidates) == 2 and candidates[0].stem == candidates[1].stem:
        if {file.suffix.lower() for file in candidates} == {".fbx", ".obj"}:
            requested = next(file.name for file in candidates if file.suffix.lower() == ".fbx")
    return select_raw(names, asset_id, requested)


def find_raw_file(source, relative_file, cancelled, credentials=None):
    if source.startswith("omniverse://"):
        with TemporaryDirectory(prefix="ozoopipe-source-") as temporary:
            def probe(uri, label):
                result = run_worker("omniPath", {}, {"uri": uri}, Path(temporary) / label,
                                    credentials, cancelled, lambda _: None)
                return result["omni_path"]

            listing = probe(source, "root")
            if not any(e["name"] == "3d_raw" and e["directory"] for e in listing.get("entries", [])):
                return None
            raw = probe(remote_file(listing, "3d_raw"), "raw")
            names = [e["name"] for e in raw["entries"] if not e["directory"] and "/" not in e["name"]]
            return raw_file_choice(names, unquote(source.rsplit("/", 1)[-1]), relative_file)
    local = Path(source)
    if not local.exists():
        raise ValueError(f"源路径不存在：{local}")
    raw = local / "3d_raw"
    if not raw.is_dir():
        return None
    names = [p.name for p in raw.iterdir() if p.is_file() and p.resolve().is_relative_to(raw.resolve())]
    requested = raw_file_choice(names, local.name, relative_file)
    return local_raw(local, requested)[0].name


def normalization_source(source, credentials, cancelled):
    with TemporaryDirectory(prefix="ozoopipe-source-") as temporary:
        data = run_worker("asset_inventory", {}, {"target_file_path": source}, Path(temporary),
                          credentials, cancelled, lambda _: None)["inventory"]
    if data["selected_file"]:
        if Path(data["selected_file"]).suffix.lower() not in MESH_SUFFIXES:
            raise ValueError("请提供支持的三维服装网格文件")
        return source
    models = [row["path"] for row in data["files"]
              if "/" not in row["path"] and PurePosixPath(row["path"]).suffix.lower() in MESH_SUFFIXES]
    if len(models) != 1:
        raise ValueError("普通源目录需要一个顶层主模型。请直接指定服装模型文件")
    if source.startswith("omniverse://"):
        return remote_file({"uri": source, "directory": True}, models[0])
    return str(Path(source) / models[0])


def check_surface_source(source, credentials, cancelled):
    with TemporaryDirectory(prefix="ozoopipe-source-") as temporary:
        folder = Path(temporary)
        if source.startswith("omniverse://"):
            result = run_worker("omniPath", {}, {"uri": source}, folder / "source", credentials,
                                cancelled, lambda _: None)
            asset_source = {"omni_path": result["omni_path"]}
        else:
            asset_source = {"file_path": source}
        return run_worker("deformable_surface_check", {"asset_source": asset_source}, {"relative_file": ""},
                          folder / "handoff", credentials, cancelled, lambda _: None)["report"]["asset_id"]


def prepare(graph, config, target=None):
    targets = [target] if target else None
    order, bodies, loops = execution_with_validation_loops(graph, targets, ())
    validate(graph, order if bodies or loops else graph.order(targets, (), {}), config, False, (), {})
    # Inspect conditional stages too, before the first paid request.
    for nid in order:
        node = graph.nodes[nid]
        if node.kind in NODE_PROVIDERS:
            skill_context(node.params.get("skill_files", []))
            config.key(resolve_profile(node.kind, node.params, config)["provider"])
        if node.ai_cap and node.ai_cap["enabled"]:
            skill_context(node.ai_cap.get("skill_files", []))
            config.key(resolve_profile("ai_cap", node.ai_cap, config)["provider"])
    return targets


def run(args, config, cancelled):
    source, output = destination_path(args.source), destination_path(args.output)
    work_root = asset_path(args.work_dir)
    surface = args.template == "surface"
    source_remote = source.startswith("omniverse://")
    credentials = config.nucleus.get(authority(source)) if source_remote else None
    if not output.startswith("omniverse://") and Path(output).exists() and not Path(output).is_dir():
        raise ValueError("--output 需要目录路径")
    if not source_remote:
        local = Path(source)
        if not local.exists():
            raise ValueError(f"源路径不存在：{local}")
        if surface and local.is_file() and local.suffix.lower() not in SURFACE_FORMATS:
            raise ValueError("surface 输入需要已分组的 FBX、USD、USDA 或 USDC")
    raw_file = None if surface else find_raw_file(source, args.relative_file, cancelled, credentials)
    needs_intake = not (surface or raw_file)
    if not raw_file and args.relative_file:
        raise ValueError("--relative-file 仅用于 3d_raw，其他输入请直接提供模型文件路径")
    def log(line):
        print(config.redact(line), file=sys.stderr, flush=True)

    backend = None if surface else select_backend("cloth_quads", {}, log)
    intake_source = normalization_source(source, credentials, cancelled) if needs_intake else None

    graph = surface_asset_template() if surface else cloth_template()
    set_source(graph, source)
    final = next(n for n in graph.nodes.values() if n.kind == "write" and n.params["mode"] == "path")
    final.params["destination"] = output
    intermediate = next((n for n in graph.nodes.values() if n.kind == "write" and n.params["mode"] == "intermediate"), None)
    if intermediate:
        intermediate.params["destination"] = str(work_root / "intermediate")
        next(n for n in graph.nodes.values() if n.kind == "mesh_import").params["relative_file"] = raw_file or ""
    prepare(graph, config)
    templates = [graph.name]
    if needs_intake:
        intake = normalization_pipeline(include_batch=False)
        switch = set_source(intake, intake_source)
        normalize = next(intake.nodes[e.target] for e in intake.edges if e.source == switch.id and e.output == "asset_source")
        intake_targets = prepare(intake, config, normalize.id)
        templates.insert(0, intake.name)

    if args.check:
        result = {"status": "ready", "templates": templates, "source": source, "raw_file": raw_file,
                  "destination": output, "entry_pattern": "<资产根>/simready_usd/<资产名>.usda"}
        if surface:
            result["asset_id"] = check_surface_source(source, credentials, cancelled)
        elif backend:
            result["geometry_backend"] = backend["name"]
        if intake_source:
            result["model"] = intake_source
        return result

    work_root.mkdir(parents=True, exist_ok=True)
    job = Path(mkdtemp(prefix="cloth-", dir=work_root))
    print(f"任务目录 · {job}", file=sys.stderr, flush=True)

    def execute(pipeline, folder, targets=None):
        executor = Executor(pipeline, config, job / folder, demo=False, cancelled=cancelled, log=log)
        return executor.run(targets)

    if needs_intake:
        results, _ = execute(intake, "normalize", intake_targets)
        set_source(graph, results[normalize.id]["asset_files"]["path"])
    if intermediate:
        intermediate.params["destination"] = str(job / "intermediate")
    results, run_dir = execute(graph, "asset")
    readback = next(n for n in graph.nodes.values() if n.kind == "usd_delivery_readback")
    end = next(n for n in graph.nodes.values() if n.kind == "end")
    report = results.get(readback.id, {}).get("report", {})
    uri = results.get(final.id, {}).get("report", {}).get("primary_uri", "")
    if end.id not in results or not report.get("passed") or not report.get("package_bytes_match") or not uri.endswith(".usda"):
        raise ValueError(f"USDA 写出或回读验收未完成。运行记录：{run_dir}")
    return {"status": "verified", "templates": templates, "entry": uri,
            "files_verified": report["verified_files"], "run_directory": run_dir}


def main(argv):
    parser = argparse.ArgumentParser(prog="1011usd cloth", description="使用内置模板处理一件服装，输出完整 USDA 资产。")
    parser.add_argument("--source", required=True, help="本地或 Nucleus 原料资产目录或模型文件")
    parser.add_argument("--output", required=True, help="本地或 Nucleus 发布目录")
    parser.add_argument("--template", choices=("auto", "surface"), default="auto",
                        help="已分组且具备 Sim / High 的 FBX 或 USD 使用 surface")
    parser.add_argument("--relative-file", default="", help="3d_raw 有多个候选模型时指定其文件名")
    parser.add_argument("--work-dir", default="outputs/cloth-runs", help="本地运行记录和中间交付目录")
    parser.add_argument("--check", action="store_true", help="只读源路径和预检模板，无 API 推理和发布")
    args = parser.parse_args(argv)
    config = desktop_config()
    cancelled = Event()
    previous = signal.signal(signal.SIGINT, lambda *_: cancelled.set())
    try:
        print(json.dumps(run(args, config, cancelled), ensure_ascii=False), flush=True)
    except Cancelled:
        print("任务已取消。", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(config.redact(exc), file=sys.stderr)
        return 130 if cancelled.is_set() else 1
    finally:
        signal.signal(signal.SIGINT, previous)
    return 0
