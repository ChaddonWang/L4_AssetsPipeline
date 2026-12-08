"""Versioned node results, with generated files kept beside the saved project."""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .personal_paths import is_absolute_path

CLOTH_STAGE_VERSIONS = {"garment_native_register": 2, "garment_sleeve_trim": 2, "garment_armhole_sew": 4, "garment_sewn_pose": 5, "garment_coordinate_reference": 2, "garment_native_jobs": 6, "garment_native_publish": 5, "garment_panel_catalog": 4, "garment_panel_jobs": 8, "garment_panel_assemble": 7, "garment_clearance": 1, "garment_tripo_export": 3, "garment_flounce": 2, "garment_proportions": 3, "garment_refit": 2, "garment_benchmark": 5, "garment_reference": 2, "garment_evidence": 2, "garment_pattern": 6, "garment_drape": 16, "garment_wrinkles": 4,
                        "cloth_select": 4, "cloth_basis": 3, "cloth_quads": 4, "cloth_returns": 3,
                        "cloth_regions": 2, "cloth_panel_uv": 3, "cloth_align": 2,
                        "remesh": 2, "quad_remesh": 2, "uv_layout": 2, "mesh_subdivide": 2, "mesh_import": 2}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def cache_root(project_file, output):
    if project_file:
        path = Path(project_file).resolve()
        return path.with_name(path.name + ".cache")
    return Path(output).resolve()


def node_slots(root, nid):
    key = digest(nid)[:24]
    return [root / category / key for category in (".node-cache", ".ai-cache")]


def planning_root(primary, output, nid):
    legacy = Path(output).resolve()
    return legacy if not node_slots(primary, nid)[1].is_dir() and node_slots(legacy, nid)[1].is_dir() else primary


def project_frozen_inputs(graph, primary, output, config, *, verify=False):
    from .ai_cap import frozen_inputs

    legacy = Path(output).resolve()
    snapshot = frozen_inputs(graph, primary, config, verify=verify)
    if primary != legacy:
        snapshot.update({nid: item for nid, item in frozen_inputs(graph, legacy, config, verify=verify).items()
                         if nid not in snapshot})
    return snapshot


def save_project_cache(graph, roots, destination):
    def copy_missing(source, target):
        if not Path(target).exists():
            shutil.copy2(source, target)

    for root in dict.fromkeys(roots):
        if root == destination:
            continue
        for nid in graph.nodes:
            for source, target in zip(node_slots(root, nid), node_slots(destination, nid)):
                if source.is_dir():
                    shutil.copytree(source, target, dirs_exist_ok=True, copy_function=copy_missing)


def clear_node_cache(roots, nids):
    deleted = 0
    for root in dict.fromkeys(roots):
        for nid in nids:
            for path in node_slots(root, nid):
                if path.is_dir():
                    shutil.rmtree(path)
                    deleted += 1
    return deleted


def dependency_links(graph):
    links = {nid: {e.source for e in graph.edges if e.target == nid and not graph.is_feedback_edge(e)}
             for nid in graph.nodes}
    for nid, deps in links.items():
        try:
            deps.update(graph.dependencies(nid))
        except ValueError:
            continue
    return links


def related_nodes(links, nid, direction):
    if direction == "downstream":
        links = {source: {target for target, deps in links.items() if source in deps} for source in links}
    visited, pending = {nid}, list(links[nid])
    while pending:
        item = pending.pop()
        if item not in visited:
            visited.add(item)
            pending.extend(links.get(item, ()))
    visited.remove(nid)
    return visited


def fingerprint(value, *, directory=False):
    if isinstance(value, dict):
        return {key: fingerprint(item, directory=key == "path" and "primary_file" in value)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [fingerprint(item) for item in value]
    if is_absolute_path(value):
        path = Path(value)
        if path.is_file():
            with path.open("rb") as stream:
                return {"file": path.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
        if directory and path.is_dir():
            return {"files": {file.relative_to(path).as_posix(): fingerprint(str(file))
                              for file in sorted(path.rglob("*")) if file.is_file()}}
    return value


def input_paths(previous, current, paths):
    if isinstance(previous, dict) and isinstance(current, dict):
        for key in previous.keys() & current.keys():
            input_paths(previous[key], current[key], paths)
    elif isinstance(previous, list) and isinstance(current, (list, tuple)):
        for old, new in zip(previous, current):
            input_paths(old, new, paths)
    elif is_absolute_path(previous) and is_absolute_path(current):
        paths[previous] = current


def rebase(value, old_folder, new_folder, paths, *, check=False):
    if isinstance(value, dict):
        return {key: rebase(item, old_folder, new_folder, paths, check=check) for key, item in value.items()}
    if isinstance(value, list):
        return [rebase(item, old_folder, new_folder, paths, check=check) for item in value]
    if is_absolute_path(value):
        if value in paths:
            return paths[value]
        path = Path(value)
        if path.is_relative_to(old_folder):
            relative = path.relative_to(old_folder)
            if ".." in relative.parts:
                raise ValueError("缓存路径越界")
            target = new_folder / relative
            if check and not target.exists():
                raise FileNotFoundError(target)
            return str(target)
    return value


class ResultCache:
    def __init__(self, root, *, demo, config):
        self.root, self.demo, self.config = root, demo, config

    def has_versions(self, nid):
        return any(node_slots(self.root, nid)[0].glob("*/record.json"))

    def resolve(self, node, inputs, folder, compute):
        try:
            endpoint = self.config.bases.get(node.provider)
            if node.kind == "text_to_image":
                endpoint = {"text": endpoint, "image": self.config.bases.get("OpenAI")}
            params = {k: v for k, v in node.params.items() if node.kind != "ai_validate" or k != "retry_attempts"}
            evidence = {"parameters": params, "inputs": inputs}
            version = ({"cloth_stage_version": CLOTH_STAGE_VERSIONS[node.kind]}
                       if node.kind in CLOTH_STAGE_VERSIONS else {})
            if node.kind == "hinge_atlas_views":
                version["orthographic_sheet"] = 1
            if node.kind == "hinge_parts_assemble":
                version["assembly_version"] = 4
            if node.kind in {"furniture_intake", "furniture_blockout", "furniture_retopo", "furniture_unwrap", "furniture_publish"}:
                version["visual_mesh_version"] = 4
            if not self.demo and node.provider == "Tripo":
                version["tripo_key_scope"] = hashlib.sha256(self.config.key("Tripo").encode()).hexdigest()
            if node.kind == "garment_proportions":
                from .garment_fit import DATA
                version["trained_proportions"] = fingerprint(str(DATA.resolve()))
            signature = digest({"version": 1, **version, "kind": node.kind, "demo": self.demo, "endpoint": endpoint,
                                "evidence": fingerprint(evidence)})
        except (OSError, ValueError):
            return compute(), False
        entry = node_slots(self.root, node.id)[0] / signature
        files = entry / "files"
        paths = {}
        try:
            stored = json.loads((entry / "record.json").read_text(encoding="utf-8"))
            input_paths(stored["evidence"], evidence, paths)
            rebase(stored["result"], Path(stored["folder"]), files, paths, check=True)
        except (OSError, ValueError, KeyError, TypeError):
            stored = None
        if stored is not None and node.id not in getattr(self, "force_nodes", ()):
            shutil.copytree(files, folder, dirs_exist_ok=True)
            return rebase(stored["result"], Path(stored["folder"]), folder, paths), True
        result = compute()
        if (node.kind == "ai_validate" and not result["validation"]["passed"]
                or isinstance(result.get("report"), dict) and result["report"].get("passed") is False):
            return result, False
        try:
            entry.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=entry.parent, prefix=".pending-") as temporary:
                staging = Path(temporary) / "entry"
                shutil.copytree(folder, staging / "files")
                record = {"folder": str(folder), "evidence": evidence, "result": result}
                (staging / "record.json").write_text(json.dumps(record), encoding="utf-8")
                try:
                    staging.rename(entry)
                except OSError:
                    # Another execution may already have published this signature.
                    if not entry.exists():
                        raise
        except (OSError, ValueError):
            pass  # A cache write failure must not discard the completed result.
        return result, False
