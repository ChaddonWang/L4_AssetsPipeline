"""Independent nodes shared by the DAG executor and a future MCP adapter."""
from pathlib import Path, PurePosixPath
import threading
from urllib.parse import unquote, urlsplit

from .base_specs import BASE_TOOLS, CLOTH_EXPORT_FORMATS, GEOMETRY_TOOLS, OPTIONAL_INPUTS, TOOLS
from .houdini_tools import HOUDINI_TOOLS, hython_path
from .nucleus import authority, normalize_uri, remote_file


MESH_FORMATS = {".obj", ".fbx", ".usd", ".usda", ".usdc"}
PASSTHROUGH = {"mesh_inspect", "uv_inspect", "topology_compare"}
POSITION_ONLY = {"mesh_contact_repair", "mesh_collar_flow", "mesh_midpoint", "mesh_project", "pose_separate", "mesh_relax"}


def validate_tool(kind, inputs, parameters):
    """Validate before starting a worker. Input values are optional at DAG preflight."""
    tool = TOOLS[kind]
    required = set(tool.inputs) - OPTIONAL_INPUTS.get(kind, set())
    if missing := required - inputs.keys():
        raise ValueError(f"{tool.title}: 缺少 {', '.join(sorted(missing))} 输入")
    if unknown := inputs.keys() - set(tool.inputs):
        raise ValueError(f"{tool.title}: 不支持的输入 {', '.join(sorted(unknown))}")
    p = tool.parameters(parameters)
    if kind == "omniPath":
        p["uri"] = normalize_uri(p["uri"])
    if kind == "write":
        from .delivery_write import destination_path, write_destination
        bundle = inputs["asset_files"]
        if bundle is None and p["mode"] in ("intermediate", "path") and not p["destination"]:
            return p
        p["destination"] = (write_destination(bundle, p) if bundle is not None
                            else destination_path(p["destination"]))
    if kind == "mesh_import" and len(inputs) > 1:
        raise ValueError("导入网格只能连接一个文件来源")
    if kind == "mesh_import" and not inputs:
        source = Path(p["file"]).expanduser()
        if p["raw_asset"]:
            from .cloth_source import local_raw
            raw, _ = local_raw(source.resolve(), p["relative_file"]) if p["file"] else (None, None)
            if raw is None:
                raise ValueError("请选择包含 3d_raw 的资产目录")
        else:
            raw = source
        if raw.suffix.lower() not in MESH_FORMATS or not raw.is_file():
            raise ValueError("导入网格需要存在的 OBJ / FBX / USD 文件，或连接文件来源")
        if raw.suffix.lower() == ".fbx":
            hython_path()
        p["file"] = str(source.resolve())
    if kind in HOUDINI_TOOLS and not (kind == "quad_remesh" and p["algorithm"] == "preserve_topology"):
        hython_path()
    if kind == "cloth_export":
        if ("bind_sim" in inputs) != ("bind_high" in inputs):
            raise ValueError("导出的 bind sim 与 bind high 需要成对连接")
        if p["format"] == "fbx":
            from .cloth_fbx import sdk_paths
            sdk_paths()
    return p


def describe_base_tools():
    """MCP discovery: each dictionary supplies a stable kind, port names, and parameter schema."""
    from .graph import SPECS

    library = {}
    for kind in ("omniPath", *BASE_TOOLS):
        spec = SPECS[kind]
        tool = TOOLS.get(kind)
        properties = ({field.name: field.schema() for field in tool.fields} if tool else
                      {name: {"type": {bool: "boolean", int: "integer", float: "number", str: "string"}[type(value)],
                              "default": value} for name, value in spec.defaults.items()})
        library[kind] = {"title": spec.title, "description": tool.description if tool else spec.subtitle,
                         "inputs": dict(spec.inputs), "outputs": dict(spec.outputs),
                         "optional_inputs": sorted(OPTIONAL_INPUTS.get(kind, ())),
                         "parameters": {"type": "object", "properties": properties, "additionalProperties": False}}
    return library


def run_base_tool(kind, inputs, parameters, folder, *, cancelled=None, log=None, nucleus_credentials=None, repair=False):
    """MCP execution contract.

    Call with the stable node kind, an input-port mapping, JSON parameters and a
    dedicated local output directory. Mesh ports use {"path": "/absolute/model.obj"}
    or the "model" result of another call. Nucleus import consumes the "omni_path"
    result of omniPath. For mesh import, "asset_source" wraps one "file_path"
    or "omni_path" value from a graph Switch. Returns output-port values.
    Positions and distances use mesh units and IDs are zero-based. Keep credentials
    in the host session and pass their authority mapping out of band. Do not expose
    credentials in the MCP schema or reuse an output directory for concurrent calls.
    """
    from .geometry import process_geometry
    from .graph import SPECS
    from .tool_worker import run_worker

    if kind in CLOTH_EXPORT_FORMATS:
        kind, parameters = "cloth_export", {**parameters, "format": CLOTH_EXPORT_FORMATS[kind]}
    if kind not in (*BASE_TOOLS, "omniPath"):
        raise ValueError("未知 BaseTools 节点")
    if unknown := parameters.keys() - SPECS[kind].defaults.keys():
        raise ValueError(f"未知参数: {', '.join(sorted(unknown))}")
    cancel = cancelled if cancelled is not None else threading.Event()
    if log is None:
        log = lambda message: None
    if kind in GEOMETRY_TOOLS:
        if inputs.keys() != {"model"}:
            raise ValueError(f"{kind}: 需要一个 model 输入")
        p = {**SPECS[kind].defaults, **parameters}
        return {"model": process_geometry(kind, inputs["model"], p, folder, cancel, log)}
    p = validate_tool(kind, inputs, parameters)
    if kind == "mesh_import" and "asset_source" in inputs:
        inputs = inputs["asset_source"]
        if not isinstance(inputs, dict) or inputs.keys() not in ({"file_path"}, {"omni_path"}):
            raise ValueError("Switch 的输出必须包含一个本地或 Nucleus 来源")
    if kind == "deformable_surface_check":
        source = inputs["asset_source"]
        if not isinstance(source, dict) or source.keys() not in ({"file_path"}, {"omni_path"}):
            raise ValueError("输入检查需要一个本地或 Nucleus 来源")
    credentials = None
    if nucleus_credentials:
        if kind == "omniPath":
            credentials = nucleus_credentials.get(authority(p["uri"]))
        elif kind in ("usd_asset_convert", "surface_physx", "usd_delivery_readback") and inputs["asset_files"]["path"].startswith("omniverse://"):
            credentials = nucleus_credentials.get(authority(inputs["asset_files"]["path"]))
        elif kind == "write" and p["destination"].startswith("omniverse://"):
            credentials = nucleus_credentials.get(authority(p["destination"]))
        elif kind == "cloth_export" and p["format"] == "usd":
            from .cloth_source import texture_source
            location = texture_source(inputs.get("raw", {}), p["texture_directory"])
            if location.startswith("omniverse://"):
                credentials = nucleus_credentials.get(authority(location))
        elif kind == "mesh_import" and "omni_path" in inputs:
            credentials = nucleus_credentials.get(authority(inputs["omni_path"]["uri"]))
        elif kind == "deformable_surface_check" and "omni_path" in source:
            credentials = nucleus_credentials.get(authority(source["omni_path"]["uri"]))
    return run_worker(kind, inputs, p, folder, credentials, cancel, log, **({"repair": True} if repair else {}))


def mesh_source_uri(location, p, credentials):
    if p["raw_asset"]:
        from .cloth_source import nucleus_raw
        return nucleus_raw(location, p["relative_file"], credentials)
    return remote_file(location, p["relative_file"]), None


def import_mesh(inputs, p, folder, credentials):
    from .cloth_mesh import read_mesh
    from .houdini_tools import cook
    from .nucleus import download

    uri, warnings, asset_id = None, [], None
    if "asset_files" in inputs:
        from .normalization import relative_path
        bundle = inputs["asset_files"]
        root = Path(bundle["path"]).resolve()
        relative = relative_path(p["relative_file"] or bundle["primary_file"])
        source = (root / relative).resolve()
        if not source.is_relative_to(root) or not source.is_file():
            raise ValueError("归一化资产的模型路径无效")
        if p["raw_asset"]:
            if source.parent.name != "3d_raw":
                raise ValueError("归一化资产的原始模型需要位于 3d_raw")
            asset_id = source.parent.parent.name
    elif "file_path" in inputs:
        source = Path(inputs["file_path"]).expanduser().resolve()
        if p["raw_asset"]:
            from .cloth_source import local_raw
            source, asset_id = local_raw(source, p["relative_file"])
        if not source.is_file():
            raise ValueError("File Path 必须指向具体模型文件")
    elif "omni_path" in inputs:
        uri, asset_id = mesh_source_uri(inputs["omni_path"], p, credentials)
        suffix = PurePosixPath(unquote(urlsplit(uri).path)).suffix.lower()
        if suffix not in MESH_FORMATS:
            raise ValueError("Nucleus 模型须为 OBJ / FBX")
        if suffix == ".fbx":
            hython_path()
        source = folder / ("source" + suffix)
        download(uri, source, credentials)
    else:
        source = Path(p["file"])
        if p["raw_asset"]:
            from .cloth_source import local_raw
            source, asset_id = local_raw(source, p["relative_file"])
    if source.suffix.lower() not in MESH_FORMATS:
        raise ValueError("后续网格导入支持 OBJ / FBX / USD")
    path = source
    if source.suffix.lower() == ".fbx":
        path, warnings = cook("mesh_import", source, p, folder)
    elif source.suffix.lower() in (".usd", ".usda", ".usdc"):
        from .raw_usd import to_obj
        path = folder / "mesh.obj"
        to_obj(source, path, canonical_cloth=p["raw_asset"])
    flat_towel = p.get("flat_towel_midsurface", False)
    if flat_towel and (not p["raw_asset"] or source.suffix.lower() != ".obj"):
        raise ValueError("毛巾中面模式需要 3d_raw 下的 OBJ")
    parsed = read_mesh(path, native=True)
    if p["raw_asset"] and source.suffix.lower() not in (".usd", ".usda", ".usdc"):
        from .cloth_mesh import write_mesh
        parsed.points *= p["legacy_scale_to_cm"]
        if p["legacy_up_axis"] == "Z":
            parsed.points = parsed.points[:, [0, 2, 1]]
            parsed.points[:, 2] *= -1
            parsed.normals = [(x, z, -y) for x, y, z in parsed.normals]
        if flat_towel:
            from .towel_surface import midsurface
            parsed = midsurface(parsed)
        path = folder / "raw_cm.obj"
        write_mesh(path, parsed, preserve_records=True)
    return {"path": str(path), "source_uri": uri, "source_path": str(source),
            "vertex_count": len(parsed.points), "polygon_count": len(parsed.faces),
            "attributes": "polygon_obj", "warnings": warnings,
            **({"sheet_front": "+Y"} if flat_towel else {}),
            **({"asset_id": asset_id, "meters_per_unit": .01, "up_axis": "Y"} if p["raw_asset"] else {})}


def compute_tool(kind, inputs, p, folder, credentials, *, repair=False):
    if kind == "houdini_uniform_remesh":
        import numpy as np
        from .cloth_mesh import read_mesh, triangles
        from .houdini_tools import cook

        source = inputs["model"]
        source_path = Path(source["path"])
        mesh = read_mesh(source_path)
        edge = float(p["target_size"])
        if p["size_mode"] == "relative":
            edge *= float(np.linalg.norm(np.ptp(mesh.points, axis=0)))
        if edge <= 0:
            raise ValueError("输入模型尺寸为零")
        faces, _ = triangles(mesh)
        a, b, c = mesh.points[faces].transpose(1, 0, 2)
        area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
        if area / (np.sqrt(3) / 4 * edge ** 2) > 2_000_000:
            raise ValueError("目标边长过小，预计超过 200 万面")
        path, warnings = cook(kind, source_path, {**p, "edge": edge}, folder)
        mesh = read_mesh(path, native=True)
        if any(len(face.points) != 3 for face in mesh.faces):
            raise ValueError("Houdini Remesh 须输出三角网格")
        return {"model": {**source, "path": str(path), "source_path": source["path"],
                          "algorithm": "Houdini Remesh 2.0 (Uniform)", "warnings": warnings,
                          "target_edge_length": edge,
                          "vertex_count": len(mesh.points), "face_count": len(mesh.faces),
                          "polygon_count": len(mesh.faces)}}
    if kind.startswith("garment_"):
        from .garment_raw import run_garment
        return run_garment(kind, inputs, p, folder)
    if kind == "hinge_atlas_views":
        from .hinge_atlas_views import orthographic_sheet
        return {"images": [str(orthographic_sheet(inputs["images"], folder))]}
    if kind == "hinge_parts_assemble":
        from .hinge_assembly import assemble
        return assemble(inputs, folder)
    if kind == "tripo_visual_export":
        from .tripo_visual import export_visual
        return export_visual(inputs["model"], folder, p["split_parts"])
    if kind == "furniture_raw_study":
        from .furniture_raw import raw_study
        return raw_study(inputs, folder)
    if kind == "furniture_retopo":
        from .furniture_topology import retopo
        return retopo(inputs, folder)
    if kind == "furniture_unwrap":
        from .furniture_topology import unwrap
        return unwrap(inputs, folder, p["resolution"])
    if kind == "furniture_swatch":
        from .furniture_textures import swatch_prompt
        return {"text": swatch_prompt(inputs["object"], inputs["text"])}
    if kind in ("furniture_bake", "furniture_publish"):
        from .furniture_textures import bake, publish
        return bake(inputs, folder) if kind == "furniture_bake" else publish(inputs, folder, p["surface_mode"])
    if kind in ("furniture_intake", "furniture_blockout", "furniture_finish"):
        from .furniture_art import intake, blockout, finish
        if kind == "furniture_intake":
            return intake(inputs, folder, measure_elevation=p["measure_elevation"])
        return (blockout if kind == "furniture_blockout" else finish)(inputs, folder)
    if kind == "deformable_surface_check":
        from .surface_input import inspect_source
        return inspect_source(inputs["asset_source"], p, folder, credentials)
    if kind == "write":
        from .delivery_write import write_delivery
        return write_delivery(inputs["asset_files"], p, credentials)
    if kind == "surface_physx":
        from .surface_asset import add_physx
        return add_physx(inputs["asset_files"], folder, credentials, p["physics_parameters"])
    if kind == "usd_delivery_readback":
        from .surface_asset import verify_published
        return verify_published(inputs["asset_files"], folder, credentials)
    if kind == "usd_asset_convert":
        from .surface_asset import convert
        return convert(inputs["asset_files"], folder, credentials, params=p)
    if kind == "asset_inventory":
        from .normalization_io import inventory
        return {"inventory": inventory(p["target_file_path"], credentials)}
    if kind == "asset_materialize":
        from .normalization_io import materialize
        return materialize(p, folder, credentials)
    if kind == "omniPath":
        from .nucleus import read_path
        return {"omni_path": read_path(p["uri"], credentials)}
    if kind == "mesh_source_signature":
        from .nucleus import read_path
        uri, _ = mesh_source_uri(inputs["omni_path"], p, credentials)
        return read_path(uri, credentials)
    if kind == "mesh_import":
        return {"model": import_mesh(inputs, p, folder, credentials)}
    if kind == "cloth_export":
        if p["format"] == "fbx":
            from .cloth_fbx import export
            return export(inputs, p, folder)
        from .cloth_usd import export
        return export(inputs, p, folder, credentials)

    if kind in {"cloth_sites","cloth_binding","cloth_attachment","cloth_regions","cloth_select","cloth_basis","cloth_quads","cloth_returns","cloth_panel_uv","cloth_align"}:
        from .cloth_stages import construct
        return construct(kind, inputs, p, folder)

    passthrough = (
        kind == "mesh_extract" and p["keep_all_if_empty"] and not (p["faces"] or p["component_seeds"])
        or kind == "mesh_sew" and p["skip_if_empty"] and not (p["pairs"] or p["bridge_chains"] or p["fill_loops"])
        or kind == "mesh_fold" and p["skip_if_empty"] and not p["vertices"]
        or kind == "pose_separate" and p["skip_if_empty"] and not p["offsets"]
    )
    if passthrough:
        return {"model": inputs["model"], "report": {"applied": False}}

    from . import cloth_ops
    from .cloth_mesh import read_mesh, write_mesh
    from .houdini_tools import cook

    native = kind in {"topology_compare", "pose_separate", "uv_layout", "uv_inspect", "uv_transfer", "mesh_midpoint", "mesh_subdivide", "mesh_collar_flow"}
    model = inputs["model"]
    mesh = read_mesh(model["path"], native=native)
    reference = read_mesh(inputs["reference"]["path"], native=native) if "reference" in inputs else None
    if kind == "mesh_match_seams":
        from .cloth_repair import match_seams
        return match_seams(mesh, inputs["selection"], p)
    if kind == "mesh_plan_seams":
        from .cloth_repair import preflight_seams
        return {"report": preflight_seams(mesh, p)}
    report = None
    if kind == "mesh_inspect":
        report = cloth_ops.inspect(mesh, p)
        report["coordinates"] = {key: model[key] for key in ("meters_per_unit", "up_axis") if key in model}
        if p["seam_candidates"]:
            from .cloth_repair import seam_candidates
            report["seam_candidates"] = seam_candidates(mesh, report["largest_components"], p["seam_tolerance"])
            report["seam_tolerance"] = p["seam_tolerance"]
            report["component_count"] = len(report["components"])
        expected = p["expected_components"]
        expected_loops = p["expected_boundary_loops"]
        loop_count = len(report["boundary_loops"])
        loop_match = expected_loops < 0 or loop_count == expected_loops
        issues = {}
        if p["require_valid_surface"]:
            checks = ("branched_boundaries", "nonmanifold_vertices", "nonmanifold_edges", "inconsistent_winding_edges",
                      "invalid_polygon_faces", "degenerate_faces", "self_intersecting_faces")
            issues = {key: len(report[key]) for key in checks if report.get(key)}
        if report.get("equilateral_passed") is False:
            if not p["report_failures"]:
                raise ValueError(f"Sim 近等边三角面占比不足：{report['equilateral_fraction']:.2%}")
            issues["non_equilateral_faces"] = round(len(mesh.faces) * (1 - report["equilateral_fraction"]))
        if report.get("edge_direction_passed") is False:
            if not p["report_failures"]:
                raise ValueError(f"Sim 平面边方向集中度过高：{report['edge_direction_bias']:.3f}")
            issues["edge_direction_bias_above_target"] = 1
        components_match = expected < 0 or len(report["components"]) == expected
        if p["report_failures"] or p["require_valid_surface"]:
            from collections import Counter
            report["face_shape_counts"] = {str(size): int(count) for size, count in Counter(len(f.points) for f in mesh.faces).items()}
            report["boundary_geometry"] = [
                {"vertices": len(loop), "center": mesh.points[loop].mean(axis=0).round(4).tolist(),
                 "bounds": [mesh.points[loop].min(axis=0).round(4).tolist(), mesh.points[loop].max(axis=0).round(4).tolist()]}
                for loop in report["boundary_loops"]
            ]
        if p["report_failures"]:
            report.update(passed=not issues and components_match and loop_match, issue_counts=issues,
                          component_count=len(report["components"]), expected_components=expected,
                          boundary_loop_count=loop_count, expected_boundary_loops=expected_loops)
        elif not components_match:
            raise ValueError(f"基面有 {len(report['components'])} 个连通块，预期 {expected}。请确认版片连接和缝合边。")
        elif not loop_match:
            raise ValueError(f"基面有 {loop_count} 个自由边界环，预期 {expected_loops}")
        elif issues:
            samples = {key: report[key][:10] for key in issues}
            raise ValueError(f"基面检查未通过，请核对提取、缝合与绕序 · {samples}")
    elif kind == "mesh_extract":
        report = cloth_ops.extract(mesh, p)
    elif kind == "uv_inspect":
        report = cloth_ops.inspect_uv(mesh, p)
        report["issue_counts"] = {key: len(value) for key, value in report.items()
                                  if isinstance(value, list) and value and key != "clockwise_islands"}
    elif kind == "uv_transfer":
        report = cloth_ops.transfer_uv(mesh, reference, p)
    elif kind == "topology_compare":
        report = cloth_ops.compare_topology(mesh, reference)
    elif kind == "mesh_project":
        report = cloth_ops.project(mesh, reference, p)
    elif kind == "mesh_relax":
        report = cloth_ops.relax(mesh, p)
    elif kind == "quad_remesh" and p["algorithm"] == "preserve_topology":
        from .cloth_repair import pair_quads
        mesh, report = pair_quads(mesh, p["target_count"], p["preserve_feature_faces"])
    elif kind == "mesh_contact_repair":
        from .cloth_repair import repair_contacts
        report = repair_contacts(mesh, p)
    elif kind == "mesh_collar_flow":
        from .collar_flow import collar_flow
        report = collar_flow(mesh, p, repair=repair)
        if not report["repair_applied"]:
            return {"model": model, "report": report}
    elif kind == "mesh_midpoint":
        cloth_ops.midpoint(mesh, reference, p)
    elif kind == "mesh_fold":
        report = cloth_ops.fold(mesh, p)
    elif kind == "mesh_sew":
        report = cloth_ops.sew(mesh, p)
    elif kind == "mesh_orient":
        cloth_ops.orient(mesh, p)
    elif kind == "pose_separate":
        cloth_ops.separate(mesh, p)

    result = {"model": model}
    if kind not in PASSTHROUGH and (kind != "mesh_project" or p["apply"]):
        warnings = []
        if kind in HOUDINI_TOOLS and not (kind == "quad_remesh" and p["algorithm"] == "preserve_topology"):
            # The quad operation is also available after existing triangle tools (PLY).
            source = Path(model["path"])
            if source.suffix.lower() != ".obj":
                source = folder / "input.obj"
                write_mesh(source, mesh)
            native_params = p
            if kind == "uv_layout" and p["mode"] == "unwrap" and p["use_source_charts"]:
                from .cloth_repair import chart_seams
                seams = sorted({tuple(sorted(edge)) for edge in (*p["seam_edges"], *chart_seams(mesh))})
                native_params = {**p, "seam_edges": seams}
            path, warnings = cook(kind, source, native_params, folder)
            mesh = read_mesh(path, native=True)
            if kind == "uv_layout":
                report = {"enlarged_islands": []}
                if p["min_child_uv_area"]:
                    from .uv_packing import enlarge_small_islands

                    report = enlarge_small_islands(mesh, p["min_child_uv_area"])
                    if report["enlarged_islands"]:
                        expanded = folder / "uv_enlarged.obj"
                        write_mesh(expanded, mesh)
                        packing = folder / "uv_repack"
                        packing.mkdir()
                        path, extra = cook(kind, expanded, {**native_params, "mode": "pack"}, packing)
                        warnings.extend(extra)
                        mesh = read_mesh(path, native=True)
        else:
            path = folder / "mesh.obj"
            write_mesh(path, mesh, preserve_records=kind in POSITION_ONLY)
        result["model"] = {"path": str(path), "source_path": model["path"], "operation": kind,
                           "vertex_count": len(mesh.points), "polygon_count": len(mesh.faces),
                           "parameters": p, "demo": model.get("demo", False), "warnings": warnings,
                           **{key: model[key] for key in ("asset_id", "meters_per_unit", "up_axis") if key in model}}
    if report is not None:
        result["report"] = report
    return result
