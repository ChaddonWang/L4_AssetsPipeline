"""Houdini operators reused from the cloth workflow, invoked in hython."""
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys


HOUDINI_TOOLS = {"cloth_quads", "cloth_panel_uv", "quad_remesh", "uv_layout", "mesh_subdivide"}


class HoudiniUnavailable(ValueError):
    pass


def select_backend(kind, params, log=None):
    if kind == "remesh":
        if params["mode"] not in ("uniform", "two_pass_uniform", "houdini_uniform"):
            return None
    elif kind not in HOUDINI_TOOLS or (kind == "quad_remesh" and params["algorithm"] == "preserve_topology"):
        return None
    try:
        return {"name": "houdini", "hython": str(hython_path())}
    except HoudiniUnavailable as exc:
        message = f"Houdini 依赖错误 · {exc} 正在使用本地备用算法（{kind}）。"
        (log or logging.getLogger(__name__).warning)(message)
        return {"name": "local", "warning": message}


def record_backend(result, backend):
    if backend:
        for key in ("model", "report"):
            if key in result:
                result[key]["backend"] = backend["name"]
                if "warning" in backend:
                    result[key]["warnings"] = [*result[key].get("warnings", []), backend["warning"]]
    return result


def hython_path():
    windows = sys.platform == "win32"
    name = "hython.exe" if windows else "hython"
    configured = os.environ.get("HOUDINI_HYTHON")
    if configured:
        candidates = [Path(configured).expanduser()]
    elif os.environ.get("HFS"):
        candidates = [Path(os.environ["HFS"]) / "bin" / name]
    else:
        candidates = [Path(found)] if (found := shutil.which(name)) else []
        if windows:
            program_files = Path(os.environ.get("ProgramFiles") or r"C:\Program Files")
            sidefx = program_files / "Side Effects Software"
            candidates.extend(install / "bin" / name for install in sorted(sidefx.glob("Houdini 22.*"), reverse=True))
        else:
            candidates.append(Path("/opt/hfs22.0/bin/hython"))
    for executable in candidates:
        if executable.is_file() and os.access(executable, os.X_OK):
            return executable.resolve()
    raise HoudiniUnavailable(f"未找到可执行的 {name}。默认使用 Houdini 22，可通过 HOUDINI_HYTHON 指定可执行文件。")


def cook(kind, source, params, folder, executable):
    executable = Path(executable)
    source = Path(source).resolve()
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    entry = Path(__file__).resolve()
    output = folder / "mesh.obj"
    result = folder / "houdini_result.json"
    result.unlink(missing_ok=True)
    output.unlink(missing_ok=True)
    command = [str(executable), str(entry), kind, str(source), str(output), str(result)]
    install = executable.parent.parent
    if sys.platform != "win32" and (install / "houdini_setup_bash").is_file():
        command = ["bash", "-c", 'cd "$1" && source ./houdini_setup_bash >/dev/null && shift && exec "$@"',
                   "houdini-tool", str(install), *command]
    # The outer tool worker terminates descendants when cancelled.
    with (folder / "houdini.log").open("w", encoding="utf-8") as log:
        env = os.environ.copy()
        env.pop("OMNI_CLIENT_PATH", None)
        process = subprocess.run(command, input=json.dumps(params), text=True,
                       stdout=log, stderr=subprocess.STDOUT, env=env, check=False)
    if process.returncode or not result.is_file():
        raise ValueError(f"Houdini 未产出结果，请检查许可证及运行日志 {folder / 'houdini.log'}")
    data = json.loads(result.read_text(encoding="utf-8"))
    if "error" in data:
        raise ValueError("Houdini: " + data["error"])
    if not output.is_file():
        raise ValueError("Houdini 未输出网格")
    return output, data["warnings"]


def cook_mesh(kind, mesh, params, folder, executable):
    from .cloth_mesh import read_mesh, write_mesh

    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "input.obj"
    write_mesh(source, mesh)
    path, warnings = cook(kind, source, params, folder, executable)
    result = read_mesh(path, native=True)
    if not result.faces:
        raise ValueError("Houdini 输出的网格没有多边形")
    result.libraries = mesh.libraries
    return result, warnings


def uv_layout(mesh, params, folder, executable):
    from .cloth_ops import inspect_uv
    from .cloth_uv import enlarge_small_islands

    if params["mode"] == "unwrap" and params["use_source_charts"]:
        from .cloth_repair import chart_seams

        seams = sorted({tuple(sorted(edge)) for edge in (*params["seam_edges"], *chart_seams(mesh))})
        params = {**params, "seam_edges": [list(map(int, edge)) for edge in seams]}
    result, warnings = cook_mesh("uv_layout", mesh, params, folder, executable)
    report = {"enlarged_islands": [], "warnings": warnings}
    if params["min_child_uv_area"]:
        report.update(enlarge_small_islands(result, params["min_child_uv_area"]))
        if report["enlarged_islands"]:
            result, extra = cook_mesh("uv_layout", result, {**params, "mode": "pack"}, folder / "repack", executable)
            warnings.extend(extra)
    mesh.uv = result.uv
    for face, mapped in zip(mesh.faces, result.faces, strict=True):
        if face.points != mapped.points:
            raise ValueError("Houdini UV 展开后的面角身份无法匹配")
        face.uv = mapped.uv
    report["island_count"] = inspect_uv(mesh, {"area_tolerance": 1e-10})["island_count"]
    return report


def _geometry(mesh, seams, require_uv):
    import hou
    import numpy as np

    geo = hou.Geometry()
    points = geo.createPoints(mesh.points.tolist())
    labels = [geo.addAttrib(hou.attribType.Prim, "base_" + name, "")
              for name in ("object", "group", "material", "smoothing")]
    has_uv = all(None not in face.uv for face in mesh.faces)
    if require_uv and not has_uv:
        raise ValueError("重排 UV 需要每个面角已有 UV")
    uv = geo.addAttrib(hou.attribType.Vertex, "uv", (0., 0., 0.)) if has_uv else None
    for face in mesh.faces:
        primitive = geo.createPolygon()
        # Houdini's polygon convention is the reverse of OBJ.
        for point, texcoord in reversed(list(zip(face.points, face.uv))):
            vertex = primitive.addVertex(points[point])
            if uv is not None:
                vertex.setAttribValue(uv, (*mesh.uv[texcoord], 0.))
        for attrib, value in zip(labels, face.labels):
            primitive.setAttribValue(attrib, value)
    if seams:
        group = geo.createEdgeGroup("base_selected_edges")
        group.add(geo.globEdges(" ".join(f"p{a}-{b}" for a, b in seams)))
        if len(group.edges()) != len({tuple(sorted(pair)) for pair in seams}):
            raise ValueError("UV 缝包含不存在的边")
    return geo


def _read_geometry(geo):
    import hou
    import numpy as np
    from asset_factory.cloth_mesh import Face, Mesh

    points = np.asarray(geo.pointFloatAttribValues("P"), dtype=float).reshape(-1, 3)
    vertex_uv = geo.findVertexAttrib("uv")
    point_uv = geo.findPointAttrib("uv")
    names = ("base_object", "base_group", "base_material", "base_smoothing")
    attributes = [geo.findPrimAttrib(name) for name in names]
    faces, uv, uv_ids = [], [], {}
    for primitive in geo.prims():
        if not isinstance(primitive, hou.Polygon) or not primitive.isClosed() or len(primitive.vertices()) < 3:
            raise ValueError("Houdini 输出包含非多边形图元")
        corners = tuple(reversed(primitive.vertices()))
        indices, uvs = [], []
        for corner in corners:
            point = corner.point()
            indices.append(point.number())
            if vertex_uv is None and point_uv is None:
                uvs.append(None)
                continue
            value = (corner.attribValue(vertex_uv) if vertex_uv else point.attribValue(point_uv))[:2]
            if value not in uv_ids:
                uv_ids[value] = len(uv)
                uv.append(value)
            uvs.append(uv_ids[value])
        values = tuple(str(primitive.attribValue(attr)) if attr else "" for attr in attributes)
        faces.append(Face(tuple(indices), tuple(uvs), (None,) * len(indices), values))
    return Mesh(points, faces, uv, [])


def _settings(node, values):
    for name, value in values.items():
        parameter = node.parm(name)
        if parameter is None:
            raise ValueError(f"{node.type().name()} 缺少参数 {name}")
        try:
            parameter.set(value)
        except Exception as exc:
            raise ValueError(f"{node.type().name()}.{name}: {exc}") from exc


def _run(kind, source, output, p):
    import hou
    import numpy as np
    from asset_factory.cloth_mesh import read_mesh, write_mesh
    from asset_factory.cloth_ops import checked_pairs, vector

    network = hou.node("/obj").createNode("geo")
    source_node = network.createNode("file")
    nodes = [source_node]
    mesh = read_mesh(source)
    seams = []
    if kind == "uv_layout" and p["mode"] == "unwrap":
        seams = checked_pairs(p["seam_edges"], len(mesh.points), "UV 缝")
    elif kind == "quad_remesh":
        seams = checked_pairs(p["feature_edges"], len(mesh.points), "特征边")
    if kind == "uv_layout" and p["mode"] == "unwrap" and not seams:
        from asset_factory.cloth_mesh import edges
        if not p["allow_natural_boundary"] or not any(len(uses) == 1 for uses in edges(mesh).values()):
            raise ValueError("UV 展开需要显式缝线，或启用有自由边的网格展开")
    geo = _geometry(mesh, seams, kind == "uv_layout" and p["mode"] == "pack")
    source_grain = kind == "quad_remesh" and p.get("source_grain") and any(
        None not in face.uv for face in mesh.faces)
    if source_grain:
        grain_attr = geo.addAttrib(hou.attribType.Prim, "cloth_grain", (0.,0.,0.))
        for primitive, face in zip(geo.prims(), mesh.faces):
            if None in face.uv:
                continue
            coords = np.asarray([mesh.uv[i] for i in face.uv])
            matrix = coords[1:] - coords[0]
            if np.linalg.matrix_rank(matrix) == 2:
                gradient = np.linalg.lstsq(matrix, mesh.points[list(face.points[1:])] -
                                           mesh.points[face.points[0]], rcond=None)[0][1]
                primitive.setAttribValue(grain_attr, tuple(gradient / max(1e-12, np.linalg.norm(gradient))))
    elif kind == "quad_remesh" and p["grain"]:
        grain = vector(p["grain"], "材料方向")
        length = np.linalg.norm(grain)
        if length == 0:
            raise ValueError("材料方向不能为零")
        geo.addAttrib(hou.attribType.Prim, "cloth_grain", tuple(grain / length))
    intermediate = output.with_name("input.bgeo.sc")
    geo.saveToFile(str(intermediate))
    source_node.parm("file").set(intermediate.as_posix())

    def append(node_type, **settings):
        node = network.createNode(node_type)
        node.setInput(0, nodes[-1])
        _settings(node, settings)
        nodes.append(node)
        return node

    if kind == "houdini_uniform_remesh":
        smoothing = .1 if p["smoothing"] else 0.
        # The coarse pass replaces existing grid connectivity before sizing
        # the final mesh. A single uniform pass can retain the input rows.
        targets = (p["coarse_scale"] * p["edge"], p["edge"]) if p["mode"] == "two_pass_uniform" else (p["edge"],)
        for target in targets:
            append("remesh::2.0", sizing="uniform", targetsize=target,
                   iterations=p["iterations"], smoothing=smoothing)
    elif kind == "quad_remesh":
        append("quadremesh", resolution="quad_count", targetquadcount=p["target_count"], symmetry=0, method=0,
               enableadaptivity=p["adaptive"], featuredges="base_selected_edges" if seams else "",
               featureboundaries=p["feature_boundaries"], output=0, guide=bool(p["grain"] or source_grain),
               guideattrib="cloth_grain", localguideweight=p["guide_weight"], curvature=1,
               localcurvatureweight=p["curvature_weight"], boundary=1,
               localboundaryweight=p["boundary_weight"], fieldsmoothingiterations=p["field_smoothing"],
               usesimplestitching=1)
    elif kind == "uv_layout":
        if p["mode"] == "unwrap":
            append("uvflatten::3.0", seamgroup="base_selected_edges" if seams else "", method={"conformal": "abf", "harmonic": "scp"}[p["method"]])
        append("uvlayout", resolution="custom", customresolution=int(p["resolution"]),
               padding=p["padding"], paddingboundary=p["padding"], rotstep="PI2")
    elif kind == "mesh_subdivide":
        expected_faces = sum(len(face.points) for face in mesh.faces) * 4 ** (p["iterations"] - 1)
        if expected_faces > 2000000:
            raise ValueError("预计细分后超过 200 万面，请减少细分次数")
        append("subdivide", algorithm="osdcc", iterations=p["iterations"], fvarlinear="bilinear", buildpolysoups=0)

    data = _read_geometry(nodes[-1].geometry())
    if kind == "uv_layout":
        if (data.points.shape != mesh.points.shape or not np.allclose(data.points, mesh.points, rtol=2e-7, atol=2e-7)
                or len(data.faces) != len(mesh.faces)):
            raise ValueError("展开后检查发现点面身份改变")
        for original, result in zip(mesh.faces, data.faces):
            if len(set(original.points)) != len(original.points) or set(original.points) != set(result.points):
                raise ValueError("展开后面角身份无法匹配")
            by_point = dict(zip(result.points, result.uv))
            original.uv = tuple(by_point[i] for i in original.points)
            if None in original.uv:
                raise ValueError("展开后存在无 UV 的面角")
        mesh.uv = data.uv
        data = mesh
    elif kind == "mesh_subdivide":
        weight = p.get("shape_smoothing", 1.)
        if weight < 1:
            linear_node = network.createNode("subdivide")
            linear_node.setInput(0, source_node)
            _settings(linear_node, {"algorithm": "osdbilinear", "iterations": p["iterations"],
                                    "fvarlinear": "bilinear", "buildpolysoups": 0})
            linear = _read_geometry(linear_node.geometry())
            nodes.append(linear_node)
            if (data.points.shape != linear.points.shape
                    or len(data.faces) != len(linear.faces)
                    or any(a.points != b.points for a, b in zip(data.faces, linear.faces))):
                raise ValueError("细分拓扑不一致，无法限制 Catmull–Clark 平滑位移")
            data.points = linear.points + weight * (data.points - linear.points)
        data.libraries = mesh.libraries
    errors = [message for node in nodes for message in node.errors()]
    if errors:
        raise ValueError("\n".join(errors))
    write_mesh(output, data)
    return [message for node in nodes for message in node.warnings()]


if __name__ == "__main__":
    # hython starts from the installation directory and may use another Python.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    kind, source, output, result = sys.argv[1:]
    try:
        payload = {"warnings": _run(kind, Path(source), Path(output), json.load(sys.stdin))}
    except Exception as exc:
        payload = {"error": str(exc) or type(exc).__name__}
    Path(result).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
