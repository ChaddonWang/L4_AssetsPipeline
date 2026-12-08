"""Local geometry operations, executed in a cancellable native-library subprocess."""
from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys
import time

from .base_specs import migrate_mesh_parameters

KINDS = {"remesh", "reduce", "tetmesh", "coacd", "polyhole"}


def validate_params(kind, p):
    def number(key, low, high, integer=False):
        value = p[key]
        try:
            valid = math.isfinite(float(value)) and low <= float(value) <= high
            valid = valid and (not integer or int(value) == float(value))
        except (ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            raise ValueError(f"{kind}: {key} 需要在 {low}–{high} 范围内" + ("的整数" if integer else ""))

    def choice(key, values):
        if p[key] not in values:
            raise ValueError(f"{kind}: 无效的 {key}")

    if kind == "remesh":
        p = migrate_mesh_parameters(kind, p)
        choice("mode", ("uniform", "adaptive", "equilateral_sheet", "two_pass_uniform"))
        choice("size_mode", ("relative", "absolute"))
        number("target_size", .000001, 1 if p["size_mode"] == "relative" else 1e6)
        number("iterations", 1, 100, True)
        number("feature_angle", 0, 180)
        number("max_deviation", .000001, 1)
        if p["mode"] == "two_pass_uniform":
            number("coarse_scale", 1, 4)
    elif kind == "reduce":
        choice("target_mode", ("percentage", "count"))
        number("keep_percent", .01, 100)
        number("target_count", 4, 10000000, True)
        number("boundary_weight", .000001, 10000)
        number("quality_threshold", 0, 1)
        number("planar_weight", 0, 100)
    elif kind == "tetmesh":
        number("base_size", .000001, 1e6)
        number("max_tet_scale", .001, 1)
        number("radius_edge_ratio", 1.01, 10)
        number("min_dihedral", 0, 20)
        number("optimization", 0, 10, True)
        number("steiner_limit", 0, 1000000, True)
    elif kind == "coacd":
        number("threshold", .001, 1)
        number("max_convex_hull", 1, 1000, True)
        choice("preprocess_mode", ("auto", "on", "off"))
        number("preprocess_resolution", 20, 200, True)
        number("resolution", 100, 100000, True)
        number("mcts_nodes", 1, 100, True)
        number("mcts_iterations", 1, 1000, True)
        number("mcts_max_depth", 1, 10, True)
        number("max_ch_vertex", 4, 1024, True)
        number("seed", 0, 2147483647, True)
    elif kind == "polyhole":
        number("max_hole_edges", 3, 100000, True)
        number("refine_edge_percent", .01, 100)


def process_geometry(kind, model, params, folder, cancelled, log, *, backend=None):
    """A separate process also allows Stop to interrupt TetGen/CoACD C++ code."""
    from .providers import Cancelled
    from .houdini_tools import record_backend, select_backend

    params = migrate_mesh_parameters(kind, params)
    validate_params(kind, params)
    if cancelled.is_set():
        raise Cancelled("几何处理已停止")
    backend = backend or select_backend(kind, params, log)
    log = log or (lambda _: None)
    if backend and backend["name"] == "houdini":
        from .tool_worker import run_worker

        result = run_worker("houdini_uniform_remesh", {"model": model}, params, folder, None, cancelled, log,
                            hython=backend["hython"])
        return record_backend(result, backend)["model"]
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    request = folder / "geometry_job.json"
    request.write_text(json.dumps({"kind": kind, "model": model, "params": params,
                                   "folder": str(folder)}, ensure_ascii=False), encoding="utf-8")
    response = folder / "geometry_result.json"
    response.unlink(missing_ok=True)
    log(f"本地几何处理 · {kind}")
    with (folder / "geometry.log").open("w", encoding="utf-8") as output:
        process = subprocess.Popen([sys.executable, "-m", "asset_factory.geometry", str(request)],
                                   stdout=output, stderr=subprocess.STDOUT)
        start = time.monotonic()
        try:
            while process.poll() is None:
                if cancelled.wait(.1):
                    raise Cancelled("本地几何处理已停止")
                if time.monotonic() - start > 600:
                    raise ValueError("几何处理超过 10 分钟，请降低网格密度或搜索精度")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    if cancelled.is_set():
        raise Cancelled("本地几何处理已停止")
    if not response.is_file():
        raise ValueError(f"{kind} 原生算法异常退出（{process.returncode}），详情见 {folder / 'geometry.log'}")
    result = json.loads(response.read_text(encoding="utf-8"))
    if "error" in result:
        raise ValueError(result["error"])
    if process.returncode:
        raise ValueError(f"{kind} 处理失败，详情见 geometry.log")
    log(f"✓ {kind} · {result['vertex_count']:,} 顶点 · {result['face_count']:,} 三角面"
        + (f" · {result['tet_count']:,} 四面体" if "tet_count" in result else "")
        + (f" · {result['part_count']} 凸包" if "part_count" in result else ""))
    return record_backend({"model": result}, backend)["model"]


def houdini_remesh(mesh, model, params, folder, executable):
    import numpy as np

    from .cloth_mesh import triangles, write_mesh
    from .houdini_tools import cook_mesh

    edge = float(params["target_size"])
    if params["size_mode"] == "relative":
        edge *= float(np.linalg.norm(np.ptp(mesh.points, axis=0)))
    if edge <= 0:
        raise ValueError("输入模型尺寸为零")
    faces, _ = triangles(mesh)
    a, b, c = mesh.points[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
    if area / (math.sqrt(3) / 4 * edge ** 2) > 2_000_000:
        raise ValueError("目标边长过小，预计超过 200 万面")
    result, warnings = cook_mesh("houdini_uniform_remesh", mesh, {**params, "edge": edge}, folder / "houdini", executable)
    if any(len(face.points) != 3 for face in result.faces):
        raise ValueError("Houdini Remesh 须输出三角网格")
    path = folder / "mesh.obj"
    write_mesh(path, result)
    return {**model, "path": str(path), "source_path": model["path"], "operation": "remesh",
            "input_face_count": len(mesh.faces), "face_count": len(result.faces), "polygon_count": len(result.faces),
            "vertex_count": len(result.points), "parameters": params, "attributes": "geometry_only",
            "target_edge_length": edge, "algorithm": "Houdini Remesh", "warnings": warnings}


def boundary_faces(tets):
    import numpy as np
    faces = tets[:, [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]].reshape(-1, 3)
    _, indices, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    return faces[indices[counts == 1]]


def _compute(job):
    import numpy as np
    import trimesh
    kind, model, p, folder = job["kind"], job["model"], job["params"], Path(job["folder"])
    p = migrate_mesh_parameters(kind, p)
    validate_params(kind, p)
    mesh = trimesh.load(model["path"], force="mesh", process=False)
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("输入模型不包含三角网格")
    if not np.isfinite(mesh.vertices).all():
        raise ValueError("输入顶点包含 NaN 或无穷值")
    # GLB and OBJ can duplicate vertices at UV/normal seams. Weld only identical
    # positions for geometry operations; no automatic filling of actual holes.
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    mesh.update_faces(mesh.unique_faces())
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.remove_unreferenced_vertices()
    if len(mesh.faces) == 0:
        raise ValueError("输入模型只包含退化面")
    diagonal = float(np.linalg.norm(mesh.extents))
    if diagonal <= 0:
        raise ValueError("输入模型尺寸为零")
    result = {"operation": kind, "source_path": model["path"], "demo": model.get("demo", False),
              "input_face_count": len(mesh.faces), "parameters": p,
              "attributes": "geometry_only"}
    if kind == "remesh" and p["mode"] == "equilateral_sheet":
        from .towel_surface import equilateral_sim
        if model.get("sheet_front") != "+Y":
            raise ValueError("等边毛巾模式需要平铺毛巾中面输入")
        edge = float(p["target_size"]) * (diagonal if p["size_mode"] == "relative" else 1)
        mesh = equilateral_sim(mesh, edge)
        result.update(algorithm="staggered triangular lattice on measured towel surface", target_edge_length=edge)
    elif kind in ("remesh", "reduce", "polyhole"):
        import pymeshlab as ml
        ms = ml.MeshSet()
        ms.add_mesh(ml.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32)))
        if kind == "remesh":
            edge = float(p["target_size"]) * (diagonal if p["size_mode"] == "relative" else 1)
            if mesh.area / (math.sqrt(3) / 4 * edge ** 2) > 2000000:
                raise ValueError("目标边长过小，预计超过 200 万面；请增大 Target Size")
            two_pass = p["mode"] == "two_pass_uniform"
            targets = (edge * p["coarse_scale"], edge) if two_pass else (edge,)
            for target in targets:
                ms.meshing_isotropic_explicit_remeshing(
                    iterations=int(p["iterations"]), adaptive=p["mode"] == "adaptive",
                    targetlen=ml.PureValue(target), featuredeg=float(p["feature_angle"]),
                    checksurfdist=True, maxsurfdist=ml.PureValue(diagonal * float(p["max_deviation"])),
                    smoothflag=bool(p["smoothing"]), reprojectflag=bool(p["reproject"]))
            result["target_edge_length"] = edge
        elif kind == "reduce":
            target = int(p["target_count"]) if p["target_mode"] == "count" else max(4, round(len(mesh.faces) * float(p["keep_percent"]) / 100))
            if target < len(mesh.faces):
                ms.meshing_decimation_quadric_edge_collapse(
                    targetfacenum=target, targetperc=0., preserveboundary=bool(p["preserve_boundary"]),
                    boundaryweight=float(p["boundary_weight"]), preservenormal=bool(p["preserve_normal"]),
                    preservetopology=bool(p["preserve_topology"]), qualitythr=float(p["quality_threshold"]),
                    planarquadric=True, planarweight=float(p["planar_weight"]), autoclean=True)
            result["requested_face_count"] = target
        else:
            before = int(np.count_nonzero(np.bincount(mesh.edges_unique_inverse) == 1))
            # MeshLab uses a strict '<' limit; the UI's maximum is inclusive.
            ms.meshing_close_holes(maxholesize=int(p["max_hole_edges"]) + 1,
                                   selfintersection=bool(p["prevent_self_intersection"]),
                                   refinehole=bool(p["refine"]),
                                   refineholeedgelen=ml.PercentageValue(float(p["refine_edge_percent"])))
            result["boundary_edges_before"] = before
        out = ms.current_mesh()
        mesh = trimesh.Trimesh(out.vertex_matrix(), out.face_matrix(), process=False)
        if kind == "remesh" and two_pass:
            from .cloth_mesh import Mesh, new_face
            from .cloth_repair import repair_contacts

            candidate = Mesh(np.asarray(mesh.vertices), [new_face(face) for face in mesh.faces], [], [])
            repair = repair_contacts(candidate, {"iterations": 12,
                                     "max_displacement": min(.15 * edge, diagonal * p["max_deviation"])})
            if repair["remaining_faces"]:
                raise ValueError("两次均匀重网格后仍有自交，请调整目标边长")
            mesh.vertices = candidate.points
            result["contact_repair"] = repair
        if kind == "polyhole":
            result["boundary_edges_after"] = int(np.count_nonzero(np.bincount(mesh.edges_unique_inverse) == 1))
        result["algorithm"] = "PyMeshLab / " + {"remesh": "isotropic remeshing", "reduce": "quadric edge collapse", "polyhole": "close holes"}[kind]
        if kind == "remesh" and two_pass:
            result["algorithm"] += " (two passes)"
    elif kind == "tetmesh":
        import tetgen
        import meshio
        if not mesh.is_watertight:
            raise ValueError("TetMesh 需要闭合的流形表面。请先用 PolyHole 补洞；单层布片须先加厚为实体。")
        if len(mesh.split(only_watertight=False)) != 1:
            raise ValueError("TetMesh 当前需要单个连通实体，请先拆分多个独立壳体")
        mesh.fix_normals(multibody=False)
        base = float(p["base_size"]) if p["use_base_size"] else diagonal
        edge = base * float(p["max_tet_scale"])
        volume = edge ** 3 / (6 * math.sqrt(2))
        use_volume_limit = bool(p["high_quality"] and p["use_max_scale"])
        if use_volume_limit and abs(mesh.volume) / volume > 2000000:
            raise ValueError("Max Tet Scale 过小，预计超过 200 万四面体；请增大尺寸")
        working_volume = volume
        for attempt in range(4):
            generator = tetgen.TetGen(np.asarray(mesh.vertices), np.asarray(mesh.faces, dtype=np.int32))
            output = generator.tetrahedralize(
                plc=True, quality=bool(p["high_quality"]), order=1,
                minratio=float(p["radius_edge_ratio"]), mindihedral=float(p["min_dihedral"]),
                nobisect=not bool(p["allow_surface_modification"]),
                fixedvolume=use_volume_limit, maxvolume=working_volume if use_volume_limit else -1.,
                opt_iterations=int(p["optimization"]) if p["high_quality"] else 0,
                steinerleft=int(p["steiner_limit"]), quiet=True)
            points, tets = output[0], output[1][:, :4].copy()
            if not len(tets):
                raise ValueError("TetGen 没有生成四面体")
            signed = np.linalg.det(points[tets[:, 1:]] - points[tets[:, :1]]) / 6
            if not np.isfinite(signed).all() or np.any(signed == 0):
                raise ValueError("TetGen 生成了退化四面体")
            if not use_volume_limit or abs(signed).max() <= volume * 1.001:
                break
            # Native optimization can enlarge cells beyond the requested size.
            # Re-run more finely and verify the final volume, rather than claim
            # the size constraint was satisfied just because TetGen returned.
            working_volume *= min(.75, volume / float(abs(signed).max()) * .8)
        else:
            raise ValueError("无法满足最大四面体尺寸；请增大 Max Tet Scale、新增点上限，或允许表面细分")
        negative = signed < 0
        tets[negative, :2] = tets[negative, :2][:, ::-1]
        np.savez_compressed(folder / "volume.npz", points=points, tetrahedra=tets)
        meshio.write_points_cells(folder / "volume.vtu", points, [("tetra", tets)])
        mesh = trimesh.Trimesh(points, boundary_faces(tets), process=False)
        mesh.remove_unreferenced_vertices()
        result.update(algorithm="TetGen / constrained Delaunay", tet_count=len(tets),
                      volume_path=str(folder / "volume.vtu"), volume_data_path=str(folder / "volume.npz"),
                      max_tet_volume=volume if use_volume_limit else None,
                      tet_volume_min=float(abs(signed).min()), tet_volume_max=float(abs(signed).max()))
    elif kind == "coacd":
        import coacd
        coacd.set_log_level("error")
        parts = coacd.run_coacd(coacd.Mesh(np.asarray(mesh.vertices), np.asarray(mesh.faces)),
                               **{key: p[key] for key in ("threshold", "max_convex_hull", "preprocess_mode",
                                   "preprocess_resolution", "resolution", "mcts_nodes", "mcts_iterations",
                                   "mcts_max_depth", "pca", "merge", "max_ch_vertex", "seed")}, decimate=True)
        if not parts:
            raise ValueError("CoACD 没有生成凸包")
        scene, files = trimesh.Scene(), []
        parts_folder = folder / "convex_parts"
        parts_folder.mkdir(exist_ok=True)
        for index, (vertices, faces) in enumerate(parts):
            part = trimesh.Trimesh(vertices, faces, process=False)
            path = parts_folder / f"hull_{index:03}.obj"
            part.export(path)
            files.append(str(path))
            color = [(index * 67 + 90) % 156 + 80, (index * 43 + 55) % 156 + 80, (index * 97 + 20) % 156 + 80, 255]
            part.visual.vertex_colors = color
            scene.add_geometry(part, node_name=f"hull_{index:03}")
        path = folder / "convex_decomposition.glb"
        scene.export(path)
        mesh = scene.to_mesh()
        result.update(algorithm="CoACD", part_count=len(parts), convex_parts=files, path=str(path))
    else:
        raise ValueError(f"未知几何操作: {kind}")
    if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("处理结果为空或包含无效顶点")
    if "path" not in result:
        path = folder / f"{kind}.ply"
        mesh.export(path)
        result["path"] = str(path)
    result.update(vertex_count=len(mesh.vertices), face_count=len(mesh.faces), watertight=bool(mesh.is_watertight))
    return result


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        response = _compute(job)
    except Exception as exc:
        response = {"error": f"{job['kind']}: {exc}"}
    (Path(job["folder"]) / "geometry_result.json").write_text(
        json.dumps(response, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.exit(1 if "error" in response else 0)
