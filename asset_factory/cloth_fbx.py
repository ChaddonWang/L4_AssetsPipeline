"""Publish a local pre-SimReady FBX only after geometry and SDK roundtrip checks."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

GROUPS = {"high": "group_viusalMesh", "sim": "group_simMesh", "low": "group_low",
          "bind_sim": "group_bindMesh", "bind_high": "group_bindMesh"}


def sdk_paths():
    configured = os.environ.get("FBX_SDK_ROOT")
    if sys.platform == "win32":
        program_files = Path(os.environ.get("ProgramFiles") or r"C:\Program Files")
        installs = [Path(configured).expanduser()] if configured else sorted(
            (program_files / "Autodesk/FBX").glob("FBX SDK*"), reverse=True)
        libraries = ("libfbxsdk-md.lib", "libxml2-md.lib", "zlib-md.lib")
        for install in installs:
            include = install / "include"
            if not (include / "fbxsdk.h").is_file():
                continue
            for library in sorted((install / "lib").glob("vs*/x64/release"), reverse=True):
                if all((library / name).is_file() for name in libraries):
                    compiler = shutil.which("cl.exe")
                    if not compiler:
                        raise ValueError("分组 FBX 导出需要 MSVC，请从 x64 Native Tools Command Prompt 启动 run.bat")
                    return compiler, include.resolve(), library.resolve()
        raise ValueError("分组 FBX 导出需要 Autodesk FBX SDK 的 x64 Release 库，请设置 FBX_SDK_ROOT 指向安装目录")
    roots = ([Path(configured).expanduser().resolve()] if configured
             else [Path("/opt/fbxsdk"), Path("/usr/local/fbxsdk")])
    for root in roots:
        layouts = [(root / "include", lib) for lib in (root / "lib", root / "lib64",
                   *sorted((root / "lib").glob("*/x64/release")))]
        layouts.append((root / "toolkit/include/fbx", root / "dsolib"))
        for headers, libraries in layouts:
            if (headers / "fbxsdk.h").is_file() and any(
                (libraries / library).is_file() for library in ("libfbxsdk.so", "libfbxsdk.a")
            ):
                compiler = shutil.which("c++")
                if not compiler:
                    raise ValueError("分组 FBX 导出需要系统 C++ 编译器")
                return compiler, headers, libraries
    raise ValueError("分组 FBX 读写需要 Autodesk FBX SDK，请设置 FBX_SDK_ROOT 指向安装目录")


def compile_sdk_tool(filename, working, log):
    compiler, include, library = sdk_paths()
    source = Path(__file__).with_name(filename + ".cpp")
    binary = working / (filename + (".exe" if sys.platform == "win32" else ""))
    if sys.platform == "win32":
        shutil.copyfile(source, working / source.name)
        command = [compiler, "/nologo", "/std:c++17", "/EHsc", "/O2", "/MD", "/I" + str(include),
                   source.name, "/Fe" + binary.name, "/link", "/MACHINE:X64", "/LIBPATH:" + str(library),
                   "libfbxsdk-md.lib", "libxml2-md.lib", "zlib-md.lib"]
    else:
        command = [compiler, "-std=c++17", "-O2", "-I" + str(include), str(source),
                   "-L" + str(library), "-Wl,-rpath," + str(library), "-lfbxsdk"]
        if not (library / "libfbxsdk.so").is_file():
            command.extend(("-lxml2", "-lz", "-ldl", "-pthread"))
        command.extend(("-o", str(binary)))
    subprocess.run(command, cwd=working, stdout=log, stderr=subprocess.STDOUT, check=True)
    return binary


def _number_row(values):
    return " ".join(format(value, ".17g") for value in values)


def _records(stream, meshes, asset_id):
    from .cloth_mesh import normal, unit

    stream.write(f"{len(meshes)}\n")
    for role, mesh in meshes.items():
        name = f"{asset_id}_{role.removeprefix('bind_')}"
        has_uv = role not in ("sim", "bind_sim") or all(None not in face.uv for face in mesh.faces)
        materials = sorted({face.labels[2] for face in mesh.faces})
        if materials == [""]:
            materials = []
        material_ids = {label: i for i, label in enumerate(materials)}
        stream.write(f"{GROUPS[role]} {name} {len(mesh.points)} {len(mesh.faces)} {int(has_uv)} {len(materials)}\n")
        for material in materials:
            # JSON quoting and std::quoted agree for quotes and backslashes. Remove controls.
            label = "".join(c if ord(c) >= 32 else "_" for c in material)
            stream.write(json.dumps(label or "__unassigned__", ensure_ascii=False) + "\n")
        for point in mesh.points:
            stream.write(_number_row(point) + "\n")
        for face in mesh.faces:
            polygon_normal = unit(normal(mesh.points[list(face.points)]))
            stream.write(f"{len(face.points)} {material_ids.get(face.labels[2], -1)}\n")
            for vertex, texcoord, normal_id in zip(face.points, face.uv, face.normals):
                corner_normal = polygon_normal if normal_id is None else mesh.normals[normal_id]
                stream.write(f"{vertex} " + _number_row(corner_normal))
                if has_uv:
                    stream.write(" " + _number_row(mesh.uv[texcoord]))
                stream.write("\n")


def _mesh_quality(role, mesh, expected):
    from .cloth_ops import inspect, inspect_uv

    geometry = inspect(mesh, {"self_intersections": True})
    checks = ("branched_boundaries", "nonmanifold_edges", "nonmanifold_vertices", "invalid_polygon_faces",
              "degenerate_faces", "inconsistent_winding_edges", "self_intersecting_faces")
    issues = {key: len(geometry[key]) for key in checks if geometry[key]}
    if issues:
        raise ValueError(f"{role} 未通过网格验收 · {issues}")
    if expected >= 0 and len(geometry["boundary_loops"]) != expected:
        raise ValueError(f"{role} 自由边界环数不匹配 · 预期 {expected}，实际 {len(geometry['boundary_loops'])}")
    if role in ("sim", "bind_sim") and any(len(face.points) != 3 for face in mesh.faces):
        raise ValueError(f"{role} 需要三角网格")
    uv = None
    if role in ("low", "high", "bind_high"):
        uv = inspect_uv(mesh, {"area_tolerance": 1e-10})
        if not uv["passed"]:
            issues = {key: len(value) for key, value in uv.items()
                      if isinstance(value, list) and value and key != "clockwise_islands"}
            raise ValueError(f"{role} 未通过 UV 验收 · {issues}")
    return {"vertices": len(mesh.points), "polygons": len(mesh.faces), "bounds_cm": geometry["bounds"],
            "boundary_loop_count": len(geometry["boundary_loops"]), "components": len(geometry["components"]),
            "uv_island_count": uv["island_count"] if uv else None}


def prepare_delivery(inputs, p):
    import numpy as np
    from .cloth_mesh import read_mesh
    from .cloth_ops import compare_topology

    asset_id = p["asset_id"].strip() or inputs.get("raw", {}).get("asset_id") or "cloth_asset"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_]{0,79}", asset_id):
        raise ValueError("资产 ID 须为 ASCII 字母、数字和下划线，可在导出节点设置")
    ordered = ("high", "sim", "low", "bind_sim", "bind_high")
    meshes = {role: read_mesh(inputs[role]["path"], native=True) for role in ordered if role in inputs}
    binding = {}
    if "bind_sim" in meshes:
        for role in ("sim", "high"):
            bind = meshes["bind_" + role]
            comparison = compare_topology(meshes[role], bind)
            if not comparison["passed"]:
                raise ValueError(f"bind {role} 原生点面或属性发生变化 · {comparison}")
            binding[role] = {"identical_topology": True,
                             "max_displacement_cm": float(np.linalg.norm(bind.points - meshes[role].points, axis=1).max())}
        active = [role for role in binding if binding[role]["max_displacement_cm"] > 1e-10]
        if not active:
            del meshes["bind_sim"], meshes["bind_high"]
        elif len(active) != 2:
            raise ValueError("分离姿态已修改一个角色，请为 sim 与 high 都设置配对偏移")

    expected = {"sim": p["expected_sim_openings"], "low": p["expected_low_openings"],
                "high": p["expected_low_openings"], "bind_sim": p["expected_sim_openings"], "bind_high": p["expected_low_openings"]}
    report = {"asset_id": asset_id, "units": "cm", "up_axis": "Y", "structure_notes": p["structure_notes"],
              "groups": {role: GROUPS[role] for role in meshes}, "bind_comparison": binding,
              "meshes": {role: _mesh_quality(role, mesh, expected[role]) for role, mesh in meshes.items()}}
    return meshes, report


def export(inputs, p, folder):
    if inputs.get("attachment", {}).get("required"):
        raise ValueError("此服装需要软连接，请选择可写入并回读点对的 USD 交付")
    folder = Path(folder)
    meshes, report = prepare_delivery(inputs, p)
    asset_id = report["asset_id"]
    output = folder / "delivery"
    if output.exists():
        raise ValueError("服装交付目录已存在，请使用独立的运行目录")
    filename = f"{asset_id}_methodAgent.fbx"
    try:
        with TemporaryDirectory(prefix="sdk-", dir=folder) as working:
            working = Path(working).resolve()
            manifest = working / "mesh_arrays.txt"
            with manifest.open("w", encoding="utf-8") as stream:
                _records(stream, meshes, asset_id)
            destination = working / filename
            with (folder / "fbx_sdk.log").open("w", encoding="utf-8") as log:
                binary = compile_sdk_tool("cloth_fbx_sdk", working, log)
                subprocess.run([str(binary.resolve()), manifest.name, destination.name], cwd=working, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
            delivery = working / "delivery"
            delivery.mkdir()
            destination.replace(delivery / filename)
            report["native_fbx_roundtrip_verified"] = True
            (delivery / "cloth_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            delivery.rename(output)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"FBX SDK 写入或回读失败，详见 {folder / 'fbx_sdk.log'}") from exc
    return {"asset_files": {"path": str(output), "primary_file": filename, "status": "ready",
                            "entries": [{"path": name, "directory": False, "status": "ready"}
                                        for name in (filename, "cloth_report.json")]}, "report": report}
