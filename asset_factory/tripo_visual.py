"""Preserve the Tripo mesh and its UVs while separating loose parts and exporting Y-up."""
import json
import os
from pathlib import Path
import shutil
import subprocess

from pxr import Usd, UsdGeom, UsdShade


def export_visual(model, folder, split):
    folder = Path(folder).resolve()
    worker = Path(__file__).with_name("tripo_blender.py")
    runtime = os.environ.get("OZOO_BLENDER_PYTHON")
    embedded = Path.home() / ".local/share/ozoopipe/blender-python/bin/python"
    blender = shutil.which("blender")
    if runtime or embedded.is_file():
        command = [runtime or str(embedded), str(worker)]
    elif blender:
        command = [blender, "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(worker), "--"]
    else:
        raise ValueError("需要 Blender 4.5+ 或通过 OZOO_BLENDER_PYTHON 指定安装 bpy 的 Python")
    output = folder / "visual.usdz"
    result = subprocess.run([*command, str(Path(model["path"]).resolve()), str(output), str(int(split))],
                            capture_output=True, text=True)
    (folder / "blender.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise ValueError("Blender 导出失败：" + (result.stderr or result.stdout)[-900:])
    stage = Usd.Stage.Open(str(output))
    meshes = [UsdGeom.Mesh(p) for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    counts = [len_ for mesh in meshes for len_ in mesh.GetFaceVertexCountsAttr().Get()]
    report = json.loads((folder / "source_stats.json").read_text())
    report.update(up_axis=str(UsdGeom.GetStageUpAxis(stage)), parts=len(meshes), faces=len(counts),
                  quads=counts.count(4), meshes_with_uv=sum(bool(UsdGeom.PrimvarsAPI(m).GetPrimvar("st").Get()) for m in meshes),
                  texture_files=sorted({str(a.Get().path) for p in stage.Traverse() if p.IsA(UsdShade.Shader)
                                        for a in p.GetAttributes() if a.GetName()=="inputs:file" and a.Get()}))
    if (not counts or report["up_axis"] != "Y" or len(counts) != report["source_faces"]
            or report["quads"] != report["source_quads"]):
        raise ValueError("USD 回读的轴向或源多边形数量不一致")
    (folder / "quality.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return {"model": {"path": str(output)}, "report": report}
