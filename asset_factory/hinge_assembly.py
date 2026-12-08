"""Run the toolbox registration and geometry checks in the local Blender runtime."""
import json
import os
from pathlib import Path
import shutil
import subprocess


def assemble(inputs, folder):
    runtime = os.environ.get("OZOO_BLENDER_PYTHON")
    embedded = Path.home() / ".local/share/ozoopipe/blender-python/bin/python"
    worker = str(Path(__file__).with_name("hinge_blender.py"))
    if runtime or embedded.is_file():
        cmd = [runtime or str(embedded), worker]
    elif blender := shutil.which("blender"):
        cmd = [blender, "-b", "--factory-startup", "--python-exit-code", "1", "-P", worker, "--"]
    else:
        raise ValueError("工具箱装配需要 Blender 或 OZOO_BLENDER_PYTHON")
    dest = Path(folder).resolve()
    job = dest / "parts.json"
    job.write_text(json.dumps(inputs))
    with (dest / "blender.log").open("w") as log:
        result = subprocess.run([*cmd, str(job)], stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise ValueError((dest / "blender.log").read_text()[-1400:])
    report = json.loads((dest / "checks.json").read_text())
    return {"model": {"path": str(dest / "toolbox.usdz")}, "report": report,
            "images": [str(file) for file in sorted(dest.glob("*.png"))]}
