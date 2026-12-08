"""Locate the optional hython runtime for the legacy GarmentCode Vellum node."""
import os
from pathlib import Path
import shutil
import sys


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
        if executable.is_file():
            return executable.resolve()
    raise ValueError(f"此工具需要 Houdini 的 {name}。默认使用 Houdini 22，可通过 HOUDINI_HYTHON 指定可执行文件。")
