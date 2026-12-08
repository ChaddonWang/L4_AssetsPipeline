"""One boundary for app inputs, project serialization and private user data."""

import os
from pathlib import Path
import sys


def assistant_directory():
    if sys.platform == "win32":
        data = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local"
    else:
        data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share"
    return Path(data) / "1011usd/assistant"


def is_absolute_path(value):
    return isinstance(value, str) and "\x00" not in value and Path(value).is_absolute()


def is_path_reference(value):
    return (is_absolute_path(value) or value.startswith(("/", "~/", "./", "../"))
            or sys.platform == "win32" and (bool(Path(value).anchor) or value.startswith(("~\\", ".\\", "..\\"))))


def asset_path(value):
    private = assistant_directory().resolve()
    path = Path(value).expanduser().resolve()
    if path.is_relative_to(private) or private.is_relative_to(path):
        raise ValueError("个人智能体目录只用于本机助手，不能作为项目输入或输出")
    return path


def check_file_values(value):
    """Check path-like values without interpreting arbitrary prompt text as a filename."""
    if isinstance(value, dict):
        for child in value.values():
            check_file_values(child)
    elif isinstance(value, (tuple, list)):
        for child in value:
            check_file_values(child)
    elif (
        isinstance(value, str)
        and value
        and len(value) < 4096
        and "\n" not in value
        and "\x00" not in value
    ):
        if is_path_reference(value):
            asset_path(value)
