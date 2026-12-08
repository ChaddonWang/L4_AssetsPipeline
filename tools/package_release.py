"""Build the distributable desktop archives without copying workspaces or caches."""

import argparse
from hashlib import file_digest
from pathlib import Path
import subprocess
import tarfile
import tomllib
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
APP_FILES = {"main.py", "run.sh", "run.bat", "README.md", "pyproject.toml"}
APP_DIRECTORIES = ("asset_factory/", ".agents/skills/", "examples/", "docs/", "tools/nucleus_preview/")


def release_files():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode("utf-8").split("\0")
    return sorted(ROOT / name for name in tracked
                  if name in APP_FILES or name.startswith(APP_DIRECTORIES) and "tests" not in Path(name).parts)


def write_archives(output, runtime):
    metadata = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    bundle = "ozoopipe-" + metadata["project"]["version"]
    files = release_files()
    windows = output / f"{bundle}-windows-x64.zip"
    temporary = windows.with_suffix(".zip.part")
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for path in files:
            archive.write(path, f"{bundle}/{path.relative_to(ROOT).as_posix()}")
    temporary.replace(windows)
    yield windows

    if runtime is not None:
        linux = output / f"{bundle}-linux-x86_64.tar.gz"
        temporary = linux.with_suffix(".gz.part")
        with tarfile.open(temporary, "w:gz", compresslevel=3) as archive:
            for path in files:
                archive.add(path, f"{bundle}/{path.relative_to(ROOT).as_posix()}")
            archive.add(runtime, f"{bundle}/runtime", filter=lambda member:
                        None if "__pycache__" in Path(member.name).parts else member)
        temporary.replace(linux)
        yield linux


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/release")
    parser.add_argument("--linux-runtime", type=Path, help="Relocatable Linux x86_64 Python with runtime dependencies installed")
    args = parser.parse_args()
    if args.linux_runtime and not (args.linux_runtime / "bin/python3").is_file():
        parser.error("--linux-runtime must contain bin/python3")
    args.output.mkdir(parents=True, exist_ok=True)
    checksums = []
    for archive in write_archives(args.output, args.linux_runtime):
        with archive.open("rb") as stream:
            checksum = file_digest(stream, "sha256").hexdigest()
        checksums.append(f"{checksum}  {archive.name}\n")
        print(archive.resolve(), flush=True)
    checksum_file = args.output / "SHA256SUMS"
    checksum_file.write_text("".join(checksums), encoding="ascii")


if __name__ == "__main__":
    main()
