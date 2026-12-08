"""Interruptible child process for BaseTools and SDK work."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from uuid import uuid4


def windows_process_job(pid):
    import win32api
    import win32con
    import win32job

    job = win32job.CreateJobObject(None, "Local\\1011usd-worker-" + uuid4().hex)
    try:
        info_class = win32job.JobObjectExtendedLimitInformation
        limits = win32job.QueryInformationJobObject(job, info_class)
        limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(job, info_class, limits)
        handle = win32api.OpenProcess(win32con.PROCESS_SET_QUOTA | win32con.PROCESS_TERMINATE, False, pid)
        try:
            win32job.AssignProcessToJobObject(job, handle)
        finally:
            handle.Close()
    except BaseException:
        job.Close()
        raise
    return job


def run_worker(kind, inputs, params, folder, credentials, cancelled, log, *, repair=False, hython=None):
    from .providers import Cancelled
    from .nucleus import sdk_environment

    if cancelled.is_set():
        raise Cancelled("操作已停止")
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    response = folder / "tool_result.json"
    response.unlink(missing_ok=True)
    request = json.dumps({"kind": kind, "inputs": inputs, "params": params, "credentials": credentials,
                          "repair": repair, "hython": hython})
    remote = (kind in ("omniPath", "mesh_source_signature") or kind == "mesh_import" and "omni_path" in inputs
              or kind == "deformable_surface_check" and "omni_path" in inputs["asset_source"]
              or kind in ("asset_inventory", "asset_materialize") and params["target_file_path"].startswith("omniverse://")
              or kind in ("usd_asset_convert", "surface_physx", "usd_delivery_readback") and inputs["asset_files"]["path"].startswith("omniverse://")
              or kind == "write" and params["destination"].startswith("omniverse://"))
    if kind == "cloth_export" and params["format"] == "usd":
        from .cloth_source import texture_source
        remote = texture_source(inputs.get("raw", {}), params["texture_directory"]).startswith("omniverse://")
    env = sdk_environment() if remote else None
    log(f"运行基础工具 · {kind}")
    with (folder / "tool.log").open("w", encoding="utf-8") as output:
        process = subprocess.Popen(
            [sys.executable, "-m", "asset_factory.tool_worker", str(folder)], stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL if remote else output, stderr=subprocess.DEVNULL if remote else subprocess.STDOUT,
            encoding="utf-8", env=env, start_new_session=os.name == "posix",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        deadline = time.monotonic() + 600
        job = None
        try:
            if os.name == "nt":
                # Assign before communicating the request so descendants inherit the job.
                job = windows_process_job(process.pid)
            while True:
                try:
                    process.communicate(request, timeout=.2)
                    break
                except subprocess.TimeoutExpired:
                    request = None  # communicate resumes the original stdin write.
                    if kind == "write":
                        continue  # A publisher must finish its commit or roll back before stopping.
                    if cancelled.is_set():
                        raise Cancelled("操作已停止")
                    if time.monotonic() > deadline:
                        raise ValueError(f"{kind} 执行超过 10 分钟")
        finally:
            if job is not None:
                import win32job

                try:
                    if process.poll() is None:
                        win32job.TerminateJobObject(job, 1)
                finally:
                    job.Close()
            if process.poll() is None:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                elif job is None:
                    process.kill()
                process.wait()
    if cancelled.is_set() and kind != "write":
        raise Cancelled("操作已停止")
    if not response.is_file():
        raise ValueError(f"{kind} 执行进程异常退出（{process.returncode}）")
    result = json.loads(response.read_text(encoding="utf-8"))
    if "error" in result:
        raise ValueError(result["error"])
    if process.returncode:
        raise ValueError(f"{kind} 执行失败（{process.returncode}）")
    return result


if __name__ == "__main__":
    from .base_tools import compute_tool

    job = json.loads(sys.stdin.buffer.read())
    directory = Path(sys.argv[1])
    try:
        result = compute_tool(job["kind"], job["inputs"], job["params"], directory, job["credentials"],
                              repair=job.get("repair", False), hython=job.get("hython"))
    except Exception as exc:
        message = str(exc)
        if job["credentials"]:
            secret = job["credentials"][1]
            if secret:
                message = message.replace(secret, "[REDACTED]")
        result = {"error": message or type(exc).__name__}
    (directory / "tool_result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
