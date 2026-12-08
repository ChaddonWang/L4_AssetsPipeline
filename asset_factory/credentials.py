"""Credential storage in the operating system's desktop keyring."""
import ctypes as c
import sys


def keyring(provider, action="lookup", password="", *, namespace="AssetFactory"):
    service = f"com.ai1011.{namespace}"
    if sys.platform == "win32":
        return windows_keyring(provider, action, password, service=service)
    try:
        secret = c.CDLL("libsecret-1.so.0")
        schema = secret.secret_schema_new
        schema.argtypes = [c.c_char_p, c.c_int]
        schema.restype = c.c_void_p
    except OSError as exc:
        raise RuntimeError("系统密钥环不可用") from exc

    handle = schema(service.encode(), 0, c.c_char_p(b"provider"), c.c_int(0), c.c_void_p())
    attribute = (c.c_char_p(b"provider"), c.c_char_p(provider.encode()), c.c_void_p())
    error = c.c_void_p()
    pointer = c.POINTER(c.c_void_p)
    try:
        if action == "lookup":
            function = secret.secret_password_lookup_sync
            function.argtypes = [c.c_void_p, c.c_void_p, pointer]
            function.restype = c.c_void_p
            value = function(handle, None, c.byref(error), *attribute)
            if value:
                try:
                    return c.string_at(value).decode()
                finally:
                    secret.secret_password_free.argtypes = [c.c_void_p]
                    secret.secret_password_free(value)
            return ""
        if action == "clear":
            function = secret.secret_password_clear_sync
            function.argtypes = [c.c_void_p, c.c_void_p, pointer]
            function(handle, None, c.byref(error), *attribute)
            return ""
        function = secret.secret_password_store_sync
        function.argtypes = [c.c_void_p, c.c_char_p, c.c_char_p, c.c_char_p, c.c_void_p, pointer]
        if not function(handle, None, f"1011USD {provider} API Key".encode(), password.encode(),
                        None, c.byref(error), *attribute):
            raise RuntimeError("无法保存密钥，请确认系统密钥环已解锁")
        return ""
    finally:
        secret.secret_schema_unref.argtypes = [c.c_void_p]
        secret.secret_schema_unref(handle)
        if error:
            glib = c.CDLL("libglib-2.0.so.0")
            glib.g_error_free.argtypes = [c.c_void_p]
            glib.g_error_free(error)
            raise RuntimeError("无法访问系统密钥环，请确认密钥环已解锁")


def windows_keyring(provider, action, password, *, service):
    try:
        import pywintypes
        import win32cred
        import winerror
    except ImportError as exc:
        raise RuntimeError("Windows 凭据管理器不可用，请重新运行 run.bat 安装依赖") from exc

    target = service + "/" + provider
    kind = win32cred.CRED_TYPE_GENERIC
    try:
        if action == "lookup":
            return win32cred.CredRead(target, kind)["CredentialBlob"].decode("utf-16-le")
        if action == "clear":
            win32cred.CredDelete(target, kind)
        else:
            win32cred.CredWrite({"Type": kind, "TargetName": target, "UserName": provider,
                                "CredentialBlob": password,
                                "Persist": win32cred.CRED_PERSIST_LOCAL_MACHINE}, 0)
    except pywintypes.error as exc:
        if action not in ("lookup", "clear") or exc.winerror != winerror.ERROR_NOT_FOUND:
            raise RuntimeError("无法访问 Windows 凭据管理器") from exc
    return ""
