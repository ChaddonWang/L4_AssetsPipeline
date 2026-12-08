"""Read-only local Nucleus/local-folder browser. No remote writes or embedded credentials."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, unquote, urlsplit, urlunsplit
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
if __name__ == '__main__' and not __package__:
    sys.path.insert(0, str(HERE.parent.parent))
FORMATS = {'.fbx': 0, '.obj': 1}
RAW_DIRECTORIES = {'3d_raw', 'raw'}
SKIP = {'website', *RAW_DIRECTORIES, 'textures', 'backup', 'backups', 'preview', '_preview', '.git'}
MESH_ROLES = ('sim', 'low', 'high')
METHOD_SUFFIX = re.compile(r'[_ .-]method([a-z][a-z0-9]*)\.fbx$', re.IGNORECASE)


def normalize(value: str) -> str:
    value = value.strip()
    if value.startswith('omniverse://'):
        parts = urlsplit(value)
        if not parts.hostname or parts.username or parts.password or parts.query or parts.fragment:
            raise ValueError('请输入不含账号、查询参数的 omniverse://服务器/目录 地址')
        path = unquote(parts.path)
        if '\\' in path or any(p in {'.', '..'} for p in path.split('/')):
            raise ValueError('目录地址不能包含 . 或 ..')
        return urlunsplit(('omniverse', parts.netloc, quote(path, safe='/@:+,()[]_-.'), '', '')).rstrip('/')
    if '://' in value:
        raise ValueError('支持 omniverse:// 地址或本机文件夹绝对路径')
    path = Path(value).expanduser()
    if not path.is_absolute():
        raise ValueError('本机文件夹需要使用绝对路径')
    return str(path.resolve())


def join(root: str, name: str) -> str:
    if root.startswith('omniverse://'):
        return root.rstrip('/') + '/' + quote(name, safe='@:+,()[]_-.')
    return str(Path(root) / name)


def parent(root: str) -> str:
    if root.startswith('omniverse://'):
        p = urlsplit(root)
        return urlunsplit((p.scheme, p.netloc, str(PurePosixPath(p.path).parent).rstrip('/'), '', ''))
    return str(Path(root).parent)


def leaf_name(path: str) -> str:
    if path.startswith('omniverse://'):
        return unquote(PurePosixPath(urlsplit(path).path).name)
    return Path(path).name


def classify(filename: str) -> tuple[str, str] | None:
    """Match role tokens, never substrings such as 'simple' or 'highlight'."""
    stem = Path(filename).stem.lower()
    pattern = r'(?<![a-z0-9])(?:(?:visual|render)[_ .-]*)?(sim|low|high)(?![a-z0-9])'
    match = re.search(pattern, stem)
    if not match:
        return None
    key = (stem[:match.start()] + '_' + stem[match.end():]).strip('_ .-')
    return match[1], re.sub(r'[_ .-]+', '_', key)


class Storage:
    def __init__(self, credentials=None):
        self.client = None
        self.lock = threading.Lock()
        self.credentials = credentials
        self.registration = None

    def nucleus(self):
        with self.lock:
            if self.client is not None:
                return self.client
            from asset_factory.nucleus import open_client

            uri, login = self.credentials or (None, None)
            self.client, self.registration = open_client(uri, login)
            self.client.set_retries(5000, 100, 50)
            return self.client

    @staticmethod
    def entry(name, directory, size, stamp, version=''):
        token = hashlib.sha256(f'{name}|{size}|{stamp}|{version}'.encode()).hexdigest()[:24]
        return dict(name=name, directory=directory, size=size, modified=str(stamp), version=token)

    def list(self, root):
        if root.startswith('omniverse://'):
            c = self.nucleus()
            result, entries = c.list(root)
            if result != c.Result.OK:
                raise OSError(f'Nucleus 目录读取失败：{result.name}。请检查地址、网络和 Omniverse Hub 登录状态。')
            rows = [self.entry(unquote(e.relative_path), bool(e.flags & c.ItemFlags.CAN_HAVE_CHILDREN), e.size,
                               e.modified_time, str(getattr(e, 'version', '')) + str(getattr(e, 'hash', '')))
                    for e in entries]
        else:
            rows = []
            for p in Path(root).iterdir():
                if p.is_symlink():
                    continue
                s = p.stat()
                rows.append(self.entry(p.name, p.is_dir(), s.st_size, s.st_mtime_ns))
        return sorted(rows, key=lambda e: (not e['directory'], e['name'].lower()))

    def stat(self, path):
        if path.startswith('omniverse://'):
            c = self.nucleus()
            result, e = c.stat(path)
            if result != c.Result.OK:
                raise FileNotFoundError(f'Nucleus 文件读取失败：{result.name}')
            return self.entry(unquote(PurePosixPath(urlsplit(path).path).name),
                              bool(e.flags & c.ItemFlags.CAN_HAVE_CHILDREN), e.size,
                              e.modified_time, str(getattr(e, 'version', '')) + str(getattr(e, 'hash', '')))
        p = Path(path)
        s = p.stat()
        return self.entry(p.name, p.is_dir(), s.st_size, s.st_mtime_ns)

    def read(self, path):
        if path.startswith('omniverse://'):
            c = self.nucleus()
            result, _, content = c.read_file(path)
            if result != c.Result.OK:
                raise OSError(f'Nucleus 文件下载失败：{result.name}')
            return bytes(content)
        return Path(path).read_bytes()


def model_options(candidates):
    candidates.sort(key=lambda e: (FORMATS[Path(e['name']).suffix.lower()], e['name'].casefold(), e['path']))
    return {**candidates[0], 'alternatives': candidates}


def single_asset(entry, folder, role):
    source = {**entry, 'path': join(folder, entry['name'])}
    model = {**source, 'alternatives': [source]}
    return dict(id=hashlib.sha256(source['path'].encode()).hexdigest()[:20],
                label=entry['name'], folder=folder, models={role: model}, singleRole=role, complete=False)


def packed_method(entry, folder):
    match = METHOD_SUFFIX.search(entry['name'])
    if match:
        name = match[1]
        source = {**entry, 'path': join(folder, entry['name'])}
        models = {role: {**source, 'meshRole': role, 'alternatives': [source]} for role in MESH_ROLES}
        return dict(id=name.casefold(), name=name, folder=folder, models=models)


def variant_key(folder):
    name = leaf_name(folder).casefold()
    # The library uses both two- and three-digit names for the same variant.
    name = re.sub(r'([_ -])0*(\d+)$', lambda match: '_' + str(int(match[2])), name)
    return parent(folder) + '/' + name


def method_assets(assets, packages):
    legacy = {}
    for asset in assets:
        legacy.setdefault(variant_key(asset['folder']), []).append(asset)

    for key, rows_by_method in packages.items():
        old = legacy.pop(key, [])
        default = rows_by_method.get('default')
        rows = sorted(rows_by_method.values(), key=lambda row: (row['id'] != 'default', row['id']))
        if old and not default:
            baseline = min(old, key=lambda asset: (not asset['complete'], asset['folder'], asset['label']))
            rows.insert(0, dict(id='legacy', name='', folder=baseline['folder'], models=baseline['models']))
        first = rows[0]
        folder = first['folder']
        label = leaf_name(folder)
        for row in rows:
            suffix = '' if row['id'] in {'default', 'legacy'} else '_' + ('Agent' if row['id'] == 'agent' else row['name'])
            row['label'] = label + suffix
        yield dict(id=hashlib.sha256(key.encode()).hexdigest()[:20], label=first['label'], folder=folder,
                   models=first['models'], methods=rows, complete=len(first['models']) == 3)

    for items in legacy.values():
        yield from items


def raw_model(storage, folder):
    seen = set()
    for location in (folder, parent(folder)):
        if location in seen:
            continue
        seen.add(location)
        try:
            entries = storage.list(location)
        except OSError:
            continue
        for entry in entries:
            if not entry['directory'] or entry['name'].casefold() not in RAW_DIRECTORIES:
                continue
            raw = join(location, entry['name'])
            try:
                children = storage.list(raw)
                supported = [{**e, 'path': join(raw, e['name'])} for e in children
                             if not e['directory'] and Path(e['name']).suffix.lower() in FORMATS]
                if supported:
                    return model_options(supported)
                portable = next((e for e in children if e['directory'] and e['name'].casefold() == 'portable'), None)
                if portable:
                    path = join(raw, portable['name'])
                    supported = [{**e, 'path': join(path, e['name'])} for e in storage.list(path)
                                 if not e['directory'] and Path(e['name']).suffix.lower() in FORMATS]
                    if supported:
                        return model_options(supported)
            except OSError:
                continue


def scan(storage, root, depth=3, *, allow_file=False, include_methods=False, include_loose=False):
    assets, warnings = [], []
    packages = {}
    visited = 0
    single_role = None

    def walk(folder, level, raw=False):
        nonlocal visited
        visited += 1
        if visited > 300:
            raise ValueError('目录超过 300 个，请选择更具体的资产文件夹')
        try:
            entries = storage.list(folder)
        except OSError as exc:
            if level == 0:
                raise
            warnings.append(f'{folder}：{exc}')
            return
        groups = {}
        for e in entries:
            if e['directory'] or Path(e['name']).suffix.lower() not in FORMATS:
                continue
            if raw:
                assets.append(single_asset(e, folder, 'raw'))
                continue
            if include_methods and (method := packed_method(e, folder)):
                packages.setdefault(variant_key(folder), {}).setdefault(method['id'], method)
                continue
            role = classify(e['name'])
            if not role:
                if include_loose:
                    assets.append(single_asset(e, folder, 'model'))
                continue
            kind, prefix = role
            groups.setdefault(prefix, {}).setdefault(kind, []).append(e)
        for prefix, roles in sorted(groups.items()):
            models = {}
            for role, candidates in roles.items():
                models[role] = model_options([{**e, 'path': join(folder, e['name'])} for e in candidates])
                if len(candidates) > 1:
                    warnings.append(f'{models[role]["name"]}：同组存在多个文件，优先使用 FBX；可在卡片中切换源文件')
            key = folder + '#' + prefix
            folder_name = leaf_name(folder)
            label = folder_name if not prefix or prefix == folder_name.lower() else f'{folder_name} · {prefix}'
            assets.append(dict(id=hashlib.sha256(key.encode()).hexdigest()[:20], label=label,
                               folder=folder, models=models, complete=len(models) == 3))
        if level < depth:
            for e in entries:
                if not e['directory'] or e['name'].startswith('.'):
                    continue
                name = e['name'].casefold()
                if raw:
                    if name == 'portable':
                        walk(join(folder, e['name']), level + 1, raw=True)
                elif include_loose and name in RAW_DIRECTORIES:
                    walk(join(folder, e['name']), level + 1, raw=True)
                elif name not in SKIP:
                    walk(join(folder, e['name']), level + 1)
    is_file = False
    if allow_file and leaf_name(root):
        source = storage.stat(root)
        if not source['directory']:
            is_file = True
            name = source['name']
            if Path(name).suffix.lower() not in FORMATS:
                raise ValueError('请选择 Nucleus 目录或 FBX / OBJ 模型文件')
            folder = parent(root)
            if include_methods and (method := packed_method(source, folder)):
                packages[variant_key(folder)] = {method['id']: method}
            else:
                single_role = (classify(name) or ('model', ''))[0]
                assets.append(single_asset(source, folder, single_role))
    if not is_file:
        leaf = leaf_name(root).casefold()
        walk(root, 0, raw=include_loose and leaf in RAW_DIRECTORIES)
    if packages:
        grouped = [asset for asset in assets if 'singleRole' not in asset]
        assets = [asset for asset in assets if 'singleRole' in asset] + list(method_assets(grouped, packages))
    assets.sort(key=lambda a: ('singleRole' in a, not a['complete'], a['folder'].casefold(), a['label'].casefold()))
    signature = hashlib.sha256(json.dumps(assets, sort_keys=True).encode()).hexdigest()
    result = dict(root=root, assets=assets, signature=signature, warnings=warnings, directories=visited)
    if single_role:
        result['singleRole'] = single_role
    return result


class Handler(BaseHTTPRequestHandler):
    server_version = 'NucleusPreview/1.0'

    def reply(self, status, body, content_type='application/json; charset=utf-8', extra=None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        host = self.headers.get('Host', '').split(':')[0]
        if host not in {'127.0.0.1', 'localhost'}:
            self.reply(403, b'{"error":"Local access only"}')
            return
        parts = urlsplit(self.path)
        query = parse_qs(parts.query)
        embedded = getattr(self.server, 'embedded', False)
        try:
            if parts.path == '/api/config':
                result = dict(application='nucleus-mesh-preview', defaultRoot=self.server.default_root, localRoot=str(HERE.parent.parent), pollSeconds=5, formats=['FBX', 'OBJ'])
                if embedded:
                    result['embedded'] = True
            elif parts.path in {'/api/browse', '/api/scan'}:
                if embedded and parts.path == '/api/browse':
                    self.reply(403, b'{"error":"Use the connected OmniPath"}')
                    return
                root = self.server.default_root if embedded else normalize(query.get('path', [self.server.default_root])[0])
                if parts.path == '/api/scan':
                    depth = max(0, min(5, int(query.get('depth', ['3'])[0])))
                    with self.server.scan_lock:
                        result = scan(self.server.storage, root, depth, allow_file=embedded,
                                      include_methods=embedded, include_loose=embedded)
                        if embedded:
                            self.server.preview_assets = {asset['id']: asset['folder'] for asset in result['assets']}
                            self.server.allowed_files = {entry['path'] for asset in result['assets']
                                                         for method in asset.get('methods', [asset])
                                                         for model in method['models'].values()
                                                         for entry in model['alternatives']}
                else:
                    rows = self.server.storage.list(root)
                    result = dict(path=root, parent=parent(root), entries=[{**e, 'path': join(root, e['name'])} for e in rows])
            elif parts.path == '/api/raw' and embedded:
                asset_id = query.get('asset', [''])[0]
                with self.server.scan_lock:
                    folder = getattr(self.server, 'preview_assets', {}).get(asset_id)
                    if folder is None:
                        raise ValueError('请先选择已扫描的资产')
                    model = raw_model(self.server.storage, folder)
                    if model:
                        self.server.allowed_files.update(entry['path'] for entry in model['alternatives'])
                result = {'model': model}
            elif parts.path == '/api/file':
                path = normalize(query.get('path', [''])[0])
                if embedded and path not in self.server.allowed_files:
                    self.reply(403, b'{"error":"File is outside the connected preview"}')
                    return
                filename = urlsplit(path).path if path.startswith('omniverse://') else path
                if Path(filename).suffix.lower() not in FORMATS:
                    raise ValueError('只能读取 FBX / OBJ 模型')
                meta = self.server.storage.stat(path)
                if meta['size'] > 256 * 1024 * 1024:
                    raise ValueError('单个模型超过 256 MB，请选择更小的预览文件')
                etag = '"' + meta['version'] + '"'
                if self.headers.get('If-None-Match') == etag:
                    self.reply(304, b'', extra={'ETag': etag})
                    return
                body = self.server.storage.read(path)
                self.reply(200, body, 'application/octet-stream', {'ETag': etag, 'Cache-Control': 'no-cache'})
                return
            else:
                types = {'index.html': 'text/html', 'viewer.js': 'text/javascript', 'app.css': 'text/css'}
                name = 'index.html' if parts.path == '/' else parts.path.removeprefix('/')
                if name not in types:
                    self.reply(404, b'{"error":"Not found"}')
                    return
                self.reply(200, (HERE / 'web' / name).read_bytes(), types[name] + '; charset=utf-8')
                return
            self.reply(200, json.dumps(result, ensure_ascii=False).encode())
        except (ValueError, OSError, RuntimeError) as exc:
            status = 400 if isinstance(exc, ValueError) else 503
            self.reply(status, json.dumps({'error': str(exc)}, ensure_ascii=False).encode())

    def log_message(self, fmt, *args):
        if args and str(args[1] if len(args) > 1 else '') not in {'200', '304'}:
            super().log_message(fmt, *args)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8778)
    parser.add_argument('--root', default=str(Path.cwd()), help='布料资产目录或模型文件')
    parser.add_argument('--embedded', action='store_true', help='锁定到传入的目录或模型文件')
    parser.add_argument('--credentials-stdin', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--open', action='store_true', help='启动后在浏览器中打开；已有同一工具运行时复用')
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    if sys.platform.startswith('linux'):
        from asset_factory.nucleus import sdk_environment

        env = sdk_environment()
        if env.get('LD_LIBRARY_PATH') != os.environ.get('LD_LIBRARY_PATH'):
            # The ELF loader reads LD_LIBRARY_PATH at process startup.
            os.execve(sys.executable, [sys.executable, str(HERE / 'server.py'), *argv], env)
    root = normalize(args.root)
    url = f'http://127.0.0.1:{args.port}'
    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    except OSError:
        if args.embedded:
            raise
        try:
            with urlopen(url + '/api/config', timeout=2) as response:
                running = json.load(response).get('application') == 'nucleus-mesh-preview'
        except (OSError, ValueError):
            running = False
        if not running:
            raise
        print('工具已经运行：' + url, flush=True)
        if args.open:
            webbrowser.open(url)
        return
    login = json.load(sys.stdin) if args.embedded and args.credentials_stdin else None
    server.storage = Storage((root, login) if login else None)
    server.default_root = root
    server.scan_lock = threading.Lock()
    server.embedded = args.embedded
    server.allowed_files = set()
    url = f'http://127.0.0.1:{server.server_port}'
    print('Nucleus Preview: ' + url, flush=True)
    if args.open:
        threading.Timer(.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if server.storage.client:
            server.storage.client.shutdown()


if __name__ == '__main__':
    main()
