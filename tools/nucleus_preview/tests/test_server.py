"""Semantic grouping, live changes, URL handling and HTTP cache correctness."""
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

spec = spec_from_file_location('nucleus_preview_server', Path(__file__).resolve().parents[1] / 'server.py')
server = module_from_spec(spec)
spec.loader.exec_module(server)


@pytest.mark.parametrize('name,expected', [
    ('tshirt_sim.fbx', ('sim', 'tshirt')),
    ('tshirt_visual_low.fbx', ('low', 'tshirt')),
    ('tshirt_render_high.OBJ', ('high', 'tshirt')),
    ('visual low.fbx', ('low', '')),
    ('simple.fbx', None), ('highlight.obj', None), ('lowpoly.obj', None),
])
def test_roles(name, expected):
    assert server.classify(name) == expected


def test_real_file_changes_and_alternatives(tmp_path):
    folder = tmp_path / 'shirt'
    folder.mkdir()
    for name in ['cloth_sim.fbx', 'cloth_low.obj', 'cloth_low.fbx', 'cloth_high.fbx']:
        (folder / name).write_bytes(b'model')
    storage = server.Storage()
    first = server.scan(storage, str(tmp_path))
    assert len(first['assets']) == 1
    asset = first['assets'][0]
    assert asset['complete']
    assert asset['models']['low']['name'] == 'cloth_low.fbx'
    assert len(asset['models']['low']['alternatives']) == 2
    (folder / 'cloth_low.fbx').write_bytes(b'changed model')
    second = server.scan(storage, str(tmp_path))
    assert second['signature'] != first['signature']
    assert second['assets'][0]['id'] == asset['id']
    (folder / 'cloth_high.fbx').unlink()
    assert not server.scan(storage, str(tmp_path))['assets'][0]['complete']
    hidden = folder / '3d_raw'
    hidden.mkdir()
    (hidden / 'raw_sim.fbx').touch()
    assert len(server.scan(storage, str(tmp_path))['assets']) == 1


def test_urls(tmp_path):
    assert server.normalize(tmp_path.anchor) == tmp_path.anchor
    url = 'omniverse://host/My Clothes/中文'
    normalized = server.normalize(url)
    assert server.normalize(normalized) == normalized
    assert '%20' in normalized
    for bad in ['https://example.com', 'omniverse://name:pass@host/data', 'omniverse://host/a/%2e%2e/b', 'relative']:
        with pytest.raises(ValueError):
            server.normalize(bad)


def test_method_rows_sort_and_prefer_packs_over_legacy_triplets(tmp_path):
    jacket = tmp_path / 'jacket' / 'jacket_01'
    split = tmp_path / 'shirt' / 'shirt_04'
    packed = split.with_name('shirt_004')
    agent_only = tmp_path / 'skirt' / 'skirt_003'
    for folder in (jacket, split, packed, agent_only):
        folder.mkdir(parents=True)
    for name in ('a_methodAgent.fbx', 'z_methodDefault.fbx', 'z_methodSplit.fbx', 'jacket_sim.fbx'):
        (jacket / name).touch()
    for role in ('sim', 'low', 'high'):
        (split / f'shirt_{role}.obj').touch()
    (packed / 'shirt_methodAgent.fbx').touch()
    (agent_only / 'skirt_methodAgent.fbx').touch()

    result = server.scan(server.Storage(), str(tmp_path), include_methods=True)
    jacket, shirt, skirt = result['assets']
    assert len(result['assets']) == 3
    assert [row['id'] for row in jacket['methods']] == ['default', 'agent', 'split']
    assert [row['label'] for row in jacket['methods']] == ['jacket_01', 'jacket_01_Agent', 'jacket_01_Split']
    assert jacket['models']['sim']['name'] == 'z_methodDefault.fbx'
    assert {role: file['meshRole'] for role, file in jacket['models'].items()} == dict(zip(server.MESH_ROLES, server.MESH_ROLES))
    assert [row['id'] for row in shirt['methods']] == ['legacy', 'agent']
    assert shirt['methods'][1]['models']['low']['path'] == str(packed / 'shirt_methodAgent.fbx')
    assert skirt['label'] == 'skirt_003_Agent'
    direct = server.scan(server.Storage(), str(packed / 'shirt_methodAgent.fbx'), allow_file=True, include_methods=True)
    assert 'singleRole' not in direct and direct['assets'][0]['label'] == 'shirt_004_Agent'


def test_raw_uses_variant_or_parent_source_directory(tmp_path):
    variant = tmp_path / 'shirt_004'
    raw = tmp_path / '3d_raw' / 'portable'
    variant.mkdir()
    raw.mkdir(parents=True)
    (variant / 'shirt_low.obj').touch()
    (raw / 'unrelated.zprj').touch()
    assert server.raw_model(server.Storage(), str(variant)) is None
    (raw / 'shirt.obj').touch()
    (raw / 'shirt.fbx').touch()
    model = server.raw_model(server.Storage(), str(variant))
    assert model['path'] == str(raw / 'shirt.fbx')
    assert [entry['name'] for entry in model['alternatives']] == ['shirt.fbx', 'shirt.obj']


def test_embedded_folder_indexes_raw_and_loose_models_alongside_comparisons(tmp_path):
    folder = tmp_path / 'shirt'
    raw = folder / '3d_raw'
    portable = raw / 'portable'
    backup = folder / 'backup'
    for directory in (portable, backup):
        directory.mkdir(parents=True)
    for path in (
        folder / 'shirt_methodAgent.fbx', folder / 'draft.fbx', raw / 'shirt1.obj',
        portable / 'source_sim.obj', raw / 'stage.usdc', backup / 'old.obj',
    ):
        path.write_bytes(b'model')

    options = dict(allow_file=True, include_methods=True, include_loose=True)
    result = server.scan(server.Storage(), str(folder), **options)
    assert 'singleRole' not in result
    packed, draft, source, portable_source = result['assets']
    assert packed['methods'][0]['id'] == 'agent'
    assert draft['singleRole'] == 'model'
    assert source['models']['raw']['path'] == str(raw / 'shirt1.obj')
    assert portable_source['singleRole'] == 'raw'
    assert list(portable_source['models']) == ['raw']
    assert len(server.scan(server.Storage(), str(folder), depth=0, **options)['assets']) == 2
    assert not server.scan(server.Storage(), str(folder))['assets']


def test_http_cache_and_errors(tmp_path):
    model = tmp_path / 'cloth_low.obj'
    model.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
    app = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
    app.storage = server.Storage()
    app.default_root = str(tmp_path)
    app.scan_lock = threading.Lock()
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{app.server_port}'
    url = base + '/api/file?path=' + server.quote(str(model))
    try:
        with urlopen(url) as response:
            etag = response.headers['ETag']
            assert response.read() == model.read_bytes()
        with pytest.raises(HTTPError) as exc:
            urlopen(Request(url, headers={'If-None-Match': etag}))
        assert exc.value.code == 304
        model.write_text(model.read_text() + '# changed\n')
        with urlopen(Request(url, headers={'If-None-Match': etag})) as response:
            assert response.status == 200
            assert response.headers['ETag'] != etag
        with pytest.raises(HTTPError) as exc:
            urlopen(base + '/api/file?path=' + server.quote(str(tmp_path / 'secret.json')))
        assert exc.value.code == 400
        assert json.load(urlopen(base + '/api/scan'))['assets'][0]['models']['low']['name'] == model.name
    finally:
        app.shutdown()
        app.server_close()
        thread.join()


def test_embedded_file_preview_uses_only_connected_path(tmp_path):
    model = tmp_path / 'model.obj'
    model.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
    other = tmp_path / 'other_low.obj'
    other.write_bytes(model.read_bytes())
    app = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
    app.storage = server.Storage()
    app.default_root = str(model)
    app.scan_lock = threading.Lock()
    app.embedded = True
    app.allowed_files = set()
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{app.server_port}'
    try:
        with urlopen(base + '/api/scan?path=' + server.quote(str(other))) as response:
            data = json.load(response)
        assert data['singleRole'] == 'model'
        assert data['assets'][0]['models']['model']['path'] == str(model)
        with urlopen(base + '/api/file?path=' + server.quote(str(model))) as response:
            assert response.read() == model.read_bytes()
        with pytest.raises(HTTPError) as exc:
            urlopen(base + '/api/file?path=' + server.quote(str(other)))
        assert exc.value.code == 403
    finally:
        app.shutdown()
        app.server_close()
        thread.join()


def test_embedded_directory_serves_discovered_raw_obj(tmp_path):
    folder = tmp_path / 'shirt'
    raw = folder / '3d_raw'
    raw.mkdir(parents=True)
    model = raw / 'shirt1.obj'
    model.write_text('v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n')
    app = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
    app.storage = server.Storage()
    app.default_root = str(folder)
    app.scan_lock = threading.Lock()
    app.embedded = True
    app.allowed_files = set()
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{app.server_port}'
    try:
        with urlopen(base + '/api/scan') as response:
            asset, = json.load(response)['assets']
        assert asset['label'] == 'shirt1.obj' and asset['singleRole'] == 'raw'
        path = asset['models']['raw']['path']
        with urlopen(base + '/api/file?path=' + server.quote(path)) as response:
            assert response.read() == model.read_bytes()
    finally:
        app.shutdown()
        app.server_close()
        thread.join()
