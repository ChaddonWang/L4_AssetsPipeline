from enum import Enum, IntFlag, auto
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname
import shutil

import pytest
from pxr import Usd, UsdGeom

from asset_factory.base_tools import run_base_tool
from asset_factory.base_specs import TOOLS
from asset_factory.cloth_usd import export
from asset_factory.delivery_write import LocalStore, write_delivery
from asset_factory.engine import Executor
from asset_factory.graph import Graph
from asset_factory.providers import APIConfig


PANEL = "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0 0\nvt 1 0\nvt 0 1\nf 1/1 2/2 3/3\n"


def test_single_usdc_and_sibling_textures_through_write_node(tmp_path):
    source = tmp_path / "panel.obj"
    source.write_text(PANEL)
    textures = tmp_path / "textures" / "maps"
    textures.mkdir(parents=True)
    (textures / "base color.png").write_bytes(b"texture example")

    graph = Graph()
    graph.add("global_variables", values={"modelPath": str(source), "outLibPath": str(tmp_path / "published"),
                                         "sourceLibPath": "omniverse://server/Clothes"})
    mesh = graph.add("mesh_import", file="@modelPath")
    omni = graph.add("omniPath", uri="@sourceLibPath")
    export = graph.add("cloth_export", asset_id="sample")
    write = graph.add("write", destination="@outLibPath")
    for role in ("raw", "sim", "low", "high"):
        graph.connect(mesh.id, "model", export.id, role)
    graph.connect("begin", "exec", export.id, "exec")
    graph.connect(export.id, "asset_files", write.id, "asset_files")
    graph.connect(export.id, "exec", write.id, "exec")
    graph.connect(write.id, "exec", "end", "exec")
    project = tmp_path / "test.ozoo"
    graph.save(project)
    graph = Graph.load(project)
    assert graph.nodes[omni.id].params["uri"] == "@sourceLibPath"
    assert graph.resolved_parameters(graph.nodes[omni.id])["uri"] == "omniverse://server/Clothes"
    assert graph.nodes[write.id].params["destination"] == "@outLibPath"

    for name in ("sample.usdc", "sample_1.usdc", "sample_2.usdc"):
        results, _ = Executor(graph, APIConfig(), tmp_path / "runs").run([write.id])
        output = results[write.id]["asset_files"]
        assert output["primary_file"] == name
        path = Path(output["path"]) / name
        assert path.read_bytes().startswith(b"PXR-USDC")
        stage = Usd.Stage.Open(str(path))
        assert not stage.GetRootLayer().subLayerPaths and not stage.GetDefaultPrim().HasPayload()
        assert {prim.GetName() for prim in stage.Traverse() if prim.IsA(UsdGeom.Mesh)} == {
            "sample_high", "sample_sim", "sample_low"
        }
        assert (path.parent / "textures/maps/base color.png").read_bytes() == b"texture example"
        assert not (path.parent / "Payloads").exists()


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "delivery"
    (root / "textures").mkdir(parents=True)
    (root / "sample.usdc").write_bytes(b"new USD")
    (root / "textures/base color.png").write_bytes(b"new texture")
    return {"path": str(root), "primary_file": "sample.usdc",
            "entries": [{"path": "sample.usdc"}, {"path": "textures", "directory": True},
                        {"path": "textures/base color.png"}]}


def test_changed_textures_get_a_sibling_directory_for_each_version(tmp_path, bundle):
    target = tmp_path / "published"
    params = {"destination": str(target), "mode": "increment"}
    write_delivery(bundle, params)
    write_delivery(bundle, params)
    (Path(bundle["path"]) / "textures/base color.png").write_bytes(b"newer texture")
    result = write_delivery(bundle, params)
    assert result["asset_files"]["primary_file"] == "sample_2/sample_2.usdc"
    assert (target / "textures/base color.png").read_bytes() == b"new texture"
    assert (target / "sample_2/textures/base color.png").read_bytes() == b"newer texture"


def test_failed_overwrite_restores_previous_delivery(tmp_path, bundle, monkeypatch):
    target = tmp_path / "published"
    (target / "textures").mkdir(parents=True)
    (target / "sample.usdc").write_bytes(b"old USD")
    (target / "sample.fbx").write_bytes(b"manual FBX")
    (target / "textures/base color.png").write_bytes(b"old texture")
    params = {"destination": str(target), "mode": "overwrite"}
    promote = LocalStore.promote

    def fail_primary(self, source, destination, overwrite):
        if destination.name == "sample.usdc":
            raise OSError("simulated publish failure")
        promote(self, source, destination, overwrite)

    with monkeypatch.context() as patch:
        patch.setattr(LocalStore, "promote", fail_primary)
        with pytest.raises(OSError, match="simulated publish failure"):
            write_delivery(bundle, params)
    assert (target / "sample.usdc").read_bytes() == b"old USD"
    assert (target / "textures/base color.png").read_bytes() == b"old texture"
    run_base_tool("write", {"asset_files": bundle}, params, tmp_path / "tool")
    assert (target / "sample.usdc").read_bytes() == b"new USD"
    assert (target / "textures/base color.png").read_bytes() == b"new texture"
    assert (target / "sample.fbx").read_bytes() == b"manual FBX"


class NucleusClient:
    """Model the file operations used by Write using a disposable directory."""

    class Result(Enum):
        OK = auto()
        ERROR_NOT_FOUND = auto()
        ERROR_ALREADY_EXISTS = auto()

    class ItemFlags(IntFlag):
        CAN_HAVE_CHILDREN = auto()

    class CopyBehavior(Enum):
        ERROR_IF_EXISTS = auto()
        OVERWRITE = auto()

    def __init__(self, root):
        self.root = root
        root.mkdir()

    def resolve(self, uri):
        parts = urlsplit(uri)
        if parts.scheme == "file":
            return Path(url2pathname(parts.path))
        return self.root / unquote(parts.path).lstrip("/")

    def stat(self, uri):
        path = self.resolve(uri)
        if not path.exists():
            return self.Result.ERROR_NOT_FOUND, None
        return self.Result.OK, SimpleNamespace(flags=self.ItemFlags.CAN_HAVE_CHILDREN if path.is_dir() else 0,
                                               size=path.stat().st_size)

    def create_folder(self, uri):
        try:
            self.resolve(uri).mkdir()
        except FileExistsError:
            return self.Result.ERROR_ALREADY_EXISTS
        return self.Result.OK

    def list(self, uri):
        return self.Result.OK, [
            SimpleNamespace(relative_path=child.name,
                            flags=self.ItemFlags.CAN_HAVE_CHILDREN if child.is_dir() else 0)
            for child in self.resolve(uri).iterdir()
        ]

    def write_file(self, uri, data):
        self.resolve(uri).write_bytes(data)
        return self.Result.OK

    def read_file(self, uri):
        return self.Result.OK, "", self.resolve(uri).read_bytes()

    def copy(self, source, destination, *, behavior):
        target = self.resolve(destination)
        if target.exists() and behavior == self.CopyBehavior.ERROR_IF_EXISTS:
            return self.Result.ERROR_ALREADY_EXISTS
        shutil.copyfile(self.resolve(source), target)
        return self.Result.OK

    def delete(self, uri):
        path = self.resolve(uri)
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        return self.Result.OK


def test_nucleus_write_preserves_existing_files_and_relative_texture_names(tmp_path, bundle, monkeypatch):
    client = NucleusClient(tmp_path / "fake_nucleus")
    monkeypatch.setattr("asset_factory.delivery_write.open_client", lambda *_: (client, None))
    destination = "omniverse://server/Clothes/My%20Asset"
    params = {"destination": destination, "mode": "increment"}
    write_delivery(bundle, params)
    (client.resolve(destination) / "manual.fbx").touch()
    result = write_delivery(bundle, params)
    assert result["report"]["primary_uri"] == destination + "/sample_1.usdc"
    assert (client.resolve(destination) / "manual.fbx").is_file()
    assert {path.name for path in client.resolve(destination).iterdir()} == {
        "sample.usdc", "sample_1.usdc", "textures", "manual.fbx"
    }
    assert (client.resolve(destination) / "textures/base color.png").read_bytes() == b"new texture"


def test_usdc_copies_textures_next_to_the_nucleus_source(tmp_path, monkeypatch):
    client = NucleusClient(tmp_path / "fake_nucleus")
    monkeypatch.setattr("asset_factory.nucleus.open_client", lambda *_: (client, None))
    source = tmp_path / "panel.obj"
    source.write_text(PANEL)
    origin = "omniverse://server/Clothes/sample/3d_raw"
    remote = client.resolve(origin) / "textures/maps"
    remote.mkdir(parents=True)
    (remote / "base color%20.png").write_bytes(b"remote texture")
    inputs = {role: {"path": str(source)} for role in ("sim", "low", "high")}
    inputs["raw"] = {"source_uri": origin + "/panel.obj", "asset_id": "sample", "path": str(source)}
    result = export(inputs, TOOLS["cloth_export"].defaults, tmp_path)
    output = Path(result["asset_files"]["path"])
    assert (output / "sample.usdc").is_file()
    assert (output / "textures/maps/base color%20.png").read_bytes() == b"remote texture"
    assert result["report"]["texture_file_count"] == 1
    monkeypatch.setattr("asset_factory.delivery_write.open_client", lambda *_: (client, None))
    for _ in range(2):
        saved = write_delivery(result["asset_files"], {"mode": "intermediate", "destination": ""})
    assert saved["report"]["primary_uri"] == "omniverse://server/Clothes/sample/sample/sample.usdc"
    assert client.resolve(saved["report"]["primary_uri"]).read_bytes() == (output / "sample.usdc").read_bytes()


def test_complete_asset_writer_resolves_nucleus_root_and_loads_analysis_skill(tmp_path):
    import json
    from asset_factory.ai_cap import run_capped, settings
    from asset_factory.delivery_write import write_destination
    from asset_factory.providers import APIConfig

    outer = "omniverse://server/Clothes/sample"
    middle = outer + "/sample"
    bundle = {"path": str(tmp_path), "primary_file": "simready_usd/sample.usda",
              "source_asset_root": outer, "intermediate_directory": middle}
    for configured in ("", outer, middle, outer + "/simready_usd", middle + "/simready_usd"):
        assert write_destination(bundle, {"mode": "path", "destination": configured}) == outer
    assert write_destination(bundle, {"mode": "path", "destination": "omniverse://server/Backup"}) == "omniverse://server/Backup/sample"
    assert write_destination(bundle, {"mode": "intermediate", "destination": ""}) == middle

    skill = tmp_path / "SKILL.md"
    skill.write_text("# Verify the asset directory\n")
    graph = Graph()
    node = graph.add("write", destination=middle, mode="path")
    node.ai_cap = settings("write", {"skill_files": [str(skill)], "fields": []})
    project = tmp_path / "delivery.ozoo"
    graph.save(project)
    assert json.loads(project.read_text())["nodes"][-1]["ai_cap"]["skill_files"] == ["SKILL.md"]
    node = Graph.load(project).nodes[node.id]
    inputs = {"asset_files": bundle, "ai_context": {"passed": True}}

    class Provider:
        config = APIConfig()
        billing = {}

        def prompt(self, params, prompt, images):
            request = json.loads(prompt)
            assert "Verify the asset directory" in request["skills"]
            assert request["resolved_write"]["entry"] == outer + "/simready_usd/sample.usda"
            return json.dumps({"parameters": {}, "reason": "verified directory"})

        def check(self):
            pass

    def publish(params, values):
        assert "ai_context" not in values
        return {"report": {"target": write_destination(values["asset_files"], params)}}

    result = run_capped(node, inputs, tmp_path, Provider(), publish, demo=False)
    assert result["report"]["target"] == outer
    assert result["ai_cap"]["resolved_write"]["entry"] == outer + "/simready_usd/sample.usda"


@pytest.mark.parametrize("selected, suffix", [("fbx", ".fbx"), ("usd", ".usdc")])
def test_cloth_export_presets_use_the_native_roundtrip(tmp_path, selected, suffix):
    from asset_factory.base_tools import describe_base_tools
    from asset_factory.cloth_fbx import sdk_paths

    if selected == "fbx":
        try:
            sdk_paths()
        except ValueError as exc:
            pytest.skip(str(exc))
    library = describe_base_tools()
    assert {"cloth_fbx", "cloth_usd"}.isdisjoint(library)
    assert library["cloth_export"]["parameters"]["properties"]["format"]["enum"] == ["usd", "fbx"]
    source = tmp_path / "panel.obj"
    source.write_text(PANEL)
    inputs = {role: {"path": str(source)} for role in ("sim", "low", "high")}
    result = run_base_tool("cloth_export", inputs, {"format": selected, "asset_id": "sample"}, tmp_path / "out")
    files = result["asset_files"]
    assert (Path(files["path"]) / files["primary_file"]).is_file()
    assert files["primary_file"].endswith(suffix)
    assert result["report"][f"native_{selected}_roundtrip_verified"] is True
