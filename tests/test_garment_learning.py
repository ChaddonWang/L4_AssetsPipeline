from decimal import Decimal

from asset_factory.billing import DIRECT_ENDPOINTS, image_reservation, text_reservation
from asset_factory.garment_budget import GarmentCampaign


def test_garment_limits_survive_retries_concurrent_items_and_interruptions(tmp_path, monkeypatch):
    from asset_factory import garment_budget
    monkeypatch.setattr(garment_budget, "CAMPAIGN", 3_000_000)
    ledger = GarmentCampaign(tmp_path/"runs.db")
    assert ledger.open("a","shirt",None) == 2
    assert ledger.open("b","shirt",None) == 0
    assert ledger.open("c","pants",None) == 1
    ledger.close("a",{"spent_usd":.20,"reserved_usd":0,"unconfirmed_usd":.15})
    again = GarmentCampaign(tmp_path/"runs.db")
    assert again.open("d","shirt",None) == Decimal("1.65")
    assert again.open("e","skirt",None) == 0


def test_only_supported_image_requests_are_reservable():
    endpoint = DIRECT_ENDPOINTS["OpenAI"]
    assert image_reservation(endpoint, "gpt-image-1.5","1536x1024","medium",1,"shirt",[]) > Decimal(".05")
    assert image_reservation(endpoint, "gpt-image-1.5","1536x1024","medium",1,"shirt",["photo"]) is None
    assert text_reservation("OpenAI",endpoint,"gpt-4.1-mini","look",["photo"],8192) > 0
    assert text_reservation("OpenAI","https://example.com","gpt-4.1-mini","look",["photo"],8192) is None


def test_reference_obj_is_only_used_after_generation():
    from asset_factory.garment_pipeline import garment_raw_template
    g = garment_raw_template()
    benchmark, = (n for n in g.nodes.values() if n.kind == "garment_benchmark")
    assert [g.nodes[n].kind for n in g.order([benchmark.id])][-1] == "garment_benchmark"
    assert all(benchmark.id not in g.order([n.id]) for n in g.nodes.values() if n.kind in ("ai_recognize","garment_panel_jobs","tripo","garment_panel_assemble"))


def test_tripo_loop_builds_the_main_reviewed_garment():
    from asset_factory.foreach import execution_plan
    from asset_factory.garment_pipeline import garment_raw_template
    graph=garment_raw_template()
    nodes={n.kind:n for n in graph.nodes.values()}
    loop=nodes["foreach"]
    order,bodies=execution_plan(graph,["end"])
    assert [graph.nodes[n].kind for n in bodies[loop.id]]==["garment_panel_image","tripo","garment_panel_result"]
    assert order.index(nodes["tripo"].id)<order.index(nodes["garment_panel_assemble"].id)<order.index(nodes["garment_benchmark"].id)
    assert all(any(e.source==loop.id and e.target==nodes["garment_panel_assemble"].id and e.output==port for e in graph.edges) for port in ("work_items","completed"))
    chain = ["garment_pattern", "garment_drape", "garment_flounce", "garment_panel_catalog",
             "garment_panel_jobs", "garment_panel_assemble", "garment_benchmark", "garment_pattern_apose", "garment_clearance"]
    for before, after in zip(chain, chain[1:]):
        assert nodes[before].id in graph.dependencies(nodes[after].id)
    assert sum(n.kind=="mesh_preview" for n in graph.nodes.values())==1


def test_tripo_obj_uses_cloth_front_and_preserves_native_asset(tmp_path):
    import numpy as np
    import trimesh
    from asset_factory.garment_tripo import export_candidate
    model = trimesh.creation.box(extents=(.3,1.,.8))
    src = tmp_path/"original.glb"
    model.export(src)
    result = export_candidate({"model":{"path":str(src)}},{"front_axis":"+X","pose_sleeves":False},tmp_path)
    from pathlib import Path
    assert Path(result["model"]["path"]).read_bytes() == src.read_bytes()
    obj = trimesh.load_mesh(result["report"]["geometry_obj"])
    assert np.allclose(obj.extents,[.8,1.,.3])
