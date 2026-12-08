import numpy as np
import pytest

from asset_factory.garment_armholes import band, readback
from asset_factory.garment_seam_mesh import Surface, read_surface, save_surface


def test_exported_seam_bridges_native_rings_across_materials_and_detects_a_missing_face(
    tmp_path,
):
    n = 64
    theta = 2 * np.pi * np.arange(n) / n
    points = np.column_stack((np.zeros(n), np.cos(theta), np.sin(theta)))
    v = np.vstack([points + [x, 0, 0] for x in (-0.25, 0, 0.15, 0.34)])
    rings = np.arange(4 * n).reshape(4, n)

    def strip(a, b):
        return np.vstack(
            (
                np.column_stack((a, b, np.roll(b, -1))),
                np.column_stack((a, np.roll(b, -1), np.roll(a, -1))),
            )
        )

    f = np.vstack((strip(*rings[:2]), strip(*rings[2:])))
    groups = np.repeat([0, 1], 2 * n)
    labels = [
        {"job": name, "material": i, "name": name}
        for i, name in enumerate(("body", "sleeve"))
    ]
    materials = [{"name": f"MaterialNone0{i}"} for i in (1, 2)]
    mesh = Surface(v, np.zeros((len(v), 2), np.float32), f, groups, labels, materials)
    result = band(mesh, rings[1][::-1], rings[2], "sleeve", "body", 1, "outer")
    seams = {"sleeve": {"seams": {"outer": result}}}
    path = tmp_path / "surface.glb"
    save_surface(mesh, path)
    reread = read_surface(path)
    assert np.array_equal(reread.uv[: len(v)], np.zeros((len(v), 2)))
    assert reread.materials == materials
    proof = readback(reread, seams)["sleeve"]
    assert proof["outer"]["joint"]["two_opposite_faces"] == 128
    assert proof["outer"]["joint"]["max_mm"] == 0
    assert proof["transition_self_intersecting_faces"] == 0
    joint = np.array(result["joint"])
    face = np.flatnonzero(np.isin(reread.f, joint).sum(1) == 2)[0]
    reread.remove([face])
    with pytest.raises(ValueError, match="开边"):
        readback(reread, seams)
