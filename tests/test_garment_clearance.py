import numpy as np
import trimesh

from asset_factory.garment_clearance import clear_parts


def test_dangling_tip_moves_and_pocket_stays_attached():
    host = trimesh.creation.box(extents=(1.0, 1.0, 0.2))
    pieces = [host]
    for x in (0.25, -0.25):
        part = trimesh.creation.box(extents=(0.1, 0.3, 0.02))
        part.apply_translation((x, 0.0, 0.112))
        pieces.append(part)
    points = np.vstack([piece.vertices for piece in pieces])
    faces = np.vstack([piece.faces + i * 8 for i, piece in enumerate(pieces)])
    labels = np.repeat(["host", "pendant", "pocket"], 12)
    moved, report = clear_parts(points, faces, labels, 0.05, legs=False)
    np.testing.assert_array_equal(points[:8], moved[:8])
    np.testing.assert_array_equal(points[16:], moved[16:])
    anchor = pieces[1].vertices[:, 1] > 0
    np.testing.assert_array_equal(points[8:16][anchor], moved[8:16][anchor])
    assert np.all(moved[8:16][~anchor, 2] > points[8:16][~anchor, 2])
    assert report["parts"][0]["signed_after"] > report["parts"][0]["signed_before"]
    assert report["self_intersecting_faces_after"] == 0


def test_fused_mesh_and_pocket_have_no_independent_leg_pair():
    box = trimesh.creation.box()
    for label in ("body", "pocket"):
        points, report = clear_parts(
            box.vertices, box.faces, np.repeat(label, 12), 0.05
        )
        np.testing.assert_array_equal(points, box.vertices)
        assert report["moved_vertices"] == 0


def test_crossing_leg_surfaces_open_gradually_below_crotch():
    angle = np.arange(16) * 2 * np.pi / 16
    verts = []
    faces = []
    labels = []
    for side, label in ((-1, 'pant_f_l'), (1, 'pant_f_r')):
        start = len(verts)
        for y in np.linspace(0, 1, 9):
            center = side * (.186 + .014 * y)
            verts.extend(zip(center + .2 * np.cos(angle), np.full(16, y), .14 * np.sin(angle)))
        for row in range(8):
            for i in range(16):
                a = start + row * 16 + i
                b = start + row * 16 + (i + 1) % 16
                faces.extend(((a,b,b+16),(a,b+16,a+16)))
                labels.extend([label,label])
    # Sew the two upper inner points; below that point the legs only overlap in space.
    faces = np.array(faces)
    faces[faces == 144 + 128 + 8] = 128
    points = np.array(verts)
    out, report = clear_parts(points, faces, labels, .05)
    assert report['scale'] > 0
    assert report['self_intersecting_faces_after'] < report['self_intersecting_faces_before']
    assert report['sections'][0]['before'] < 0 < report['sections'][0]['after']
    np.testing.assert_array_equal(points[points[:, 1] == 1], out[points[:, 1] == 1])
    displacement = out[:,0] - points[:,0]
    assert displacement[0] < displacement[64] < 0
