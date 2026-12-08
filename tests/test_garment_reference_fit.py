import numpy as np
from PIL import Image, ImageDraw

from asset_factory.garment_cuffs import cuff_regions, fit_cuff_bands, measure_cuffs
from asset_factory.garment_fit import foreground
from asset_factory.garment_panels import source_view_labels
from asset_factory.garment_silhouette import (
    horizontal_correction,
    intersection_over_union,
    photo_mask,
)


def test_foreground_retains_low_contrast_sleeves_and_real_gaps(tmp_path):
    photo = Image.new("RGB", (140, 140), (214, 214, 214))
    draw = ImageDraw.Draw(photo)
    cloth = (221, 221, 221)
    draw.rectangle((51, 28, 88, 119), fill=cloth)
    draw.rectangle((30, 30, 110, 58), fill=cloth)
    draw.rectangle((30, 57, 41, 107), fill=cloth)
    draw.rectangle((99, 57, 110, 107), fill=cloth)
    draw.rectangle((66, 70, 69, 73), fill=(214,) * 3)
    path = tmp_path / "low_contrast.png"
    photo.save(path)
    mask = foreground(path)
    assert mask[95, 35] and mask[95, 105]
    assert not mask[95, 46] and not mask[95, 92]
    assert mask[71, 67]
    assert photo_mask(path).any()


def test_row_warp_contracts_unseen_arm_gap_without_reversing_x():
    source = np.zeros((280, 700), bool)
    target = source.copy()
    source[:, 205:260] = source[:, 280:425] = source[:, 445:495] = True
    target[:, 220:481] = True
    x = np.arange(700)
    points = np.column_stack((x, np.full(700, 155)))
    correction, rows = horizontal_correction(source, target, points)
    assert rows > 100
    assert np.all(np.diff(x + correction) > 0)
    assert correction[205] > 0 and correction[494] < 0
    warped = np.interp(x, x + correction, source[155].astype(float)) > 0.5
    assert intersection_over_union(warped, target[155]) > intersection_over_union(
        source[155], target[155]
    )


def test_photo_warp_preserves_open_cuff_length_and_eases_into_sleeve():
    ring_size = 16
    angle = np.linspace(0, 2 * np.pi, ring_size, endpoint=False)
    levels = (-16, -12, -8, -4, 0, 2.5, 5)
    points = np.array(
        [(4 * np.cos(a), y, 4 * np.sin(a)) for y in levels for a in angle]
    )
    faces = []
    labels = []
    for ring in range(len(levels) - 1):
        for index in range(ring_size):
            a = ring * ring_size + index
            b = ring * ring_size + (index + 1) % ring_size
            faces.extend([(a, b, a + ring_size), (b, b + ring_size, a + ring_size)])
            labels.extend(["right_sleeve_f" if ring < 4 else "sl_right_cuff_f"] * 2)
    faces = np.asarray(faces)
    regions = cuff_regions(
        points,
        faces,
        np.asarray(labels),
        {"right": {"sleeve_faces": np.ones(len(faces), dtype=bool)}},
    )

    warped = points.copy()
    warped[:, 1] = 1.25 * points[:, 1] + 0.35 * points[:, 0]
    fitted = fit_cuff_bands(points, warped, regions)

    flat = points.copy()
    flat[:, 2] *= 0.5
    supported = fit_cuff_bands(flat, flat, regions, supported=True)
    wrist_edges = regions["right"]["rim_edges"]

    def perimeter(v):
        a, b = wrist_edges.T
        return np.linalg.norm(v[b] - v[a], axis=1).sum()

    assert np.isclose(perimeter(supported), perimeter(flat))
    assert np.isclose(
        measure_cuffs(supported, regions)["right"]["section_short_long"], 0.82
    )
    assert np.allclose(fit_cuff_bands(flat, flat, regions), flat)

    cuff = regions["right"]
    assert len(cuff["join"]) == len(cuff["wrist"]) == ring_size
    assert measure_cuffs(warped, regions)["right"]["rim_axial_range_cm"] > 2
    measurement = measure_cuffs(fitted, regions)["right"]
    assert np.isclose(measurement["band_length_cm"], 5)
    assert measurement["rim_axial_range_cm"] < 1e-10
    assert measurement["tilt_from_forearm_deg"] < 1e-6
    assert np.array_equal(fitted[: 2 * ring_size], warped[: 2 * ring_size])
    assert not np.array_equal(
        fitted[3 * ring_size : 4 * ring_size], warped[3 * ring_size : 4 * ring_size]
    )


def test_source_views_can_be_grouped_without_losing_the_real_image_number():
    assert source_view_labels(
        {
            "source_views": [
                {"source": 2, "view": "back"},
                "unknown",
                {"source": 5, "view": "front"},
            ]
        },
        2,
    ) == ["unknown", "back"]
    assert source_view_labels({"source_views": [{"source": 1, "viewpoint": "front"},
                                                {"source": 2, "side": "left"}]}, 2) == ["front", "left"]


def test_review_exports_distinct_front_views_for_base_and_detail(tmp_path):
    from asset_factory.garment_review import reference_board

    atlas = Image.new("RGB", (1680, 862), "white")
    atlas.paste("red", (0, 11, 420, 431))
    atlas.paste("blue", (0, 442, 420, 862))
    atlas.save(tmp_path / "comparison.jpg")
    Image.new("RGB", (1680, 431), "green").save(tmp_path / "sewn-base.jpg")
    photo = tmp_path / "preview.png"
    Image.new("RGB", (100, 100), "yellow").save(photo)
    board, base, detail = reference_board(tmp_path, photo)
    with Image.open(board) as im:
        assert im.width == 1730
    with Image.open(base) as im:
        assert im.getpixel((200, 200))[1] > 100
    with Image.open(detail) as im:
        assert im.getpixel((200, 200))[2] > 240


def test_body_below_cuffs_tracks_the_photo_torso():
    source = np.zeros((280, 700), bool)
    source[:, 300:400] = True
    source[70:160, 240:275] = source[70:160, 425:460] = True
    target = source.copy()
    target[160:225, 240:275] = target[160:225, 425:460] = True
    pixels = np.array([[300, 195], [399, 195]])
    shift, _ = horizontal_correction(source, target, pixels, sleeved=True)
    assert np.max(np.abs(shift)) < 1.


def test_flounce_direction_reads_the_diagonal_on_the_original_image(tmp_path):
    from asset_factory.garment_flounce import verify_direction
    photo = Image.new("RGBA", (240, 240))
    pen = ImageDraw.Draw(photo)
    pen.rectangle((25, 20, 214, 219), fill="white")
    pen.line((25, 110, 214, 40), fill="black", width=3)
    path = tmp_path / "skirt.png"
    photo.save(path)
    result = verify_direction(path, {"left_depth": .1, "right_depth": .45})
    assert result["source_direction_corrected"]
    assert result["left_depth"] > result["right_depth"]


def test_front_facing_fit_needs_a_filled_center(tmp_path):
    from asset_factory.garment_silhouette import closed_front
    photo = Image.new("RGBA", (180, 200))
    pen = ImageDraw.Draw(photo)
    pen.rectangle((25, 15, 154, 180), fill="white")
    path = tmp_path / "shirt.png"
    photo.save(path)
    assert closed_front(path)
    pen.rectangle((82, 37, 97, 182), fill=(255, 255, 255, 0))
    photo.save(path)
    assert not closed_front(path)
