"""Present the same front view of the design, sewn base, detail mesh and Library OBJ."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .garment_fit import foreground_image


def reference_board(folder, photo, *, include_base=True):
    # Benchmark front views all share the same orthographic scale and origin.
    with Image.open(folder / "comparison.jpg") as atlas:
        library = atlas.crop((0, 11, 420, 431)).convert("RGB")
        detail = atlas.crop((0, 442, 420, 862)).convert("RGB")
    tiles = []
    if photo and Path(photo).is_file():
        with Image.open(photo) as source:
            preview = ImageOps.exif_transpose(source).convert("RGB")
        mask = foreground_image(preview)
        if mask is not None:
            y, x = np.where(mask)
            scaled = preview.copy()
            scaled.thumbnail((512, 512))
            sx, sy = preview.width / scaled.width, preview.height / scaled.height
            preview = preview.crop(
                (
                    int(x.min() * sx),
                    int(y.min() * sy),
                    round((x.max() + 1) * sx),
                    round((y.max() + 1) * sy),
                )
            )
        rows = np.where((np.asarray(library).min(axis=2) < 220).any(axis=1))[0]
        segments = np.split(rows, np.where(np.diff(rows) > 1)[0] + 1)
        height = max(map(len, segments)) if len(rows) and mask is not None else 420
        preview = ImageOps.contain(preview, (420, height), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (420, 420), "white")
        tile.paste(preview, ((420 - preview.width) // 2, (420 - preview.height) // 2))
        tiles.append(("原图", "Preview", tile))
    if include_base:
        with Image.open(folder / "sewn-base.jpg") as atlas:
            base = atlas.crop((0, 11, 420, 431)).convert("RGB")
        base.save(folder / "base-front.jpg", quality=95)
        tiles.append(("底版", "Sewn base", base))
    tiles.extend(
        [
            ("细节模型", "Detail model", detail),
            ("原始 OBJ", "Library OBJ", library),
        ]
    )
    board = Image.new("RGB", (430 * len(tiles) + 10, 470), "white")
    draw = ImageDraw.Draw(board)
    try:
        font = ImageFont.truetype("NotoSansCJK-Regular.ttc", 23)
        chinese = True
    except OSError:
        font, chinese = ImageFont.load_default(), False
    for i, (title, fallback, tile) in enumerate(tiles):
        x = 10 + i * 430
        draw.text((x, 4), title if chinese else fallback, font=font, fill="#253c41")
        board.paste(tile, (x, 44))
    board.save(folder / "reference-front.jpg", quality=95)
    detail.save(folder / "detail-front.jpg", quality=95)
    return [
        str(folder / name)
        for name in ("reference-front.jpg", *(["base-front.jpg"] if include_base else []), "detail-front.jpg")
    ]
