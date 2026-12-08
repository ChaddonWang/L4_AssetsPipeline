"""Keep observed details, synthesized views and library analogues distinguishable."""
import hashlib
import json
import math
from pathlib import Path
from shutil import copyfile

import numpy as np
from PIL import Image, ImageOps

CASES = Path(__file__).with_name("resources") / "garment_cases"
VIEWS = ("front", "side", "back")


def library(paths):
    index = CASES / "index.json"
    if not index.is_file():
        return []
    hashes = set()
    for path in paths:
        with Path(path).open("rb") as stream:
            hashes.add(hashlib.file_digest(stream, "sha256").hexdigest())
    return [c for c in json.loads(index.read_text(encoding="utf-8"))
            if c["source_sha256"] not in hashes]


def atlas_grid(image):
    # The image service sometimes draws a narrow white gutter off the requested
    # grid. Follow continuous separators, leaving ordinary white backgrounds alone.
    bright = np.asarray(image.convert("RGB")).min(axis=2) > 246

    def boundary(axis, fraction):
        score = bright.mean(axis=axis)
        size = len(score)
        center = round(size * fraction)
        radius = max(2, round(size * .07))
        lines = np.flatnonzero(score[max(0, center-radius):center+radius] > .91) + max(0, center-radius)
        runs = np.split(lines, np.flatnonzero(np.diff(lines) != 1) + 1)
        candidates = [round((int(run[0])+int(run[-1])+1)/2) for run in runs
                      if len(run) and len(run) <= max(2, size*.015)]
        return min(candidates, key=lambda value: abs(value-center), default=center)

    return [0, boundary(0, 1/3), boundary(0, 2/3), image.width], [0, boundary(1, .5), image.height]


def prepare_evidence(inputs, folder):
    sources, atlases = inputs["image"], inputs["images"]
    if not sources or len(atlases) != 1:
        raise ValueError("需要服装原图及一张三列两行的视图与细节图板")
    brief = inputs["object"]
    details = brief.get("details")
    if not isinstance(details, list) or len(details) != 3:
        raise ValueError("拍摄清单需要三个带原图位置的细节")
    out = folder / "references"
    out.mkdir(exist_ok=True)
    records = []
    def save(im, name, role, **metadata):
        im.save(out / name)
        records.append(dict(file=name, role=role, **metadata))

    origin = "user_reference" if inputs["boolean"] else "text_generated_design"
    for i, p in enumerate(sources, 1):
        with Image.open(p) as im:
            view = ImageOps.exif_transpose(im).convert("RGBA")
            view.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            save(view, f"source_{i}.png", origin, source=i)
    for i, d in enumerate(details, 1):
        source = d.get("source")
        box = d.get("box")
        if (type(source) is not int or not 1 <= source <= len(sources) or
                not isinstance(box, list) or len(box) != 4 or
                not all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1 for v in box)
                or box[0] >= box[2] or box[1] >= box[3] or not isinstance(d.get("feature"), str)):
            raise ValueError(f"细节 {i} 的来源图编号或归一化裁切框无效")
        with Image.open(sources[source-1]) as im:
            view = ImageOps.exif_transpose(im).convert("RGBA")
            rect = (math.floor(box[0]*view.width), math.floor(box[1]*view.height),
                    math.ceil(box[2]*view.width), math.ceil(box[3]*view.height))
            crop = view.crop(rect)
            crop.thumbnail((640, 640), Image.Resampling.LANCZOS)
            save(crop, f"crop_{i}.png", "source_crop", source=source, box=box, feature=d["feature"])
    copyfile(atlases[0], out / "generated_atlas.png")
    with Image.open(atlases[0]) as im:
        columns, rows = atlas_grid(im)
        for i, name in enumerate((*VIEWS, "detail_1", "detail_2", "detail_3")):
            x, y = i % 3, i // 3
            tile = im.crop((columns[x], rows[y], columns[x+1], rows[y+1]))
            save(tile, f"generated_{name}.png", "inferred_view" if i < 3 else "inferred_detail",
                 feature=name if i < 3 else details[i-3]["feature"])
    cases = {c["id"]: c for c in library(sources)}
    selected = brief.get("case_ids", [])
    if not isinstance(selected, list) or not selected or any(not isinstance(k, str) or k not in cases for k in selected):
        raise ValueError("案例选择需要使用本次目录中可用的相似服装 ID")
    for case_id in list(dict.fromkeys(selected))[:3]:
        c = cases[case_id]
        name = "case_" + case_id + ".jpg"
        copyfile(CASES / (case_id + ".jpg"), out / name)
        records.append(dict(file=name, role="library_analogue", id=case_id, features=c["features"],
                            width_height=c["width_height"], preview=c["preview"], raw=c["raw"]))
    manifest = {"image_order": records, "survey": brief, "layout": "front, side, back / three detail studies"}
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"images": [str(out / r["file"]) for r in records],
            "document": inputs["document"] + "\n图像来源与顺序\n" + json.dumps(manifest, ensure_ascii=False),
            "asset_files": {"path": str(out), "primary_file": "manifest.json"}}
