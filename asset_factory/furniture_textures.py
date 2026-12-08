"""Bake evidence-backed swatches onto the accepted quad mesh and publish its material network."""
import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .furniture_art import bundle, copy_bundle, save_json, working_root
from .furniture_geometry import number, validate_materials
from .furniture_lookdev import readback, write_usd
from .furniture_topology import TRI, triangulate
from .furniture_views import face_uv, views


SIDES = (("left", "right"), ("front", "back"), ("bottom", "top"))


def swatch_prompt(palette, brief):
    validate_materials(palette)
    columns = ceil(sqrt(len(palette)))
    rows = ceil(len(palette) / columns)
    layout = "\n".join(f"第 {i//columns+1} 行第 {i%columns+1} 列 {key} · {json.dumps(palette[key], ensure_ascii=False)}"
                       for i, key in enumerate(sorted(palette)))
    return (f"制作供三维模型贴图烘焙的无光照材质样片。画面均分 {rows} 行 × {columns} 列，从左上开始。"
            "每格满铺一种可以平铺的材质纹理，保持实物纹理比例、方向和工艺。剩余格留空。"
            "排除文字、分隔线、标签、场景、器物轮廓、高光和投影。末两张输入是目标四边面模型与 UV 参考。\n"
            + layout + "\n" + brief)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rgb(file):
    with Image.open(file) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def sample_tiles(material, refs, available):
    samples = []
    for sample in material.get("samples", []):
        index = sample["reference"]
        box = np.asarray(sample["box"], dtype=float)
        parts, sides = set(sample["parts"]), set(sample["sides"])
        if (type(index) is not int or not 0 <= index < len(refs) or box.shape != (4,)
                or not np.isfinite(box).all() or box.min() < 0 or box.max() > 1 or np.any(box[2:] <= box[:2])
                or not parts or not parts <= available or not sides or not sides <= set(sum(SIDES, ()))):
            raise ValueError(f"参考取样需给出有效原图、区域、零件与朝向 {sample}")
        original = read_rgb(refs[index])
        rect = np.rint(box * [*original.size, *original.size]).astype(int)
        if min(rect[2:] - rect[:2]) < 2:
            raise ValueError("参考样片小于两个像素")
        tile = original.crop(tuple(rect))
        tile.thumbnail((1024, 1024))
        # Remove broad illumination gradients without erasing the sample's average hue.
        pixels = np.asarray(tile, dtype=float)
        low = np.asarray(tile.filter(ImageFilter.GaussianBlur(max(2, min(tile.size) / 6))), dtype=float)
        flat = np.clip(pixels * np.maximum(low.mean(axis=(0, 1)), 1) / np.maximum(low, 1), 0, 255)
        width = sample.get("width_m")
        if width is not None:
            number(width, .001, 30, "参考取样宽度（米）")
        samples.append((parts, sides, flat.astype("uint8"), width))
    return samples


def rasterize(points, quads, uv, part, size, samples, fill):
    mesh = triangulate(points, quads)
    tiled = face_uv(points - part["origin_m"], mesh.faces, mesh.face_normals, part)
    targets = uv[:, TRI].reshape(-1, 3, 2) * [size, -size] + [0, size]
    canvas = np.zeros((size, size, 3), dtype="uint8")
    occupied = np.zeros((size, size), dtype=bool)
    by_source = {"reference": 0, "infill": 0}
    for triangle, texcoords, normal in zip(targets, tiled, mesh.face_normals):
        lo = np.maximum(0, np.floor(triangle.min(axis=0)).astype(int))
        hi = np.minimum(size, np.ceil(triangle.max(axis=0)).astype(int))
        x0, y0 = lo
        x1, y1 = hi
        if x0 >= x1 or y0 >= y1:
            continue
        a, b, c = triangle
        ab, ac = b-a, c-a
        area = ab[0]*ac[1] - ab[1]*ac[0]
        y, x = np.ogrid[y0:y1, x0:x1]
        dx, dy = x + .5 - a[0], y + .5 - a[1]
        s = (dx*ac[1] - dy*ac[0]) / area
        t = (ab[0]*dy - ab[1]*dx) / area
        inside = (s >= 0) & (t >= 0) & (s+t <= 1)
        if not inside.any():
            continue
        axis = np.abs(normal).argmax()
        side = SIDES[axis][int(normal[axis] > 0)]
        observed = next(((tile, width) for keys, sides, tile, width in samples if part["id"] in keys and side in sides), None)
        tile, width_m = observed if observed is not None else fill
        by_source["reference" if observed is not None else "infill"] += int(inside.sum())
        coords = texcoords[0] + s[inside, None]*(texcoords[1]-texcoords[0]) + t[inside, None]*(texcoords[2]-texcoords[0])
        if width_m is not None:
            coords *= part.get("uv_tile_m", .32) / width_m
        h, w = tile.shape[:2]
        ij = np.floor(coords * w).astype(int) % [w, h]
        canvas[y0:y1, x0:x1][inside] = tile[h-1-ij[:, 1], ij[:, 0]]
        occupied[y0:y1, x0:x1] |= inside
    if not occupied.any():
        raise ValueError(f"{part['id']} 的 UV 未覆盖任何像素")
    nearest = distance_transform_edt(~occupied, return_distances=False, return_indices=True)
    return canvas[tuple(nearest)], by_source


def surface_maps(color, material):
    # Estimate fine relief only for finishes with a grain signal. Work in atlas tangent axes.
    gain = {"woven": 2., "wood": .8, "stone": .5, "brushed": .3}.get(material["finish"], 0.)
    luminance = (color @ np.array([.2126, .7152, .0722], dtype="float32")) / 255.
    detail = luminance - gaussian_filter(luminance, 2.)
    dy, dx = np.gradient(gaussian_filter(detail, .6))
    normal = np.stack((-dx * gain, dy * gain, np.ones_like(dx)), axis=-1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    roughness = np.clip(material["roughness"] - detail * min(gain, 1.) * .25, 0, 1)
    return {"BaseColor": color, "Roughness": np.rint(roughness * 255).astype("uint8"),
            "Metallic": np.full(color.shape[:2], round(material["metallic"] * 255), dtype="uint8"),
            "Normal": np.rint((normal * .5 + .5) * 255).astype("uint8")}


def bake(inputs, folder):
    root = working_root(folder, "baked")
    copy_bundle(inputs["asset_files"], root)
    study = root / "Development"
    design = json.loads((study / "design.json").read_text(encoding="utf8"))
    palette = inputs["object"]
    validate_materials(palette)
    if palette.keys() != design["materials"].keys() or len(inputs["image"]) != 1:
        raise ValueError("需要完整材质表和一张补绘样片图")
    refs = sorted((study / "Sources").glob("reference_*"))
    sheet = read_rgb(inputs["image"][0])
    sheet.save(study / "infill_swatches.png")
    cols = ceil(sqrt(len(palette)))
    rows = ceil(len(palette)/cols)
    sources = {}
    for i, key in enumerate(sorted(palette)):
        x, y = i % cols, i // cols
        cell = sheet.crop((x*sheet.width//cols, y*sheet.height//rows,
                           (x+1)*sheet.width//cols, (y+1)*sheet.height//rows))
        material = palette[key]
        width = material.get("infill_width_m")
        if width is not None:
            number(width, .001, 30, "补绘样片宽度（米）")
        allowed = {p["id"] for p in design["parts"] if p["material"] == key}
        sources[key] = sample_tiles(material, refs, allowed), (np.asarray(cell), width)
    (root / "Textures").mkdir(exist_ok=True)
    uv_report = json.loads((root / "UV/report.json").read_text(encoding="utf8"))
    report = {}
    for part in design["parts"]:
        key, mat = part["id"], part["material"]
        topo_file, uv_file = root / "Topology" / (key+".npz"), root / "UV" / (key+".npz")
        with np.load(topo_file) as mesh, np.load(uv_file) as atlas:
            size = uv_report[key]["resolution"]
            pixels, usage = rasterize(mesh["points"], mesh["quads"], atlas["uv"], part, size, *sources[mat])
        files = {}
        for channel, data in surface_maps(pixels, palette[mat]).items():
            image = Image.fromarray(data)
            relative = "Textures/" + key + "_" + channel + ".png"
            image.save(root / relative)
            files[channel] = relative
        report[key] = {"textures": files, "sampled_pixels": usage, "quad_sha256": digest(topo_file),
                       "uv_sha256": digest(uv_file), "normal_source": "estimated microrelief from albedo",
                       "roughness_source": "material estimate with local variation", "metallic_source": "material estimate"}
    design["materials"] = palette
    save_json(root / "design.json", design)
    save_json(root / "Textures/bake_report.json", report)
    return {"asset_files": bundle(root, "Textures/bake_report.json"), "report": {"passed": True, "parts": report}}


def publish(inputs, folder, surface_mode="baked"):
    from .furniture_casework import PLACEHOLDER

    placeholders = surface_mode == "placeholder"
    destination = working_root(folder, "delivery")
    with TemporaryDirectory(dir=folder) as temp:
        root = Path(temp) / "asset"
        copy_bundle(inputs["asset_files"], root)
        if placeholders:
            design = json.loads((root / "Development/design.json").read_text(encoding="utf8"))
            design["materials"] = {slot: dict(PLACEHOLDER) for slot in design["materials"]}
            save_json(root / "design.json", design)
            save_json(root / "material_slots.json", {
                "state": "placeholder", "library": "",
                "slots": {slot: [p["id"] for p in design["parts"] if p["material"] == slot]
                          for slot in design["materials"]}})
        else:
            design = json.loads((root / "design.json").read_text(encoding="utf8"))
            manifest = json.loads((root / "Textures/bake_report.json").read_text(encoding="utf8"))
        meshes, surfaces, previews = {}, {}, {}
        for part in design["parts"]:
            key = part["id"]
            topo, layout = root / "Topology" / (key+".npz"), root / "UV" / (key+".npz")
            maps = None
            if not placeholders:
                record = manifest[key]
                if digest(topo) != record["quad_sha256"] or digest(layout) != record["uv_sha256"]:
                    raise ValueError(f"{key} 的拓扑或 UV 已变更，需重新烘焙")
                maps = record["textures"]
            with np.load(topo) as data, np.load(layout) as atlas:
                quads, uv = data["quads"], atlas["uv"]
                meshes[key] = triangulate(data["points"], quads)
            surfaces[key] = (quads, uv, maps)
            if maps:
                previews[key] = (uv[:, TRI].reshape(-1, 3, 2), np.asarray(read_rgb(root / maps["BaseColor"])))
        usd = root / (design["asset_id"] + ".usda")
        index = write_usd(usd, design, meshes, surfaces, placeholders=placeholders)
        report = readback(usd, design, index)
        if not report["passed"]:
            raise ValueError(f"USD 回读未通过 {report['stage_errors']}")
        save_json(root / "component_index.json", {"units":"m", "up":"+Z", "front":"-Y", "parts":index})
        save_json(root / "quality_report.json", report)
        views(root / "finish_views.png", meshes, design, clay=False, baked=previews)
        root.rename(destination)
    return {"asset_files": bundle(destination, usd.name), "model": {"path": str(destination / "UV/assembly.obj")},
            "report": report, "images": [str(destination / "finish_views.png")]}
