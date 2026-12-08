"""Executable furniture art stages. Each handoff owns a relocatable file bundle."""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from PIL import Image
import trimesh

from .delivery_write import manifest
from .furniture_geometry import build, inspect_assembly, triangle_mesh
from .furniture_lookdev import readback, write_usd
from .furniture_views import views


def working_root(folder, name):
    root = folder / name
    return root if not root.exists() else folder / (name + "_" + uuid4().hex[:10])


def save_json(file, data):
    file.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def bundle(root, primary):
    entries = [{"path": p.relative_to(root).as_posix()} for p in sorted(root.rglob("*")) if p.is_file()]
    return {"path": str(root), "primary_file": primary, "entries": entries}


def copy_bundle(source, target):
    _, files, _ = manifest(source)
    for relative, src in files.items():
        dest = target / str(relative)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)


def intake(inputs, folder, *, measure_elevation=False):
    text = inputs.get("text", "").strip()
    images = inputs.get("image", [])
    if not text and not images:
        raise ValueError("请填写产品描述或添加一张产品参考图")
    root = folder / "sources"
    if root.exists():
        root = folder / ("sources_" + uuid4().hex[:10])
    root.mkdir()
    references, paths = [], []
    for i, file in enumerate(images):
        source = Path(file)
        with Image.open(source) as picture:
            fmt, size = picture.format, picture.size
            picture.verify()
        target = root / f"reference_{i+1:02}.{fmt.lower()}"
        shutil.copyfile(source, target)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        references.append({"original_name": source.name, "file": target.name, "pixels": size, "sha256": digest})
        paths.append(str(target))
    save_json(root / "source.json", {"description": text, "references": references})
    if measure_elevation and paths:
        from .furniture_elevation import box_elevation
        rectified = root / "broad_elevation.png"
        evidence = box_elevation(paths[0], rectified)
        if evidence:
            save_json(root / "elevation.json", evidence)
            ratios = [round(f, 3) for f in evidence["width_depth_height_per_width"]]
            text += (f"\n按正交箱体外壳拟合，壳体宽深高（外凸把手另计）的比例为 {ratios}，无量纲。用户给出的实测尺寸优先。"
                     "末图是首图宽面的正视校正，来自相同照片。核对其是否为正面，"
                     "按贯穿板宽的门缝及独立把手识别前板。内嵌的框芯边缘属于同一扇门。"
                     f"立面长边位置（0..1）{evidence['long_edges']}，深色条形区域（左上至右下）{evidence['dark_bars_xyxy_from_top']}。")
            paths.append(str(rectified))
    return {"asset_files": bundle(root, "source.json"), "text": text, "images": paths}


def write_placeholder_mtl(folder, design):
    path = folder / "slots.mtl"
    path.write_text("".join(f"newmtl {slot}\nKd 0.5029 0.5029 0.5029\n\n"
                            for slot in design["materials"]), encoding="utf8")
    return path.name


def blockout(inputs, folder):
    from .furniture_casework import expand_casework

    recipe = inputs["object"]
    plan = recipe
    root = folder / "study"
    if root.exists():
        root = folder / ("study_" + uuid4().hex[:10])
    root.mkdir()
    copy_bundle(inputs["asset_files"], root / "Sources")
    save_json(root / "design.json", recipe)
    (root / "art_direction.md").write_text(inputs["text"], encoding="utf-8")
    try:
        family = next((key for key in ("casework", "lidded", "display") if key in recipe), None)
        if family:
            from .furniture_housings import expand_housing
            elevation = root / "Sources/elevation.json"
            if family == "casework" and elevation.is_file():
                from .furniture_elevation import fit_stacked_fronts
                fitted = fit_stacked_fronts(recipe, json.loads(elevation.read_text(encoding="utf8")))
                if fitted is not recipe:
                    save_json(root / "before_elevation_fit.json", recipe)
                    recipe = fitted
            save_json(root / (family + ".json"), recipe)
            recipe = expand_casework(recipe) if family == "casework" else expand_housing(recipe, family)
            save_json(root / "design.json", recipe)
        if "mechanism_plan" in inputs:
            requested = inputs["mechanism_plan"]
            for field, limit in (("hinges",16),("snaps",8)):
                if type(requested.get(field)) is not int or not 0 <= requested[field] <= limit:
                    raise ValueError(f"机构分析数量无效 {field}")
                found = len(recipe.get("mechanism",{}).get(field,[]))
                if found != requested[field]:
                    raise ValueError(f"{field} 识别出 {requested[field]} 组，白模只定义了 {found} 组")
            save_json(root/"mechanism_plan.json",requested)
        source = root/"Sources/raw_surface.npz"
        if source.exists():
            from .furniture_raw import source_panels
            if family=="lidded" and "mechanism" not in recipe:
                raise ValueError("开盖资产缺少铰链和扣合结构配方")
            keys = ["body","lid"] if family=="lidded" else plan.get("raw_skin_parts")
            if family=="lidded" and not plan[family]["slope_drop"]:
                next(p for p in recipe["parts"] if p["id"]=="lid").pop("detail_solids",None)
            transfers = source_panels(recipe,source,plan.get("raw_front"),keys,root/"RawParts")
            save_json(root/"raw_partition_report.json",transfers)
            save_json(root/"design.json",recipe)
        parts = build(recipe, detailed=False, raw_dir=root/"RawParts")
        meshes = {k: triangle_mesh(s,precision64=source.exists()) for k, s in parts.items()}
        report = inspect_assembly(recipe, parts, meshes)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        report = {"passed": False, "stage_errors": {"CAD": str(exc)}}
        save_json(root / "structure_report.json", report)
        return {"report": report, "images": [], "text": "", "asset_files": bundle(root, "design.json")}
    save_json(root / "structure_report.json", report)
    model = root / "blockout.obj"
    mtl = write_placeholder_mtl(root, recipe)
    with model.open("w", encoding="utf8") as stream:
        stream.write(f"mtllib {mtl}\n")
        offset = 1
        for part in recipe["parts"]:
            mesh = meshes[part["id"]]
            stream.write(f"o {part['id']}\ng {part['owner']}\nusemtl {part['material']}\n")
            np.savetxt(stream, mesh.vertices, fmt="v %.12g %.12g %.12g")
            np.savetxt(stream, mesh.faces + offset, fmt="f %d %d %d")
            offset += len(mesh.vertices)
    sheet = root / "blockout_views.png"
    views(sheet, meshes, recipe, clay=True)
    references = sorted((root / "Sources").glob("reference_*"))
    if (rectified := root / "Sources/broad_elevation.png").is_file():
        references.append(rectified)
    references.extend(p for p in (root/"Sources/concept_closed.png", root/"Sources/concept_open.png") if p.is_file())
    return {"model": {"path": str(model)}, "images": [str(sheet), *map(str, references)], "report": report,
            "text": inputs["text"] + "\nCAD 材质表\n" + json.dumps(recipe["materials"], ensure_ascii=False),
            "asset_files": bundle(root, "design.json")}


def finish(inputs, folder):
    if inputs["report"].get("passed") is not True:
        raise ValueError("需要通过白模评审")
    with TemporaryDirectory(dir=folder) as tmp:
        staging = Path(tmp) / "delivery"
        study = staging / "Development"
        copy_bundle(inputs["asset_files"], study)
        if not json.loads((study / "structure_report.json").read_text(encoding="utf-8"))["passed"]:
            raise ValueError("白模实测未通过")
        design = json.loads((study / "design.json").read_text(encoding="utf-8"))
        if not isinstance(inputs["object"], dict) or inputs["object"].keys() != design["materials"].keys():
            raise ValueError("表面精修必须覆盖 CAD 材质表中的每个材质 ID")
        design["materials"] = inputs["object"]
        parts = build(design, detailed=True)
        meshes = {key: triangle_mesh(solid) for key, solid in parts.items()}
        asset = design["asset_id"]
        save_json(staging / "design.json", design)
        save_json(study / "art_review.json", inputs["report"])
        usd = staging / (asset + ".usda")
        index = write_usd(usd, design, meshes)
        report = readback(usd, design, index)
        save_json(folder / "usd_readback.json", report)
        if not report["passed"]:
            raise ValueError("精模 USD 回读失败 · " + " / ".join(report["stage_errors"].values()))
        save_json(staging / "quality_report.json", report)
        save_json(staging / "component_index.json", {"units": "m", "up": "+Z", "front": "-Y", "parts": index})
        views(staging / "finish_views.png", meshes, design, clay=False)
        model = folder / "finished_preview.obj"
        trimesh.util.concatenate(list(meshes.values())).export(model)
        destination = folder / "delivery"
        if destination.exists():
            destination = folder / ("delivery_" + uuid4().hex[:10])
        staging.rename(destination)
    return {"asset_files": bundle(destination, usd.name), "model": {"path": str(model)},
            "report": report, "images": [str(destination / "finish_views.png")]}
