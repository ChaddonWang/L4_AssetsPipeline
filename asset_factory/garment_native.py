"""Prepare image jobs and package the geometry returned by native Tripo tasks."""

import hashlib
import json
import math
import re
import shutil
import struct
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageOps

from .garment_panels import collect, write_json


def coordinate_reference(inputs, folder, *, panel_candidates=True, include_clean=False):
    from PIL import ImageFont

    paths = []
    for index, path in enumerate(inputs["images"]):
        with Image.open(path) as src:
            picture = ImageOps.exif_transpose(src).convert("RGB")
        from .garment_regions import coat_regions, proposals

        if include_clean:
            clean = picture.copy()
            clean.thumbnail((1000, 1000))
            target = folder / f"clean_{index + 1}.png"
            clean.save(target)
            paths.append(str(target))
        regions = coat_regions(picture) if panel_candidates else None
        if regions:
            picture = proposals(picture, regions)
        picture.thumbnail((1200, 1200))
        w, h = picture.size
        draw = ImageDraw.Draw(picture, "RGBA")
        font = ImageFont.load_default(size=max(10, min(w, h) // 55))
        for tick in range(5, 100, 5):
            x, y = round((w - 1) * tick / 100), round((h - 1) * tick / 100)
            draw.line((x, 0, x, h), fill=(0, 100, 160, 85))
            draw.line((0, y, w, y), fill=(0, 100, 160, 85))
            if tick % 10 == 0:
                for pos in ((x + 1, 1), (1, y + 1)):
                    draw.text(
                        pos,
                        str(tick),
                        font=font,
                        fill="black",
                        stroke_width=1,
                        stroke_fill="white",
                    )
        target = folder / f"view_{index + 1}.png"
        picture.save(target)
        paths.append(str(target))
    return {"images": paths}


def whole_garment_plan(inputs):
    from .garment_panels import source_view_labels

    paper = inputs.get("pattern_plan")
    if paper is None:
        # Previously saved native graphs supplied the plan in the sewing bundle.
        paper = json.loads((Path(inputs["asset_files"]["path"]) / "pattern/plan.json").read_text())
    detail = inputs["object"]
    labels = source_view_labels(detail, len(inputs["images"]))
    if "front" in labels:
        source = labels.index("front") + 1
    elif len(labels) == 1 and labels[0] == "unknown":
        source = 1  # The only photograph anchors the synthesized views.
    else:
        raise ValueError("整衣多视角建模需要一张正面参考图")
    extra = [{"source": labels.index(view) + 1, "view": view}
             for view in ("left", "back", "right") if view in labels]
    return {
        "mode": "native_parts", "height_cm": paper["body_length_cm"],
        "reason": detail.get("reason", ""), "source_views": labels,
        "infer_views": not extra, "extra_views": extra, "requires_geometry_handoff": True,
        "jobs": [{"id": "garment", "source": source, "outline": [], "height_ratio": 1,
                  "center": [0, 0, 0], "yaw_deg": 0}],
    }


def jobs(inputs, folder, *, whole_from_pattern=False):
    plan = whole_garment_plan(inputs) if whole_from_pattern else inputs["object"]
    sources = inputs["images"]
    mode, items = plan["mode"], plan["jobs"]
    if (
        mode not in ("native_parts", "separate_parts")
        or not items
        or (mode == "native_parts" and len(items) != 1)
    ):
        raise ValueError("规划须含一个原生分件任务，或一组独立版片任务")
    if not math.isfinite(plan["height_cm"]) or not 0 < plan["height_cm"] <= 1000:
        raise ValueError("成衣高度须以厘米表示")
    dest = folder / "pieces"
    dest.mkdir()
    from .garment_placement import assembly_order
    from .garment_wrinkles import read_guides

    list(assembly_order(items))
    for item in items:
        read_guides({"guides": item.get("fold_guides", [])})
        if mode == "separate_parts" and item.get("role") == "sleeve":
            if not 15 <= item.get("a_pose_angle_deg", 0) <= 65:
                raise ValueError("袖片需要明确的 A-pose 向外展开角度")
            if item.get("region", "polygon") == "polygon":
                if any(
                    np.asarray(item.get(k)).shape != (3,)
                    or not np.isfinite(item[k]).all()
                    for k in ("shoulder", "cuff")
                ):
                    raise ValueError("分袖建模需要有效的三维肩腕锚点")
    ids = set()
    occupied = {}
    frames = {}
    for item in items:
        key = item["id"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", key) or key in ids:
            raise ValueError("各版片需要唯一英文 ID")
        ids.add(key)
        if type(item["source"]) is not int or not 1 <= item["source"] <= len(sources):
            raise ValueError("原图编号无效")
        center = np.asarray(item["center"], dtype=float)
        if (
            center.shape != (3,)
            or not np.isfinite(center).all()
            or not math.isfinite(item["yaw_deg"])
            or not 0 < item["height_ratio"] <= 3
        ):
            raise ValueError("版片的刚性装配参数无效")
        with Image.open(sources[item["source"] - 1]) as im:
            picture = ImageOps.exif_transpose(im).convert("RGBA")
        if mode == "separate_parts":
            region = item.get("region", "polygon")
            if region != "polygon":
                from .garment_regions import coat_regions

                masks = coat_regions(picture, refine=True)
                if region not in masks:
                    raise ValueError(f"{key} 指定的照片区域不存在")
                mask = masks[region]
            else:
                poly = np.asarray(item["outline"], dtype=float)
                if (
                    poly.ndim != 2
                    or poly.shape[1] != 2
                    or len(poly) < 3
                    or not np.isfinite(poly).all()
                    or np.any((poly < 0) | (poly > 1))
                ):
                    raise ValueError("独立版片需要原图上的完整外轮廓")
                mask = Image.new("L", picture.size)
                ImageDraw.Draw(mask).polygon(
                    [tuple(x) for x in poly * (np.array(picture.size) - 1)], fill=255
                )
            mask = Image.fromarray(
                np.minimum(np.asarray(mask), np.asarray(picture.getchannel("A")))
            )
            rect = mask.getbbox()
            if not rect or min(rect[2] - rect[0], rect[3] - rect[1]) < 4:
                raise ValueError("版片轮廓中没有足够的像素")
            if "role" in item:
                small = np.asarray(mask.resize((180, 180))) > 127
                source_key = item["source"]
                for other, prior in occupied.setdefault(source_key, []):
                    if np.sum(prior & small) > 0.60 * min(prior.sum(), small.sum()):
                        raise ValueError(
                            f"{key} 和 {other} 的取图大幅重复，请修正规划再提交 Tripo"
                        )
                occupied[source_key].append((key, small))
                top = np.asarray(
                    mask.crop(
                        (
                            rect[0],
                            rect[1],
                            rect[2],
                            rect[1] + max(1, round(0.08 * (rect[3] - rect[1]))),
                        )
                    )
                )
                _, x_top = np.nonzero(top)
                frames[key] = {
                    "box": list(rect),
                    "top_x": float(rect[0] + np.median(x_top)),
                    "source": source_key,
                    "image_size": list(picture.size),
                }
            picture.putalpha(mask)
            picture = ImageOps.expand(
                picture.crop(rect), border=8, fill=(255, 255, 255, 0)
            )
        directory = dest / key
        directory.mkdir()
        # Synthesizing a new front for an isolated bodice can grow the collar
        # and sleeves back. Preserve the photographed cutout for this job.
        isolated_cut = mode == "separate_parts" and item.get("role") in (
            "body",
            "sleeve",
        )
        if isolated_cut:
            opaque = Image.new("RGB", picture.size, "white")
            opaque.paste(picture.convert("RGB"), mask=picture.getchannel("A"))
            picture = opaque
        picture.save(directory / "reference.png")
        views = ["front"]
        extra = plan.get("extra_views", [])
        if extra and mode != "native_parts":
            raise ValueError("独立版片需要自己的取景，不能使用整件服装的附加视图")
        used = {item["source"]}
        for info in extra:
            side, number = info["view"], info["source"]
            if (
                side not in ("left", "back", "right")
                or side in views
                or type(number) is not int
                or not 1 <= number <= len(sources)
                or number in used
            ):
                raise ValueError("附加视图方向或图号无效")
            used.add(number)
            views.append(side)
            with Image.open(sources[number - 1]) as im:
                ImageOps.exif_transpose(im).convert("RGBA").save(
                    directory / (side + ".png")
                )
        write_json(
            directory / "views.json",
            {
                "views": views,
                "infer": bool(
                    plan.get("infer_views") and not extra and not isolated_cut
                ),
            },
        )
    plan = {**plan, "photo_frames": frames} if frames else plan
    write_json(folder / "plan.json", plan)
    return {"asset_source": {"file_path": str(dest)}, "object": plan}


def reference(inputs):
    directory = Path(inputs["file_path"])
    route = json.loads((directory / "views.json").read_text())
    return {
        "object": route,
        "images": [
            str(directory / ("reference.png" if v == "front" else v + ".png"))
            for v in route["views"]
        ],
    }


def read_glb_header(stream):
    magic, version, _ = struct.unpack("<4sII", stream.read(12))
    if (magic, version) != (b"glTF", 2):
        raise ValueError("Tripo 需要交付 GLB 2.0")
    length, kind = struct.unpack("<I4s", stream.read(8))
    if kind != b"JSON":
        raise ValueError("GLB 缺少 JSON 块")
    return json.loads(stream.read(length))


def read_glb(path):
    with Path(path).open("rb") as stream:
        doc = read_glb_header(stream)
        length, kind = struct.unpack("<I4s", stream.read(8))
        data = stream.read(length)
        if kind != b"BIN\0" or len(data) != length or len(doc["buffers"]) != 1:
            raise ValueError("预期独立 GLB 二进制缓冲区")
    return doc, data


def write_glb(path, doc, data):
    header = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    data += b"\0" * (-len(data) % 4)
    with path.open("wb") as stream:
        stream.write(struct.pack("<4sII", b"glTF", 2, 28 + len(header) + len(data)))
        stream.write(struct.pack("<I4s", len(header), b"JSON"))
        stream.write(header)
        stream.write(struct.pack("<I4s", len(data), b"BIN\0"))
        stream.write(data)


def shift(entry, key, offset):
    if key in entry:
        entry[key] += offset


def append_native(doc, output, byte_offset, transform, job_id, *, group_by_job=False):
    """Rebase static glTF resource indices. Accessor bytes stay untouched."""
    fields = (
        "bufferViews",
        "accessors",
        "images",
        "samplers",
        "textures",
        "materials",
        "meshes",
        "nodes",
    )
    offsets = {key: len(output.setdefault(key, [])) for key in fields}
    if doc.get("skins") or doc.get("animations"):
        raise ValueError("原始服装需要静态 GLB")
    allowed = {"KHR_materials_unlit", "KHR_mesh_quantization", "KHR_texture_transform"}
    if set(doc.get("extensionsUsed", [])) - allowed:
        raise ValueError(f"该 GLB 含不支持的扩展：{doc['extensionsUsed']}")
    for key in ("extensionsRequired", "extensionsUsed"):
        if key in doc:
            output[key] = sorted(set(output.get(key, [])) | set(doc[key]))
    for view in doc["bufferViews"]:
        view["byteOffset"] = byte_offset + view.get("byteOffset", 0)
    for accessor in doc["accessors"]:
        shift(accessor, "bufferView", offsets["bufferViews"])
        if "sparse" in accessor:
            for k in ("indices", "values"):
                shift(accessor["sparse"][k], "bufferView", offsets["bufferViews"])
    for im in doc.get("images", []):
        shift(im, "bufferView", offsets["bufferViews"])
    for tex in doc.get("textures", []):
        shift(tex, "source", offsets["images"])
        shift(tex, "sampler", offsets["samplers"])
    for mat in doc.get("materials", []):
        for parent in (mat, mat.get("pbrMetallicRoughness", {})):
            for key, info in parent.items():
                if key.endswith("Texture") and isinstance(info, dict):
                    shift(info, "index", offsets["textures"])
    for key in fields[:5]:
        output[key].extend(doc.get(key, []))
    parts = []
    for i, mesh in enumerate(doc["meshes"]):
        original = mesh.get("name") or f"mesh_{i}"
        name = f"{job_id}/{original}_{i}"
        mesh["name"] = name
        for j, prim in enumerate(mesh["primitives"]):
            if prim.get("mode", 4) != 4:
                raise ValueError("原生服装网格需要三角面")
            attrs = prim["attributes"]
            count = doc["accessors"][attrs["POSITION"]]["count"]
            corners = (
                doc["accessors"][prim["indices"]]["count"]
                if "indices" in prim
                else count
            )
            provider_material = (
                doc["materials"][prim["material"]].get("name")
                if "material" in prim
                else None
            )
            index = offsets["materials"] if group_by_job else len(output["materials"])
            if index == len(output["materials"]):
                output["materials"].append({"name": f"MaterialNone{index + 1:02d}"})
            material = output["materials"][index]
            prim["material"] = index
            parts.append(
                {
                    "job": job_id,
                    "provider_mesh": original,
                    "mesh": name,
                    "primitive": j,
                    "material": material["name"],
                    "provider_material": provider_material,
                    "vertices": count,
                    "triangles": corners // 3,
                    "uv": "TEXCOORD_0" in attrs,
                }
            )
            shift(prim, "indices", offsets["accessors"])
            for attributes in [attrs, *prim.get("targets", [])]:
                for attribute in attributes:
                    attributes[attribute] += offsets["accessors"]
        output["meshes"].append(mesh)
    for n in doc["nodes"]:
        shift(n, "mesh", offsets["meshes"])
        if "children" in n:
            n["children"] = [offsets["nodes"] + i for i in n["children"]]
        if "mesh" in n:
            n["name"] = output["meshes"][n["mesh"]]["name"]
        output["nodes"].append(n)
    roots = doc["scenes"][doc.get("scene", 0)]["nodes"]
    output["scenes"][0]["nodes"].append(len(output["nodes"]))
    output["nodes"].append(
        {
            "name": job_id,
            "matrix": transform.T.ravel().tolist(),
            "children": [i + offsets["nodes"] for i in roots],
        }
    )
    return parts


def publish(inputs, folder, *, rest_pose=False):
    plan = inputs["object"]
    if "asset_files" in inputs and (plan["mode"] != "native_parts" or len(plan["jobs"]) != 1):
        raise ValueError("带底版参考的整衣交付需要一个完整成衣任务")
    models = collect(plan, inputs["work_items"])
    root = folder / "garment"
    archive = root / "tripo"
    archive.mkdir(parents=True)
    output = {
        "asset": {"version": "2.0", "generator": "ozoopipe native Tripo packaging"},
        "scene": 0,
        "scenes": [{"nodes": []}],
    }
    binary = bytearray()
    parts = []
    sources = []
    from .garment_placement import assembly_order, isolate_single_sleeve, place

    hosts = {}
    elements = {
        Path(item["element"]).name: Path(item["element"])
        for item in inputs["work_items"]
    }
    for job in assembly_order(plan["jobs"]):
        key = job["id"]
        model = models[key]
        path = archive / (key + ".glb")
        shutil.copyfile(model["path"], path)
        doc, data = read_glb(path)
        duplicate = (
            isolate_single_sleeve(doc, data)
            if job.get("role") == "sleeve" and plan["mode"] == "separate_parts"
            else None
        )
        if duplicate:
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(dir=folder) as tmp:
                selected = Path(tmp) / "selected.glb"
                write_glb(selected, doc, data)
                scene = trimesh.load_scene(selected, process=False)
        else:
            scene = trimesh.load_scene(path, process=False)
        if not scene.geometry or scene.extents[1] <= 0:
            raise ValueError(f"Tripo 任务 {key} 没有可用的服装网格")
        mat, placement = place(scene, plan, job, hosts)
        if rest_pose and "roll_deg" in placement:
            mat = trimesh.transformations.rotation_matrix(
                -np.radians(placement["roll_deg"]), [0, 0, 1], point=placement["shoulder_m"]) @ mat
        binary.extend(b"\0" * (-len(binary) % 4))
        offset = len(binary)
        packed = append_native(
            doc, output, offset, mat, key, group_by_job=plan["mode"] == "separate_parts"
        )
        for part in packed:
            part["material_group"] = job.get("material_group", key)
        parts.extend(packed)
        binary.extend(data)
        refs = archive / (key + "_references")
        refs.mkdir()
        for image in elements[key].glob("*.png"):
            shutil.copy2(image, refs / image.name)
        inferred = Path(model["path"]).parent / "inferred_views"
        view_task = (
            (inferred / "source_task.txt").read_text().strip()
            if (inferred / "source_task.txt").exists()
            else None
        )
        if view_task:
            for image in inferred.iterdir():
                if image.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                    shutil.copy2(image, refs / ("inferred_" + image.name))
        sources.append(
            {
                "id": key,
                "inferred_views_task": view_task,
                "references": str(refs.relative_to(root)),
                "task_id": model["task_id"],
                "source_glb": str(path.relative_to(root)),
                "buffer_offset": offset,
                "byte_length": len(data),
                "buffer_sha256": hashlib.sha256(data).hexdigest(),
                "transform": mat.tolist(),
                "placement": placement,
                "duplicate_sleeve": duplicate,
            }
        )
    output["buffers"] = [{"byteLength": len(binary)}]
    for key in list(output):
        if output[key] == []:
            del output[key]
    primary = root / "garment.glb"
    write_glb(primary, output, binary)
    final, readback = read_glb(primary)
    for source in sources:
        offset = source["buffer_offset"]
        if (
            hashlib.sha256(
                readback[offset : offset + source["byte_length"]]
            ).hexdigest()
            != source["buffer_sha256"]
        ):
            raise ValueError("Tripo 顶点、面索引或属性缓冲区回读失败")
    by_name = {mesh["name"]: mesh for mesh in final["meshes"]}
    for part in parts:
        primitive = by_name[part["mesh"]]["primitives"][part["primitive"]]
        if final["materials"][primitive["material"]] != {"name": part["material"]}:
            raise ValueError("版片材质绑定回读失败")
    # OBJ is an evaluation-only view of the same scene in its world frame.
    world = trimesh.load_scene(primary, process=False).to_geometry()
    obj = root / "comparison_geometry.obj"
    obj.write_text(
        trimesh.exchange.obj.export_obj(
            world, include_texture=False, include_color=False
        )
    )
    if len(world.faces) != sum(part["triangles"] for part in parts):
        # Instanced meshes can be drawn more than once; count each mesh node.
        expected = sum(
            sum(
                p["triangles"]
                for p in parts
                if p["mesh"] == final["meshes"][n["mesh"]]["name"]
            )
            for n in final["nodes"]
            if "mesh" in n
        )
        if len(world.faces) != expected:
            raise ValueError("GLB 世界坐标回读与 Tripo 面数不符")
    report = {
        "plan": plan,
        "sources": sources,
        "parts": parts,
        "material_groups": [
            {
                "slot": m["name"],
                "job": group[0]["job"],
                "intent": group[0]["material_group"],
                "primitives": [
                    {"mesh": part["mesh"], "primitive": part["primitive"]}
                    for part in group
                ],
            }
            for m in final["materials"]
            if (group := [part for part in parts if part["material"] == m["name"]])
        ],
        "triangles": len(world.faces),
        "native_front": "+Z",
        "assembly_pose": "photographed" if rest_pose else "A-pose",
        "geometry_obj": str(obj),
        "native_buffers_verified": True,
    }
    if "asset_files" in inputs:
        bundle = inputs["asset_files"]
        reference_root = root / "pattern"
        paper_dir = Path(bundle["path"])
        if not (paper_dir / "plan.json").is_file():
            paper_dir = paper_dir / "pattern"
        shutil.copytree(paper_dir, reference_root)
        if not all(part["uv"] for part in parts):
            raise ValueError("整衣原生模型有部件缺少 UV，请检查 Tripo 输出")
        paper = json.loads((reference_root / "plan.json").read_text())
        params = paper["parameters"]
        detail_type = "upper" if params.get("meta.upper") else "pants" if params.get("meta.bottom") == "Pants" else "other"
        report.update(
            comparison_detail_type=detail_type, unplaced_reference_pockets=paper.get("unplaced_reference_pockets", []),
            appearance_source="native_whole", sewing_reference="pattern",
            reference_pose={"front_photo": str(root / sources[0]["references"] / "reference.png")},
        )
    write_json(root / "parts.json", report)
    return {
        "model": {
            "path": str(primary),
            "meters_per_unit": 1.0,
            "up_axis": "Y",
            "provider": "Tripo",
        },
        "asset_files": {"path": str(root), "primary_file": primary.name},
        "report": report,
    }
