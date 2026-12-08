"""Build raw cloth from a new design, preserving the pattern and its material seams."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .houdini_tools import hython_path


def runtime():
    root = Path(os.environ.get("GARMENTCODE_ROOT", Path.home() / ".local/share/ozoopipe/garmentcode")).expanduser().resolve()
    python = Path(os.environ.get("GARMENTCODE_PYTHON", root / ".venv" /
                                 ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")))
    if not python.is_file() or not (root / "assets/design_params/t-shirt.yaml").is_file():
        raise ValueError("请按 docs/garment-raw.md 安装 GarmentCode 打版环境，或设置 GARMENTCODE_ROOT 和 GARMENTCODE_PYTHON")
    return root, python


def run_tool(command, folder, stage, *, cwd=None, data=None):
    log = folder / (stage + ".log")
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run(command, cwd=cwd, input=json.dumps(data), stdout=stream,
                                 stderr=subprocess.STDOUT, text=True, env={**os.environ, "MPLBACKEND": "Agg"})
    if process.returncode:
        lines = log.read_text(errors="replace").strip().splitlines()
        raise ValueError(f"{stage} 失败 · {lines[-1] if lines else process.returncode} · {log}")


def run_garment(kind, inputs, params, folder):
    from .garment_evidence import library, prepare_evidence
    if kind == "garment_design_input":
        text=inputs.get("text","").strip()
        if not (text or inputs.get("image")):
            raise ValueError("请选择服装参考图，或填写款式文字")
        return {"text":text,"boolean":bool(inputs.get("image"))}
    if kind == "garment_coordinate_reference":
        from .garment_native import coordinate_reference
        return coordinate_reference(inputs, folder, panel_candidates=params.get("panel_candidates", True),
                                    include_clean=params.get("include_clean", False))
    if kind == "garment_native_reference":
        from .garment_native import reference
        return reference(inputs)
    if kind == "garment_native_jobs":
        from .garment_native import jobs
        return jobs(inputs, folder, whole_from_pattern=params.get("whole_from_pattern", False))
    if kind == "garment_native_folds":
        from .garment_native_folds import finish
        return finish(inputs, folder)
    if kind in ("garment_sleeve_trim", "garment_armhole_sew", "garment_sewn_pose"):
        from .garment_armholes import stage
        return stage(kind, inputs, params, folder)
    if kind == "garment_native_register":
        from .garment_native import publish
        return publish(inputs, folder, rest_pose=True)
    if kind == "garment_native_publish":
        from .garment_native import publish
        return publish(inputs,folder)
    if kind == "garment_panel_result":
        from .garment_panels import panel_result
        return panel_result(inputs)
    if kind == "garment_pattern_apose":
        from .garment_pattern_pose import make_apose
        return make_apose(inputs, folder)
    if kind in ("garment_panel_catalog", "garment_panel_jobs", "garment_panel_image", "garment_panel_assemble"):
        from .garment_panels import catalog, prepare, item_image, assemble
        if kind == "garment_panel_jobs":
            return prepare(inputs, folder, from_pattern_plan=params.get("from_pattern_plan", False))
        if kind == "garment_panel_assemble":
            return assemble(inputs, folder, preserve_pattern=params.get("preserve_pattern", False))
        return {"garment_panel_catalog":catalog, "garment_panel_image":item_image}[kind](inputs, folder)
    if kind == "garment_clearance":
        from .garment_clearance import process
        return process(inputs, params, folder)
    if kind == "garment_tripo_export":
        from .garment_tripo import export_candidate
        return export_candidate(inputs, params, folder)
    if kind == "garment_flounce":
        from .garment_flounce import finish_flounce
        return finish_flounce(inputs, folder, base_only=params.get("base_only", False))
    if kind == "garment_refit":
        from .garment_refit import refit
        return refit(inputs, params, folder)
    if kind == "garment_proportions":
        from .garment_fit import estimate
        return {"report": estimate(inputs["image"][0])}
    if kind == "garment_benchmark":
        report = dict(inputs["report"])
        images = list(inputs["images"])
        target = params.get("reference_obj", "").strip()
        if target:
            _, python = runtime()
            base = report.get("reference_base_obj")
            detail_type = report.get("comparison_detail_type")
            detail_args = ["--detail-type", detail_type] if detail_type else []
            run_tool([str(python), str(Path(__file__).with_name("garment_benchmark.py").resolve()),
                      report.get("geometry_obj",inputs["model"]["path"]), str(Path(target).expanduser().resolve()), str(folder), *([base] if base else []), *detail_args], folder, "benchmark")
            images.append(str(folder/"comparison.jpg"))
            if base or detail_args:
                from .garment_review import reference_board
                images = reference_board(folder, report.get("reference_pose", {}).get("front_photo"), include_base=bool(base)) + images
                if base:
                    images.append(str(folder/"sewn-base.jpg"))
            if detail_args:
                images.insert(1, str(folder/"reference-details.jpg"))
            report["reference_comparison"] = json.loads((folder/"comparison.json").read_text())
        else:
            report["reference_comparison"] = {"status":"仅图片验收，无同款原模"}
        return {"report": report, "images": images}
    if kind == "garment_wrinkles":
        from .garment_wrinkles import add_wrinkles
        return add_wrinkles(inputs, params, folder)
    if kind == "garment_evidence":
        return prepare_evidence(inputs, folder)
    root, python = runtime()
    tool = [str(python), str(Path(__file__).with_name("garment_pattern.py").resolve())]
    if kind == "garment_reference":
        description = inputs.get("text", "").strip()
        has_images = bool(inputs.get("image"))
        if not (has_images or description):
            raise ValueError("请选择服装参考图，或填写服装描述")
        run_tool([*tool, "schema", str(folder)], folder, "schema", cwd=root)
        return {"boolean": has_images, "text": description + "\n单件服装正面产品图，按描述的穿着姿态，素色背景，全衣可见。",
                "report": {c["id"]: c["features"] for c in library(inputs.get("image", []))},
                "document": f"本次参考图总数 {len(inputs.get('image', [])) or 1}，按输入顺序编号。\n"
                            + "GarmentCode 可用版型参数\n" + (folder / "parameters.json").read_text()}
    if kind == "garment_pattern":
        plan = inputs["object"]
        folder_out = folder / "pattern"
        folder_out.mkdir(exist_ok=True)
        flags = ["--sewing-reference"] if params.get("sewing_reference") else []
        run_tool([*tool, "pattern", str(folder_out), *flags], folder, "pattern", cwd=root, data=plan)
        if "asset_files" in inputs:
            shutil.copytree(inputs["asset_files"]["path"], folder_out / "references", dirs_exist_ok=True)
        spec = next(folder_out.glob("*_specification.json"))
        pattern = json.loads(spec.read_text())["pattern"]
        saved_plan = json.loads((folder_out / "plan.json").read_text())
        return {"asset_files": {"path": str(folder_out), "primary_file": spec.name},
                "images": [str(next(folder_out.glob("*_pattern.png")))],
                "report": {"panels": list(pattern["panels"]), "seams": len(pattern["stitches"]), "unmodeled": saved_plan["unmodeled"]}}

    from .garment_export import export_raw
    bundle = inputs["asset_files"]
    pattern_dir = Path(bundle["path"])
    spec = pattern_dir / bundle["primary_file"]
    plan = json.loads((pattern_dir / "plan.json").read_text(encoding="utf-8"))
    run_tool([*tool, "assemble", str(folder), str(spec), str(params["spacing_cm"])], folder, "sew", cwd=root)
    buttoned = False
    if plan.get("front_open") and plan.get("buttons") and plan.get("buttoned") is not False:
        from .garment_panels import source_view_labels
        from .garment_silhouette import closed_front
        photos = inputs.get("image", [])
        views = source_view_labels(inputs.get("object", {}), len(photos))
        if plan.get("buttoned") is True or any(
            closed_front(photo) for view, photo in zip(views, photos) if view == "front"
        ):
            buttoned = True
    run_tool([str(hython_path()), str(Path(__file__).with_name("garment_vellum.py").resolve()), str(folder),
              str(root / "assets/bodies/mean_all.obj"), plan["fabric"], str(bool(plan["parameters"]["meta.upper"]))],
             folder, "vellum")
    result = export_raw(folder, pattern_dir, plan, buttoned=buttoned)
    if params.get("fit_reference"):
        from .garment_pattern_pose import match_reference

        pose_folder = folder / "reference"
        pose_folder.mkdir()
        result = match_reference({**result, "object": inputs.get("object", {}),
                                  "images": inputs.get("image", [])}, pose_folder)
    # The review gets the entire reference frame at a bounded size; the source
    # and exported four-view image retain their original resolutions.
    from PIL import Image, ImageOps
    for i, path in enumerate(inputs.get("image", [])):
        with Image.open(path) as original:
            view = ImageOps.exif_transpose(original).convert("RGBA")
            view.thumbnail((640, 640), Image.Resampling.LANCZOS)
            ref = folder / f"reference_{i+1}.png"
            view.save(ref)
            result["images"].append(str(ref))
    for detail in sorted((pattern_dir / "references").glob("crop_*.png")):
        result["images"].append(str(detail))
    return result
