"""Common graph-node contract for cloth construction, evidence and local retry."""

from pathlib import Path
import numpy as np

from .cloth_mesh import read_mesh, write_mesh
from .cloth_ops import inspect
from .cloth_regions import region_inventory, select_panels, shape_basis, openings
from .cloth_visual import ClothReturnFailure, clean_quads, make_returns, return_sections

ISSUES = (
    "branched_boundaries",
    "nonmanifold_edges",
    "nonmanifold_vertices",
    "invalid_polygon_faces",
    "degenerate_faces",
    "inconsistent_winding_edges",
    "self_intersecting_faces",
)


def quality(mesh):
    report = inspect(mesh, {"self_intersections": True})
    return {
        **{k: len(report[k]) for k in ISSUES if report[k]},
        "components": len(report["components"]),
        "quad_fraction": report["quad_fraction"],
        "boundary_count": len(report["boundary_loops"]),
        "quad_edge_ratio_quantiles": report.get("quad_edge_ratio_quantiles", []),
        "quad_angle_quantiles": report.get("quad_corner_angle_quantiles_deg", []),
    }


def quadrangulate(mesh, model, p, folder):
    from .base_specs import TOOLS
    from .houdini_tools import cook

    trials = []
    attempts = [
        (1.0, p["adaptive"], p["guide_weight"]),
        (1.0, False, p["guide_weight"]),
        (1.08, False, p["guide_weight"]),
        (0.92, False, p["guide_weight"]),
    ]
    for factor, adaptive, guide in dict.fromkeys(attempts):
        work = folder / f"quad_{len(trials) + 1}"
        work.mkdir(exist_ok=True)
        parameters = {
            **TOOLS["quad_remesh"].defaults,
            **p,
            "target_count": max(50, round(p["target_count"] * factor)),
            "source_grain": True,
            "adaptive": adaptive,
            "guide_weight": guide,
        }
        try:
            path, _ = cook("quad_remesh", model["path"], parameters, work)
            candidate = read_mesh(path)
            outcome = clean_quads(candidate, mesh, model.get("sheet_front"))
            metrics = quality(candidate)
            trials.append(
                {"target_count": parameters["target_count"], "adaptive": adaptive, "metrics": metrics}
            )
            if not any(k in metrics for k in ISSUES) and metrics["boundary_count"] == len(openings(mesh)[0]):
                return candidate, {**outcome, **return_sections(candidate)[1], **metrics, "candidates": trials}
        except ValueError as exc:
            trials.append(
                {"target_count": parameters["target_count"], "adaptive": adaptive, "error": str(exc)}
            )
    raise ValueError(f"四边面候选未通过 {trials}")


def construct(kind, inputs, p, folder):
    model = inputs["model"]
    mesh = read_mesh(model["path"])
    ref = read_mesh(inputs["reference"]["path"]) if "reference" in inputs else None
    try:
        if kind == "cloth_sites":
            from .cloth_binding import contact_sites

            sites = contact_sites(mesh) if p["needs_bind"] or p["needs_attachment"] else []
            return {"model": model, "report": {**p, "site_candidates": sites}}
        if kind in ("cloth_binding", "cloth_attachment"):
            from .cloth_binding import bind_pose, selected_sites

            sites = selected_sites(inputs["selection"]["site_candidates"], p["site_ids"], p["required"])
            if kind == "cloth_attachment":
                return {
                    "model": model,
                    "report": {
                        "passed": True,
                        "required": p["required"],
                        "pairs": [s["points"] for s in sites],
                        "stiffness": p["stiffness"],
                        "source_model": model["path"],
                    },
                }
            report = bind_pose(mesh, sites, p["distance"], p["rings"], p["sim"])
            if not sites:
                return {"model": model, "report": report}
        elif kind == "cloth_regions":
            from .cloth_regions import panel_image

            return {"model": model, "report": region_inventory(mesh), "images": [panel_image(mesh, folder)]}
        elif kind == "cloth_select":
            report = select_panels(mesh, p["panels"])
            from .cloth_repair import seam_candidates

            stats = inspect(mesh, {"self_intersections": False})
            report["repair_metrics"] = {key: len(stats[key]) for key in
                                        ("branched_boundaries", "nonmanifold_edges", "nonmanifold_vertices")}
            if report["branched_boundaries"]:
                return {"report": {**report, "passed": False, "stage": kind,
                    "failure": f"选片后有 {report['branched_boundaries']} 组分叉自由边，"
                               f"连接处涉及版片 {report['boundary_junctions']}，请结合原料证据复核叠选。"}}
            report["seam_candidates"] = seam_candidates(mesh, stats["largest_components"], 0.08)
        elif kind == "cloth_basis":
            report = shape_basis(mesh, p["punctures"], p["seams"], p["middle_pairs"], ref, model.get("sheet_front"))
            metrics = quality(mesh)
            report.update(metrics)
            if any(k in metrics for k in ISSUES) or metrics["boundary_count"] != p["opening_count"]:
                return {"report": {**report, "passed": False, "failure": f"基面未满足结构约定 {metrics}",
                                   "repair_metrics": {**{k: metrics.get(k, 0) for k in ISSUES},
                                                      "opening_count_error": abs(metrics["boundary_count"] - p["opening_count"])}}}
        elif kind == "cloth_quads":
            mesh, report = quadrangulate(mesh, model, p, folder)
        elif kind == "cloth_returns":
            report = make_returns(mesh, p["decisions"])
        elif kind == "cloth_panel_uv":
            from .cloth_panel_uv import unwrap

            mesh, report = unwrap(mesh, ref, inputs["selection"], p, folder)
        elif kind == "cloth_align":
            from scipy.optimize import linear_sum_assignment
            from scipy.spatial.distance import cdist

            a, b = [openings(m)[1]["opening_candidates"] for m in (mesh, ref)]
            if len(a) != len(b):
                raise ValueError("两分支开口数量不同，须按结构方案复核")
            distances = cdist([v["center"] for v in a], [v["center"] for v in b]) if a else np.empty((0, 0))
            left, right = linear_sum_assignment(distances)
            offsets = distances[left, right]
            report = {
                "opening_center_offsets_cm": offsets.tolist(),
                "attachment_required": p["needs_attachment"],
            }
            if np.any(offsets > p["max_offset"]):
                raise ValueError(f"开口空间对应偏差超限 {offsets}")
            return {"model": model, "report": {**report, "passed": True}}
    except ClothReturnFailure as exc:
        return {"report": {"passed": False, "stage": kind, "failure": str(exc),
                           "attempted_parameters": p, "repair_metrics": exc.metrics}}
    except (ValueError, KeyError, TypeError) as exc:
        if kind in ("cloth_attachment", "cloth_binding"):
            raise
        # Preserve the actual failed candidate's evidence for the AI gate. The
        # execution edge from that gate is required before any consumer runs.
        return {
            "report": {"passed": False, "stage": kind, "failure": str(exc), "attempted_parameters": p},
        }
    path = Path(folder) / "mesh.obj"
    write_mesh(path, mesh)
    return {
        "model": {
            **model,
            "source_path": model["path"],
            "path": str(path),
            "operation": kind,
            "polygon_count": len(mesh.faces),
            "vertex_count": len(mesh.points),
        },
        "report": {**report, "passed": True},
    }
