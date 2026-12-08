"""Common graph-node contract for cloth construction, evidence and local retry."""

from pathlib import Path
import numpy as np

from .cloth_mesh import read_mesh, write_mesh
from .cloth_ops import inspect
from .cloth_regions import region_inventory, select_panels, shape_basis, openings
from .cloth_visual import ClothReturnFailure, make_returns, return_sections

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


def quadrangulate(mesh, p, *, folder=None, hython=None, sheet_front=None):
    from .base_specs import TOOLS
    from .cloth_repair import quad_remesh

    trials = []
    source = inspect(mesh, {"self_intersections": False})
    expected_openings = len(source["boundary_loops"])
    expected_components = len(source["components"])
    if hython:
        from .cloth_visual import clean_quads
        from .houdini_tools import cook_mesh

        attempts = [(None, adaptive, False, factor) for factor, adaptive in
                    dict.fromkeys(((1., p["adaptive"]), (1., False), (1.08, False), (.92, False)))]
    else:
        densities = ([(1.1, True), (1.0, False), (None, True)] if p["adaptive"]
                     else [(1.0, False), (1.1, False), (None, False)])
        attempts = [(density, adaptive, extended, 1.) for density, adaptive in densities for extended in (False, True)]
    best = None
    for density, adaptive, extended, factor in attempts:
        parameters = {
            **TOOLS["quad_remesh"].defaults,
            **p,
            "adaptive": adaptive,
            "target_count": round(p["target_count"] * factor),
        }
        try:
            if hython:
                work = folder / f"quad_{len(trials) + 1}"
                candidate, warnings = cook_mesh("quad_remesh", mesh, {**parameters, "source_grain": True}, work, hython)
                outcome = {**clean_quads(candidate, mesh, sheet_front), "algorithm": "Houdini Quad Remesh",
                           "warnings": warnings}
            else:
                candidate, outcome = quad_remesh(mesh, parameters, source_grain=True, density=density, extended=extended)
            metrics = quality(candidate)
            trials.append(
                {"target_count": parameters["target_count"], "adaptive": adaptive, "density": density,
                 "algorithm": outcome.get("algorithm"), "extended_pairing": extended, "metrics": metrics}
            )
            if (not any(k in metrics for k in ISSUES) and metrics["boundary_count"] == expected_openings
                    and metrics["components"] == expected_components):
                if best is None or metrics["quad_fraction"] > best[2]["quad_fraction"]:
                    best = candidate, outcome, metrics
                if hython or metrics["quad_fraction"] >= .90:
                    break
        except ValueError as exc:
            trials.append(
                {"target_count": parameters["target_count"], "adaptive": adaptive, "density": density,
                 "extended_pairing": extended, "error": str(exc)}
            )
    if best is not None:
        candidate, outcome, metrics = best
        return candidate, {**outcome, **return_sections(candidate)[1], **metrics, "candidates": trials}
    raise ValueError(f"四边面候选未通过 {trials}")


def construct(kind, inputs, p, folder, *, hython=None):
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
            mesh, report = quadrangulate(mesh, p, folder=folder, hython=hython, sheet_front=model.get("sheet_front"))
        elif kind == "cloth_returns":
            report = make_returns(mesh, p["decisions"])
        elif kind == "cloth_panel_uv":
            from .cloth_panel_uv import unwrap

            mesh, report = unwrap(mesh, ref, inputs["selection"], p, folder=folder, hython=hython)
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
