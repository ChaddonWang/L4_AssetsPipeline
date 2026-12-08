#!/usr/bin/env python3
"""Check an ordered final/bind mesh pair; never remap points or modify inputs."""
import argparse
import hashlib
import json
import sys

import numpy as np


def read_mesh(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    for key in ("points", "counts", "indices"):
        if key not in arrays:
            raise ValueError(f"missing required array: {key}")
    points, counts, indices = (arrays[k] for k in ("points", "counts", "indices"))
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.issubdtype(points.dtype, np.number)
            or np.iscomplexobj(points) or not np.isfinite(points).all()):
        raise ValueError("points must be a nonempty finite real N x 3 array")
    for key, array in (("counts", counts), ("indices", indices)):
        if array.ndim != 1 or not np.issubdtype(array.dtype, np.integer):
            raise ValueError(f"{key} must be a one-dimensional integer array")
    if not len(counts) or (counts < 3).any() or int(counts.sum()) != len(indices):
        raise ValueError("invalid polygon counts or corner count")
    if (indices < 0).any() or (indices >= len(points)).any():
        raise ValueError("polygon indices outside control-point range")
    if "point_ids" in arrays:
        ids = arrays["point_ids"]
        if ids.shape != (len(points),) or len(np.unique(ids)) != len(points):
            raise ValueError("point_ids must contain one unique stable ID per point")
    for key in ("normals", "N"):
        if key in arrays:
            normal = arrays[key]
            if (normal.ndim != 2 or normal.shape[1] != 3
                    or len(normal) not in (len(points), len(indices), len(counts))
                    or not np.issubdtype(normal.dtype, np.number)
                    or np.iscomplexobj(normal) or not np.isfinite(normal).all()):
                raise ValueError(f"{key} must be finite normals in point/face/corner order")
    return arrays


def compare(final, bind):
    errors = []
    if final["points"].shape != bind["points"].shape:
        errors.append("control-point count differs")
    for key in sorted(set(final) | set(bind)):
        if key not in final or key not in bind:
            errors.append(f"array missing on one side: {key}")
        elif key in ("normals", "N"):
            if final[key].shape != bind[key].shape:
                errors.append(f"normal array shape differs: {key}")
        elif key != "points" and not np.array_equal(final[key], bind[key]):
            errors.append(f"ordered array differs: {key}")
    report = {
        "array_contract_passed": not errors,
        "errors": errors,
        "stable_point_ids_supplied": "point_ids" in final and "point_ids" in bind,
        "point_identity_note": "Check clone provenance; IDs assigned after reordering do not prove identity.",
        "binding_quality_validated": False,
        "preserved_arrays_compared": sorted((set(final) | set(bind)) - {"points", "normals", "N"}),
    }
    if final["points"].shape == bind["points"].shape:
        distances = np.linalg.norm(bind["points"].astype(float) - final["points"].astype(float), axis=1)
        report["displacement_quantiles_input_units"] = np.quantile(distances, [0, .5, .95, 1]).tolist()
    for role, arrays in (("final", final), ("bind", bind)):
        report[role] = {
            "points": len(arrays["points"]),
            "faces": len(arrays["counts"]),
            "counts_sha256_int64": hashlib.sha256(arrays["counts"].astype("<i8").tobytes()).hexdigest(),
            "indices_sha256_int64": hashlib.sha256(arrays["indices"].astype("<i8").tobytes()).hexdigest(),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("final")
    parser.add_argument("bind")
    args = parser.parse_args()
    try:
        report = compare(read_mesh(args.final), read_mesh(args.bind))
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        report = {"array_contract_passed": False, "errors": [str(exc)], "binding_quality_validated": False}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["array_contract_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
