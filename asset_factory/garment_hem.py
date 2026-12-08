"""Fit a sewn pullover hem band and its overhanging body to the photographed profile."""

import numpy as np
from scipy.ndimage import median_filter


def fit_band(points, faces, labels, mask):
    band = np.isin(labels, ["wb_front", "wb_back"])
    torso = np.char.endswith(labels, "torso")
    if not band.any() or not torso.any():
        return points
    join = np.intersect1d(faces[band], faces[torso])
    if len(join) < 8:
        return points
    ids = np.unique(faces[band | torso])
    p = points[ids]
    height = np.ptp(points[:, 1])
    y = (p[:, 1] - points[:, 1].min()) / height
    # The reference is normalized to garment height. Require an actual inward
    # step close to the sewn join, away from the sleeve silhouette.
    widths = np.array(
        [
            np.ptp(x) + 1 if len(x) else 0
            for x in (np.flatnonzero(row) for row in mask[::-1])
        ]
    ) / len(mask)
    widths = median_filter(widths, size=3)
    seam = (np.median(points[join, 1]) - points[:, 1].min()) / height
    if not 0.025 < seam < 0.17:
        return points
    pos = np.arange(len(widths)) / (len(widths) - 1)
    candidates = np.flatnonzero((pos >= seam * 0.55) & (pos <= seam * 1.4))
    edge = candidates[np.argmax(np.diff(widths, prepend=widths[0])[candidates])]
    if widths[edge] - widths[edge - 1] < 0.014:
        return points
    low_width = np.median(widths[(pos > 0.011) & (pos < pos[edge] * 0.85)])
    if not 0.2 < low_width < 1.4:
        return points
    # Match the width change at the physical seam. Include a short upturn
    # above it and ease back into the draped torso.
    grid = np.linspace(0, min(0.32, seam + 0.22), 24)
    radii = []
    for level in grid:
        ring = p[np.abs(y - level) < 0.016]
        radii.append(
            np.ptp(ring[:, [0, 2]], axis=0) if len(ring) > 8 else [np.nan, np.nan]
        )
    radii = np.asarray(radii)
    good = np.isfinite(radii).all(1) & (radii[:, 0] > 0.1 * height)
    if good.sum() < 8:
        return points
    high_width = np.median(widths[edge : edge + 4])

    # Ease one step from the cuffed band to the outer shirt. Ignore sleeves
    # crossing the same image rows above the measured step.
    def ease(t):
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    rise = ease((y - seam + 0.006) / 0.018)
    target_x = height * (low_width + (high_width - low_width) * rise)
    fade = 1 - ease((y - seam - 0.035) / 0.14)
    center = (np.max(points[join], axis=0) + np.min(points[join], axis=0)) / 2
    depth = np.median(radii[good][-5:, 1])
    result = points.copy()
    for k, (axis, target) in enumerate(
        ((0, target_x), (2, depth * (0.90 + 0.10 * rise)))
    ):
        diameter = np.interp(y, grid[good], radii[good, k])
        scale = 1 + fade * (
            np.clip(target / np.maximum(diameter, 1.0e-6), 0.73, 1.26) - 1
        )
        result[ids, axis] = center[axis] + (p[:, axis] - center[axis]) * scale
    return result
