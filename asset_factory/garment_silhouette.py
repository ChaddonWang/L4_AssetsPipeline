"""Measure the photographed silhouette and fit the sewn mesh in its front view."""

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d, map_coordinates

from .garment_fit import foreground, foreground_image

HEIGHT = 280
WIDTH = 700


def photo_mask(path):
    mask = foreground(path)
    if mask is None:
        return None
    y, x = np.nonzero(mask)
    # Keep the photographed aspect ratio in the same metric frame as the mesh.
    crop = mask[y.min() : y.max() + 1, x.min() : x.max() + 1]
    width = round(crop.shape[1] * HEIGHT / crop.shape[0])
    if not 8 <= width < WIDTH - 12:
        return None
    resized = Image.fromarray(crop).resize((width, HEIGHT), Image.Resampling.NEAREST)
    canvas = np.zeros((HEIGHT, WIDTH), dtype=bool)
    start = (WIDTH - width) // 2
    canvas[:, start : start + width] = np.asarray(resized)
    return canvas


def closed_front(photo):
    mask = photo_mask(photo)
    if mask is None:
        return False
    # A buttoned shirt on the invisible form has fabric along its center.
    rows = mask[round(HEIGHT * .25):round(HEIGHT * .85)]
    center = rows[:, WIDTH // 2 - 3:WIDTH // 2 + 4]
    return float(np.mean(center.all(axis=1))) > .98


def encoded(points):
    center = (points[:, 0].max() + points[:, 0].min()) * 0.5
    top = points[:, 1].max()
    height = np.ptp(points[:, 1])
    return np.column_stack(
        (
            (points[:, 0] - center) * ((HEIGHT - 1) / height) + (WIDTH - 1) * 0.5,
            (top - points[:, 1]) * ((HEIGHT - 1) / height),
        )
    ), height


def projection(pixels, faces):
    mask = Image.new("1", (WIDTH, HEIGHT))
    pen = ImageDraw.Draw(mask)
    for triangle in np.rint(pixels[faces]).astype(int).reshape(-1, 6).tolist():
        pen.polygon(triangle, fill=1)
    return np.asarray(mask)


def intervals(row):
    edges = np.flatnonzero(np.diff(np.r_[False, row, False]))
    spans = edges.reshape(-1, 2)
    # Suppress one-pixel trim and masked details that do not divide the garment.
    groups = []
    for low, high in spans:
        if high - low < 5:
            continue
        if groups and low - groups[-1][1] < 4:
            groups[-1][1] = high
        else:
            groups.append([low, high])
    return np.asarray(groups)


def intersection_over_union(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def separated_rows(mask, *, minimum_span=.18):
    rows = []
    height = np.ptp(np.flatnonzero(mask.any(1))) + 1
    for y, row in enumerate(mask):
        groups = intervals(row)
        if len(groups) != 3:
            continue
        left, body, right = groups
        if np.ptp(body) >= 0.17 * height and all(
            np.ptp(s) >= 0.04 * height for s in (left, right)
        ):
            rows.append(
                [
                    y,
                    left.mean(),
                    right.mean(),
                    (left[1] + body[0]) * 0.5,
                    (body[1] + right[0]) * 0.5,
                ]
            )
    if len(rows) < min(.13, minimum_span * .75) * height or np.ptp(np.asarray(rows)[:, 0]) < minimum_span * height:
        return None
    return np.asarray(rows)


def spread_sleeve_masks(photo):
    """Separate a frontal long-sleeve garment using the observed armpit gaps."""
    mask = foreground_image(photo)
    if mask is None or (sections := separated_rows(mask)) is None:
        return {}
    if min(slope_from_rows(sections).values()) <= 18:
        return {}
    y, x = np.indices(mask.shape)
    foreground_rows = np.flatnonzero(mask.any(1))
    first, last = foreground_rows[[0, -1]]
    # Above the first open gap, the cut follows its uppermost measured position
    # toward the shoulder. Below the cuffs the garment mask is torso only.
    left = np.interp(np.arange(len(mask)), sections[:, 0], sections[:, 3])
    right = np.interp(np.arange(len(mask)), sections[:, 0], sections[:, 4])
    mid = (left + right) * 0.5
    left = gaussian_filter1d(left, 3)
    right = gaussian_filter1d(right, 3)
    upper = y >= first + 0.09 * (last - first)
    sleeves = [mask & upper & (x < left[:, None]), mask & upper & (x >= right[:, None])]
    collar = (
        mask
        & (y < first + 0.145 * (last - first))
        & (abs(x - mid[:, None]) < 0.15 * (last - first))
    )
    torso = mask & ~(sleeves[0] | sleeves[1] | collar)
    split = x < mid[:, None]
    panels = {
        "right_sleeve_f": sleeves[0],
        "left_sleeve_f": sleeves[1],
        "right_ftorso": torso & split,
        "left_ftorso": torso & ~split,
        "right_collar_front": collar & split,
        "left_collar_front": collar & ~split,
    }
    return {
        key: Image.fromarray(region)
        .resize(photo.size, Image.Resampling.NEAREST)
        .convert("L")
        for key, region in panels.items()
    }


def slope_from_rows(rows):
    return {
        side: float(
            np.degrees(np.arctan(sign * np.polyfit(rows[:, 0], rows[:, index], 1)[0]))
        )
        for side, sign, index in (("right", -1, 1), ("left", 1, 2))
    }


def sleeve_slopes(mask):
    """Fallback for spread sleeves with separate left, centre and right spans."""
    rows = separated_rows(mask, minimum_span=.12)
    if rows is None:
        return {}
    slopes = slope_from_rows(rows)
    # Nearly vertical sleeves still give a direction when both visible
    # centerlines are straight and progress outward down the arm.
    for column in (1, 2):
        axis = np.polyfit(rows[:, 0], rows[:, column], 1)
        residual = rows[:, column] - np.polyval(axis, rows[:, 0])
        if np.sqrt(np.mean(residual**2)) > .018 * HEIGHT:
            return {}
    return slopes if min(slopes.values()) >= 0 and max(slopes.values()) <= 65 else {}


def horizontal_correction(source, target, pixels, *, sleeved=False):
    """Fit outer edges and visible sleeve-to-body boundaries without changing y.

    Each row maps ordered x positions to ordered x positions. Across-height
    smoothing keeps a connected surface and limits changes where segmentation
    switches between touching and separate visible panels.
    """
    axis = np.arange(WIDTH)
    grid = np.zeros_like(source, dtype=float)
    used = []
    internal = 0
    cuff_rows = []
    if sleeved:
        for mask in (source, target):
            sections = separated_rows(mask, minimum_span=.12)
            cuff_rows.append(sections[-1, 0] if sections is not None else HEIGHT)
    for y, (mesh_row, photo_row) in enumerate(zip(source, target, strict=True)):
        a, b = intervals(mesh_row), intervals(photo_row)
        if not len(a) or not len(b):
            continue
        if sleeved and len(a) == 1 and len(b) == 3 and y > cuff_rows[0]:
            # Only the body remains below the mesh cuff. Fit it to the body
            # between the photographed sleeves, keeping the hem from flaring.
            from_x, to_x = a[0], b[1]
        elif sleeved and len(a) == 3 and len(b) == 1 and y > cuff_rows[1]:
            from_x, to_x = a[1], b[0]
        elif len(a) == 3 and 0.29 * HEIGHT < y < 0.98 * HEIGHT:
            from_x = a.ravel()
            if len(b) == 3:
                to_x = b.ravel()
                internal += 1
            elif len(b) == 1:
                to_x = np.interp(from_x, [from_x[0], from_x[-1]], b[0])
                # Sleeves can look as if they touch the body in the photo.
                # Contract the visible gap gradually while keeping a small
                # separation on the mesh.
                for left in (1, 3):
                    center = to_x[left : left + 2].mean()
                    half = min((to_x[left + 1] - to_x[left]) * 0.5, 0.009 * HEIGHT)
                    to_x[left : left + 2] = center + np.array([-half, half])
                internal += 1
            else:
                from_x, to_x = [a[0, 0], a[-1, 1]], [b[0, 0], b[-1, 1]]
        else:
            from_x, to_x = [a[0, 0], a[-1, 1]], [b[0, 0], b[-1, 1]]
        shift = np.clip(np.subtract(to_x, from_x), -0.16 * HEIGHT, 0.16 * HEIGHT)
        grid[y] = np.interp(axis, from_x, shift)
        used.append(y)
    if len(used) < 0.7 * HEIGHT:
        return np.zeros(len(pixels)), internal
    for y in np.setdiff1d(np.arange(HEIGHT), used):
        grid[y] = grid[min(used, key=lambda i: abs(i - y))]
    grid = gaussian_filter1d(grid, 7, axis=0, mode="nearest")
    grid = gaussian_filter1d(grid, 3, axis=1, mode="nearest")
    return map_coordinates(grid, pixels[:, ::-1].T, order=1, mode="nearest"), internal
