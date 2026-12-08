"""Propose visible construction regions on a frontal, isolated long-sleeved garment."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi


def coat_regions(picture, *, refine=False):
    sample = picture.convert("RGBA")
    sample.thumbnail((640, 640))
    rgba = np.asarray(sample, dtype=float)
    rgb, alpha = rgba[:, :, :3], rgba[:, :, 3]
    h, w = alpha.shape
    if min(w, h) < 48:
        return {}
    if (alpha < 8).mean() > 0.1:
        mask = alpha > 40
    else:
        edge = max(2, w // 90)
        left, right = (np.median(p, axis=1) for p in (rgb[:, :edge], rgb[:, -edge:]))
        if np.median(np.linalg.norm(left - right, axis=1)) > 30:
            return {}
        t = np.linspace(0, 1, w)[None, :, None]
        mask = (
            np.linalg.norm(rgb - (left[:, None] * (1 - t) + right[:, None] * t), axis=2)
            > 12
        )
    labels, count = ndi.label(ndi.binary_closing(mask, iterations=2))
    if not count:
        return {}
    main = ndi.binary_fill_holes(
        labels == np.argmax(np.bincount(labels.ravel())[1:]) + 1
    )
    j, i = np.nonzero(main)
    if len(i) < 0.06 * w * h or len(i) > 0.85 * w * h:
        return {}
    y, x = np.indices(main.shape)
    u = (x - i.min()) / max(1, np.ptp(i))
    v = (y - j.min()) / max(1, np.ptp(j))
    # At sleeve height follow the strongest near-vertical edge in a narrow
    # armhole corridor. Foreground gaps between cuffs and body count as edges.
    grad = ndi.gaussian_filter(
        np.linalg.norm(np.gradient(rgb, axis=1), axis=2)
        + 100 * np.abs(np.gradient(main.astype(float), axis=1)),
        1,
    )
    tracks = []
    for side in (u, 1 - u):
        guess = np.interp(
            v[:, 0], [0, 0.15, 0.32, 0.55, 1], [0.15, 0.17, 0.24, 0.245, 0.19]
        )
        weight = grad * np.exp(-0.5 * ((side - guess[:, None]) / 0.024) ** 2)
        eligible = np.abs(side - guess[:, None]) < 0.045
        index = np.argmax(np.where(eligible, weight, -1), axis=1)
        found = side[np.arange(h), index]
        best = np.where(weight[np.arange(h), index] > 2, found, guess)
        track = ndi.gaussian_filter1d(ndi.median_filter(best, size=9), 2)
        if refine:
            # Pocket welts run close to the sleeve in a front photograph. Keep
            # a long contrasting welt on the body side of the sleeve boundary.
            lower = main & (v > 0.56) & (v < 0.91) & (abs(side - 0.23) < 0.10)
            colors = lower & ((rgb.max(2) - rgb.min(2)) > 38)
            labels, _ = ndi.label(ndi.binary_closing(colors, iterations=2))
            for component, bounds in enumerate(ndi.find_objects(labels), 1):
                if bounds is None:
                    continue
                rows, cols = bounds
                if rows.stop - rows.start < 0.11 * np.ptp(
                    j
                ) or rows.stop - rows.start < 2 * (cols.stop - cols.start):
                    continue
                for row in range(rows.start, rows.stop):
                    welt = side[row, labels[row] == component]
                    if len(welt):
                        track[row] = min(track[row], welt.min() - 0.012)
            # Piecewise row maxima are noisy on creased cloth. Keep the
            # armhole-to-side trajectory continuous across the seams and zip.
            track = ndi.gaussian_filter1d(track, max(3, 0.028 * np.ptp(j)))
        tracks.append(track)
    left = main & (u < tracks[0][:, None])
    right = main & (1 - u < tracks[1][:, None])
    # A contrasting collar often yields its actual lower edge and zipper.
    upper = main & (v < 0.12)
    if not upper.any():
        return {}
    chroma = rgb.max(2) - rgb.min(2)
    if np.median(chroma[upper]) > 35:
        hue = rgb - rgb.mean(2)[:, :, None]
        target = np.median(hue[upper], axis=0)
        similar = (
            main
            & (v < 0.30)
            & (
                np.linalg.norm(hue - target, axis=2)
                < max(30, np.linalg.norm(target) * 0.62)
            )
        )
        collar = np.zeros_like(main)
        for row in np.unique(np.where(similar)[0]):
            cols = np.flatnonzero(similar[row] & (abs(u[row] - 0.5) < 0.26))
            if len(cols) >= 3:
                collar[row, cols.min() : cols.max() + 1] = True
        collar = ndi.binary_closing(collar, iterations=2) & main
    else:
        collar = main & (abs(u - 0.5) < 0.17) & (v < 0.15 - 0.35 * abs(u - 0.5))
    masks = {
        "body": main & ~(left | right | collar),
        "sleeve_left": left & ~collar,
        "sleeve_right": right & ~collar,
        "collar": collar,
    }
    if any(m.sum() < 0.004 * w * h for m in masks.values()):
        return {}
    for key, m in masks.items():
        labels, _ = ndi.label(m)
        region = labels == 1 + np.argmax(np.bincount(labels.ravel())[1:])
        if refine and key != "collar":
            region = (
                ndi.gaussian_filter(region.astype(float), max(1.5, 0.004 * np.ptp(j)))
                > 0.50
            )
        masks[key] = region
    return {
        key: Image.fromarray(m)
        .resize(picture.size, Image.Resampling.NEAREST)
        .convert("L")
        for key, m in masks.items()
    }


def proposals(picture, masks):
    result = picture.convert("RGB")
    for label, mask in masks.items():
        region = np.asarray(mask) > 0
        border = region ^ ndi.binary_erosion(
            region, iterations=max(1, min(mask.size) // 370)
        )
        result.paste((220, 50, 95), mask=Image.fromarray(border))
        y, x = np.nonzero(region)
        draw = ImageDraw.Draw(result)
        draw.text(
            (np.median(x), np.median(y)),
            label,
            anchor="mm",
            fill="white",
            stroke_width=2,
            stroke_fill="black",
        )
    return result
