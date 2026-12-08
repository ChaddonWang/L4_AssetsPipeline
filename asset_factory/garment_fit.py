"""Fit a small regularized proportion model to paired Library previews and raw bounds."""
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

from .garment_evidence import CASES

DATA = CASES / "proportion_samples.json"


def foreground(path):
    with Image.open(path) as source:
        return foreground_image(ImageOps.exif_transpose(source))


def foreground_image(image):
    im = image.convert("RGBA")
    im.thumbnail((512, 512))
    px = np.asarray(im, dtype=float)
    rgb, alpha = px[:, :, :3], px[:, :, 3]
    h, w = alpha.shape
    if min(h, w) < 20:
        return None
    edge = max(2, w // 40)
    left = np.median(rgb[:, :edge], axis=1)
    right = np.median(rgb[:, -edge:], axis=1)
    if (alpha < 10).mean() > .15:
        mask = alpha > 100
    else:
        side_difference = np.linalg.norm(left-right, axis=1)
        if np.median(side_difference) > 32:
            return None
        t = np.linspace(0, 1, w)[None, :, None]
        bg = left[:, None]*(1-t) + right[:, None]*t
        # On a plain render backdrop, off-white cloth can be closer than
        # 23 RGB units to the background. Raise the limit for uneven backdrops.
        edge_noise = np.r_[
            np.linalg.norm(rgb[:, :edge] - left[:, None], axis=2).ravel(),
            np.linalg.norm(rgb[:, -edge:] - right[:, None], axis=2).ravel(),
        ]
        threshold = float(np.clip(3 + 2 * np.percentile(edge_noise, 75) + .3 * np.median(side_difference), 7, 23))
        mask = np.linalg.norm(rgb-bg, axis=2) > threshold
    mask = ndimage.binary_closing(mask, iterations=2)
    labels, count = ndimage.label(mask)
    if not count:
        return None
    sizes = np.bincount(labels.ravel())
    main = np.argmax(sizes[1:])+1
    foreground_mask = ndimage.binary_fill_holes(labels == main)
    yy, xx = np.nonzero(foreground_mask)
    height = yy.max()-yy.min()+1
    width = xx.max()-xx.min()+1
    if height < h*.32 or width < w*.12 or len(xx)/(w*h) < .035 or len(xx)/(w*h) > .89:
        return None
    return foreground_mask


def describe(path, *, return_box=False):
    mask = foreground(path)
    if mask is None:
        return None
    yy, xx = np.nonzero(mask)
    height = yy.max() - yy.min() + 1
    width = xx.max() - xx.min() + 1
    if return_box:
        return tuple(map(int,(xx.min(), yy.min(), xx.max()+1, yy.max()+1)))
    rows = []
    for level in (.1,.3,.5,.7,.9):
        x = xx[np.abs((yy-yy.min())/height-level) <= .035]
        if not len(x):
            return None
        rows.append((x.max()-x.min()+1)/height)
    return [float(width/height), *map(float, rows)]


def predict(samples, features, ridge):
    # Predict residual perspective bias in log width and the full log depth.
    x = np.log(np.array([s["features"] for s in samples]))
    target = np.log(np.array([s["ratios"] for s in samples]))
    target[:, 0] -= x[:, 0]
    mean = x.mean(axis=0)
    centered = x - mean
    coef = np.linalg.solve(centered.T@centered + ridge*np.eye(x.shape[1]), centered.T@(target-target.mean(0)))
    result = target.mean(0) + (np.log(features)-mean)@coef
    result[0] += np.log(features[0])
    return np.exp(result)


def estimate(path):
    features = describe(path)
    if features is None:
        return {"status": "背景或轮廓不适合自动测量"}
    data = json.loads(DATA.read_text())
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    # Also exclude pixel-identical resaves with identical measured features.
    records = [s for s in data["samples"] if s["sha256"] != digest and not np.allclose(s["features"], features, atol=.0001)]
    w, d = predict(records, features, data["ridge"])
    if data["policy"]["width"] == "photo":
        w = features[0]
    if data["policy"]["depth"] == "median":
        d = np.median([s["ratios"][1] for s in records])
    return {"status": "比例先验", "front_photo_width_over_height": features[0], "row_widths_over_height": features[1:],
            "estimated_model_width_over_height": round(float(w), 3), "estimated_model_depth_over_height": round(float(d), 3),
            "reference_count": len(records), "validation": data["validation"],
            "interpretation": "图中最大宽高和分段宽度是观测，侧向厚度是跨款统计估计。姿势、侧拍和阴影会带来误差。"}
