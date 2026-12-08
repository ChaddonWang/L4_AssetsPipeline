"""Recover the broad elevation of an upright cuboid in an orthographic product photo."""
import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.spatial import ConvexHull
from scipy.signal import find_peaks
from shapely.geometry import Polygon


def box_elevation(source, output):
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGBA")
    image.thumbnail((1024, 1024))
    rgba = np.asarray(image)
    rgb = rgba[:, :, :3].astype(float)
    if rgba[:, :, 3].min() < 10:
        mask = rgba[:, :, 3] > 128
    else:
        edges = np.concatenate((rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]))
        background = np.median(edges, axis=0)
        if np.percentile(abs(edges - background), 90) > 18:
            return
        mask = np.max(abs(rgb - background), axis=2) > 30
    labels, count = ndimage.label(mask)
    if not count:
        return
    subject = labels == (np.bincount(labels.ravel())[1:].argmax() + 1)
    if not .04 < subject.mean() < .92:
        return
    y, x = np.where(subject & ~ndimage.binary_erosion(subject))
    points = np.column_stack((x, y))
    if min(np.ptp(points, axis=0)) < 48:
        return
    outline = Polygon(points[ConvexHull(points).vertices])
    hexagon = outline.simplify(.012 * max(np.ptp(points, axis=0)))
    if len(hexagon.exterior.coords) != 7 or subject.sum() / outline.area < .95:
        return
    xy = np.asarray(hexagon.exterior.coords)[:-1]
    delta = np.roll(xy, -1, axis=0) - xy
    # Orthographic cuboids project to three pairs of opposite parallel edges.
    if np.any(np.linalg.norm(delta[:3] + delta[3:], axis=1) > .07*np.linalg.norm(delta[:3], axis=1)):
        return
    vertical = np.flatnonzero(abs(delta[:, 0]) < .05 * abs(delta[:, 1]))
    if len(vertical) != 2:
        return
    columns = np.array([xy[[i, (i+1) % 6]] for i in vertical])
    bottom = np.array([col[col[:, 1].argmax()] for col in columns])
    down = np.mean([col[col[:, 1].argmax()] - col[col[:, 1].argmin()] for col in columns], axis=0)
    corner = xy[xy[:, 1].argmax()]
    runs = bottom - corner
    if (runs[:, 1] >= -3).any():
        return
    broad, narrow = np.argsort(np.linalg.norm(runs, axis=1))[::-1]
    axes = np.stack([runs[broad], runs[narrow], down])
    lengths = np.linalg.norm(axes, axis=1)
    x, y = (axes / lengths[:, None]).T
    basis = np.stack((x*x, y*y, x*y))
    if np.linalg.cond(basis) > 50:
        return
    factors = np.linalg.solve(basis, [1., 1., 0.])
    if np.any((factors < .07) | (factors > 1.02)):
        return
    dimensions = lengths / np.sqrt(factors)
    proportions = dimensions / dimensions[0]
    # Rectification is an additional observation. Input photos retain their own bytes.
    left, right = sorted([corner, bottom[broad]], key=lambda p: p[0])
    size = (640, max(64, min(1280, round(640 * proportions[2]))))
    quad = np.stack([left-down, left, right, right-down]).flatten()
    front = image.convert("RGB").transform(size, Image.Transform.QUAD, quad, Image.Resampling.BICUBIC)
    front.save(output)
    luminance = np.asarray(front.convert("L"), dtype=float)
    lines = {}
    for name, values in (("vertical_x", luminance), ("horizontal_y_from_top", luminance.T)):
        # Long edges survive the median across scanlines, including a frame edge.
        signal = np.median(abs(np.diff(values, axis=1)), axis=0)
        peaks, _ = find_peaks(signal, height=max(1.5, signal.max()*.12), distance=max(3, len(signal)//70))
        lines[name] = sorted(round(float(i+1)/len(signal), 3) for i in sorted(peaks, key=lambda i: -signal[i])[:12])
    marks = []
    dark_labels, _ = ndimage.label(luminance < np.percentile(luminance, 50)*.50)
    for bounds in ndimage.find_objects(dark_labels):
        if bounds is None:
            continue
        yb, xb = bounds
        w, h = (xb.stop-xb.start)/size[0], (yb.stop-yb.start)/size[1]
        if max(w,h) > .06 and max(w,h) < .7 and max(w,h) > 3*min(w,h):
            marks.append([round(xb.start/size[0],3), round(yb.start/size[1],3),
                          round(xb.stop/size[0],3), round(yb.stop/size[1],3)])
    return {"assumption": "orthographic upright cuboid; broad visible face treated as front",
            "width_depth_height_per_width": proportions.tolist(),
            "long_edges": lines, "dark_bars_xyxy_from_top": marks[:20],
            "source_thumbnail_pixels": list(image.size), "front_corners_tl_bl_br_tr": quad.reshape(4, 2).tolist()}


def fit_stacked_fronts(recipe, evidence):
    """Fit repeated horizontal hardware only when seams and a symmetric frame agree."""
    case = recipe["casework"]
    fronts = case.get("fronts", [])
    marks = sorted((r for r in evidence["dark_bars_xyxy_from_top"] if r[2]-r[0] > 3*(r[3]-r[1])),
                   key=lambda r: r[1])
    count = len(fronts)
    if not 2 <= count <= 6 or len(marks) != count or any(f.get("pull") != "horizontal" for f in fronts):
        return recipe
    centers = np.array([[(l+r)/2, (t+b)/2] for l,t,r,b in marks])
    if np.ptp(centers[:, 0]) > .035 or np.max(abs(np.diff(centers[:,1])-1/count)) > .06:
        return recipe
    edges = evidence["long_edges"]
    seams = [min(edges["horizontal_y_from_top"], key=lambda p: abs(p-i/count), default=-1) for i in range(1,count)]
    if any(abs(s-i/count) > .035 for i,s in enumerate(seams,1)):
        return recipe
    rails = [p for p in edges["vertical_x"] if .035 < p < .25 and any(abs(q-(1-p)) < .02 for q in edges["vertical_x"])]
    if len(rails) != 1:
        return recipe
    width, _, height = recipe["size_m"]
    border = rails[0]*width
    bounds = [0,*seams,1.]
    adjusted = []
    for i, (top, bottom, front, mark) in enumerate(zip(bounds[:-1],bounds[1:],fronts,marks)):
        x, y = centers[i]
        # Check the upper AND lower rails before adding a recessed center.
        expected = (top+border/height,bottom-border/height)
        if (not top < y < bottom or min(bottom-top, 1) * height < 2.1*border
                or any(not any(abs(p-q) < .025 for p in edges["horizontal_y_from_top"]) for q in expected)):
            return recipe
        thickness = min(case["pull_depth_m"]*.7,(mark[3]-mark[1])*height,
                        2*height*min(y-top, bottom-y)-case["gap_m"]*1.1)
        if thickness < .0001:
            return recipe
        adjusted.append({**front, "id":f"front_row_{i+1}", "rect":[0,1-bottom,1,1-top],
                         "pull_xy":[float(x),float((bottom-y)/(bottom-top))],
                         "pull_length_m":width*(mark[2]-mark[0]), "pull_diameter_m":thickness,
                         "inset_border_m":border,
                         "inset_depth_m":front.get("inset_depth_m") or case["door_m"]*.25})
    return {**recipe, "casework":{**case,"fronts":adjusted}}
