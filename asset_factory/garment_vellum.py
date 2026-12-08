"""Houdini worker. Preserve the cloth's point indices through the Vellum solve."""
from pathlib import Path
import sys

import hou
import numpy as np


def stash(parent, geo):
    node = parent.createNode("stash")
    node.parm("stash").set(geo)
    return node


def waist_loop(faces, points):
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    neighbors = {}
    for a, b in edges[counts == 1]:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    unseen = set(neighbors)
    loops = []
    while unseen:
        stack = [unseen.pop()]
        ids = []
        while stack:
            i = stack.pop()
            ids.append(i)
            for j in neighbors[i]:
                if j in unseen:
                    unseen.remove(j)
                    stack.append(j)
        loops.append(ids)
    return max(loops, key=lambda ring: points[ring, 1].mean())


def simulate(folder, body_path, fabric, upper):
    data = np.load(folder / "sewn.npz")
    points, faces = data["points"] * .01, data["faces"]
    obj = hou.node("/obj").createNode("geo")
    collision = obj.createNode("file")
    collision.parm("file").set(body_path)
    body = collision.geometry()
    pinned = [] if upper else waist_loop(faces, points)
    if upper:
        # Support the shoulder seam at the upper intersection of the actual
        # shoulder. A loose neckline must not slide below the upper arm.
        labels = data["names"][data["panel"]]
        for side in ("left", "right"):
            front = faces[labels == side + "_ftorso"]
            back = faces[labels == side + "_btorso"]
            seam = np.intersect1d(front, back)
            if not len(seam):
                continue
            for i in seam[points[seam, 1] > points[seam, 1].max() - .03]:
                x, y, z = points[i]
                pos, normal, uv = hou.Vector3(), hou.Vector3(), hou.Vector3()
                if body.intersect(hou.Vector3(float(x), 1.65, -.025), hou.Vector3(0, -1, 0), pos, normal, uv) >= 0:
                    points[i] = tuple(pos + .004 * normal)
                    pinned.append(i)
        hood_faces = faces[np.char.endswith(labels.astype(str), "_hood")]
        if len(hood_faces):
            hood = np.unique(hood_faces)
            # Keep the raised hood seated on the head. Support a narrow crown
            # patch against the actual collider, leaving the face and neck free.
            for i in hood[points[hood, 1] > points[hood, 1].max() - .016]:
                x, y, z = points[i]
                pos, normal, uv = hou.Vector3(), hou.Vector3(), hou.Vector3()
                if body.intersect(hou.Vector3(float(x), 2.2, float(z)), hou.Vector3(0, -1, 0), pos, normal, uv) >= 0 and pos[1] > 1.55:
                    points[i] = tuple(pos + .007 * normal)
                    pinned.append(i)
    # Support a separate lower garment on the actual waist cross section.
    for i in ([] if upper else pinned):
        x, y, z = points[i]
        direction = hou.Vector3(float(x), 0., float(z)).normalized()
        pos, normal, uv = hou.Vector3(), hou.Vector3(), hou.Vector3()
        if body.intersect(hou.Vector3(0., float(y), 0.), direction, pos, normal, uv) >= 0:
            points[i] = tuple(pos + direction * .003)

    geo = hou.Geometry()
    pts = geo.createPoints(points.tolist())
    geo.createPolygons([tuple(pts[int(i)] for i in reversed(face)) for face in faces])
    if pinned:
        geo.createPointGroup("support").add([pts[i] for i in pinned])
    cloth = obj.createNode("vellumconstraints")
    cloth.setInput(0, stash(obj, geo))
    cloth.setParms({"constrainttype": "cloth", "domass": "calcvarying", "dothickness": "on",
                    "thickness": .0025, "bendstiffness": {"light": .15, "medium": .5, "heavy": 1.5}[fabric],
                    "bendstiffnessexp": -4, "pingroup": "support" if pinned else ""})

    # The placed mesh has already joined matching sewing edges. Recover the flat-pattern
    # rest lengths on both sides of every seam and remove box-placement creases.
    lengths = {}
    flat = data["flat"] * .01
    for a, b in ((0, 1), (1, 2), (2, 0)):
        uv = data["face_uv"]
        rest = np.linalg.norm(flat[uv[:, a]] - flat[uv[:, b]], axis=1)
        for pair, length in zip(faces[:, [a, b]], rest):
            lengths.setdefault(tuple(sorted(pair)), []).append(length)
    constraints = cloth.geometryAtFrame(1, output_index=1).freeze(read_only=False)
    for prim in constraints.prims():
        if prim.stringAttribValue("type") == "distance":
            ids = tuple(sorted(p.number() for p in prim.points()))
            prim.setAttribValue("restlength", float(np.mean(lengths[ids])))
        elif prim.stringAttribValue("type") == "bend":
            prim.setAttribValue("restlength", 0.)
    solver = obj.createNode("vellumsolver")
    solver.setInput(0, cloth)
    solver.setInput(1, stash(obj, constraints))
    solver.setInput(2, collision)
    solver.setParms({"substeps": 4, "niter": 150, "veldamping": .15})
    for frame in range(1, 73):
        hou.setFrame(frame)
        result = solver.geometry()
        if solver.errors():
            raise RuntimeError(" ".join(solver.errors()))
    posed = np.array(result.pointFloatAttribValues("P")).reshape(-1, 3)
    if posed.shape != points.shape or not np.isfinite(posed).all() or np.ptp(posed, axis=0).max() > 3:
        raise ValueError("人台解算输出异常")
    if np.linalg.norm(posed - points, axis=1).max() < .001 or posed[:, 1].max() < points[:, 1].max() - .25:
        raise ValueError(f"服装未在 A-pose 人台上稳定撑起 (顶部 {points[:,1].max():.3f} → {posed[:,1].max():.3f} m, 支撑点 {len(pinned)})")
    np.save(folder / "posed_cm.npy", posed * 100.)


if __name__ == "__main__":
    simulate(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4] == "True")
