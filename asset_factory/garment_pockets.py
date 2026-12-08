"""Fit pockets and closures to the sewn garment, retaining their own UV islands."""
import numpy as np
import trimesh


def add_pockets(plan, points, faces, uv, corners, labels, panels):
    pockets = plan.get("pockets", [])
    attachments = []
    if not pockets:
        return points, faces, uv, corners, labels, panels, attachments
    # Reserve a separate atlas strip with the same texel scale for both pockets.
    uv = uv * .8
    for k, pocket in enumerate(pockets):
        side = pocket["side"]
        location = pocket.get("location", "chest")
        outer = location == "thigh_side"
        if outer:
            suffix = "_l" if side == "wearer_left" else "_r"
            owners = [name for name in labels if name.startswith("pant_") and name.endswith(suffix)]
            normal_axis = np.array([1. if side == "wearer_left" else -1., 0., 0.])
        else:
            owners = [("left" if side == "wearer_left" else "right") + "_ftorso"]
            normal_axis = np.array([0., 0., 1.])
        source_ids = np.flatnonzero(np.isin(panels, [labels.index(name) for name in owners]))
        if not len(source_ids):
            raise ValueError(f"{location} 找不到裁片 {side}")
        surface = trimesh.Trimesh(points, faces[source_ids], process=False)
        vertical = np.array([0., 1., 0.])
        basis = np.stack((np.cross(vertical, normal_axis), vertical, normal_axis))
        owner_pts = points[np.unique(surface.faces)] @ basis.T
        lo, hi = owner_pts.min(0), owner_pts.max(0)
        width, height, tip = (float(pocket[key]) for key in ("width_cm", "height_cm", "tip_cm"))
        # Coordinates in cm in the local cut pattern (top edge is deliberately free).
        nx, ny = max(5, round(width)), max(5, round(height))
        u, v = (a.ravel() for a in np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny)))
        cut = np.column_stack(((u-.5)*width, -v*(height-tip + tip*(1-abs(2*u-1)))))
        xmid = (lo[0]+hi[0])*.50
        span = hi[1] - lo[1]
        # Measure top placement on the owner panel while retaining hem clearance.
        default_top = min(27./span, .43) if outer else .30
        depth = min(pocket.get("top_fraction", default_top)*span, span-height-1.)
        ytop = hi[1] - depth
        origins = np.column_stack((xmid+cut[:, 0], ytop+cut[:, 1], np.full_like(u, hi[2]+2)))
        origins = origins @ basis
        dirs = np.tile(-normal_axis, (len(u), 1))
        if outer:
            # Wrap a cargo pocket around the local leg section. A planar ray
            # grid loses the front and back ends of wide side pockets.
            leg = points[np.unique(surface.faces)]
            for row in range(ny):
                ids = slice(row*nx, (row+1)*nx)
                level = np.mean(origins[ids, 1])
                ring = leg[np.abs(leg[:, 1]-level) < 1.5]
                if len(ring) < 4:
                    raise ValueError("裤腿在袋片高度处缺少截面")
                center = (ring.min(0)+ring.max(0))/2
                radius = np.ptp(ring, axis=0)[[0,2]].mean()/2
                angle = cut[ids, 0] / max(radius, 1.)
                outward = np.outer(np.cos(angle), normal_axis) + np.outer(np.sin(angle), basis[0])
                coords = center + outward*(hi[2]-lo[2]+2)
                coords[:, 1] = origins[ids, 1]
                origins[ids], dirs[ids] = coords, -outward
        # A chest pocket has to fit the worn panel at pocket height.
        # Its whole-panel bounding box also includes the shoulder and armhole.
        # Keep cut dimensions and height, shifting laterally only as needed.
        shifts = [0.] if outer else [n * width for n in (0., -.05, .05, -.10, .10, -.15, .15, -.20, .20)]
        for lateral_shift in shifts:
            sample_origins = origins + lateral_shift * basis[0]
            locations, rays, hits = surface.ray.intersects_location(sample_origins, dirs, multiple_hits=True)
            order = np.lexsort((np.linalg.norm(locations-sample_origins[rays], axis=1), rays))
            _, first = np.unique(rays[order], return_index=True)
            pick = order[first]
            if len(pick) == len(u):
                break
        else:
            raise ValueError(f"{side} 贴袋跨出版片，请收窄袋宽或调整位置")
        host = hits[pick]
        loc = locations[pick]
        weights = trimesh.triangles.points_to_barycentric(surface.triangles[host], loc)
        normals = (surface.vertex_normals[surface.faces[host]] * weights[:, :, None]).sum(1)
        normals /= np.linalg.norm(normals, axis=1)[:, None]
        puff = .12 + (.95 if outer else .35)*np.sin(np.pi*u)*(1-v)
        verts = loc + puff[:, None]*normals
        ids = np.arange(len(u)).reshape(ny, nx)
        a, b, c, d = (q.ravel() for q in (ids[:-1, :-1], ids[:-1, 1:], ids[1:, :-1], ids[1:, 1:]))
        local_faces = np.vstack((np.stack((a, c, b), axis=1), np.stack((b, c, d), axis=1)))
        label = location + "_pocket_" + side
        seam = np.r_[ids[:, 0], ids[-1, 1:], ids[-2::-1, -1]]
        attachments.append({"panel": label, "owners": owners, "cut_outline_cm": cut[[0, nx-1, -1, -nx + nx//2, -nx]].tolist(),
                            "sewn_vertex": (len(points)+seam).tolist(), "host_triangle": source_ids[host[seam]].tolist(),
                            "host_barycentric": weights[seam].tolist(), "open_edge": "top", "lateral_shift_cm": lateral_shift})
        faces = np.vstack((faces, local_faces + len(points)))
        corners = np.vstack((corners, local_faces + len(uv)))
        points = np.vstack((points, verts))
        uv = np.vstack((uv, (cut-cut.min(0))*.0055 + [.015 + .5*k, .81]))
        panels = np.r_[panels, np.full(len(local_faces), len(labels))]
        labels.append(label)
        flap = pocket.get("flap_cm", 0)
        if flap:
            rows = min(ny-1, max(2, round(flap / height * (ny-1))+1))
            size = rows*nx
            face_ids = local_faces[(local_faces < size).all(axis=1)]
            # Turn the cover down over the bag. Only the top is attached.
            cover = verts[:size] + normals[:size]*(.16+.13*v[:size,None])
            first = ids[0]
            flap_name = label + "_flap"
            attachments.append({"panel": flap_name, "owners": owners, "sewn_vertex": (len(points)+first).tolist(),
                                "host_triangle": source_ids[host[first]].tolist(), "host_barycentric": weights[first].tolist(),
                                "cut_outline_cm": cut[[0,nx-1,size-1,size-nx]].tolist(), "open_edge": "bottom_and_sides"})
            faces = np.vstack((faces, face_ids+len(points)))
            corners = np.vstack((corners, face_ids+len(uv)))
            points = np.vstack((points, cover))
            cover_uv = cut[:size] - cut[:size].min(0)
            uv = np.vstack((uv, cover_uv*.0055 + [.21+.5*k, .81]))
            panels = np.r_[panels, np.full(len(face_ids), len(labels))]
            labels.append(flap_name)
    return points, faces, uv, corners, labels, panels, attachments


def add_placket(plan, data, points, faces, uv, corners, labels, panels):
    """Tailor an outer facing to the actual left and right lips of the slit."""
    if "lip_left_ftorso" not in data or "lip_right_ftorso" not in data:
        return points, faces, uv, corners, labels, panels
    lip = points[data["lip_left_ftorso"]]
    length = np.linalg.norm(np.diff(lip, axis=0), axis=1).sum()
    n = max(6, round(length*2)) if plan.get("front_open") else max(6, round(plan["placket_cm"]*2))
    t = np.linspace(0, 1, n)
    lips = []
    for key in ("lip_right_ftorso", "lip_left_ftorso"):
        edge = points[data[key]]
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge, axis=0), axis=1))]
        lips.append(np.column_stack([np.interp(t*arc[-1], arc, col) for col in edge.T]))
    center = (lips[0]+lips[1])/2
    across = np.array([1., 0, 0])
    half = np.maximum(1.35, abs(lips[1][:, 0]-lips[0][:, 0])/2+.55)
    center[:, 2] = np.maximum(lips[0][:, 2], lips[1][:, 2]) + .25
    if plan.get("front_open"):
        # The facing belongs to one front edge. It cannot span the open skin
        # of the collar break, even when the first button sits far below it.
        weight = np.clip((.18-t)/.05, 0, 1)
        weight *= weight*(3-2*weight)
        edge_center = np.clip(center[:, 0], lips[1][:, 0]-1.35, lips[1][:, 0]+1.35)
        center[:, 0] += weight*(edge_center-center[:, 0])
        half += weight*(1.35-half)
    transverse = np.outer(half, across)
    verts = np.stack((center-transverse, center, center+transverse), axis=1)
    verts[:, 1, 2] += .10
    verts = verts.reshape(-1, 3)
    # Drape the overlap onto the frontmost bodice beneath each sample.
    host_ids = np.isin(panels, [labels.index("left_ftorso"), labels.index("right_ftorso")])
    host = trimesh.Trimesh(points, faces[host_ids], process=False)
    origins = verts.copy()
    origins[:, 2] = points[:, 2].max()+2
    pos, rays, _ = host.ray.intersects_location(origins, np.tile([0.,0.,-1.], (len(verts),1)))
    np.maximum.at(verts[:, 2], rays, pos[:, 2]+.12)
    row = np.arange(3*(n-1))
    a = row[row % 3 != 2]
    local = np.vstack((np.stack((a, a+3, a+1), axis=1), np.stack((a+1, a+3, a+4), axis=1)))
    faces = np.vstack((faces, local+len(points)))
    corners = np.vstack((corners, local+len(uv)))
    panels = np.r_[panels, np.full(len(local), len(labels))]
    labels.append("placket")
    points = np.vstack((points, verts))
    uv = np.vstack((uv, np.column_stack((np.tile([.41,.42,.43], n), .81+.17*np.repeat(1-t,3)))))
    strip = trimesh.Trimesh(verts, local, process=False)
    for i, at in enumerate(np.linspace(.18, .88, plan.get("buttons", 0))):
        mid = verts[1::3]
        base = np.array([np.interp(at,t,col) for col in mid.T])
        dome = trimesh.creation.icosphere(subdivisions=2)
        row_id = int(round(at * (n-1)))
        row_id = min(n-2, max(1, row_id))
        right = verts[3*row_id+2] - verts[3*row_id]
        right /= np.linalg.norm(right)
        up = mid[row_id-1] - mid[row_id+1]
        normal = np.cross(right, up)
        normal /= np.linalg.norm(normal)
        up = np.cross(normal, right)
        button = (dome.vertices * [.46, .46, .12]) @ np.stack((right, up, normal)) + base + normal*.14
        # Measure the underside against the sloping facing before attaching it.
        rays_from = button.copy()
        rays_from[:, 2] = verts[:, 2].max()+2
        contact, ids, _ = strip.ray.intersects_location(rays_from, np.tile([0., 0., -1.], (len(button), 1)))
        if len(ids):
            button[:, 2] += max(0., np.max(contact[:, 2] - button[ids, 2]) + .018)
        faces = np.vstack((faces, dome.faces+len(points)))
        # Spherical button UVs split at the back meridian and the poles.
        tex = dome.vertices[dome.faces]
        u = np.arctan2(tex[:, :, 2],tex[:, :, 0])/(2*np.pi)+.5
        u = np.where((np.ptp(u,axis=1)>.5)[:,None] & (u<.5), u+1, u)
        v = np.arccos(np.clip(tex[:, :, 1],-1,1))/np.pi
        atlas = np.stack((.51+.045*i+.022*u, .985+.012*v),axis=-1)
        corners = np.vstack((corners, np.arange(len(uv), len(uv)+atlas.size//2).reshape(-1,3)))
        uv = np.vstack((uv, atlas.reshape(-1,2)))
        points = np.vstack((points,button))
        panels = np.r_[panels, np.full(len(dome.faces),len(labels))]
        labels.append(f"button_{i+1}")
    return points, faces, uv, corners, labels, panels


def add_v_binding(points, faces, uv, corners, labels, panels):
    """Fit a narrow, mitered knit facing to the front around the inset placket."""
    names = np.asarray(labels)[panels]
    front = np.isin(names, ["left_ftorso", "right_ftorso"])
    stand = np.isin(names, ["left_collar_front", "right_collar_front"])
    placket = points[np.unique(faces[names == "placket"])]
    if not front.any() or not stand.any() or not len(placket):
        return points, faces, uv, corners, labels, panels
    neck = points[np.intersect1d(faces[stand], faces[front])]
    if not len(neck):
        return points, faces, uv, corners, labels, panels
    tip = placket[np.argmin(placket[:, 1])].copy()
    tip[0] = placket[:, 0].mean()
    tip[1] -= 0.85
    half_width = np.ptp(neck[:, 0]) * 0.53
    height = neck[:, 1].max() - tip[1] - 0.65
    if min(half_width, height) < 2:
        return points, faces, uv, corners, labels, panels
    t = np.linspace(-1, 1, 81)
    across = np.linspace(-0.5, 0.5, 7)
    x = tip[0] + half_width * t
    y = tip[1] + height * (0.55 * abs(t) + 0.45 * t * t)
    # At center the two sides share one miter. Vertical offsets preserve a
    # consistent apparent band width as the side angle steepens.
    slope = height / half_width * (0.55 + 0.9 * abs(t))
    band = np.zeros((len(t), len(across), 3))
    band[:, :, 0] = x[:, None]
    band[:, :, 1] = y[:, None] + np.sqrt(1 + slope[:, None] ** 2) * across
    verts = band.reshape(-1, 3)
    verts[:, 2] = points[:, 2].max() + 2
    host = trimesh.Trimesh(points, faces[front], process=False)
    hit, rays, _ = host.ray.intersects_location(
        verts, np.tile([0.0, 0.0, -1.0], (len(verts), 1))
    )
    z = np.full(len(verts), -np.inf)
    np.maximum.at(z, rays, hit[:, 2])
    valid = np.isfinite(z.reshape(len(t), -1)).all(1)
    # Stop either end at the real front surface if the visual opening is wider.
    mid = len(t) // 2
    if not valid[mid]:
        return points, faces, uv, corners, labels, panels
    lo = hi = mid
    while lo > 0 and valid[lo - 1]:
        lo -= 1
    while hi + 1 < len(t) and valid[hi + 1]:
        hi += 1
    if min(mid - lo, hi - mid) < len(t) // 4:
        return points, faces, uv, corners, labels, panels
    band[:, :, 2] = z.reshape(len(t), -1) + 0.10 + 0.20 * (1 - 4 * across**2)
    verts = band[lo : hi + 1].reshape(-1, 3)
    cols = len(across)
    a = np.arange((hi - lo) * cols)
    a = a[a % cols != cols - 1]
    tris = np.vstack(
        (
            np.column_stack((a, a + cols, a + 1)),
            np.column_stack((a + 1, a + cols, a + cols + 1)),
        )
    )
    tex = np.column_stack(
        (
            0.82 + 0.16 * np.repeat((t[lo : hi + 1] + 1) / 2, cols),
            0.81 + 0.013 * np.tile(across + 0.5, hi - lo + 1),
        )
    )
    groups = np.r_[panels, np.full(len(tris), len(labels))]
    return (
        np.vstack((points, verts)),
        np.vstack((faces, tris + len(points))),
        np.vstack((uv, tex)),
        np.vstack((corners, tris + len(uv))),
        [*labels, "v_neck_binding"],
        groups,
    )
