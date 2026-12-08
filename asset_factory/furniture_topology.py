"""Shape-preserving hard-surface quad construction and seam-aware xatlas packing."""
import json

import numpy as np
import trimesh
from PIL import Image, ImageDraw

from .cloth_mesh import Mesh, Face, write_mesh
from .cloth_ops import inspect_uv
from .furniture_art import bundle, copy_bundle, save_json, working_root
from .furniture_geometry import build, geometry_report, inspect_assembly, triangle_mesh
from .furniture_views import views


TRI = np.array([0, 1, 2, 0, 2, 3])


def triangulate(points, quads):
    return trimesh.Trimesh(points, quads[:, TRI].reshape(-1, 3), process=False)


def quadrangulate(mesh):
    """Join convex coplanar triangle pairs, then split mixed patches conformingly."""
    faces = mesh.faces
    paired, polygons = set(), []
    candidates = []
    for (a, b), edge, angle in zip(mesh.face_adjacency, mesh.face_adjacency_edges, mesh.face_adjacency_angles):
        if angle > 1e-6:
            continue
        tri = list(faces[a])
        tip = next(i for i in tri if i not in edge)
        start = tri.index(tip)
        other = next(i for i in faces[b] if i not in edge)
        poly = [tip, tri[(start+1) % 3], other, tri[(start+2) % 3]]
        points = mesh.vertices[poly]
        sides = np.roll(points, -1, axis=0) - points
        cross = np.cross(sides, np.roll(sides, -1, axis=0)) @ mesh.face_normals[a]
        if cross.min() <= 1e-15:
            continue
        unit = sides / np.linalg.norm(sides, axis=1)[:, None]
        candidates.append((np.abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1)).max(), a, b, poly))
    for _, a, b, poly in sorted(candidates):
        if a not in paired and b not in paired:
            paired.update((a, b))
            polygons.append(poly)
    if len(paired) == len(faces):
        return np.asarray(mesh.vertices), np.asarray(polygons)
    polygons.extend(f for i, f in enumerate(faces) if i not in paired)
    vertices = list(mesh.vertices)
    quads, mids = [], {}
    for poly in polygons:
        center = len(vertices)
        vertices.append(mesh.vertices[poly].mean(axis=0))
        ring = []
        for i, a in enumerate(poly):
            b = poly[(i+1) % len(poly)]
            key = tuple(sorted((a, b)))
            if key not in mids:
                mids[key] = len(vertices)
                vertices.append((mesh.vertices[a] + mesh.vertices[b]) / 2)
            ring.append(mids[key])
        quads.extend([a, ring[i], center, ring[i-1]] for i, a in enumerate(poly))
    return np.asarray(vertices), np.asarray(quads)


def quad_proportions(points, faces):
    vectors = np.roll(points[faces],-1,axis=1)-points[faces]
    lengths = np.linalg.norm(vectors,axis=2)
    ratios = lengths.max(axis=1)/np.maximum(lengths.min(axis=1),1e-15)
    return lengths, {"p95_edge_ratio":float(np.percentile(ratios,95)),
                     "median_edge_ratio":float(np.median(ratios)),
                     "over_8_to_1_fraction":float((ratios>8).mean())}


def refine_quad_strips(points, faces):
    """Subdivide long edge loops consistently on both sides of each shared edge."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    lengths, before = quad_proportions(points,faces)
    edges = np.stack((faces,np.roll(faces,-1,axis=1)),axis=2)
    unique, inverse = np.unique(np.sort(edges,axis=2).reshape(-1,2),axis=0,return_inverse=True)
    ids = inverse.reshape(-1,4)
    rows, cols = ids[:,:2].ravel(),ids[:,2:].ravel()
    groups, labels = connected_components(coo_matrix((np.ones(len(rows)),(rows,cols)),
                                               shape=(len(unique),len(unique))),directed=False)
    opposite = (lengths[:,:2]+lengths[:,2:])/2
    wanted = np.ceil(opposite/np.maximum(3*opposite[:,::-1],1e-15)).clip(1,4).astype(int)
    cuts = np.ones(groups,dtype=int)
    np.maximum.at(cuts,labels[ids[:,:2]].ravel(),wanted.ravel())
    segments = cuts[labels]
    extra, polygons, rings = list(points), [], []
    for (a,b),n in zip(unique,segments):
        ring=[a]
        for i in range(1,n):
            ring.append(len(extra))
            extra.append(points[a]+(points[b]-points[a])*i/n)
        rings.append(ring+[b])
    for face, indices in zip(faces,ids):
        sides=[rings[e] if rings[e][0]==a else rings[e][::-1] for a,e in zip(face,indices)]
        u,v=len(sides[0])-1,len(sides[1])-1
        grid=np.empty((v+1,u+1),dtype=int)
        grid[0],grid[:,-1],grid[-1,::-1],grid[::-1,0]=sides
        for j in range(1,v):
            left,right=(np.asarray(extra[i]) for i in (grid[j,0],grid[j,-1]))
            for i in range(1,u):
                grid[j,i]=len(extra)
                extra.append(left+(right-left)*i/u)
        polygons.extend(np.stack((grid[:-1,:-1],grid[:-1,1:],grid[1:,1:],grid[1:,:-1]),axis=2).reshape(-1,4))
    new_points,new_faces=np.asarray(extra),np.asarray(polygons)
    _,after=quad_proportions(new_points,new_faces)
    if after["p95_edge_ratio"] < before["p95_edge_ratio"] and after["over_8_to_1_fraction"] <= before["over_8_to_1_fraction"]:
        facts=geometry_report(triangulate(new_points,new_faces))
        if facts["watertight"] and facts["outward"] and not facts["degenerate"] and not facts["self_intersecting_faces"]:
            return new_points,new_faces,{"before":before,"final":after}
    return points,faces,{"before":before,"final":before}


def extruded_hardware(mesh, max_lanes=12):
    """Build axial quad loops from the actual bored end cap of a constant-X extrusion."""
    v=np.asarray(mesh.vertices)
    x0,x1=mesh.bounds[:,0]
    tol=max((x1-x0)*1e-8,1e-10)
    if np.any(np.minimum(v[:,0]-x0,x1-v[:,0])>tol):
        return None
    cap_ids=np.flatnonzero(np.all(v[mesh.faces,0]<x0+tol,axis=1))
    if not len(cap_ids):
        return None
    cap=mesh.submesh([cap_ids],append=True,repair=False)
    p,q=quadrangulate(cap)
    p[:,0]=x0
    width=x1-x0
    eq=np.stack([q,np.roll(q,-1,axis=1)],axis=2).reshape(-1,2)
    _,ids,counts=np.unique(np.sort(eq,axis=1),axis=0,return_index=True,return_counts=True)
    # The side must wind opposite the near cap along each common boundary.
    perimeter=eq[ids[counts==1]][:,::-1]
    boundary,inv=np.unique(perimeter,return_inverse=True)
    perimeter=inv.reshape(-1,2)
    typical=np.percentile(np.linalg.norm(p[boundary[perimeter[:,0]]]-p[boundary[perimeter[:,1]]],axis=1),70)
    lanes=int(np.clip(np.ceil(width/max(typical*2,tol)),1,max_lanes))
    vertices=[p,p+np.array([width,0,0])]
    quads=[q,q[:,::-1]+len(p)]
    start=boundary
    offset=2*len(p)
    for row in range(1,lanes+1):
        if row==lanes:
            end=boundary+len(p)
        else:
            vertices.append(p[boundary]+np.array([width*row/lanes,0,0]))
            end=np.arange(len(boundary))+offset
            offset+=len(boundary)
        a,b=perimeter.T
        quads.append(np.stack((start[a],start[b],end[b],end[a]),axis=1))
        start=end
    return np.vstack(vertices),np.vstack(quads)


def resolve_quad_foldovers(points,quads,origin):
    """Move only flagged face corners along their incident surface or crease; audit USD precision."""
    from .cloth_ops import intersections
    v=(points-origin).astype("float32").astype(float)+origin
    start=v.copy()
    limit=np.ptp(v,axis=0).max()*.0002
    for _ in range(6):
        mesh=triangulate(v,quads)
        bad=intersections(v,mesh.faces,np.arange(len(mesh.faces)))
        if not bad:
            return v
        old=v.copy()
        for i in np.unique(mesh.faces[bad]):
            attached=mesh.vertex_faces[i]
            normals=mesh.face_normals[attached[attached>=0]]
            _,values,axes=np.linalg.svd(normals,full_matrices=True)
            tangent=axes[np.count_nonzero(values>values.max()*.07):]
            delta=old[mesh.vertex_neighbors[i]].mean(axis=0)-old[i]
            dest=old[i]+.30*(tangent.T@(tangent@delta))-start[i]
            v[i]=start[i]+dest*min(1.,limit/max(np.linalg.norm(dest),1e-15))
        v=(v-origin).astype("float32").astype(float)+origin
    return v


def retopo(inputs, folder):
    if not inputs["report"]["passed"]:
        raise ValueError("需要通过白模评审")
    root = working_root(folder, "working")
    study = root / "Development"
    copy_bundle(inputs["asset_files"], study)
    design = json.loads((study / "design.json").read_text(encoding="utf8"))
    if not json.loads((study / "structure_report.json").read_text(encoding="utf8"))["passed"]:
        raise ValueError("白模实测未通过")
    save_json(study / "art_review.json", inputs["report"])
    parts = build(design, detailed=True, raw_dir=study/"RawParts")
    topo = root / "Topology"
    topo.mkdir(parents=True, exist_ok=True)
    meshes, counts, proportions = {}, {}, {}
    offset = 1
    obj = topo / "assembly.obj"
    origins = {p["id"]:np.asarray(p["origin_m"]) for p in design["parts"]}
    source_trial = (study/"raw_partition_report.json").is_file()
    with obj.open("w", encoding="utf8") as stream:
        for key, solid in parts.items():
            source_mesh = triangle_mesh(solid,precision64=source_trial)
            hardware = design.get("mechanism",{}).get("hinges",[])
            swept = extruded_hardware(source_mesh) if any(key in (h["pin"], h["moving"], *h["fixed"]) for h in hardware) else None
            if swept is not None:
                origin=origins[key]
                for cap in (12,6,2):
                    if cap!=12:
                        swept=extruded_hardware(source_mesh,cap)
                    v,f=swept
                    native=(v-origin).astype("float32").astype(float)+origin
                    checks = [geometry_report(triangulate(p,f)) for p in (v,native)]
                    if all(not c["degenerate"] and not c["self_intersecting_faces"] for c in checks):
                        break
                else:
                    swept=None
            points, quads = swept if swept is not None else quadrangulate(source_mesh)
            if swept is not None:
                proportions[key]={"method":"axial_loops","final":quad_proportions(points,quads)[1]}
            elif source_trial:
                points = (points-origins[key]).astype("float32").astype(float)+origins[key]
                points=resolve_quad_foldovers(points,quads,origins[key])
                base_points,base_quads=points,quads
                points,quads,proportions[key] = refine_quad_strips(points,quads)
                native = (points-origins[key]).astype("float32").astype(float)+origins[key]
                facts = geometry_report(triangulate(native,quads))
                if facts["degenerate"] or facts["self_intersecting_faces"]:
                    points,quads = base_points,base_quads
                    proportions[key]["final"]=proportions[key]["before"]
                else:
                    points=native
            np.savez_compressed(topo / (key + ".npz"), points=points, quads=quads)
            stream.write(f"o {key}\n")
            np.savetxt(stream, points, fmt="v %.12g %.12g %.12g")
            np.savetxt(stream, quads + offset, fmt="f %d %d %d %d")
            offset += len(points)
            meshes[key] = triangulate(points, quads)
            counts[key] = len(quads)
    report = inspect_assembly(design, parts, meshes)
    if not report["passed"]:
        raise ValueError(f"四边面重拓扑验收失败 {report['stage_errors']}")
    report["quad_faces"] = counts
    if proportions:
        report["quad_proportions"] = proportions
    save_json(topo / "report.json", report)
    views(topo / "quad_views.png", meshes, design, clay=True)
    return {"asset_files": bundle(root, "Topology/assembly.obj"), "model": {"path": str(obj)}, "report": report}


def pack(points, quads, size):
    import xatlas

    # Use a scale-independent working frame so millimetric bevels survive atlas tolerances.
    vertices = (points - points.min(axis=0)) * (1000 / np.ptp(points, axis=0).max())
    triangles = np.ascontiguousarray(quads[:, TRI].reshape(-1, 3), dtype="uint32")
    atlas = xatlas.Atlas()
    atlas.add_mesh(np.ascontiguousarray(vertices, dtype="float32"), triangles)
    opts = xatlas.PackOptions()
    opts.resolution, opts.padding, opts.bilinear = size, 4, True
    charts = xatlas.ChartOptions()
    charts.fix_winding = True
    atlas.generate(charts, opts)
    remap, ix, uv = atlas[0]
    if atlas.atlas_count != 1 or not np.array_equal(remap[ix], triangles):
        raise ValueError("UV 打包改变了面角对应关系或超出单张图集")
    corners = uv[ix].reshape(-1, 6, 2)
    result = corners[:, [0, 1, 2, 5]].copy()
    split = np.any(corners[:, [0, 2]] != corners[:, [3, 4]], axis=(1, 2))
    if split.any():
        separate_quad_charts(points, quads, result, np.flatnonzero(split))
    return result


def separate_quad_charts(points, quads, uv, ids):
    """Move damaged charts to a reserved strip, preserving the other xatlas seams."""
    cols = max(4, int(np.ceil(np.sqrt(len(quads)))))
    rows = int(np.ceil(len(ids) / cols))
    cell = 1 / (cols + rows)
    uv *= cols * cell
    for i, face_id in enumerate(ids):
        polygon = points[quads[face_id]]
        u = polygon[1] - polygon[0]
        u /= np.linalg.norm(u)
        normal = np.cross(u, polygon[2] - polygon[0])
        v = np.cross(normal / np.linalg.norm(normal), u)
        local = (polygon - polygon[0]) @ np.stack([u, v], axis=1)
        span = np.ptp(local, axis=0)
        origin = [(i % cols + .5) * cell, (cols + i // cols + .5) * cell]
        uv[face_id] = (local - local.min(axis=0) - span/2) * (.90*cell/span.max()) + origin



def unwrap(inputs, folder, resolution):
    root = working_root(folder, "working")
    copy_bundle(inputs["asset_files"], root)
    design = json.loads((root / "Development/design.json").read_text(encoding="utf8"))
    layout = root / "UV"
    layout.mkdir(exist_ok=True)
    parts = design["parts"]
    sheet = Image.new("RGB", (768, 180*((len(parts)+3)//4)), "#20252b")
    draw = ImageDraw.Draw(sheet)
    report = {}
    vertices, corners, faces = [], [], []
    point_offset, uv_offset = 0, 0
    for n, part in enumerate(parts):
        key = part["id"]
        with np.load(root / "Topology" / (key+".npz")) as data:
            points, quads = data["points"], data["quads"]
        uv = pack(points, quads, resolution)
        ids = np.arange(quads.size).reshape(-1, 4)
        poly = Mesh(points, [Face(tuple(q), tuple(i), (None,)*4) for q, i in zip(quads, ids)], uv.reshape(-1, 2), [])
        check = inspect_uv(poly, {"area_tolerance": 1e-14})
        if not check["passed"]:
            initial = uv.copy()
            repaired = set()
            for _ in range(4):
                damaged = set(check["degenerate_uv_faces"] + check["invalid_uv_faces"]
                              + [i for pair in check["overlapping_faces"] for i in pair])
                if not damaged - repaired:
                    break
                repaired.update(damaged)
                uv[:] = initial
                separate_quad_charts(points, quads, uv, sorted(repaired))
                poly.uv = uv.reshape(-1, 2)
                check = inspect_uv(poly, {"area_tolerance": 1e-14})
        vertices.append(points)
        corners.append(poly.uv)
        faces.extend(Face(tuple(q+point_offset), tuple(i+uv_offset), (None,)*4, (key, part["owner"], part["material"], "off"))
                     for q, i in zip(quads, ids))
        point_offset += len(points)
        uv_offset += quads.size
        if not check["passed"]:
            raise ValueError(f"{key} · UV 验收失败 { {k:len(v) for k,v in check.items() if isinstance(v,list) and v} }")
        tri = uv[:, TRI].reshape(-1, 3, 2).astype(float)
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        coverage = float(np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]).sum()/2)
        density = resolution * np.sqrt(coverage / triangulate(points, quads).area)
        report[key] = {"islands": check["island_count"], "quads": len(quads), "resolution": resolution,
                       "uv_coverage": coverage, "texels_per_meter": float(density),
                       "overlapping_faces": 0, "outside_unit_tile_faces": 0, "degenerate_uv_faces": 0}
        np.savez_compressed(layout / (key+".npz"), uv=uv)
        shift = [192*(n%4)+12, 180*(n//4)+8]
        for quad in uv:
            coords = (quad * [154, -154] + [0, 154] + shift).ravel().tolist()
            draw.polygon(coords, fill="#374d5f", outline="#97c5c9")
        draw.text((shift[0], shift[1]+156), key, fill="white")
    from .furniture_art import write_placeholder_mtl
    mtl = write_placeholder_mtl(layout, design)
    write_mesh(layout / "assembly.obj", Mesh(np.concatenate(vertices), faces, np.concatenate(corners), [], (mtl,)))
    sheet.save(layout / "islands.png")
    save_json(layout / "report.json", report)
    refs = sorted((root/"Development/Sources").glob("reference_*"))
    guides = [*refs, root/"Topology/quad_views.png", layout/"islands.png"]
    brief = (root/"Development/art_direction.md").read_text(encoding="utf8")
    return {"asset_files": bundle(root, "UV/assembly.obj"), "images": list(map(str, guides)),
            "text": f"{brief}\n原始参考图数量 {len(refs)}，最后两张是四边面模型视图与 UV 岛图。\n"
                    + json.dumps({"materials":design["materials"], "parts":{p["id"]:p["material"] for p in parts}}, ensure_ascii=False),
            "report": {"passed":True, "parts":report}}
