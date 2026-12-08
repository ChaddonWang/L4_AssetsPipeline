"""Carry a repaired Tripo surface, real references and inferred pose studies into CAD."""
import json
from pathlib import Path

import manifold3d as mf
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from .furniture_art import bundle, copy_bundle, save_json, working_root
from .furniture_geometry import geometry_report
from scipy import ndimage
from skimage.measure import marching_cubes

FRONTS = {"+X":(1,0,0), "-X":(-1,0,0), "+Z":(0,0,1), "-Z":(0,0,-1)}


def as_solid(mesh):
    return mf.Manifold(mf.Mesh64(np.ascontiguousarray(mesh.vertices,dtype="float64"),
                                 np.ascontiguousarray(mesh.faces,dtype="uint64")))


def as_mesh(solid):
    data = solid.to_mesh64()
    return trimesh.Trimesh(data.vert_properties[:,:3].copy(), data.tri_verts, process=False)


def raw_study(inputs, folder):
    from .garment_benchmark import render

    root = working_root(folder, "sources")
    copy_bundle(inputs["asset_files"],root)
    original = json.loads((root/"source.json").read_text(encoding="utf8"))
    evidence = [str(root/item["file"]) for item in original["references"]]
    for port, filename in (("closed_image","concept_closed.png"),("open_image","concept_open.png")):
        if len(inputs[port])!=1:
            raise ValueError("每个姿态需要一张独立图例")
        with Image.open(inputs[port][0]) as im:
            im.convert("RGB").save(root/filename)
        evidence.append(str(root/filename))
    src = Path(inputs["model"]["path"])
    scene = trimesh.load_scene(src,process=False)
    pieces, quality = [], {}
    for name in sorted(scene.graph.nodes_geometry):
        matrix, geom = scene.graph[name]
        mesh = scene.geometry[geom].copy()
        mesh.apply_transform(matrix)
        mesh.merge_vertices(merge_tex=True,merge_norm=True)
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise ValueError(f"无效的原始部件 {name}")
        quality[name] = geometry_report(mesh)
        pieces.append(mesh)
    if not pieces:
        raise ValueError("Tripo 原模没有三角面")
    merged = trimesh.util.concatenate(pieces)
    scale = float(merged.extents.max())
    if scale<=0:
        raise ValueError("原模没有有效尺寸")
    merged.apply_translation(-merged.bounds.mean(axis=0))
    merged.apply_scale(1/scale)
    # Reconstruct the outer envelope across open native seams. Functional seams are cut later.
    safe = all(q["watertight"] and q["outward"] and not q["degenerate"] and not q["self_intersecting_faces"] for q in quality.values())
    if safe and len(pieces)==1:
        shape = as_solid(merged)
    else:
        pitch = 1/144
        voxels = merged.voxelized(pitch)
        pad = 3
        occupied = np.pad(voxels.matrix,pad)
        occupied = ndimage.binary_closing(occupied,iterations=1)
        occupied = ndimage.binary_fill_holes(occupied)
        field = ndimage.gaussian_filter(occupied.astype("f4"),sigma=.7)
        vertices, faces, _, _ = marching_cubes(field,.47,allow_degenerate=False)
        origin = voxels.indices_to_points(np.zeros((1,3)))[0]
        skin = trimesh.Trimesh((vertices-pad)*pitch+origin, faces,process=False)
        if skin.volume<0:
            skin.invert()
        shape = as_solid(skin)
    if shape.status()!=mf.Error.NoError or shape.is_empty():
        raise ValueError("Tripo 外表重建失败")
    repaired = as_mesh(shape.simplify(.0018))
    # Dual contours on long planar patches can contain a collinear triangle.
    # Relax only its one-ring positions; retain the indexed closed surface.
    for _ in range(3):
        bad = ~repaired.nondegenerate_faces(height=1e-10)
        if not bad.any():
            break
        old = repaired.vertices.copy()
        for i in np.unique(repaired.faces[bad]):
            delta = old[repaired.vertex_neighbors[i]].mean(axis=0)-old[i]
            repaired.vertices[i] += delta*min(.3,.001/max(np.linalg.norm(delta),1e-12))
    check = geometry_report(repaired)
    if not check["watertight"] or not check["outward"] or check["self_intersecting_faces"] or check["degenerate"]:
        raise ValueError(f"重建外表未通过水密/自穿检查 {check}")
    np.savez_compressed(root/"raw_surface.npz",points=repaired.vertices,faces=repaired.faces)
    sheet=Image.new("RGB",(840,470),"white")
    draw=ImageDraw.Draw(sheet)
    for i,(label,front) in enumerate(FRONTS.items()):
        eye=np.array(front,dtype=float)+[0,.35,0]
        eye/=np.linalg.norm(eye)
        right=np.cross([0,1,0],eye);right/=np.linalg.norm(right)
        up=np.cross(eye,right)
        zoom=185/max(abs(repaired.vertices@a).max() for a in (right,up))
        tile=render(repaired.vertices,repaired.faces,right,eye,zoom).resize((198,198))
        x,y=(i%2)*420,(i//2)*235
        draw.text((x+14,y+8),"FRONT "+label,fill="black")
        sheet.paste(tile,(x+105,y+29))
    sheet.save(root/"raw_axes.png")
    evidence.append(str(root/"raw_axes.png"))
    report={"raw_parts":quality,"repaired":check,"axis_sheet":["+X","-X","+Z","-Z"],
            "source_reference_count":len(original["references"]),"pose_order":["originals","inferred_closed","inferred_open","raw_axes"],
            "raw_file":src.name,"raw_envelope":"raw_surface.npz","units":"normalized longest dimension; glTF Y-up"}
    save_json(root/"raw_report.json",report)
    return {"asset_files":bundle(root,"raw_surface.npz"),"images":evidence,"report":report}


def aligned_envelope(source, front, size):
    if front not in FRONTS:
        raise ValueError("raw_front 需要依据方向图选择 +X、-X、+Z 或 -Z")
    eye=np.asarray(FRONTS[front],dtype=float)
    right=np.cross([0,1,0],eye)
    with np.load(source) as data:
        v=data["points"]@np.stack([right,-eye,[0,1,0]],axis=1)
        lo,hi=v.min(axis=0),v.max(axis=0)
        if (hi-lo).min()<=0:
            raise ValueError("原模有零宽坐标轴")
        v=(v-lo)/(hi-lo)*size-np.array([size[0]/2,size[1]/2,0])
        return as_solid(trimesh.Trimesh(v,data["faces"],process=False))


def relief_cutter(mesh, bounds, axis, side, thickness):
    """Sample an actual raw face on a regular lattice and close the cut volume above it."""
    other = [i for i in range(3) if i!=axis]
    span = bounds[1]-bounds[0]
    center = bounds.mean(axis=0)
    sign = 2*side-1
    # The frame keeps body seams and hardware seats untouched.
    xs,ys = [np.linspace(-.33*span[q],.33*span[q],n)+center[q] for q,n in zip(other,(15,11))]
    u,v=np.meshgrid(xs,ys)
    origins=np.zeros((u.size,3))
    origins[:,other[0]],origins[:,other[1]]=u.ravel(),v.ravel()
    origins[:,axis]=bounds[side,axis]+sign*(span.max()+.01)
    directions=np.zeros_like(origins)
    directions[:,axis]=-sign
    hits, rays, _=mesh.ray.intersects_location(origins,directions,multiple_hits=False)
    if len(rays)<u.size*.5:
        raise ValueError("原模宽面采样不足，请核对朝向及分件")
    maximum=span[axis]*.18
    depth=np.full(u.size,np.nan)
    depth[rays]=np.clip((bounds[side,axis]-hits[:,axis])*sign,0,maximum)
    depth=depth.reshape(u.shape)
    invalid=~np.isfinite(depth)
    depth=depth[tuple(ndimage.distance_transform_edt(invalid,return_distances=False,return_indices=True))]
    depth=ndimage.gaussian_filter(depth,.75)
    if np.ptp(depth)<thickness*.01:
        return mf.Manifold(), len(rays)
    # Compress deep photo features into the allowed wall stock, preserving relative relief.
    depth=thickness*(.12+.83*np.clip(depth/maximum,0,1))
    bottom=origins.copy(); bottom[:,axis]=bounds[side,axis]-sign*depth.ravel()
    top=origins.copy(); top[:,axis]=bounds[side,axis]+sign*thickness
    ids=np.arange(u.size).reshape(u.shape)
    quads=np.stack((ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]),axis=-1).reshape(-1,4)
    ring=np.r_[ids[0,:-1],ids[:-1,-1],ids[-1,:0:-1],ids[:0:-1,0]]
    quad_faces=np.vstack([quads[:,::-1],quads+u.size,np.stack([ring,np.roll(ring,-1),
                                 np.roll(ring,-1)+u.size,ring+u.size],axis=1)])
    t=trimesh.Trimesh(np.vstack([bottom,top]),quad_faces[:,[0,1,2,0,2,3]].reshape(-1,3),process=False)
    if t.volume<0:
        t.invert()
    return as_solid(t),len(rays)


def source_panels(design, source, front, keys, folder):
    """Intersect actual raw geometry with per-owner outer skin masks. Preserve seating faces and wall depth."""
    from .furniture_geometry import build
    size=np.asarray(design["size_m"])
    cloud=aligned_envelope(source,front,size)
    surface=as_mesh(cloud)
    solids=build(design,False)
    if not isinstance(keys,list) or not keys or any(k not in solids for k in keys):
        raise ValueError("raw_skin_parts 需要选择实际存在的外壳部件 ID")
    folder.mkdir(exist_ok=True)
    results={}
    components={p["id"]:p for p in design["parts"]}
    for key in dict.fromkeys(keys):
        s=solids[key]
        bounds=np.array(s.bounding_box()).reshape(2,3)
        span=bounds[1]-bounds[0]
        # Restrict the transfer to the broad outside face nearest the product exterior.
        axis=int(np.argmin(span))
        outer=np.array([[-size[0]/2,-size[1]/2,0],[size[0]/2,size[1]/2,size[2]]])
        side=int(abs(bounds[1,axis]-outer[1,axis]) < abs(bounds[0,axis]-outer[0,axis]))
        sign=2*side-1
        thickness=min(span[axis]*.012,size.min()*.009)
        removal,hits=relief_cutter(surface,bounds,axis,side,thickness)
        raw_section=cloud ^ mf.Manifold.cube(span,True).translate(bounds.mean(axis=0))
        if raw_section.is_empty():
            raise ValueError(f"{key} 未与原始网格对应，请修订坐标或分件")
        mesh=as_mesh(raw_section)
        mesh.export(folder/(key+"_raw.ply"))
        if not removal.is_empty():
            crop=as_mesh(removal)
            np.savez_compressed(folder/(key+".npz"),points=crop.vertices,faces=crop.faces)
            components[key]["raw_skin"]=True
        results[key]={"axis":axis,"side":sign,"transfer_depth_m":float(thickness),
                      "raw_partition_faces":len(mesh.faces),"rays_with_source_surface":hits,"removed_m3":float((s^removal).volume())}
    return results
