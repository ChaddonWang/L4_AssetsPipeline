"""Draft a front flounce on an image-measured attachment line of a draped skirt."""
import json
from pathlib import Path
import shutil

import numpy as np
from trimesh import Trimesh, triangles

from .cloth_mesh import Face, read_mesh, write_mesh
from .cloth_ops import intersections
from .garment_preview import render


def verify_direction(photo, recipe):
    from PIL import Image, ImageOps
    from scipy.ndimage import gaussian_filter, map_coordinates
    from .garment_fit import describe
    box = describe(photo, return_box=True)
    if not box or abs(recipe["left_depth"]-recipe["right_depth"]) < .09:
        return recipe
    with Image.open(photo) as source:
        image = ImageOps.exif_transpose(source).convert("L")
        image.thumbnail((512,512))
        gray = np.asarray(image.crop(box),dtype=float)
    gy,gx = np.gradient(gaussian_filter(gray,1.2))
    u = np.linspace(.20,.80,100)
    h,w = gray.shape
    scores = []
    for left,right in ((recipe["left_depth"],recipe["right_depth"]),(recipe["right_depth"],recipe["left_depth"])):
        slope = (right-left)*h/w
        normal = np.abs(gy-slope*gx)/np.sqrt(1+slope*slope)
        best = (0., left, right)
        for dl in np.linspace(-.09, .09, 13):
            for dr in np.linspace(-.09, .09, 13):
                l, r = left + dl, right + dr
                if not (.08 <= min(l,r) and max(l,r) <= .68 and (r-l)*(right-left) > 0):
                    continue
                line = np.stack(((l+(r-l)*u)*h,u*w))
                strength = float(np.median(map_coordinates(normal,line,order=1)))
                if strength > best[0]:
                    best = (strength, l, r)
        scores.append(best)
    alt,base = scores[1][0],scores[0][0]
    result = dict(recipe, source_gradient_scores=[round(base,3),round(alt,3)])
    if alt > max(1.3,1.4*base):
        result.update(left_depth=float(scores[1][1]), right_depth=float(scores[1][2]), source_direction_corrected=True)
    return result


def construct(surface, recipe):
    left, right, drop, waves = (recipe[k] for k in ("left_depth","right_depth","drop","fold_count"))
    if not all(type(x) in (float,int) for x in (left,right,drop,waves)):
        raise ValueError("荷叶边缺少可测的接缝位置或自由边尺寸")
    if not (.08 <= min(left,right) <= max(left,right) <= .68 and .08 <= drop <= .40 and (waves == 0 or 3 <= waves <= 22)):
        raise ValueError("荷叶边尺寸超出可制作范围")
    nx, ny = max(96,int(waves)*14), 19
    u,v = [a.ravel() for a in np.meshgrid(np.linspace(0,1,nx),np.linspace(0,1,ny))]
    # Left and right refer to the observer in the front (+Z) view.
    angle = (u-.5)*np.pi*1.05
    outward = np.column_stack((np.sin(angle),np.zeros(len(u)),np.cos(angle)))
    low, high = surface.bounds
    height = high[1]-low[1]
    center = (low+high)/2
    seam = left+(right-left)*(.5+.5*np.sin(angle))
    phase = 2*np.pi*(u*waves+.12*np.sin(2*np.pi*u))
    wave = np.cos(phase) if waves else 0.
    depth = np.minimum(.92, seam + drop*v*(1+.10*wave))
    origins = center + outward*(3*max(high-low))
    origins[:,1] = high[1]-height*depth
    land = np.zeros_like(origins)
    host = np.full(len(u),-1,dtype=int)
    for start in range(0,len(u),96):
        sl = slice(start,start+96)
        hits, ray, tri = surface.ray.intersects_location(origins[sl],-outward[sl],multiple_hits=False)
        land[start+ray] = hits
        host[start+ray] = tri
    if np.any(host<0):
        raise ValueError("裙身未覆盖整条接缝或自由边")
    fullness = height*drop*(.20 + .13*wave)
    vertices = land+outward*(.22+fullness*v**.84)[:,None]
    idx = np.arange(nx*ny).reshape(ny,nx)
    a,b,c,d = [part.ravel() for part in (idx[:-1,:-1],idx[:-1,1:],idx[1:,:-1],idx[1:,1:])]
    faces = np.vstack((np.stack((a,c,b),axis=1),np.stack((b,c,d),axis=1)))
    top = land[:nx]
    bary = triangles.points_to_barycentric(surface.triangles[host[:nx]],top)
    # Planar strip uses gathered arc length at each level, in centimetres.
    rows = vertices.reshape(ny,nx,3)
    lengths = np.concatenate((np.zeros((ny,1)),np.cumsum(np.linalg.norm(np.diff(rows,axis=1),axis=2),axis=1)),axis=1)
    offsets = np.r_[0,np.cumsum(np.mean(np.linalg.norm(np.diff(rows,axis=0),axis=2),axis=1))]
    cut = np.column_stack((lengths.ravel(),np.repeat(offsets,nx)))
    attachment = {"panel":"front_flounce","host_triangle":host[:nx].tolist(),"host_barycentric":bary.tolist(),
                  "sewn_top_vertices":list(range(nx)),"clearance_cm":.22,"grid":[ny,nx],"cut_xy_cm":cut.tolist(),"recipe":recipe}
    return vertices,faces,cut,attachment


def finish_flounce(inputs, folder, *, base_only=False):
    model,bundle = inputs["model"],inputs["asset_files"]
    original = {"model":model,"asset_files":bundle,"images":inputs["images"],"report":inputs["report"]}
    root = Path(bundle["path"])
    plan = json.loads((root/"pattern/plan.json").read_text())
    recipe = inputs["object"]
    if base_only:
        recipe = {**recipe, "fold_count": 0}
    if "skirt" not in str(plan["parameters"].get("meta.bottom")).lower() or not recipe.get("visible"):
        return original
    mesh = read_mesh(model["path"],native=True)
    faces = np.array([f.points for f in mesh.faces])
    substrate = Trimesh(mesh.points,faces,process=False)
    def rejected(reason):
        return {**original,"report":{**original["report"],"front_flounce":{"status":"retained_base","reason":reason}}}
    try:
        front = original["report"].get("reference_pose", {}).get("front_photo")
        photo = Path(front) if front else root/"pattern/references/source_1.png"
        if photo.is_file() and all(type(recipe.get(k)) in (int,float) for k in ("left_depth","right_depth")):
            recipe = verify_direction(photo, recipe)
        vertices,tris,cut,anchors = construct(substrate,recipe)
    except ValueError as exc:
        return rejected(str(exc))
    offset,tex = len(mesh.points),len(mesh.uv)
    anchors["sewn_top_vertices"] = [offset+i for i in anchors["sewn_top_vertices"]]
    all_faces = np.vstack((faces,tris+offset))
    points = np.vstack((mesh.points,vertices))
    hits = intersections(points,all_faces,np.arange(len(all_faces)))
    if len(hits)>original["report"]["self_intersecting_faces"] or any(i>=len(faces) for i in hits):
        return rejected("荷叶片与裙身相交")
    mesh.points = points
    mesh.normals = Trimesh(points,all_faces,process=False).vertex_normals.tolist()
    mesh.uv = (np.asarray(mesh.uv)*.8).tolist() + (.805+cut*(.19/max(cut.max(0)))).tolist()
    for tri in tris:
        ids = tuple(map(int,tri+offset))
        mesh.faces.append(Face(ids,tuple(map(int,tri+tex)),ids,(model["asset_id"],"front_flounce","fabric","1")))
    dest = folder/root.name
    shutil.copytree(root,dest,dirs_exist_ok=True)
    path = dest/bundle["primary_file"]
    write_mesh(path,mesh)
    check = read_mesh(path,native=True)
    if check.faces != mesh.faces or not np.array_equal(check.uv,mesh.uv) or not np.array_equal(check.points,mesh.points) or not np.array_equal(check.normals,mesh.normals) or check.libraries != mesh.libraries:
        raise ValueError("荷叶片 OBJ 回读失败")
    (dest/"pattern/front_flounce.json").write_text(json.dumps(anchors,ensure_ascii=False))
    report = {**original["report"],"front_flounce":{"status":"applied","top_stitches":len(anchors["host_triangle"]),
              "visible_source":recipe.get("evidence")},"self_intersecting_faces":len(hits),"bounds_cm":np.ptp(points,axis=0).tolist(),
              "vertices":len(points),"triangles":len(all_faces),"panels":[*original["report"]["panels"],"front_flounce"],
              "material_by_panel":{**original["report"]["material_by_panel"],"front_flounce":"fabric"},
              "boundary_edges":original["report"]["boundary_edges"]+2*sum(x-1 for x in anchors["grid"])}
    (dest/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    palette = {k:list(bytes.fromhex(val[1:])) for k,val in {"fabric":plan["color"],**plan.get("trim_colors",{})}.items()}
    preview = dest/"Previews"/(model["asset_id"]+".png")
    render(preview,points,all_faces,np.array([palette[f.labels[2]] for f in mesh.faces]),np.zeros(len(all_faces),dtype=bool))
    return {"model":{**model,"path":str(path),"vertex_count":len(points),"polygon_count":len(all_faces)},
            "asset_files":{**bundle,"path":str(dest)},"images":[str(preview),*inputs["images"][1:]],"report":report}
