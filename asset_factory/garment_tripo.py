"""Export the textured whole garment and inspectable geometry in the cloth frame."""
import json
from pathlib import Path
import shutil

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
import trimesh


def spread_sleeves(mesh):
    """Use separate lower sleeve components as anchors for a continuous shoulder turn."""
    points = np.array(mesh.vertices)
    height = np.ptp(points[:, 1])
    if height <= 0:
        return None, {"status":"empty"}
    center = (points.max(0)+points.min(0))/2
    center[1] = points[:,1].min()
    norm = (points-center)/height
    _, first, inverse = np.unique(norm.round(6),axis=0,return_index=True,return_inverse=True)
    vertices = norm[first]
    links = np.unique(np.sort(inverse[mesh.edges],axis=1),axis=0)
    links = links[links[:,0]!=links[:,1]]
    width = np.ptp(vertices[:,0])
    def graph(edges):
        lengths = np.linalg.norm(vertices[edges[:,0]]-vertices[edges[:,1]],axis=1)
        sparse = coo_matrix((lengths,edges.T),shape=(len(vertices),len(vertices))).tocsr()
        return sparse+sparse.T
    for cut in (.65,.60,.55,.50):
        edges = links[(vertices[links][:,:,1] < cut).all(1)]
        _,labels = connected_components(graph(edges),directed=False)
        ids,counts = np.unique(labels,return_counts=True)
        parts = [np.flatnonzero(labels==i) for i in ids[counts>len(vertices)*.025]]
        parts.sort(key=lambda idx:vertices[idx,0].mean())
        if len(parts) == 3:
            left,body,right = parts
            if (vertices[left,0].max() < -width*.12 and vertices[right,0].min() > width*.12
                    and np.ptp(vertices[body,0]) > width*.38):
                break
    else:
        return None, {"status":"no_separate_long_sleeves"}
    full = graph(links)
    torso = np.unique(np.r_[body[vertices[body,1] < cut-.18],np.flatnonzero(abs(vertices[:,0]) < width*.19)])
    db = dijkstra(full,indices=torso,min_only=True)
    posed = norm.copy()
    angles = []
    measured = []
    for sign,part in ((-1,left),(1,right)):
        sleeve = vertices[part]
        bands = [sleeve[sleeve[:,1] < np.quantile(sleeve[:,1],.1)],
                 sleeve[sleeve[:,1] > np.quantile(sleeve[:,1],.9)]]
        cuff,upper = [np.median(b,axis=0) for b in bands]
        angle = np.arctan2(sign*(cuff[0]-upper[0]),upper[1]-cuff[1])
        if not -.18 <= angle <= .6 or upper[1]-cuff[1] < .22:
            return None, {"status":"sleeve_pose_outside_range"}
        ds = dijkstra(full,indices=part[vertices[part,1] < cut-.18],min_only=True)
        weight = np.zeros(len(vertices))
        ok = np.isfinite(ds+db) & (ds+db > 0) & (sign*vertices[:,0]>0)
        weight[ok] = db[ok]/(ds[ok]+db[ok])
        w = weight[inverse]
        w = w*w*(3-2*w)
        pivot_x = upper[0]-sign*np.tan(angle)*(.86-upper[1])
        x,y = norm[:,0]-pivot_x,norm[:,1]-.86
        samples = [first[part[mask]] for mask in (sleeve[:,1] < np.quantile(sleeve[:,1],.1),
                                                   sleeve[:,1] > np.quantile(sleeve[:,1],.9))]
        def band_center(indices, turn):
            phi = w[indices]*sign*turn
            return np.array([np.median(np.cos(phi)*x[indices]-np.sin(phi)*y[indices]),
                             np.median(np.sin(phi)*x[indices]+np.cos(phi)*y[indices])])
        low,high = 0.,np.deg2rad(65)
        for _ in range(12):
            turn = (low+high)/2
            delta = band_center(samples[0],turn)-band_center(samples[1],turn)
            if np.arctan2(sign*delta[0],-delta[1]) < np.pi/4:
                low = turn
            else:
                high = turn
        rot = w*sign*(low+high)/2
        posed[:,0] += (np.cos(rot)-1)*x-np.sin(rot)*y
        posed[:,1] += np.sin(rot)*x+(np.cos(rot)-1)*y
        angles.append(float(np.rad2deg(angle)))
        centers = [np.median(posed[first[part[keep]]],axis=0) for keep in
                   (sleeve[:,1] < np.quantile(sleeve[:,1],.1),sleeve[:,1] > np.quantile(sleeve[:,1],.9))]
        end, start = centers
        measured.append(float(np.rad2deg(np.arctan2(sign*(end[0]-start[0]),start[1]-end[1]))))
    edge = mesh.edges_unique
    lengths = np.linalg.norm(norm[edge[:,0]]-norm[edge[:,1]],axis=1)
    ratio = np.linalg.norm(posed[edge[:,0]]-posed[edge[:,1]],axis=1)/np.maximum(lengths,1e-12)
    lo,hi = np.quantile(ratio[lengths>1e-6],[.01,.99])
    report = {"source_sleeve_angles_deg":angles,"result_sleeve_angles_deg":measured,"target_deg":45,"edge_length_ratio_p01_p99":[float(lo),float(hi)]}
    if lo < .55 or hi > 1.8:
        return None, {**report,"status":"excessive_stretch"}
    result = mesh.copy()
    result.vertices = posed*height+center
    _ = result.vertex_normals
    return result,{**report,"status":"posed"}


def export_candidate(inputs, params, folder):
    original = Path(inputs["model"]["path"])
    scene = trimesh.load_scene(original)
    mesh = scene.to_geometry()
    if not isinstance(mesh,trimesh.Trimesh) or not len(mesh.faces):
        raise ValueError("Tripo 输出不包含三角网格")
    out = folder/"garment"
    out.mkdir(exist_ok=True)
    shutil.copy2(original,out/original.name)
    angle = {"+X":-90,"-X":90,"+Z":0,"-Z":180}[params["front_axis"]]
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.deg2rad(angle),[0,1,0]))
    obj = out/"garment_geometry.obj"
    obj.write_text(trimesh.exchange.obj.export_obj(mesh,include_texture=False,include_color=False))
    report = {"geometry_obj":str(obj),"triangles":len(mesh.faces),"source_task":inputs["model"].get("task_id"),
              "native_front":params["front_axis"],"geometry_front":"+Z"}
    primary = original.name
    if params["pose_sleeves"]:
        posed,report["pose"] = spread_sleeves(mesh)
        if posed is not None:
            primary = "garment_apose.glb"
            posed.export(out/primary)
            reread = trimesh.load_scene(out/primary).to_geometry()
            if not np.array_equal(posed.faces,reread.faces) or not np.allclose(posed.vertices,reread.vertices,atol=1e-6):
                raise ValueError("A-pose 网格导出回读失败")
            from .cloth_ops import intersections
            def intersecting_faces(surface):
                surface = surface.copy()
                surface.merge_vertices(merge_tex=True,merge_norm=True)
                return set(intersections(surface.vertices,surface.faces,np.arange(len(surface.faces))))
            before,after = intersecting_faces(scene.to_geometry()),intersecting_faces(reread)
            report["pose"]["intersections"] = {"source":len(before),"posed":len(after),"added_faces":len(after-before)}
            if after-before:
                report["warning"] = "A-pose 候选含新增局部自交，需检查后用于仿真"
    if reference := params.get("reference_obj", "").strip():
        from .garment_raw import run_tool, runtime
        _, python = runtime()
        score = out/"comparison"
        run_tool([str(python),str(Path(__file__).with_name("garment_benchmark.py")),str(obj),
                  str(Path(reference).expanduser().resolve()),str(score)],folder,"benchmark")
        report["reference_comparison"] = json.loads((score/"comparison.json").read_text())
    (out/"export.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    return {"model":{**inputs["model"],"path":str(out/primary)},"asset_files":{"path":str(out),"primary_file":primary},"report":report}
