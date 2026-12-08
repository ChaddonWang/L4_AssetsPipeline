"""Same-frame OBJ geometry evaluation. Runs in GarmentCode's libigl environment."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_obj(path):
    import igl

    if path.suffix.lower() != ".obj" or not path.is_file():
        raise ValueError(f"需要本地同款 OBJ: {path}")
    v,f = igl.read_triangle_mesh(str(path))
    if not len(f) or not np.isfinite(v).all():
        raise ValueError(f"无效的三角曲面: {path}")
    used = np.unique(f)
    v, f = v[used], np.searchsorted(used,f)
    span = np.ptp(v,axis=0)
    if min(span) <= 0:
        raise ValueError(f"退化的包围盒: {path}")
    v = (v-(v.max(0)+v.min(0))/2)/span[1]
    return v, f, {"triangles":len(f),"vertices":len(v),"width_height":float(span[0]/span[1]),"depth_height":float(span[2]/span[1])}


def sample(v,f):
    rng = np.random.default_rng(94173)
    a,b,c = v[f].transpose(1,0,2)
    weight = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    ids = rng.choice(len(f),40000,p=weight/weight.sum())
    u = rng.random((len(ids),2))
    over = u.sum(1)>1
    u[over] = 1-u[over]
    return a[ids]+u[:,0,None]*(b-a)[ids]+u[:,1,None]*(c-a)[ids]


def render(v,f,right,eye,scale):
    up = np.cross(eye,right)
    xy = np.rint(v@np.array([right,-up]).T*scale+210).astype(np.int32)
    z = v@eye
    a,b,c = v[f].transpose(1,0,2)
    normals = np.cross(b-a,c-a)
    normals /= np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1.e-15)
    normals[(normals@eye)<0] *= -1
    gray = np.clip(112 + 95*(normals@(-.48*right+.65*up+.52*eye)),55,220).astype('uint8')
    canvas = Image.new("L",(420,420),250)
    draw = ImageDraw.Draw(canvas)
    order = np.argsort(z[f].mean(axis=1))
    for chunk in np.array_split(order, max(1,len(order)//12000)):
        polygons = xy[f[chunk]].reshape(-1,6).tolist()
        for points, color in zip(polygons, gray[chunk]):
            draw.polygon(points,fill=int(color))
    return canvas


def detail_board(out, candidate, original, garment_type):
    """Render matching regions from the meshes at a higher front-camera magnification."""
    w, _ = original
    half_width = np.max(abs(w[:, 0]))
    if garment_type == "upper":
        regions = [("帽领与肩部", 0, .33, .46), ("画面左袖", -.72, -.06, .52),
                   ("前身与下摆", 0, -.33, .48)]
    elif garment_type == "pants":
        regions = [("腰头与门襟", 0, .32, .44), ("画面左前片", -.49, .12, .49),
                   ("画面右侧袋与裤脚", .52, -.24, .54)]
    else:
        regions = [("上部结构", 0, .32, .48), ("画面左侧", -.52, 0, .56),
                   ("下缘", 0, -.33, .56)]
    board = Image.new("RGB", (1380, 906), "white")
    draw = ImageDraw.Draw(board)
    try:
        font = ImageFont.truetype("NotoSansCJK-Regular.ttc", 22)
    except OSError:
        font = ImageFont.load_default()
    for col, (label, x, y, span) in enumerate(regions):
        xpos = 90 + 430 * col
        draw.text((xpos, 6), label, fill="#26383f", font=font)
        center = np.array([x * half_width, y, 0.])
        for row, (v, f) in enumerate((candidate, original)):
            local = v - center
            xy = local[:, :2][f]
            visible = ((xy.min(axis=1) <= span/2) & (xy.max(axis=1) >= -span/2)).all(axis=1)
            tile = render(local, f[visible], np.array([1., 0., 0.]), np.array([0., 0., 1.]), 420/span)
            board.paste(tile, (xpos, 40 + 430 * row))
    draw.text((7, 232), "细节模型", fill="#26383f", font=font)
    draw.text((7, 662), "原始 OBJ", fill="#26383f", font=font)
    board.save(out / "reference-details.jpg", quality=95)


def benchmark(candidate, reference, out, base=None, *, detail_type=None):
    import igl

    out.mkdir(parents=True,exist_ok=True)
    v,f,c = load_obj(candidate)
    w,g,r = load_obj(reference)
    distances = []
    for source, faces, target, target_faces in [(v,f,w,g),(w,g,v,f)]:
        sq,_,_ = igl.point_mesh_squared_distance(sample(source,faces), target,target_faces)
        distances.extend(np.sqrt(np.maximum(sq,0))*100)
    report = {"method":"Y-up, +Z front, center bounding boxes, divide each by its own height; 40k area samples each way",
              "generated":c,"reference":r,"mean_distance_pct_height":float(np.mean(distances)),
              "p95_distance_pct_height":float(np.percentile(distances,95)),"silhouette_iou":{}}
    for key,p in (("generated",candidate),("reference",reference)):
        with p.open("rb") as stream:
            report[key]["sha256"] = hashlib.file_digest(stream,"sha256").hexdigest()
    board = Image.new("RGB",(4*420,862),"white")
    labels = ImageDraw.Draw(board)
    if base is not None:
        bv, bf, _ = load_obj(base)
        base_board = Image.new("RGB", (4*420, 431), "white")
        base_labels = ImageDraw.Draw(base_board)
    for i,(name,direction) in enumerate([("front",[0,0,1]),("oblique",[.88,.09,1]),("side",[1,0,0]),("back",[0,0,-1])]):
        eye = np.asarray(direction,dtype=float)
        eye /= np.linalg.norm(eye)
        right = np.cross([0,1,0],eye)
        right /= np.linalg.norm(right)
        up = np.cross(eye,right)
        scale = 195 / max(np.max(abs(points@axis)) for points in (v,w) for axis in (up,right))
        if base is not None:
            base_board.paste(render(bv, bf, right, eye, scale), (i*420, 11))
            base_labels.text((i*420+5, 0), "Sewn base / "+name, fill="black")
        masks = []
        for j,(points,faces) in enumerate(((w,g),(v,f))):
            tile = render(points,faces,right,eye,scale)
            masks.append(np.asarray(tile)<250)
            board.paste(tile,(i*420,j*431+11))
            labels.text((i*420+5,j*431),("Library OBJ" if j==0 else "Generated OBJ")+" / "+name,fill="black")
        report["silhouette_iou"][name] = float((masks[0]&masks[1]).sum()/(masks[0]|masks[1]).sum())
    if detail_type:
        detail_board(out, (v, f), (w, g), detail_type)
    if base is not None:
        base_board.save(out/"sewn-base.jpg", quality=89)
    board.save(out/"comparison.jpg",quality=89)
    (out/"comparison.json").write_text(json.dumps(report,indent=2))
    return report


if __name__ == "__main__":
    import argparse
    args = argparse.ArgumentParser()
    for field in ("candidate", "reference", "out"):
        args.add_argument(field, type=Path)
    args.add_argument("base", type=Path, nargs="?")
    args.add_argument("--detail-type", choices=("upper", "pants", "other"))
    benchmark(**vars(args.parse_args()))
