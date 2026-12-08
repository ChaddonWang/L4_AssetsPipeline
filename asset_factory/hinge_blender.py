"""Register generated toolbox parts to measured assembly frames and evaluate the visual motion."""
from collections import Counter
from itertools import permutations, product, combinations
from pathlib import Path
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree


def kdtree(points):
    tree = KDTree(len(points))
    for i, p in enumerate(points):
        tree.insert(p, i)
    tree.balance()
    return tree


def frame(points):
    return np.linalg.eigh(np.cov(points.T))[1]


def fit_mesh(vertices, samples, target, size):
    # Compare both raw axes and principal axes. Only proper rotations are allowed.
    # Target dimensions are known from the assembly drawing, not inferred from the cloud units.
    diagonal = np.linalg.norm(size)
    tree = kdtree(target / diagonal)
    target_sub = target[::4] / diagonal
    def evaluate(r):
        transformed = vertices @ r.T
        lo, hi = transformed.min(axis=0), transformed.max(axis=0)
        scale = size / np.maximum(hi-lo, 1e-12)
        offset = (hi+lo)/2
        sample = ((samples @ r.T-offset) * scale) / diagonal
        source_tree = kdtree(sample)
        a = np.mean([tree.find(p)[2] for p in sample])
        b = np.mean([source_tree.find(p)[2] for p in target_sub])
        penalty = .023*np.std(np.log(scale))
        return a+b+penalty, (r,scale,offset)
    candidates=[]
    for src_basis,dst_basis in [(np.eye(3),np.eye(3)),(frame(samples),frame(target))]:
        for perm in permutations(range(3)):
            for signs in product([-1,1],repeat=3):
                r=dst_basis[:,perm]@np.diag(signs)@src_basis.T
                if np.linalg.det(r)>0:
                    candidates.append(evaluate(r))
    best=min(candidates,key=lambda v:v[0])
    for degrees in (12,6,3,1):
        for axis in 'XYZ':
            for sign in [-1,1]:
                r=np.array(Matrix.Rotation(math.radians(sign*degrees),3,axis))@best[1][0]
                attempt=evaluate(r)
                if attempt[0]<best[0]:
                    best=attempt
    score,(rot,scale,center)=best
    transform=np.eye(4)
    transform[:3,:3]=np.diag(scale)@rot
    transform[:3,3]=-center*scale
    return Matrix(transform),float(score)


def source_mesh(path, code):
    before=set(bpy.data.objects)
    bpy.ops.object.select_all(action='DESELECT')
    if path.suffix.lower()=='.fbx':
        bpy.ops.import_scene.fbx(filepath=str(path))
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    imported=set(bpy.data.objects)-before
    meshes=[o for o in imported if o.type=='MESH']
    if not meshes:
        raise ValueError(f'{code} 未返回网格')
    for obj in meshes:
        world=obj.matrix_world.copy()
        obj.parent=None
        obj.data=obj.data.copy()
        obj.data.transform(world)
        obj.matrix_world=Matrix.Identity(4)
        obj.select_set(True)
    bpy.context.view_layer.objects.active=meshes[0]
    if len(meshes)>1:
        bpy.ops.object.join()
    obj=bpy.context.object
    for other in list(bpy.data.objects):
        if other in imported and other!=obj:
            bpy.data.objects.remove(other,do_unlink=True)
    # FBX files repeat Color.jpg, Normal.png etc. Give their packed assets
    # distinct paths before USDZ flattens them into one texture directory.
    for slot in obj.material_slots:
        mat=slot.material
        if mat and mat.use_nodes:
            for node in mat.node_tree.nodes:
                if node.type=='TEX_IMAGE' and node.image:
                    image=node.image
                    filename=Path(image.filepath).name
                    if not filename.startswith(code+'_'):
                        unique='//textures/'+code+'_'+filename
                        image.filepath=unique
                        for packed in image.packed_files:
                            packed.filepath=unique
    obj.data.name=code+' · Tripo'
    return obj


def samples_and_triangles(mesh):
    vertices=np.array([v.co[:] for v in mesh.vertices])
    mesh.calc_loop_triangles()
    tri=np.array([t.vertices[:] for t in mesh.loop_triangles])
    abc=vertices[tri]
    area=np.linalg.norm(np.cross(abc[:,1]-abc[:,0],abc[:,2]-abc[:,0]),axis=1)
    rng=np.random.default_rng(1011)
    sel=abc[rng.choice(len(tri),size=1250,p=area/area.sum())]
    uv=rng.random((len(sel),2))
    uv[uv.sum(axis=1)>1]=1-uv[uv.sum(axis=1)>1]
    return vertices,sel[:,0]+uv[:,0,None]*(sel[:,1]-sel[:,0])+uv[:,1,None]*(sel[:,2]-sel[:,0])


def geometry(mesh):
    # Reconcile coincident seam vertices solely for the diagnostic. Leave the native mesh intact.
    points=np.array([v.co[:] for v in mesh.vertices])
    _,first,indices=np.unique(np.round(points*1e7).astype('int64'),axis=0,return_index=True,return_inverse=True)
    verts=points[first]
    faces=[indices[list(p.vertices)].tolist() for p in mesh.polygons]
    edge_counts=Counter()
    orientation=Counter()
    for face in faces:
        for a,b in zip(face,face[1:]+face[:1]):
            edge_counts[min(a,b),max(a,b)]+=1
            orientation[min(a,b),max(a,b)]+=1 if a<b else -1
    mesh.calc_loop_triangles()
    tris=indices[np.array([t.vertices[:] for t in mesh.loop_triangles])]
    tree=BVHTree.FromPolygons(verts,tris,all_triangles=True)
    tri_sets=[set(t) for t in tris]
    crossing=sum(1 for a,b in tree.overlap(tree) if a<b and tri_sets[a].isdisjoint(tri_sets[b]))
    stats=dict(faces=len(faces),quads=sum(len(f)==4 for f in faces),
               open_edges=sum(n==1 for n in edge_counts.values()),
               overused_edges=sum(n>2 for n in edge_counts.values()),
               inconsistent_edges=sum(n==2 and orientation[e]!=0 for e,n in edge_counts.items()),
               degenerate_faces=sum(p.area<1e-14 for p in mesh.polygons),self_intersection_pairs=crossing,
               uv_layers=len(mesh.uv_layers))
    return verts,tris,stats


def main(job):
    out=job.parent
    inputs=json.loads(job.read_text())
    with np.load(inputs.pop('file_path')) as atlas:
        layout=json.loads(str(atlas['layout']))
        targets={code:atlas[code] for code in inputs}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc=bpy.context.scene
    parts={}; stats={}; geometry_by_code={}
    for code,model in inputs.items():
        ref=next(i for i in layout['instances'] if i['code']==code)
        obj=source_mesh(Path(model['path']),code)
        v,s=samples_and_triangles(obj.data)
        transform,score=fit_mesh(v,s,targets[code],np.array(ref['size']))
        obj.data.transform(transform)
        obj.data.update()
        pts,tris,row=geometry(obj.data)
        if code in ('B01','B02','B03'):
            # A paired vertical ray samples identical XY positions from either side.
            lo,hi=pts.min(axis=0),pts.max(axis=0)
            tree=BVHTree.FromPolygons(pts,tris,all_triangles=True)
            depths=[]
            for u,v in product((.18,.32,.5,.68,.82),(.25,.4,.55,.7)):
                x,y=(lo+(hi-lo)*[u,v,0])[:2]
                top=tree.ray_cast((x,y,hi[2]+.001),(0,0,-1))
                bottom=tree.ray_cast((x,y,lo[2]-.001),(0,0,1))
                if top[0] is not None and bottom[0] is not None:
                    depths.append([(top[3]-.001)*1000,(bottom[3]-.001)*1000])
            row['shell_depth_samples']=len(depths)
            if depths:
                row['median_top_bottom_recess_mm']=np.median(depths,axis=0).tolist()
        geometry_by_code[code]=(pts,tris)
        row.update(registration_score=score,task_id=model.get('task_id'))
        stats[code]=row
        parts[code]=obj.data
        bpy.data.objects.remove(obj,do_unlink=True)
        print('registered',code,row,flush=True)
    def empty(name,pos):
        obj=bpy.data.objects.new(name,None);sc.collection.objects.link(obj)
        obj.location=pos;obj.empty_display_size=.012;return obj
    lid=empty('Lid · rear pivot',layout['hinge'])
    rockers=[empty('Latch '+str(i+1)+' · release first',p) for i,p in enumerate(layout['latches'])]
    objs={}
    refs={i['id']:i for i in layout['instances']}
    for name,ref in refs.items():
        obj=bpy.data.objects.new(ref['code']+'_'+name,parts[ref['code']]);sc.collection.objects.link(obj)
        root=lid if ref['motion']=='lid' else rockers[int(name[-1])] if ref['motion']=='rocker' else None
        obj.parent=root
        obj.location=Vector(ref['center'])-(root.location if root else Vector())
        obj.rotation_euler.z=math.radians(ref['yaw'])
        objs[name]=obj
    def pose(rocker_angle,lid_angle):
        for obj in rockers: obj.rotation_euler.x=math.radians(rocker_angle)
        lid.rotation_euler.x=-math.radians(lid_angle)
        bpy.context.view_layer.update()
    for f,rock,opening in [(1,0,0),(25,24,0),(80,24,55),(130,24,105)]:
        pose(rock,opening)
        for obj in [lid,*rockers]:obj.keyframe_insert(data_path='rotation_euler',frame=f)
    for obj in [lid,*rockers]:
        for curve in obj.animation_data.action.fcurves:
            for key in curve.keyframe_points:key.interpolation='LINEAR'
    sc.frame_end=130
    sc.frame_set(1)
    for name,frame_num in [('LOCKED',1),('RELEASED',25),('OPEN 55',80),('OPEN 105',130)]:
        sc.timeline_markers.new(name,frame=frame_num)
    # Sample actual triangle-triangle intersections with each object in its articulated pose.
    # Static-static fits are evaluated once. Moving pairs are rechecked at every angle.
    data={}
    def collider(name):
        mat=np.array(objs[name].matrix_world)
        previous=data.get(name)
        if previous is not None and np.array_equal(previous[0],mat):return previous[1]
        pts,tris=geometry_by_code[refs[name]['code']]
        world=pts@mat[:3,:3].T+mat[:3,3]
        coll=(world.min(axis=0),world.max(axis=0),BVHTree.FromPolygons(world,tris,all_triangles=True))
        data[name]=(mat,coll)
        return coll
    def measure(ra,la,pairs):
        pose(ra,la)
        hits={}
        for a,b in pairs:
            alo,ahi,ta=collider(a);blo,bhi,tb=collider(b)
            if (ahi<blo).any() or (bhi<alo).any():continue
            count=len(ta.overlap(tb))
            if count:hits[a+' / '+b]=count
        return dict(release_deg=ra,lid_deg=la,intersections=hits)
    allpairs=list(combinations(refs,2))
    def moves(p,motion):
        return sum(refs[k]['motion']==motion for k in p)==1
    closed=measure(0,0,allpairs)
    release=[measure(a,0,[p for p in allpairs if moves(p,'rocker')]) for a in range(0,25,2)]
    sweep=[measure(24,a,[p for p in allpairs if moves(p,'lid')]) for a in [*range(0,105,3),105]]
    blocked=[measure(0,a,[(f'L02{i}',f'L03{i}') for i in (0,1)]) for a in (0,1,2,3)]
    report=dict(parts=stats,instances=len(objs),total_faces=sum(stats[r['code']]['faces'] for r in refs.values()),
                total_quads=sum(stats[r['code']]['quads'] for r in refs.values()),closed=closed,release=release,opening=sweep,locked_lift=blocked)
    (out/'checks.json').write_text(json.dumps(report,indent=2))
    render_stages(sc,out,objs,refs)
    sc.frame_set(1)
    bpy.ops.file.pack_all()
    sc.render.filepath='//toolbox.png'
    bpy.context.preferences.filepaths.save_version=0
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'toolbox.blend'))
    bpy.ops.wm.usd_export(filepath=str(out/'toolbox.usdz'), convert_orientation=True,
                          export_global_up_selection='Y', export_global_forward_selection='NEGATIVE_X',
                          export_animation=True, export_textures=True, export_lights=False,
                          export_cameras=False, triangulate_meshes=False)


def render_stages(sc,out,objs,refs):
    sc.render.engine='CYCLES';sc.cycles.samples=10;sc.cycles.use_denoising=True
    sc.render.threads_mode='FIXED';sc.render.threads=10
    sc.world=bpy.data.worlds.new('Studio');sc.world.use_nodes=True
    bg=sc.world.node_tree.nodes.get('Background')
    bg.inputs[0].default_value=(.82,.85,.89,1);bg.inputs[1].default_value=.68
    sc.render.film_transparent=True
    def aim(obj,p):
        obj.rotation_euler=(Vector(p)-obj.location).to_track_quat('-Z','Y').to_euler()
    for pos,power,size in [((-.35,-.60,.70),11,.55),((.45,-.30,.38),5,.40),((.1,.5,.65),12,.40)]:
        bpy.ops.object.light_add(type='AREA',location=pos);o=bpy.context.object
        o.data.energy=power;o.data.size=size;aim(o,(0,0,.04))
    bpy.ops.object.camera_add()
    cam=bpy.context.object;cam.data.type='ORTHO';cam.data.clip_start=.0002;cam.data.clip_end=10;sc.camera=cam
    def shot(name,direction,target,scale,visible=None,res=(860,630)):
        for k,o in objs.items():o.hide_render=visible is not None and k not in visible
        v=Vector(target);cam.location=v+Vector(direction).normalized()*.9;aim(cam,v)
        cam.data.ortho_scale=scale
        sc.render.resolution_x,sc.render.resolution_y=res;sc.render.resolution_percentage=100
        sc.render.filepath=str(out/(name+'.png'))
        bpy.ops.render.render(write_still=True)
    sc.frame_set(1)
    shot('01_closed',(.69,-1.5,.84),(0,0,.045),.57)
    front=[k for k in objs if (k.startswith(('L0','P01L')) and k.endswith('0'))]
    rear=[k for k in objs if k.startswith(('H0','P01H')) and k.endswith('0')]
    for angle in (0,12,24):
        sc.frame_set(1+angle)
        shot(f'02_latch_{angle:02}',(-1.5,-1.15,.28),(-.149,-.155,.046),.068,front,(650,530))
    for angle in (0,55,105):
        sc.frame_set({0:25,55:80,105:130}[angle])
        shot(f'03_open_{angle:03}',(.72,-1.56,.89),(0,.04,.175),.90)
    sc.frame_set(80)
    shot('04_hinge_055',(-.88,1.35,.65),(-.132,.155,.048),.055,rear,(690,550))
    sc.frame_set(1)
    pose_offsets={}
    for k,obj in objs.items():
        code=refs[k]['code']
        shift={'B01':(0,0,-.04),'B02':(0,0,.23),'B03':(0,0,.07),'B04':(0,-.08,.02)}.get(code)
        if shift is None:
            front=refs[k]['center'][1]<0
            shift=(0,-.043 if front else .045,.03 if refs[k]['motion']=='lid' else -.015)
        pose_offsets[k]=obj.location.copy();obj.location+=Vector(shift)
    shot('05_exploded',(.75,-1.6,.85),(0,0,.13),.79)
    for k,o in objs.items():o.location=pose_offsets[k];o.hide_render=False
    sc.frame_set(1);shot('06_closed_final',(.7,-1.5,.84),(0,0,.045),.57)


if __name__=='__main__':
    main(Path(sys.argv[-1]))
