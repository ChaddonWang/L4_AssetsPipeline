import * as THREE from 'three';
import { FBXLoader } from 'three/examples/jsm/loaders/FBXLoader.js';

// Convert source coordinates to metres / Y-up, preserving each file's transforms.
function coordinateMatrix(unit, axis, sign = 1) {
  const matrix = new THREE.Matrix4();
  if (axis === 2) matrix.makeRotationX(-sign * Math.PI / 2);
  else if (axis === 0) matrix.makeRotationZ(sign * Math.PI / 2);
  else if (sign < 0) matrix.makeRotationX(Math.PI);
  return matrix.premultiply(new THREE.Matrix4().makeScale(unit, unit, unit));
}

function garmentMeshRole(mesh) {
  const ancestors=[];
  for(let parent=mesh.parent;parent;parent=parent.parent)ancestors.push(parent.name.toLowerCase());
  if(ancestors.some(name=>name==='group_bindmesh'||name==='group_posemesh'))return null;
  const suffix=(mesh.userData.originalName||mesh.name).toLowerCase().match(/(?:^|[_ -])(sim|low|high)$/)?.[1];
  // Older deliveries include meshes ending in _low in the visual group.
  if(suffix)return suffix;
  for(const name of ancestors){
    if(name==='group_simmesh')return 'sim';
    if(name==='group_low')return 'low';
    if(name==='group_viusalmesh'||name==='group_visualmesh')return 'high';
  }
  return null;
}

export function parseFBX(buffer,splitRoles=false) {
  const object = new FBXLoader().parse(buffer, '');
  object.updateMatrixWorld(true);
  const settings = object.userData.sourceSettings || {};
  const unit = Number(settings.UnitScaleFactor?.value ?? 1) * .01;
  const axis = Number(settings.UpAxis?.value ?? 1);
  const sign = Number(settings.UpAxisSign?.value ?? 1);
  const conversion = coordinateMatrix(unit, axis, sign);
  const parts = [];
  const roles = {sim:[],low:[],high:[]};
  object.traverse(child => {
    if (!child.isMesh) return;
    const role = splitRoles ? garmentMeshRole(child) : null;
    if (splitRoles && !role) return;
    const source = child.geometry.userData.sourceTopology;
    if (!source) throw new Error('FBX 缺少原始多边形信息，请重新构建 viewer.js');
    const matrix = conversion.clone().multiply(child.matrixWorld);
    const geometry = child.geometry.clone().applyMatrix4(matrix);
    const points = new THREE.BufferAttribute(new Float32Array(source.positions), 3).applyMatrix4(matrix).array;
    const part={geometry, points, counts:source.counts, indices:source.indices, uv:source.uv};
    if (splitRoles) roles[role].push(part);
    else parts.push(part);
  });
  const disposed = new Set();
  object.traverse(child => {
    if (child.geometry && !disposed.has(child.geometry)) {disposed.add(child.geometry); child.geometry.dispose();}
    for (const material of Array.isArray(child.material) ? child.material : child.material ? [child.material] : []) material.dispose();
  });
  if (!parts.length && !Object.values(roles).some(group=>group.length)) throw new Error('FBX 中没有可预览的多边形网格');
  const sourceInfo=`FBX · ${unit === .01 ? 'cm' : unit === 1 ? 'm' : unit + ' m/unit'} · ${['X','Y','Z'][axis]}-up`;
  return splitRoles ? {roles,sourceInfo} : {parts,sourceInfo};
}

function faceTriangles(points, face) {
  if (face.length === 3) return [[0,1,2]];
  const vertices = face.map(i => new THREE.Vector3().fromArray(points, i * 3));
  const normal = new THREE.Vector3();
  for (let i=0; i<vertices.length; i++) {
    const p=vertices[i], q=vertices[(i+1)%vertices.length];
    normal.x += (p.y-q.y)*(p.z+q.z); normal.y += (p.z-q.z)*(p.x+q.x); normal.z += (p.x-q.x)*(p.y+q.y);
  }
  const n = normal.toArray().map(Math.abs), drop = n.indexOf(Math.max(...n));
  const polygon = vertices.map(v => drop===0 ? new THREE.Vector2(v.y,v.z) : drop===1 ? new THREE.Vector2(v.x,v.z) : new THREE.Vector2(v.x,v.y));
  const triangles = THREE.ShapeUtils.triangulateShape(polygon, []);
  if (!triangles.length) throw new Error('OBJ 中存在无法三角化的多边形');
  return triangles;
}

export function parseOBJ(text) {
  const points=[], texcoords=[], counts=[], indices=[], uv=[], triangles=[];
  let allUV=true;
  for (const raw of text.split(/\r?\n/)) {
    const line=raw.trim();
    if (!line || line[0]==='#') continue;
    const [type,...items]=line.split(/\s+/);
    if (type==='v') points.push(...items.slice(0,3).map(Number));
    else if (type==='vt') texcoords.push(items.slice(0,2).map(Number));
    else if (type==='f') {
      const face=[];
      for (const item of items) {
        if(item.startsWith('#')) break;
        const [vi,ti]=item.split('/').map(Number);
        const index=vi<0 ? points.length/3+vi : vi-1;
        if(!Number.isInteger(index)||index<0||index>=points.length/3) throw new Error('OBJ 面顶点索引无效');
        face.push(index);
        const t=ti<0?texcoords.length+ti:ti-1;
        if(Number.isInteger(t)&&texcoords[t]) uv.push(...texcoords[t]); else {uv.push(0,0);allUV=false;}
      }
      if(face.length<3) throw new Error('OBJ 中存在少于三个顶点的面');
      counts.push(face.length); indices.push(...face);
      for(const tri of faceTriangles(points,face)) for(const j of tri) triangles.push(face[j]);
    }
  }
  if(!counts.length) throw new Error('OBJ 中没有多边形面');
  // OBJ has no standard unit/up-axis metadata. The library's convention is cm/Y.
  const positions=new Float32Array(points.map(x=>x*.01));
  const geometry=new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions,3));
  geometry.setIndex(triangles);geometry.computeVertexNormals();
  return {parts:[{geometry,points:positions,counts,indices,uv:allUV?uv:[]}],sourceInfo:'OBJ · 按库约定 cm / Y-up'};
}

export function analyzeTopology(parts) {
  const bounds=new THREE.Box3(), segments=[], boundary=[], nonmanifold=[], uvSegments=[];
  let vertices=0,faces=0,quads=0,components=0,boundaryEdges=0,nonmanifoldEdges=0,triangles=0;
  for(const part of parts) {
    const {points,counts,indices,uv}=part;
    if(!Array.from(points).every(Number.isFinite)) throw new Error('模型包含无效顶点坐标');
    const n=points.length/3,parent=new Int32Array(n);for(let i=0;i<n;i++)parent[i]=i;
    function find(i){while(parent[i]!==i){parent[i]=parent[parent[i]];i=parent[i];}return i;}
    function union(a,b){const x=find(a),y=find(b);if(x!==y)parent[y]=x;}
    const edges=new Map(),used=new Set();let cursor=0;
    for(const count of counts){
      if(count<3||cursor+count>indices.length) throw new Error('模型多边形索引长度无效');
      for(let j=0;j<count;j++){
        const a=indices[cursor+j],b=indices[cursor+(j+1)%count];
        if(a<0||b<0||a>=n||b>=n)throw new Error('模型顶点索引越界');
        used.add(a);used.add(b);union(a,b);
        const lo=Math.min(a,b),hi=Math.max(a,b),key=lo*n+hi;
        if(edges.has(key))edges.get(key).count++;else edges.set(key,{a:lo,b:hi,count:1});
        if(uv?.length===indices.length*2)uvSegments.push(uv[(cursor+j)*2],uv[(cursor+j)*2+1],uv[(cursor+(j+1)%count)*2],uv[(cursor+(j+1)%count)*2+1]);
      }
      cursor+=count;faces++;if(count===4)quads++;
    }
    if(cursor!==indices.length)throw new Error('模型多边形与索引数量不一致');
    vertices+=n;components+=new Set([...used].map(find)).size;
    const v=new THREE.Vector3();for(let i=0;i<n;i++)bounds.expandByPoint(v.fromArray(points,i*3));
    for(const {a,b,count} of edges.values()){
      const line=[points[a*3],points[a*3+1],points[a*3+2],points[b*3],points[b*3+1],points[b*3+2]];
      segments.push(...line);if(count===1){boundary.push(...line);boundaryEdges++;}if(count>2){nonmanifold.push(...line);nonmanifoldEdges++;}
    }
    triangles+=(part.geometry.index?.count??part.geometry.attributes.position.count)/3;
  }
  if(bounds.isEmpty())throw new Error('模型包围盒为空');
  return {bounds,segments:new Float32Array(segments),boundary:new Float32Array(boundary),nonmanifold:new Float32Array(nonmanifold),uvSegments:new Float32Array(uvSegments),vertices,faces,quads,components,boundaryEdges,nonmanifoldEdges,triangles};
}
