import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import path from 'node:path';
import {parseFBX,parseOBJ,analyzeTopology} from '../geometry.js';

const out=process.env.PREVIEW_FBX_FIXTURES;
const artifacts=out?JSON.parse(await readFile(path.join(out,'offline_comparison/manifest.json'),'utf8')).assets:[];
for(const asset of artifacts){
  for(const role of ['sim','low','high']){
    const filename=path.join(out,'delivery',asset.id,'tshirt_'+asset.id.slice(-2),'tshirt_'+role+'.fbx');
    const bytes=await readFile(filename),buffer=bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length);
    const parsed=parseFBX(buffer),actual=analyzeTopology(parsed.parts),expected=asset.models.find(x=>x.id==='ai_'+role);
    for(const key of ['vertices','faces','components','boundaryEdges','nonmanifoldEdges'])assert.equal(actual[key],expected[key],`${asset.id}/${role} ${key}`);
    assert.ok(Math.abs(actual.quads/actual.faces-expected.quadFraction)<1e-10);
    for(let axis=0;axis<3;axis++)assert.ok(Math.abs(actual.bounds.min.toArray()[axis]-expected.bounds[0][axis]*.01)<2e-6);
    if(role!=='sim'){
      assert.equal(actual.uvSegments.length/4,expected.uvPreview.segmentCount);
      assert.ok(actual.segments.length/6<actual.triangles*3, 'Original quad edges are preserved');
    }
    for(const p of parsed.parts)p.geometry.dispose();
    console.log('PASS',asset.id,role,actual.vertices,actual.faces);
  }
}
const quad=parseOBJ('v 0 0 0\nv 100 0 0\nv 100 100 0\nv 0 100 0\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nf -4/-4 -3/-3 -2/-2 -1/-1\n');
const stats=analyzeTopology(quad.parts);
assert.equal(stats.faces,1);assert.equal(stats.quads,1);assert.equal(stats.segments.length/6,4);assert.equal(stats.triangles,2);assert.equal(stats.uvSegments.length/4,4);assert.equal(stats.bounds.max.x,1);
assert.throws(()=>parseOBJ('v 0 0 0\nf 1 2 3'),'Invalid vertex indices must fail');
console.log('PASS OBJ polygon topology, negative indices, UV, cm conversion and bad input');
