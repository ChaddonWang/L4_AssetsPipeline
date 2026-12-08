import { createRequire } from 'node:module';
import { readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const here = path.dirname(fileURLToPath(import.meta.url));
// PREVIEW_NODE_MODULES can reuse an installed toolchain; npm install also works.
const require = createRequire(process.env.PREVIEW_NODE_MODULES ? path.join(process.env.PREVIEW_NODE_MODULES, '../package.json') : import.meta.url);
const esbuild = require('esbuild');
const threeDir = path.dirname(path.dirname(require.resolve('three')));
const topologyPlugin = {
  name: 'fbx-original-polygons', setup(build) {
    build.onLoad({ filter: /FBXLoader\.js$/ }, async ({path: filename}) => {
      let contents = await readFile(filename, 'utf8');
      const point = 'const geoInfo = this.parseGeoNode( geoNode, skeleton );';
      if (!contents.includes(point)) throw new Error('FBXLoader changed; review original topology hook.');
      contents = contents.replace(point, `${point}
        const sourcePositions = new Float32BufferAttribute(geoInfo.vertexPositions, 3);
        sourcePositions.applyMatrix4(preTransform);
        const counts = [], indices = [], uv = []; let face = 0, length = 0;
        geoInfo.vertexIndices.forEach((signed, corner) => {
          const index = signed < 0 ? -signed - 1 : signed;
          indices.push(index); length++;
          if (geoInfo.uv?.[0]) uv.push(...getData(corner, face, index, geoInfo.uv[0]));
          if (signed < 0) { counts.push(length); length = 0; face++; }
        });
        geo.userData.sourceTopology = {positions: sourcePositions.array, counts, indices, uv};
      `);
      const ret = 'return new FBXTreeParser( textureLoader, this.manager ).parse( fbxTree );';
      if (!contents.includes(ret)) throw new Error('FBXLoader settings hook changed.');
      contents = contents.replace(ret, `const result = new FBXTreeParser(textureLoader, this.manager).parse(fbxTree);
        result.userData.sourceSettings = fbxTree.GlobalSettings || {};
        return result;`);
      // This is a geometry inspection tool: avoid loading embedded/remote textures.
      contents = contents.replace('const images = this.parseImages();', 'const images = {};');
      contents = contents.replace('const textures = this.parseTextures( images );', 'const textures = new Map();');
      return { contents, loader: 'js', resolveDir: path.dirname(filename) };
    });
  }
};
const test = process.argv.includes('--test');
await esbuild.build({entryPoints:[path.join(here,test?'tests/test_geometry.mjs':'viewer_source.js')], bundle:true, minify:!test,
  outfile:test?path.join(tmpdir(),'nucleus-preview-geometry-test.mjs'):path.join(here,'web/viewer.js'), format:'esm', target:'es2022',
  platform:test?'node':'browser', alias:{three:threeDir}, plugins:[topologyPlugin], legalComments:'eof'});
