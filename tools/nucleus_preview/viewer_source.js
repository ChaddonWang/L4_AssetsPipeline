import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { parseFBX, parseOBJ, analyzeTopology } from './geometry.js';

const $=id=>document.getElementById(id), roles=['sim','low','high'];
const titles={sim:'SIM',low:'VISUAL LOW',high:'VISUAL HIGH',raw:'RAW',model:'模型'};
const subtitles={sim:'仿真网格',low:'低模视觉网格',high:'高模视觉网格',raw:'原始模型',model:'源网格'};
const panels=[], state={root:'',assets:[],current:null,signature:'',generation:0,loading:0,overrides:new Map(),busy:false,modelLoading:false,showRaw:false,directRole:null};
const cachedFiles=new Map(), rawSources=new Map();
const bounds=new THREE.Box3(),center=new THREE.Vector3(),size=new THREE.Vector3();
let dirty=true,syncing=false,focused=null,radius=1,pollTimer=null,scanAbort=null,loadAbort=null,browserGeneration=0;
let config;
const fmt=n=>n.toLocaleString('en-US');
function message(text,error=false){$('message').hidden=!text;$('message').textContent=text;$('message').dataset.error=String(error);}
function connection(text,status){$('connection').textContent=text;$('connection').dataset.state=status;}
async function getJSON(url,signal){const r=await fetch(url,{cache:'no-store',signal});const result=await r.json();if(!r.ok)throw new Error(result.error||`请求失败 ${r.status}`);return result;}
function displayPath(path){return path.startsWith('omniverse://')?decodeURI(path):path;}
function api(endpoint,path,extra={}){return '/api/'+endpoint+'?'+new URLSearchParams({path,...extra});}
function save(key,value){if(config?.embedded)return;try{localStorage.setItem('nucleus-preview.'+key,value);}catch{}}
function saved(key){if(config?.embedded)return null;try{return localStorage.getItem('nucleus-preview.'+key);}catch{return null;}}
function invalidate(){dirty=true;}

function lines(array,color){const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(array,3));return new THREE.LineSegments(geometry,new THREE.LineBasicMaterial({color,transparent:true,opacity:.65,depthWrite:false}));}
function disposeGroup(group){if(!group)return;const materials=new Set(),geometries=new Set();group.traverse(o=>{if(o.geometry)geometries.add(o.geometry);for(const m of Array.isArray(o.material)?o.material:o.material?[o.material]:[])materials.add(m);});for(const g of geometries)g.dispose();for(const m of materials)m.dispose();}
function syncFrom(source){if(syncing||!$('sync').checked)return;syncing=true;for(const p of panels){if(p===source)continue;p.camera.position.copy(source.camera.position);p.camera.quaternion.copy(source.camera.quaternion);p.camera.up.copy(source.camera.up);p.camera.zoom=source.camera.zoom;p.controls.target.copy(source.controls.target);p.camera.updateProjectionMatrix();p.controls.update();}syncing=false;invalidate();}
function makePanel(row,slot,container){
  const card=document.createElement('section');card.className='model';
  card.innerHTML=`<div class="modelhead"><div><h3></h3><p></p></div><button class="enlarge">放大</button></div><div class="viewport"><div class="panelstate">等待选择资产</div><div class="axislegend">Y ↑ · 统一米制</div></div><div class="stats-with-uv"><div class="stats-list"></div><button class="uv-preview" disabled aria-label="放大原始多边形 UV"><canvas width="240" height="220"></canvas><div class="uv-caption">无 UV 数据</div></button></div><div class="modelsource">尚未读取文件</div>`;
  container.appendChild(card);
  const viewport=card.querySelector('.viewport'),renderer=new THREE.WebGLRenderer({antialias:true,preserveDrawingBuffer:true});
  renderer.setClearColor(0x202b36);renderer.setPixelRatio(Math.min(devicePixelRatio||1,1.5));renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.domElement.tabIndex=0;viewport.prepend(renderer.domElement);
  const scene=new THREE.Scene(),camera=new THREE.OrthographicCamera(-1,1,1,-1,.001,100);
  const controls=new OrbitControls(camera,renderer.domElement);controls.enableDamping=false;controls.minZoom=.1;controls.maxZoom=60;
  scene.add(new THREE.HemisphereLight(0xe6f3ff,0x576b7b,2.5));
  for(const [color,intensity,position] of [[0xffffff,2.1,[1,2,3]],[0xa4bed4,1,[-2,0,-2]]]){const light=new THREE.DirectionalLight(color,intensity);light.position.fromArray(position);scene.add(light);}
  const panel={key:row.id+':'+slot,rowId:row.id,slot,card,viewport,renderer,scene,camera,controls,group:null,info:null,file:null};panels.push(panel);
  setPanelRole(panel,slot);
  controls.addEventListener('change',()=>{invalidate();syncFrom(panel);});
  renderer.domElement.addEventListener('dblclick',()=>setView('front'));
  renderer.domElement.addEventListener('webglcontextlost',e=>{e.preventDefault();if(card.isConnected)message('WebGL 上下文丢失，请重新载入页面。',true);});
  card.querySelector('.enlarge').addEventListener('click',()=>focus(panel.key));
  card.querySelector('.uv-preview').addEventListener('click',()=>{drawUV($('uv-large'),panel.info.uvSegments);$('uv-dialog').showModal();});
  panelStatus(panel,'等待选择资产');return panel;
}
function setPanelRole(panel,role){
  panel.role=role;
  panel.card.dataset.role=role;
  panel.card.querySelector('h3').textContent=titles[role];
  panel.card.querySelector('.modelhead p').textContent=subtitles[role];
  panel.renderer.domElement.setAttribute('aria-label',titles[role]+'：拖动旋转、滚轮缩放');
}
function panelStatus(panel,text){panel.card.querySelector('.panelstate').textContent=text;panel.card.querySelector('.panelstate').hidden=!text;}
function visiblePanels(){return focused?panels.filter(p=>p.key===focused):panels;}
function methodsFor(asset){return asset?.methods??[{id:'legacy',label:'',models:asset?.models??{}}];}
function singleRole(asset){return asset?.singleRole??state.directRole;}
function setPanels(asset){
  const rows=methodsFor(asset),role=singleRole(asset),slots=role?[role]:roles;
  const next=rows.flatMap(row=>slots.map(slot=>row.id+':'+slot));
  const container=$('models');
  if(panels.length!==next.length||panels.some((p,i)=>p.key!==next[i])){
    if(focused)focus(focused);
    container.replaceChildren();
    for(const p of panels.splice(0)){clearPanel(p);p.controls.dispose();p.renderer.dispose();p.renderer.forceContextLoss();}
    for(const row of rows){
      const section=document.createElement('section'),heading=document.createElement('h3'),cards=document.createElement('div');
      section.className='method-row';section.dataset.method=row.id;
      heading.className='method-title';heading.hidden=rows.length===1;
      cards.className='method-cards';section.append(heading,cards);container.append(section);
      for(const slot of slots)makePanel(row,slot,cards);
    }
  }
  [...container.children].forEach((section,i)=>{section.querySelector('.method-title').textContent=rows[i].label;});
  container.classList.toggle('multiple',rows.length>1);
  document.body.classList.toggle('single-model',!!role);
  document.body.classList.toggle('direct-model',!!state.directRole);
  $('show-raw').disabled=!asset||!!role;
  $('show-raw').setAttribute('aria-pressed',String(!!asset&&!role&&state.showRaw));
}
function focus(key){focused=focused===key?null:key;$('models').classList.toggle('focus',!!focused);for(const p of panels){p.card.classList.toggle('focused',p.key===focused);p.card.querySelector('.enlarge').textContent=focused===p.key?'返回对照':'放大';}requestAnimationFrame(resize);}
function resize(){
  const visible=visiblePanels();let aspect=Infinity;
  for(const p of visible){const r=p.viewport.getBoundingClientRect();if(r.height&&r.width)aspect=Math.min(aspect,r.width/r.height);}
  if(!Number.isFinite(aspect))return;
  const half=Math.max(size.y/2,size.x/(2*aspect),size.z/2,.01)*1.12;
  for(const p of visible){const r=p.viewport.getBoundingClientRect(),a=r.width/r.height;p.renderer.setSize(r.width,r.height,false);Object.assign(p.camera,{left:-half*a,right:half*a,top:half,bottom:-half,far:Math.max(100,radius*20)});p.camera.updateProjectionMatrix();}
  invalidate();
}
function setView(name){
  const direction={front:[0,0,1],back:[0,0,-1],left:[-1,0,0],oblique:[.62,.18,1]}[name]||[0,0,1];syncing=true;
  for(const p of panels){p.controls.target.set(0,0,0);p.camera.position.fromArray(direction).normalize().multiplyScalar(Math.max(radius*2,.1));p.camera.up.set(0,1,0);p.camera.lookAt(0,0,0);p.camera.zoom=1;p.controls.update();}
  syncing=false;document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b.dataset.view===name));resize();
}
function appearance(){
  for(const p of panels){if(!p.group)continue;const mode=$('mode').value;
    for(const mesh of p.surfaces)mesh.material=mode==='wire'?p.hiddenMaterial:p.surfaceMaterial;
    p.edges.visible=mode!=='surface';p.edges.material.color.set(mode==='wire'?0xc3dbe5:0x15303c);p.edges.material.opacity=p.role==='sim'?.55:.8;
    p.boundary.visible=$('boundaries').checked;p.nonmanifold.visible=$('nonmanifold').checked;
  }invalidate();
}
function render(){if(dirty){dirty=false;for(const p of visiblePanels())p.renderer.render(p.scene,p.camera);}requestAnimationFrame(render);}
function drawUV(canvas,segments){
  const ctx=canvas.getContext('2d'),w=canvas.width,h=canvas.height;ctx.fillStyle='#111a22';ctx.fillRect(0,0,w,h);
  if(!segments?.length)return;
  let minU=0,minV=0,maxU=1,maxV=1;
  for(let i=0;i<segments.length;i+=2){minU=Math.min(minU,segments[i]);maxU=Math.max(maxU,segments[i]);minV=Math.min(minV,segments[i+1]);maxV=Math.max(maxV,segments[i+1]);}
  const scale=Math.min(w,h)*.88/Math.max(maxU-minU,maxV-minV),cx=(minU+maxU)/2,cy=(minV+maxV)/2;
  const x=u=>w/2+(u-cx)*scale,y=v=>h/2-(v-cy)*scale;
  ctx.strokeStyle='#394f62';ctx.lineWidth=Math.max(1,w/800);ctx.strokeRect(x(0),y(1),scale,scale);
  ctx.strokeStyle='#98cbd8';ctx.lineWidth=w>500?.8:.55;
  // Keep each canvas path small enough for large raw meshes in Qt Chromium.
  const chunk=32768*4;
  for(let start=0;start<segments.length;start+=chunk){
    ctx.beginPath();
    const end=Math.min(start+chunk,segments.length);
    for(let i=start;i<end;i+=4){ctx.moveTo(x(segments[i]),y(segments[i+1]));ctx.lineTo(x(segments[i+2]),y(segments[i+3]));}
    ctx.stroke();
  }
}
function buildGroup(parsed){
  const info=analyzeTopology(parsed.parts),group=new THREE.Group();
  const surfaceMaterial=new THREE.MeshStandardMaterial({color:0x86a3b4,roughness:.84,side:THREE.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});
  const hiddenMaterial=new THREE.MeshBasicMaterial({color:0x202b36,side:THREE.DoubleSide,polygonOffset:true,polygonOffsetFactor:1,polygonOffsetUnits:1});
  const surfaces=[];
  for(const part of parsed.parts){if(!part.geometry.attributes.normal)part.geometry.computeVertexNormals();const mesh=new THREE.Mesh(part.geometry,surfaceMaterial);surfaces.push(mesh);group.add(mesh);}
  const edges=lines(info.segments,0x15303c),boundary=lines(info.boundary,0xff8272),nonmanifold=lines(info.nonmanifold,0xf0c475);boundary.renderOrder=2;nonmanifold.renderOrder=3;group.add(edges,boundary,nonmanifold);
  return {group,info,sourceInfo:parsed.sourceInfo,surfaces,surfaceMaterial,hiddenMaterial,edges,boundary,nonmanifold};
}
function clearPanel(panel){
  if(panel.group){panel.scene.remove(panel.group);disposeGroup(panel.group);panel.hiddenMaterial.dispose();panel.surfaceMaterial.dispose();}
  Object.assign(panel,{group:null,info:null,file:null,surfaces:null,edges:null,boundary:null,nonmanifold:null,
    hiddenMaterial:null,surfaceMaterial:null});
  panel.card.querySelector('.stats-list').replaceChildren();panel.card.querySelector('.modelsource').textContent='未找到匹配文件';
  panel.card.querySelector('.uv-preview').disabled=true;panel.card.querySelector('.uv-caption').textContent='无 UV 数据';drawUV(panel.card.querySelector('.uv-preview canvas'),[]);
}
function chosen(model,key){
  if(!model)return null;
  const choice=model.alternatives.find(file=>file.path===state.overrides.get(key));
  return choice ? {...model,...choice} : model;
}
function assetVersion(asset){
  const versions=methodsFor(asset).map(row=>[row.id,Object.entries(row.models).map(([role,model])=>{
    const file=chosen(model,asset.id+':'+row.id+':'+role);
    return [role,file.path,file.version];
  })]);
  const role=singleRole(asset),showRaw=!role&&state.showRaw;
  const raw=showRaw&&chosen(rawSources.get(asset.id),asset.id+':raw');
  return JSON.stringify([versions,showRaw,raw&&[raw.path,raw.version],role]);
}
function updatePanel(panel,built,file,model,choiceKey,asset){
  clearPanel(panel);Object.assign(panel,built,{file});panel.scene.add(panel.group);panelStatus(panel,'');
  const stats=[['顶点',fmt(built.info.vertices)],['多边形',fmt(built.info.faces)],['四边面',(built.info.quads/built.info.faces*100).toFixed(2)+'%'],['连通域',fmt(built.info.components)],['开口边',fmt(built.info.boundaryEdges)],['非流形边',fmt(built.info.nonmanifoldEdges)]];
  for(const [label,value]of stats){const row=document.createElement('div');row.className='statrow';const name=document.createElement('span'),number=document.createElement('strong');name.textContent=label;number.textContent=value;row.append(name,number);panel.card.querySelector('.stats-list').appendChild(row);}
  const source=panel.card.querySelector('.modelsource'),alternatives=model.alternatives;source.replaceChildren();
  if(alternatives.length>1){const select=document.createElement('select');select.className='file-choice';select.setAttribute('aria-label',titles[panel.role]+' 源文件');for(const candidate of alternatives){const o=document.createElement('option');o.value=candidate.path;o.textContent=candidate.name;o.selected=candidate.path===file.path;select.appendChild(o);}select.addEventListener('change',()=>{state.overrides.set(choiceKey,select.value);loadAsset(asset.id,true);});source.appendChild(select);}
  const text=document.createElement('div');text.textContent=file.name+' · '+built.sourceInfo;text.title=file.path;source.appendChild(text);
  const uv=panel.card.querySelector('.uv-preview');uv.disabled=!built.info.uvSegments.length;panel.card.querySelector('.uv-caption').textContent=built.info.uvSegments.length?'UV · 点击放大':'无 UV 数据';drawUV(uv.querySelector('canvas'),built.info.uvSegments);
}

async function readModel(file,signal){
  const embedded=config.embedded;
  const cached=cachedFiles.get(file.path);
  if(embedded&&cached?.version===file.version)return cached.buffer;
  const response=await fetch(api('file',file.path),{cache:embedded?'no-store':'no-cache',signal});
  if(!response.ok){const error=await response.json();throw new Error(error.error||response.status);}
  const buffer=await response.arrayBuffer();
  if(embedded&&!signal.aborted)cachedFiles.set(file.path,{version:file.version,buffer});
  return buffer;
}

async function rawOptions(asset,signal){
  if(!rawSources.has(asset.id)){
    const {model}=await getJSON('/api/raw?'+new URLSearchParams({asset:asset.id}),signal);
    if(signal.aborted)return null;
    rawSources.set(asset.id,model);
  }
  return rawSources.get(asset.id);
}

function sourceParts(file,buffer,decoded){
  if(!file.meshRole)return file.name.toLowerCase().endsWith('.fbx')?parseFBX(buffer):parseOBJ(new TextDecoder().decode(buffer));
  if(!decoded.has(file.path)){
    try{decoded.set(file.path,parseFBX(buffer,true));}
    catch(error){decoded.set(file.path,{error});}
  }
  const source=decoded.get(file.path);
  if(source.error)throw source.error;
  const parts=source.roles[file.meshRole];
  delete source.roles[file.meshRole];
  return {parts,sourceInfo:source.sourceInfo};
}

async function loadAsset(id,keepCamera=false,force=false){
  const asset=state.assets.find(a=>a.id===id);if(!asset)return;
  setPanels(asset);
  const isSame=state.current?.id===id;
  if(config.embedded&&isSame&&!keepCamera&&(state.modelLoading||state.current.loadedVersion===assetVersion(asset)))return;
  loadAbort?.abort();loadAbort=new AbortController();const signal=loadAbort.signal,ticket=++state.loading;
  state.modelLoading=true;
  state.current={...asset,loadedVersion:null};save('selected',id);renderMenu();
  $('asset-title').textContent=asset.label;$('asset-folder').textContent=displayPath(asset.folder);$('savepng').disabled=true;
  $('load-status').textContent='正在读取源模型…';
  if(!isSame)for(const panel of panels){clearPanel(panel);panelStatus(panel,'正在读取…');}
  const rows=new Map(methodsFor(asset).map(row=>[row.id,row]));
  const rawPanel=state.showRaw&&!singleRole(asset)&&panels[0];
  let raw=null,rawError=null;
  if(rawPanel){
    if(rawPanel.role!=='raw'){clearPanel(rawPanel);setPanelRole(rawPanel,'raw');panelStatus(rawPanel,'正在读取 RAW…');}
    try{raw=await rawOptions(asset,signal);}catch(error){rawError=error;}
  }
  if(ticket!==state.loading||signal.aborted)return;
  const downloads=new Map();
  const results=await Promise.all(panels.map(async panel=>{
    const role=panel===rawPanel?'raw':panel.slot;
    if(panel.role!==role){clearPanel(panel);setPanelRole(panel,role);}
    const model=panel===rawPanel?raw:rows.get(panel.rowId).models[role];
    const choiceKey=asset.id+':'+(panel===rawPanel?'raw':panel.key);
    const file=chosen(model,choiceKey);
    if(role==='raw'&&rawError)return {panel,error:rawError};
    if(!file)return {panel,missing:role==='raw'?'此资产没有可预览的 RAW 文件':`此资产没有 ${titles[role]} 文件`};
    if(!force&&panel.file?.path===file.path&&panel.file.version===file.version)return {panel,unchanged:true};
    if(!panel.group)panelStatus(panel,'正在读取 '+titles[role]+'…');
    if(!downloads.has(file.path))downloads.set(file.path,readModel(file,signal));
    try{return {panel,model,choiceKey,file,buffer:await downloads.get(file.path)};}
    catch(error){return {panel,error};}
  }));
  if(ticket!==state.loading||signal.aborted)return;
  const failures=[];
  const decoded=new Map();
  try{
    for(const {panel,model,choiceKey,file,buffer,error,missing,unchanged} of results){
      if(unchanged)continue;
      if(missing){clearPanel(panel);panelStatus(panel,missing);continue;}
      let parsed;
      try{
        if(error)throw error;
        parsed=sourceParts(file,buffer,decoded);
        if(parsed.parts.length)updatePanel(panel,buildGroup(parsed),file,model,choiceKey,asset);
        else{clearPanel(panel);panelStatus(panel,`此方法没有 ${titles[panel.role]} 网格`);}
      }catch(e){
        for(const part of parsed?.parts??[])part.geometry.dispose();
        failures.push(titles[panel.role]+': '+e.message);
        panelStatus(panel,panel.group?'更新失败，保留上次画面\n'+e.message:'读取失败\n'+e.message);
      }
      await new Promise(requestAnimationFrame);if(ticket!==state.loading)return;
    }
  }finally{
    for(const source of decoded.values())for(const parts of Object.values(source.roles??{}))for(const part of parts)part.geometry.dispose();
  }
  bounds.makeEmpty();for(const p of panels)if(p.info)bounds.union(p.info.bounds);
  if(!bounds.isEmpty()){bounds.getCenter(center);bounds.getSize(size);radius=Math.max(size.length(),.01);for(const p of panels)if(p.group)p.group.position.copy(center).negate();}
  if(!isSame||!keepCamera)setView('front');else resize();appearance();
  const loaded=panels.filter(p=>p.group).length;$('savepng').disabled=!loaded;
  $('load-status').textContent=`已预览 ${loaded} / ${panels.length} · 左键旋转 · 滚轮缩放 · 右键平移`;
  state.current.loadedVersion=failures.length?null:assetVersion(asset);state.modelLoading=false;
  if(failures.length)message(failures.join('\n'),true);else message('');invalidate();
}

function renderMenu(){
  const filter=$('asset-filter').value.trim().toLowerCase(),nav=$('assets');nav.replaceChildren();
  const visible=filter?state.assets.filter(asset=>{
    const files=methodsFor(asset).flatMap(row=>Object.values(row.models).flatMap(model=>
      model.alternatives.flatMap(file=>[file.name,displayPath(file.path)])));
    return [asset.label,displayPath(asset.folder),...files].some(value=>value.toLowerCase().includes(filter));
  }):state.assets;
  for(const asset of visible){const b=document.createElement('button');b.classList.toggle('active',asset.id===state.current?.id);b.setAttribute('aria-pressed',String(asset.id===state.current?.id));
    const title=document.createElement('strong');title.textContent=asset.label;const path=document.createElement('small');path.textContent=displayPath(asset.folder).replace(displayPath(state.root),'').replace(/^[\\/]/,'')||'当前文件夹';
    const badges=document.createElement('div');badges.className='role-badges';const modelRole=singleRole(asset);
    for(const role of modelRole?[modelRole]:roles){const tag=document.createElement('span');tag.textContent=titles[role];tag.classList.toggle('missing',!asset.models[role]);badges.appendChild(tag);}b.append(title,path,badges);b.addEventListener('click',()=>loadAsset(asset.id));nav.appendChild(b);
  }$('asset-count').textContent=state.assets.length;$('empty-list').hidden=visible.length>0;$('empty-list').textContent=filter?'没有匹配的资产':'未找到可预览的服装网格。';
}
function schedulePoll(){if(config.embedded)return;clearTimeout(pollTimer);pollTimer=setTimeout(()=>{if($('auto-refresh').checked&&!document.hidden)refresh(false);else schedulePoll();},(config.pollSeconds||5)*1000);}
async function refresh(force=false){
  if(!state.root)return;if(state.busy){schedulePoll();return;}
  state.busy=true;const generation=state.generation;scanAbort=new AbortController();
  if(force)connection('正在扫描…','busy');$('refresh').disabled=true;
  try{
    const data=await getJSON(api('scan',state.root,{depth:$('depth').value}),scanAbort.signal);
    if(generation!==state.generation)return;
    if(config.embedded&&force){cachedFiles.clear();rawSources.clear();}
    state.directRole=data.singleRole??null;
    const changed=state.signature!==data.signature;state.assets=data.assets;state.signature=data.signature;if(changed)renderMenu();
    connection(state.root.startsWith('omniverse://')?'Nucleus 已连接':'本机目录已连接','ok');$('update-time').textContent='最近检查 '+new Date().toLocaleTimeString('zh-CN',{hour12:false});
    $('warnings').hidden=!data.warnings.length;$('warnings').querySelector('div').textContent=data.warnings.join('\n');
    let asset=state.assets.find(a=>a.id===state.current?.id);
    if(!asset){asset=state.assets.find(a=>a.id===saved('selected'))||state.assets[0];if(asset)await loadAsset(asset.id);else {loadAbort?.abort();state.loading++;state.modelLoading=false;state.current=null;setPanels();for(const p of panels){clearPanel(p);setPanelRole(p,p.slot);panelStatus(p,'未找到匹配网格');}$('asset-title').textContent='此目录暂无可预览资产';$('asset-folder').textContent=displayPath(state.root);$('savepng').disabled=true;message('请选择包含服装网格的目录。');}}
    else if((force||state.current.loadedVersion!==assetVersion(asset))&&(!state.modelLoading||config.embedded))await loadAsset(asset.id,true,force);
  }catch(e){if(e.name!=='AbortError'&&generation===state.generation){connection(config.embedded?'连接失败':'连接失败 · 自动重试','error');message(e.message+(config.embedded?'。点击「立即刷新」重试。':'。已有预览保留；恢复连接后自动更新。'),true);}}
  finally{if(generation===state.generation){state.busy=false;$('refresh').disabled=false;schedulePoll();}}
}
async function connect(){
  clearTimeout(pollTimer);scanAbort?.abort();loadAbort?.abort();state.generation++;state.loading++;state.busy=false;state.modelLoading=false;state.current=null;state.signature='';
  state.root=$('root-path').value.trim();save('root',state.root);save('depth',$('depth').value);message('');await refresh(true);
}

let browserPath='',browserParent='';
async function browse(path){
  const ticket=++browserGeneration;$('browser-status').textContent='正在读取目录…';$('choose-folder').disabled=true;$('folder-list').replaceChildren();
  try{const data=await getJSON(api('browse',path));if(ticket!==browserGeneration)return;browserPath=data.path;browserParent=data.parent;$('browser-path').value=displayPath(data.path);$('parent-folder').disabled=data.path===data.parent;
    const folders=data.entries.filter(e=>e.directory),files=data.entries.filter(e=>!e.directory&&/\.(fbx|obj)$/i.test(e.name));
    $('browser-status').textContent=`${folders.length} 个子目录 · ${files.length} 个 FBX / OBJ 文件`;
    for(const entry of folders){const b=document.createElement('button');b.textContent='▣  '+entry.name;b.addEventListener('click',()=>browse(entry.path));$('folder-list').appendChild(b);}
    for(const entry of files){const row=document.createElement('div');row.className='file-row';row.textContent=entry.name+' · '+(entry.size/1024/1024).toFixed(2)+' MB';$('folder-list').appendChild(row);}
    if(!folders.length&&!files.length)$('browser-status').textContent='空目录，或没有支持的模型文件';$('choose-folder').disabled=false;
  }catch(e){if(ticket===browserGeneration)$('browser-status').textContent=e.message;}
}
function exportPNG(){
  const list=visiblePanels(),columns=Math.min(3,list.length),w=600,h=860,canvas=document.createElement('canvas');
  canvas.width=w*columns;canvas.height=h*Math.ceil(list.length/columns);
  const ctx=canvas.getContext('2d');ctx.fillStyle='#202b36';ctx.fillRect(0,0,canvas.width,canvas.height);
  const labels=new Map(methodsFor(state.current).map(row=>[row.id,row.label]));
  for(const [i,p]of list.entries()){
    const x=(i%columns)*w,y=Math.floor(i/columns)*h;
    p.renderer.render(p.scene,p.camera);
    ctx.fillStyle='#e7eff6';ctx.font='600 23px sans-serif';ctx.fillText(titles[p.role],x+20,y+38);
    ctx.fillStyle='#b9cad7';ctx.font='16px sans-serif';
    ctx.fillText(p.info?fmt(p.info.vertices)+' 顶点 / '+fmt(p.info.faces)+' 多边形':'无模型',x+20,y+68);
    const image=p.renderer.domElement,scale=Math.min((w-16)/image.width,680/image.height);
    ctx.drawImage(image,x+(w-image.width*scale)/2,y+90+(680-image.height*scale)/2,image.width*scale,image.height*scale);
    ctx.fillText((labels.get(p.rowId)||state.current?.label||'')+' · 统一尺度 · m / Y-up',x+20,y+810);
  }
  const link=$('download-png');link.download=(state.current?.label||'asset')+'_comparison.png';link.href=canvas.toDataURL('image/png');$('export-image').src=link.href;$('export-dialog').showModal();
}

async function init(){
  if(location.protocol==='file:')throw new Error('请先运行预览启动脚本（Linux: start.sh，Windows: start.bat），再打开 http://127.0.0.1:8778。');
  config=await getJSON('/api/config');
  if(config.embedded){
    document.body.classList.add('embedded');
    document.title='OmniLibPreview';
    $('auto-refresh').checked=false;
    $('auto-refresh').closest('label').hidden=true;
    $('show-raw').hidden=false;
    $('show-raw').disabled=true;
    $('show-raw').addEventListener('click',()=>{
      if(!state.current)return;
      state.showRaw=!state.showRaw;
      $('show-raw').setAttribute('aria-pressed',String(state.showRaw));
      loadAsset(state.current.id,true);
    });
    $('asset-title').textContent='正在读取 OmniPath…';
    $('asset-folder').textContent=displayPath(config.defaultRoot);
    $('empty-list').textContent='等待扫描';
  }else setPanels();
  render();
  $('root-path').value=saved('root')||config.defaultRoot;$('depth').value=saved('depth')||'3';
  $('connect').addEventListener('click',connect);$('root-path').addEventListener('keydown',e=>{if(e.key==='Enter')connect();});$('refresh').addEventListener('click',()=>refresh(true));$('depth').addEventListener('change',()=>{save('depth',$('depth').value);refresh(true);});
  $('auto-refresh').addEventListener('change',schedulePoll);$('asset-filter').addEventListener('input',renderMenu);
  $('browse').addEventListener('click',()=>{$('folder-dialog').showModal();browse($('root-path').value||config.defaultRoot);});
  $('close-browser').addEventListener('click',()=>{$('folder-dialog').close();browserGeneration++;});$('browser-go').addEventListener('click',()=>browse($('browser-path').value));$('browser-path').addEventListener('keydown',e=>{if(e.key==='Enter')browse($('browser-path').value);});
  $('parent-folder').addEventListener('click',()=>browse(browserParent));$('local-folder').addEventListener('click',()=>browse(config.localRoot));$('nucleus-folder').addEventListener('click',()=>browse(config.defaultRoot));
  $('choose-folder').addEventListener('click',()=>{$('root-path').value=browserPath;$('folder-dialog').close();browserGeneration++;connect();});
  for(const id of ['mode','boundaries','nonmanifold'])$(id).addEventListener('change',appearance);
  $('sync').addEventListener('change',()=>{if($('sync').checked&&panels.length)syncFrom(visiblePanels()[0]);});
  document.querySelectorAll('[data-view]').forEach(b=>b.addEventListener('click',()=>setView(b.dataset.view)));$('fit').addEventListener('click',()=>setView('front'));$('savepng').addEventListener('click',exportPNG);$('close-uv').addEventListener('click',()=>$('uv-dialog').close());$('close-export').addEventListener('click',()=>$('export-dialog').close());
  window.addEventListener('resize',resize);document.addEventListener('keydown',e=>{if(e.key==='Escape'&&focused)focus(focused);});
  new ResizeObserver(resize).observe($('models'));
  if(!config.embedded)document.addEventListener('visibilitychange',()=>{if(!document.hidden&&$('auto-refresh').checked)refresh(false);});
  await connect();
}
init().catch(e=>{connection('工具未就绪','error');message(e.message,true);console.error(e);});
