import * as T from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';

const $=id=>document.getElementById(id);
const panel=$('stage'), info=JSON.parse($('info').textContent);
const last=info.count-1, duration=last*info.dt, gap=info.clearance;
const xyz=(x,y,z)=>new T.Vector3(x,z,-y);
const dim=(gap[1]-gap[0]).toFixed(3)+' m';
$('gap').textContent=dim;
$('dimension').textContent=dim;
$('duration').textContent=duration.toFixed(3);
$('scrub').max=last;

async function unpack(){
  const raw=$('archive').textContent;
  $('archive').remove();
  let bytes;
  if(Uint8Array.fromBase64) bytes=Uint8Array.fromBase64(raw);
  else {
    bytes=new Uint8Array(raw.length*3/4-(raw.endsWith('==')?2:raw.endsWith('=')?1:0));
    for(let i=0,j=0;i<raw.length;i+=262144){
      const part=atob(raw.slice(i,i+262144));
      for(let k=0;k<part.length;k++) bytes[j++]=part.charCodeAt(k);
    }
  }
  const stream=new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Response(stream).arrayBuffer();
}

function buildCups(groups,view,redraw){
  const {plates,rest=[],stroke,shear,shapes=[],rgba,rough,metal,rigid}=info.cups;
  const compression=!rigid&&view(info.cups.compression),sealed=!rigid&&view(info.cups.sealed,Uint8Array);
  const force=!rigid&&view(info.cups.force),valves=!rigid&&view(info.cups.valves,Uint8Array),count=rest.length;
  const lateral=shear&&view(info.cups.lateral);
  const material=!rigid&&new T.MeshStandardMaterial({
    color:new T.Color(...rgba.slice(0,3)).convertSRGBToLinear(),
    roughness:rough,metalness:metal,side:T.DoubleSide,
  });
  const surrounding=!rigid&&material.clone();
  if(surrounding)surrounding.color.multiplyScalar(.4);
  // Each side shares a rest mesh plus axial and transverse fields.
  // Morph influences are independent, including for the depth/shadow pass.
  const meshes=shapes.flatMap((s,side)=>{
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.BufferAttribute(view(s.v),3));
    g.setAttribute('normal',new T.BufferAttribute(view(s.n),3));
    g.setIndex(new T.BufferAttribute(view(s.f,Uint16Array),1));
    g.morphTargetsRelative=true;
    g.morphAttributes.position=s.dv.map(span=>new T.BufferAttribute(view(span),3));
    g.morphAttributes.normal=s.dn.map(span=>new T.BufferAttribute(view(span),3));
    return rest.map(p=>{
      const mesh=new T.Mesh(g,material);
      mesh.position.fromArray(p);
      mesh.castShadow=mesh.receiveShadow=true;
      groups[plates[side]].add(mesh);
      return mesh;
    });
  });

  const camera=new T.PerspectiveCamera();
  const rim=new T.DirectionalLight(0xf4faff,1.18);
  rim.position.set(.24,.2,-.29);
  rim.target.position.set(0,0,-.4);
  camera.add(rim,rim.target);
  let hand=1,selected=-1,showLateral=false,across=false;
  const hands=[...document.querySelectorAll('[data-hand]')];
  const metrics=[...document.querySelectorAll('[data-metric]')];
  const cells=rest.map((_,i)=>{
    const b=document.createElement('button');
    b.onclick=()=>focus(hand,selected===i?-1:i);
    $('grid').appendChild(b);
    return b;
  });
  $('metrics').hidden=!shear;
  $('unit').hidden=!shear;
  $('fixed').hidden=Boolean(shear);
  $('fixed').textContent=rigid?'刚体 · 无形变':'压缩 0 – '+Number((stroke*1000).toFixed(2))+' mm';
  $('readout').hidden=Boolean(rigid);
  $('vector').hidden=!shear;
  metrics.forEach(b=>b.onclick=()=>{
    showLateral=b.dataset.metric==='lateral';
    metrics.forEach(m=>m.setAttribute('aria-pressed',String(m===b)));
    $('grid').classList.toggle('lateral',showLateral);
    redraw();
  });
  hands.forEach(b=>b.onclick=()=>focus(Number(b.dataset.hand),selected));
  $('unzoom').onclick=()=>focus(hand,-1);
  $('axis').onclick=()=>{across=!across;focus(hand,selected)};
  function focus(side,index){
    hand=side;
    selected=index;
    if(index<0)across=false;
    frame();
    redraw();
  }
  function frame(side=hand){
    hand=side;
    const single=selected>=0;
    // Isolate the chosen row or cup for a clear view along either tangent.
    meshes.forEach((mesh,i)=>{
      const samePlate=Math.floor(i/count)===hand;
      const isolate=single&&samePlate;
      mesh.visible=!isolate||(across?i%count===selected:rest[i%count][1]===rest[selected][1]);
      mesh.material=isolate&&i%count!==selected?surrounding:material;
    });
    rim.visible=true;
    cells.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===selected)));
    hands.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===hand)));
    $('unzoom').hidden=!single;
    $('axis').hidden=!single||!shear;
    $('axis').textContent=across?'切至 Z 向':'切至 Y 向';
    const w=panel.clientWidth,h=panel.clientHeight;
    const readout=$('cups').getBoundingClientRect();
    const stacked=Math.abs(readout.left+readout.width/2-w/2)<2;
    const right=!stacked&&(single||h<490)?readout.width+32:0;
    const top=stacked?readout.height+20:right?0:Math.max(0,readout.height+180-h/2);
    const center=new T.Vector3(...(single?rest[selected]:info.cups.center));
    center.x-=.022;
    // Local -X points up in this side view. The front row is the last
    // five cells. Keep the camera fixed to the uncompressed plate.
    const offset=across?new T.Vector3(-.004,.004,.4):new T.Vector3(-.004,-.4,single ? .004 : .032);
    camera.position.copy(center).add(offset);
    camera.quaternion.setFromRotationMatrix(new T.Matrix4().lookAt(camera.position,center,new T.Vector3(-1,0,0)));
    // The right wrist rolls over during the side pushes. Keep the deck
    // out of the sightline there. The left camera can show the whole lid.
    camera.near=hand===1||across ? offset.length()-.085 : .025;
    const scale=Math.min(Math.max(1,w-right)/(single ? .082 : .365),
                         Math.max(1,h-top)/(single ? .075 : .155));
    camera.fov=2*Math.atan(h/(2*scale*offset.length()))*180/Math.PI;
    camera.setViewOffset(w,h,right/2,-top/2,w,h);
    groups[plates[hand]].add(camera);
  }
  function hide(){
    rim.visible=false;
    meshes.forEach(mesh=>{mesh.visible=true;mesh.material=material});
  }
  const labels={sealed:'真空吸附',venting:'关阀卸压',passive:'被动受压',free:'无接触'};
  const signed=mm=>(mm>=.005?'+':'')+(Math.abs(mm)<.005?0:mm).toFixed(2);
  function update(step,visible){
    if(rigid)return;
    const start=step*meshes.length;
    for(let i=0;i<meshes.length;i++){
      const morph=meshes[i].morphTargetInfluences;
      morph[0]=compression[start+i]/stroke;
      if(lateral){
        morph[1]=lateral[2*(start+i)]/shear;
        morph[2]=lateral[2*(start+i)+1]/shear;
      }
    }
    if(!visible)return;
    for(let i=0;i<count;i++){
      const index=hand*count+i,k=start+index;
      const axial=1000*compression[k];
      const y=lateral?1000*lateral[2*k]:0,z=lateral?1000*lateral[2*k+1]:0;
      const bend=Math.hypot(y,z),mm=showLateral?bend:axial;
      const ratio=mm/(1000*(showLateral?shear:stroke));
      const state=sealed[k]?(valves[step*2+hand]?'sealed':'venting'):
        force[k]>0?'passive':Math.max(bend,axial)>=.005?'free':'';
      const b=cells[i];
      b.textContent=mm.toFixed(mm>=.005&&mm<1?2:1);
      if(state)b.dataset.state=state;
      else delete b.dataset.state;
      b.style.setProperty('--level',T.MathUtils.clamp(ratio,0,1)*100+'%');
      if(showLateral){
        b.classList.toggle('arrow',bend>=.005);
        b.style.setProperty('--direction',Math.atan2(-y,z)+'rad');
      }
      const id='LR'[hand]+String(i).padStart(2,'0');
      const reading=id+' · '+(labels[state]||'自由')+' · 压缩 '+axial.toFixed(2)+' mm · '+force[k].toFixed(2)+' N';
      const vector='侧移 '+bend.toFixed(2)+' mm　Y '+signed(y)+'　Z '+signed(z);
      b.title=reading+(lateral?'\n'+vector:'');
      b.setAttribute('aria-label',b.title);
      if(i===selected){
        $('detail').textContent=reading;
        $('components').textContent=vector;
      }
    }
    if(selected<0){
      $('detail').textContent='点选单颗，放大查看形变与法向接触力';
      $('components').textContent=showLateral?'箭头沿吸盘板平面　↑ +Y　→ +Z':
        '压缩行程 '+stroke*1000+' mm　侧移半径 '+shear*1000+' mm';
    }
  }
  return {camera,frame,hide,update,valves};
}

async function start(){
  const renderer=new T.WebGLRenderer({antialias:true,powerPreference:'high-performance'});
  renderer.setPixelRatio(Math.min(1.5,window.devicePixelRatio||1));
  renderer.toneMapping=T.NeutralToneMapping;
  renderer.toneMappingExposure=.76;
  renderer.shadowMap.enabled=true;
  renderer.shadowMap.type=T.PCFShadowMap;
  panel.appendChild(renderer.domElement);
  const eye=new T.PerspectiveCamera(36,1,.024,90);
  const controls=new OrbitControls(eye,renderer.domElement);
  controls.minDistance=.04;
  controls.maxDistance=20;
  controls.maxPolarAngle=Math.PI*.92;
  controls.zoomToCursor=true;
  const scene=new T.Scene(),root=new T.Group();
  root.rotation.x=-Math.PI/2;
  scene.add(root);
  scene.background=new T.Color(0xe4e9ec);
  const pmrem=new T.PMREMGenerator(renderer),room=new RoomEnvironment();
  scene.environment=pmrem.fromScene(room,.04).texture;
  scene.environmentIntensity=.50;
  room.dispose();pmrem.dispose();
  const key=new T.DirectionalLight(0xfff8ee,1.5);
  key.position.set(3.7,6,1.6);key.target.position.set(.8,.6,-.25);
  key.castShadow=true;
  key.shadow.mapSize.set(2048,2048);
  Object.assign(key.shadow.camera,{left:-2.25,right:2.25,top:2.25,bottom:-2.25,near:.4,far:10});
  key.shadow.camera.updateProjectionMatrix();
  key.shadow.normalBias=.0023;key.shadow.bias=-.00016;key.shadow.radius=3;
  const fill=new T.DirectionalLight(0xe8f0ff,.66);
  fill.position.set(-3,4,-4);
  scene.add(key,key.target,fill,new T.HemisphereLight(0xfcfbff,0xdad8cf,.69));

  const data=await unpack(),view=([offset,bytes],Type=Float32Array)=>new Type(data,offset,bytes/Type.BYTES_PER_ELEMENT);
  const yaw=view(info.yaw),attached=view(info.attached,Uint8Array),contact=view(info.contact,Uint8Array);
  const poses={},groups={0:root},geos={},tex={};
  for(const [id,span] of Object.entries(info.poses)){
    poses[id]=view(span);
    groups[id]=new T.Group();
    root.add(groups[id]);
  }
  const carton=poses[info.carton];
  // The room reflection on polished steel otherwise stays bright directly
  // under the box. Approximate local occlusion using the actual oriented box
  // and the distance from each visible point on the rollers or steel deck.
  const worldToBox=new T.Matrix4();
  function contactShade(shader){
    shader.uniforms.worldToBox={value:worldToBox};
    shader.uniforms.boxHalf={value:new T.Vector3(...info.boxHalf)};
    shader.vertexShader='uniform mat4 worldToBox; varying vec3 boxPoint;\n'+shader.vertexShader.replace(
      '#include <project_vertex>',
      '#include <project_vertex>\nboxPoint = (worldToBox * modelMatrix * vec4(transformed,1.)).xyz;');
    shader.fragmentShader='uniform vec3 boxHalf; varying vec3 boxPoint;\n'+shader.fragmentShader.replace(
      '#include <opaque_fragment>',`
      float boxGap = length(max(abs(boxPoint)-boxHalf,vec3(0.0)));
      outgoingLight *= 1.0 - 0.58*exp(-boxGap*100.0) - 0.22*exp(-boxGap*16.0);
      #include <opaque_fragment>`);
  }
  const loader=new T.TextureLoader();
  const anisotropy=Math.min(8,renderer.capabilities.getMaxAnisotropy());
  await Promise.all(Object.entries(info.textures).map(async ([id,span])=>{
    const url=URL.createObjectURL(new Blob([view(span,Uint8Array)],{type:'image/png'}));
    try {
      const t=await loader.loadAsync(url);
      t.flipY=false;
      t.anisotropy=anisotropy;
      tex[id]=t;
    }finally{URL.revokeObjectURL(url)}
  }));
  for(const [k,m] of Object.entries(info.meshes)){
    const g=new T.BufferGeometry();
    g.setAttribute('position',new T.BufferAttribute(view(m.p),3));
    g.setAttribute('normal',new T.BufferAttribute(view(m.n,Int16Array),3,true));
    if(m.uv)g.setAttribute('uv',new T.BufferAttribute(view(m.uv),2));
    g.setIndex(new T.BufferAttribute(view(m.f,m.wide?Uint32Array:Uint16Array),1));
    geos[k]=g;
  }
  const paints=new Map();
  for(const {name,parent,k,p,r,mat} of info.instances){
    const cell=name.startsWith('cell_');
    const steel=name==='table_transfer_01'||name==='table_line_02';
    const id=JSON.stringify([cell,steel,mat]);
    if(!paints.has(id)){
      const color=new T.Color(...mat.rgba.slice(0,3)).convertSRGBToLinear();
      const props={color,roughness:mat.rough,metalness:mat.metal,side:T.DoubleSide,
        transparent:mat.rgba[3]<.99,opacity:mat.rgba[3]};
      if(mat.glow>0){props.emissive=color;props.emissiveIntensity=mat.glow}
      if(mat.RGB!=null){props.map=tex[mat.RGB];props.map.colorSpace=T.SRGBColorSpace}
      if(mat.ORM!=null){props.metalnessMap=props.roughnessMap=tex[mat.ORM];props.roughness=props.metalness=1}
      if(mat.NORMAL!=null&&mat.NORMAL!==mat.RGB){props.normalMap=tex[mat.NORMAL];props.normalScale=new T.Vector2(.65,.65)}
      if(cell)for(const slot of ['map','normalMap','roughnessMap']){
        if(props[slot])props[slot].wrapS=props[slot].wrapT=T.RepeatWrapping;
      }
      const surface=new T.MeshStandardMaterial(props);
      if(steel)surface.onBeforeCompile=contactShade;
      paints.set(id,surface);
    }
    const mesh=new T.Mesh(geos[k],paints.get(id));
    mesh.name=name;
    mesh.matrixAutoUpdate=false;
    mesh.matrix.set(r[0],r[1],r[2],p[0],r[3],r[4],r[5],p[1],r[6],r[7],r[8],p[2],0,0,0,1);
    mesh.castShadow=!cell;
    mesh.receiveShadow=true;
    groups[parent].add(mesh);
  }

  let mode='overview',measure=false,step=0,running=false,frame=0;
  let initial=0,begin=0,speed=1;
  const cups=buildCups(groups,view,()=>place(step));
  const [x,y,z]=info.work;
  const views={
    overview:[[3.04,3.26,2.72],[.88,.21,.80],42],
    work:[[x+.65,y+.25,2.5],[x-.12,y,z+.08],42],
    side:[[1.75,3.85,1.65],[.78,.18,.97],43],
    top:[[.83,.15,3.46],[.831,.15,.5],48],
  };
  const presets=[...document.querySelectorAll('[data-view]')];
  function annotate(){
    if(!measure)return;
    const [x0,x1,y,z0,z1]=gap;
    const project=(x,y,z)=>{
      const p=xyz(x,y,z).project(eye);
      return [(1+p.x)*panel.clientWidth/2,(1-p.y)*panel.clientHeight/2,p.z];
    };
    const start=project(x0,y,z0),end=project(x1,y,z1),a=project(x0,y,.38),b=project(x1,y,.38);
    const length=Math.hypot(b[0]-a[0],b[1]-a[1]);
    $('overlay').toggleAttribute('hidden',length<6||a[2]>1||b[2]>1);
    const pt=(v)=>v[0]+' '+v[1];
    const nx=(b[1]-a[1])/Math.max(1,length),ny=(a[0]-b[0])/Math.max(1,length);
    const tick=v=>'M'+(v[0]-nx*7)+' '+(v[1]-ny*7)+'l'+nx*14+' '+ny*14;
    $('extensions').setAttribute('d','M'+pt(start)+'L'+pt(a)+'M'+pt(end)+'L'+pt(b));
    const path='M'+pt(a)+'L'+pt(b)+tick(a)+tick(b);
    for(const id of ['highlight','ruler'])$(id).setAttribute('d',path);
    $('annotation').setAttribute('transform','translate('+((a[0]+b[0])*.5+nx*23)+' '+((a[1]+b[1])*.5+ny*23)+')');
  }
  function draw(){
    renderer.render(scene,mode==='cups'?cups.camera:eye);
    if(mode!=='cups')annotate();
  }
  function choose(v,hand){
    mode=v;
    for(const b of presets)b.setAttribute('aria-pressed',String(b.dataset.view===mode));
    const detail=mode==='cups';
    controls.enabled=!detail;
    panel.classList.toggle('detail',detail);
    $('cups').hidden=!detail;
    if(detail){
      if(measure)setMeasure(false);
      cups.frame(hand);
      cups.update(step,true);
      draw();
      return;
    }
    cups.hide();
    if(!mode){draw();return}
    const [p,c,f]=views[v];
    const ratio=Math.min(1,eye.aspect/(v==='work'?1.3:1.2));
    eye.fov=Math.min(110,2*Math.atan(Math.tan(f*Math.PI/360)/ratio)*180/Math.PI);
    eye.position.copy(xyz(...p));
    controls.target.copy(xyz(...c));
    eye.updateProjectionMatrix();
    controls.update();
    draw();
  }
  function resize(){
    const w=panel.clientWidth,h=Math.max(1,panel.clientHeight);
    renderer.setSize(w,h,false);
    eye.aspect=w/h;
    eye.updateProjectionMatrix();
    choose(mode);
  }

  const marks=info.marks.map(([i,title])=>{
    const button=document.createElement('button');
    button.textContent=title;
    button.title='跳至 '+(i*info.dt).toFixed(3)+' s';
    button.onclick=()=>{
      if(mode==='cups')cups.frame(contact[i]===1?0:1);
      seek(i);
    };
    $('events').appendChild(button);
    return {i,button};
  });
  function place(index){
    step=Math.max(0,Math.min(last,Math.round(index)));
    const j=step*7;
    for(const [b,values] of Object.entries(poses)){
      const group=groups[b];
      group.position.fromArray(values,j);
      group.quaternion.set(values[j+4],values[j+5],values[j+6],values[j+3]).normalize();
    }
    groups[info.carton].updateWorldMatrix(true,false);
    worldToBox.copy(groups[info.carton].matrixWorld).invert();
    cups.update(step,mode==='cups');
    $('scrub').value=step;
    $('elapsed').textContent=(step*info.dt).toFixed(3);
    $('yaw').textContent=Number(yaw[step].toFixed(2)).toFixed(2)+'°';
    $('travel').textContent=Math.round((carton[j+1]-carton[1])*1000)+' mm';
    $('grip').textContent=attached[step]?(!cups.valves||cups.valves[step*2+1]?'右手吸附':'右手卸压'):
      ['未吸附','左手接触','右手接触','双手接触'][contact[step]];
    $('grip').classList.toggle('on',Boolean(attached[step]||contact[step]));
    for(const [k,{button,i}] of marks.entries()){
      const next=marks[k+1]?.i??Infinity;
      button.classList.toggle('active',step>=i&&step<next&&(step-i)*info.dt<.25);
    }
    draw();
  }
  function toggle(to){
    running=to;
    cancelAnimationFrame(frame);
    $('play').setAttribute('aria-label',running?'暂停':'播放');
    $('symbol').setAttribute('d',running?'M4 3h4v14H4zM12 3h4v14h-4z':'M5 2v16l13-8z');
    if(running){
      if(step===last)place(0);
      initial=step;begin=performance.now();
      frame=requestAnimationFrame(tick);
    }
  }
  function tick(now){
    if(!running)return;
    place(initial+Math.max(0,now-begin)*.001*speed/info.dt);
    if(step===last)toggle(false);
    else frame=requestAnimationFrame(tick);
  }
  function seek(i){toggle(false);place(i)}
  $('reset').onclick=()=>seek(0);
  $('play').onclick=()=>toggle(!running);
  $('scrub').oninput=e=>seek(Number(e.target.value));
  $('speed').onchange=e=>{speed=Number(e.target.value);if(running)toggle(true)};
  function setMeasure(to){
    measure=to;
    $('measure').setAttribute('aria-pressed',String(measure));
    $('overlay').toggleAttribute('hidden',!measure);
    if(measure&&(mode==='work'||mode==='cups'))choose('top');
    else if(mode!=='cups')draw();
  }
  $('measure').onclick=()=>setMeasure(!measure);
  presets.forEach(b=>b.onclick=()=>{
    choose(b.dataset.view,attached[step]?1:contact[step]?Number(contact[step]!==1):undefined);
  });
  controls.addEventListener('change',()=>{if(!running&&!mode)draw()});
  controls.addEventListener('start',()=>{
    mode='';presets.forEach(b=>b.setAttribute('aria-pressed','false'));
  });
  window.addEventListener('resize',resize);
  window.addEventListener('hf-seek',e=>seek(e.detail.time/info.dt));
  window.addEventListener('keydown',e=>{
    if(e.altKey||e.metaKey||e.ctrlKey||e.target.tagName==='SELECT')return;
    if(e.code==='Space'){e.preventDefault();toggle(!running)}
    if(e.key==='Home'){e.preventDefault();seek(0)}
    if(e.key==='End'){e.preventDefault();seek(last)}
    if(e.key==='ArrowLeft'||e.key==='ArrowRight'){
      e.preventDefault();seek(step+(e.key==='ArrowLeft'?-1:1)*(e.shiftKey?1:.04/info.dt));
    }
    if(presets[Number(e.key)-1])presets[Number(e.key)-1].click();
  });
  document.addEventListener('visibilitychange',()=>{if(document.hidden)toggle(false)});
  resize();place(0);
  $('notice').hidden=true;
  $('stat').hidden=false;
  document.documentElement.dataset.ready='true';
  if(Number.isFinite(window.__hfThreeTime))seek(window.__hfThreeTime/info.dt);
  else toggle(true);
}
start().catch(e=>{
  console.error(e);
  $('notice').textContent='无法载入回放，请使用支持 WebGL 2 的新版浏览器并开启图形加速。';
});
