"use strict";

// Row t = [pelvis xyz, wxyz, 29 absolute joint angles in the trainer's order].
const stride = 36;
function multiply(a, b) {
  const m = new Float32Array(16);
  for (let j = 0; j < 16; j += 4) {
    for (let i = 0; i < 4; ++i)
      m[i+j] = a[i]*b[j] + a[i+4]*b[j+1] + a[i+8]*b[j+2] + a[i+12]*b[j+3];
  }
  return m;
}
function rotation(w,x,y,z) {
  const k = 2/(w*w+x*x+y*y+z*z);
  return [1-k*(y*y+z*z), k*(x*y+w*z), k*(x*z-w*y), 0,
          k*(x*y-w*z), 1-k*(x*x+z*z), k*(y*z+w*x), 0,
          k*(x*z+w*y), k*(y*z-w*x), 1-k*(x*x+y*y), 0, 0,0,0,1];
}
function forwardKinematics(links, q) {
  const root = rotation(q[3],q[4],q[5],q[6]);
  root[12]=q[0]; root[13]=q[1]; root[14]=q[2];
  const world = [root];
  for (let i=1; i<links.length; ++i) {
    const {parent, origin, angle, axis} = links[i];
    let m = multiply(world[parent], origin);
    if (axis) {
      const a=q[angle]/2, s=Math.sin(a);
      m = multiply(m, rotation(Math.cos(a), s*axis[0], s*axis[1], s*axis[2]));
    }
    world.push(m);
  }
  return world;
}

function decode(s, Type) {
  const raw = atob(s), bytes = new Uint8Array(raw.length);
  for (let i=0; i<raw.length; i++) bytes[i] = raw.charCodeAt(i);
  return new Type(bytes.buffer);
}
function label(clip) {
  const s = clip.source.toLowerCase();
  if (clip.kind === "PHP") {
    const parts = [];
    if (s.includes("forward")) parts.push("前进");
    if (s.includes("run")) parts.push("跑步");
    if (s.includes("left")) parts.push("左转");
    if (s.includes("right")) parts.push("右转");
    if (parts.length) return parts.join(" · ");
    if (s.includes("stand")) return "站立";
    return clip.file.replace(/(_motion)?\.npz$/i,"");
  }
  if (s.includes("idle_turn")) return "原地转向";
  if (s.includes("step_rotate")) return "踏步转向";
  const name = s.includes("jog") ? "慢跑" : "行走";
  if (s.includes("arc")) return "弧线" + name;
  if (s.includes("backward")) return "后退" + name;
  if (s.includes("sideway")) return s.includes("left") ? "向左侧移" : "向右侧移";
  if (s.includes("forward")) return "前进" + name;
  return clip.file.replace(/\.npz$/i,"");
}
function prepare(c) {
  c.q = decode(c.poses, Float32Array);
  delete c.poses;
  c.name = label(c);
  c.path = new Float32Array(c.frames*3);
  c.speed = new Float32Array(c.frames);
  c.travel = new Float32Array(c.frames);
  const lo=[Infinity,Infinity], hi=[-Infinity,-Infinity];
  function distance(a,b) {
    return Math.hypot(c.q[a*stride]-c.q[b*stride], c.q[a*stride+1]-c.q[b*stride+1]);
  }
  c.peak=0;
  for (let i=0; i<c.frames; i++) {
    const a=Math.max(i-1,0), b=Math.min(i+1,c.frames-1);
    c.speed[i]=distance(a,b)*c.fps/(b-a);
    c.peak=Math.max(c.peak,c.speed[i]);
    if (i) c.travel[i]=c.travel[i-1]+distance(i-1,i);
    for (let j=0; j<2; ++j) {
      const v=c.q[i*stride+j];
      lo[j]=Math.min(lo[j],v); hi[j]=Math.max(hi[j],v);
      c.path[i*3+j]=v;
    }
    c.path[i*3+2]=.008;
  }
  c.center=lo.map((v,i)=>(v+hi[i])/2);
  c.span=Math.hypot(hi[0]-lo[0],hi[1]-lo[1]);
}

// A projected joint view remains usable if the browser disables GPU acceleration.
function drawSkeleton(canvas, links, world, camera) {
  const ctx=canvas.getContext("2d"), w=canvas.width, h=canvas.height;
  const {target, eye, path}=camera;
  const yaw=Math.atan2(eye[1]-target[1],eye[0]-target[0]);
  const pitch=Math.atan2(eye[2]-target[2],Math.hypot(eye[0]-target[0],eye[1]-target[1]));
  const ca=Math.cos(yaw), sa=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  function project(x,y,z) {
    x-=eye[0]; y-=eye[1]; z-=eye[2];
    const a=x*ca+y*sa, d=-a*cp-z*sp;
    if (d<=.02) return null;
    const scale=.5*h/(Math.tan(Math.PI/9)*d);
    return [w/2+(y*ca-x*sa)*scale, h/2+(a*sp-z*cp)*scale];
  }
  function line(a,b,color,size) {
    if (!a || !b) return;
    ctx.strokeStyle=color; ctx.lineWidth=size; ctx.lineCap="round";
    ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
  }
  ctx.clearRect(0,0,w,h);
  for (let i=3;i<path.length;i+=3)
    line(project(...path.subarray(i-3,i)),project(...path.subarray(i,i+3)),"#169887",3);
  const points=world.map(m=>project(m[12],m[13],m[14]));
  for (const [i,link] of links.entries()) {
    if (!i || !link.axis && !/palm|d435/.test(link.name)) continue;
    const color=link.name.startsWith("left") ? "#028878" : "#243e60";
    line(points[link.parent],points[i],color,h*.013);
    if (points[i]) {
      ctx.beginPath();ctx.arc(...points[i],h*.009,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
    }
    if (link.name.endsWith("ankle_roll_link")) {
      const m=world[i], foot=x=>project(...[0,1,2].map(j=>m[j+12]+x*m[j]-.035*m[j+8]));
      line(foot(-.05),foot(.12),color,h*.018);
    }
  }
}

function start(data) {
  const $=id=>document.getElementById(id);
  const {clips,links,meshes}=data;
  clips.forEach(prepare);
  let canvas=$("viewport"), render;
  try {
    for (const m of meshes) {
      m.points=decode(m.points,Float32Array);
      m.indices=decode(m.indices,Uint16Array);
    }
    render=createScene(canvas,meshes);
  } catch (e) {
    console.warn(e);
    const replacement=canvas.cloneNode();
    canvas.replaceWith(replacement); canvas=replacement;
    $("hint").textContent="WebGL 不可用 · 骨架模式";
  }
  let c, frame=0, playing=false, playhead=0, lastTime=0, dirty=true;
  let filter="", shown=[], yaw, pitch, zoom, preset, follow=true, trail=true;
  const empty=new Float32Array();
  function time(seconds) {
    return Math.floor(seconds/60)+":"+(seconds%60).toFixed(2).padStart(5,"0");
  }
  function miniature(clip) {
    const svg=document.createElementNS("http://www.w3.org/2000/svg","svg");
    svg.setAttribute("viewBox","0 0 40 40");
    const scale=34/Math.max(.3,clip.span), points=[];
    for (let i=0;i<clip.frames;i+=Math.max(1,Math.round(clip.frames/80))) {
      points.push([20+scale*(clip.path[i*3]-clip.center[0]),20-scale*(clip.path[i*3+1]-clip.center[1])]);
    }
    svg.innerHTML='<polyline points="'+points.join(" ")+'"/><circle cx="'+points[0][0]+'" cy="'+points[0][1]+'" r="2" fill="currentColor"/>';
    return svg;
  }
  function buildList() {
    for (const kind of ["", ...new Set(clips.map(v=>v.kind))]) {
      const b=document.createElement("button");
      b.textContent=kind||"全部"; b.dataset.filter=kind;
      b.onclick=()=>{filter=kind; refresh();};
      $("tabs").append(b);
    }
    for (const clip of clips) {
      const b=document.createElement("button"); b.className="clip";
      b.append(miniature(clip));
      const desc=document.createElement("div");
      desc.className="name";
      const title=document.createElement("b"), id=document.createElement("small");
      title.textContent=clip.name;
      id.textContent=clip.file.replace(/(_motion)?\.npz$/i,"");
      desc.append(title,id);
      const length=document.createElement("time"); length.textContent=((clip.frames-1)/clip.fps).toFixed(1)+" s";
      b.title=clip.source; b.append(desc,length);
      b.onclick=()=>{select(clip);document.body.classList.remove("showList");};
      clip.button=b;
      $("list").append(b);
    }
    $("search").oninput=refresh;
    $("toggleList").onclick=()=>document.body.classList.toggle("showList");
    canvas.addEventListener("pointerdown",()=>document.body.classList.remove("showList"));
    refresh();
  }
  function refresh() {
    for (const b of $("tabs").children) b.setAttribute("aria-pressed",b.dataset.filter===filter);
    const query=$("search").value.trim().toLowerCase();
    shown=clips.filter(clip=>{
      const match=(!filter||clip.kind===filter) && [clip.name,clip.kind,clip.source,clip.file].join(" ").toLowerCase().includes(query);
      clip.button.style.display=match?"":"none";
      return match;
    });
    $("count").textContent=shown.length ? shown.length+" 条动作" : "未找到匹配的动作";
    $("next").disabled=$("prev").disabled=!shown.length || (shown.length===1 && shown[0]===c);
    if (c && shown.includes(c)) c.button.scrollIntoView({block:"nearest"});
  }
  function stepClip(direction) {
    if (!shown.length) return;
    const index=shown.indexOf(c);
    select(shown[index<0 ? 0 : (index+direction+shown.length)%shown.length]);
  }
  function select(clip) {
    if (c) c.button.removeAttribute("aria-current");
    c=clip; c.button.setAttribute("aria-current",true);
    $("title").textContent=c.name;
    $("kind").textContent=c.kind+"  ·  "+c.fps+" Hz"+(render ? "" : "  ·  骨架模式");
    $("filename").textContent=c.file;
    $("filename").title=c.source;
    $("peak").textContent=" / 峰值 "+c.peak.toFixed(2)+" m/s";
    $("seek").max=c.frames-1;
    frame=playhead=0;
    lastTime=performance.now();
    refresh(); speedPlot(); view("home");
  }
  function setPlaying(active) {
    if (active && frame===c.frames-1) frame=playhead=0;
    playing=active;
    lastTime=performance.now();
    $("playIcon").setAttribute("d",active?"M6 5h4v14H6zM14 5h4v14h-4z":"M7 4l13 8-13 8z");
    $("play").setAttribute("aria-label",active?"暂停":"播放");
    dirty=true;
  }
  function seek(value) {
    setPlaying(false);
    frame=playhead=Math.max(0,Math.min(c.frames-1,value));
  }
  function resize(element) {
    const dpr=Math.min(1.5,window.devicePixelRatio||1);
    element.width=Math.max(1,Math.round(element.clientWidth*dpr));
    element.height=Math.max(1,Math.round(element.clientHeight*dpr));
  }
  function speedPlot() {
    const el=$("speed"),ctx=el.getContext("2d");
    resize(el);
    const w=el.width,h=el.height;
    ctx.beginPath();
    c.speed.forEach((v,i)=>ctx.lineTo(w*i/(c.frames-1),h-2-(h-6)*v/Math.max(c.peak,.2)));
    ctx.strokeStyle="#188e83"; ctx.lineWidth=2; ctx.stroke();
    ctx.lineTo(w,h);ctx.lineTo(0,h);ctx.closePath();
    const g=ctx.createLinearGradient(0,0,0,h);
    g.addColorStop(0,"#44c0ac55");g.addColorStop(1,"#44c0ac0d");ctx.fillStyle=g;ctx.fill();
  }
  function view(type) {
    const r=rotation(...c.q.subarray(frame*stride+3,frame*stride+7));
    yaw=Math.atan2(r[1],r[0]) + (type==="front"?0:type==="side"?-Math.PI/2:-.92);
    pitch=type==="over" ? 1.54 : type==="home" ? .24 : .09;
    zoom=1; preset=type; follow=true;
    updateButtons();
  }
  function updateButtons() {
    for (const name of ["front","side","over"]) $(name).setAttribute("aria-pressed",preset===name);
    $("follow").setAttribute("aria-pressed",follow);
    $("trail").setAttribute("aria-pressed",trail);
    dirty=true;
  }
  function draw() {
    const q=c.q.subarray(frame*stride,(frame+1)*stride);
    const world=forwardKinematics(links,q);
    const target=follow ? [q[0],q[1],.69] : [...c.center,.6];
    const distance=zoom*(follow ? 2.75 : 2.8+c.span*1.6*Math.max(1,canvas.height/canvas.width));
    const eye=[target[0]+distance*Math.cos(yaw)*Math.cos(pitch),
               target[1]+distance*Math.sin(yaw)*Math.cos(pitch), target[2]+distance*Math.sin(pitch)];
    const camera={eye,target,path:trail?c.path:empty,floorZ:0};
    if (render) render({...camera,models:meshes.map(m=>multiply(world[m.link],m.origin))});
    else drawSkeleton(canvas,links,world,camera);
    $("velocity").textContent=c.speed[frame].toFixed(2);
    $("height").textContent=q[2].toFixed(2);
    $("distance").textContent=c.travel[frame].toFixed(2);
    $("frame").textContent="第 "+(frame+1)+" / "+c.frames+" 帧";
    $("clock").innerHTML=time(frame/c.fps)+" <span>/ "+time((c.frames-1)/c.fps)+"</span>";
    $("seek").value=frame;
    $("cursor").style.left=$("fill").style.width=(100*frame/(c.frames-1))+"%";
    dirty=false;
  }
  function tick(now) {
    if (playing && !document.hidden) {
      playhead+=Math.max(0,now-lastTime)*.001*c.fps*parseFloat($("rate").value);
      if (playhead>=c.frames) {
        if ($("mode").selectedIndex===2) seek(c.frames-1);
        else if ($("mode").selectedIndex===1 && shown.length) stepClip(1);
        else playhead%=c.frames;
      }
      const next=Math.floor(playhead);
      if (frame!==next) {frame=next;dirty=true;}
    }
    lastTime=now;
    if (dirty) draw();
    requestAnimationFrame(tick);
  }
  for (const name of ["front","side","over","home"]) $(name).onclick=()=>view(name);
  $("follow").onclick=()=>{follow=!follow;zoom=1;updateButtons();};
  $("trail").onclick=()=>{trail=!trail;updateButtons();};
  $("prev").onclick=()=>stepClip(-1); $("next").onclick=()=>stepClip(1);
  $("play").onclick=()=>setPlaying(!playing);
  $("back").onclick=()=>seek(frame-1); $("forward").onclick=()=>seek(frame+1);
  $("seek").oninput=e=>seek(+e.target.value);
  document.addEventListener("keydown",e=>{
    if (e.target.matches("select,input[type=search]") || e.altKey || e.metaKey || e.ctrlKey) return;
    const key={Space:"play",ArrowLeft:"back",ArrowRight:"forward",KeyN:"next",KeyP:"prev",KeyR:"home"}[e.code];
    if (key) {e.preventDefault(); $(key).click();}
  });
  let drag;
  canvas.onpointerdown=e=>{drag=[e.clientX,e.clientY,yaw,pitch];canvas.setPointerCapture(e.pointerId);};
  canvas.onpointermove=e=>{
    if (!drag) return;
    yaw=drag[2]-(e.clientX-drag[0])*.008;
    pitch=Math.max(.015,Math.min(1.56,drag[3]+(e.clientY-drag[1])*.006));
    preset=""; updateButtons();
  };
  canvas.onlostpointercapture=()=>{drag=null;};
  canvas.onwheel=e=>{e.preventDefault();zoom=Math.max(.35,Math.min(5,zoom*Math.exp(e.deltaY*.001)));dirty=true;};
  canvas.ondblclick=()=>view("home");
  document.addEventListener("visibilitychange",()=>{lastTime=performance.now();});
  new ResizeObserver(()=>{resize(canvas);speedPlot();dirty=true;}).observe(canvas);
  buildList();
  resize(canvas);
  select(clips[data.first]);
  draw();
  $("notice").hidden=true;
  setPlaying(!data.paused);
  requestAnimationFrame(tick);
}

if (typeof document !== "undefined") {
  try {
    const node=document.getElementById("motionData");
    const data=JSON.parse(node.textContent);
    node.remove();
    start(data);
  } catch (error) {
    document.getElementById("notice").textContent="加载失败 · "+error.message;
    console.error(error);
  }
}
