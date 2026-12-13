import * as THREE from 'three';
import meshes from './geometry.json';

const vertexShader = `
varying vec3 local, viewPosition;
void main(){
 local=position;
 vec4 view=modelViewMatrix*vec4(position,1.);
 viewPosition=view.xyz;
 gl_Position=projectionMatrix*view;
}`;
// Illustrative material finishes. The FRESH print meshes ship without textures.
const fragmentShader = `
varying vec3 local, viewPosition;
uniform float kind;
float hash(vec2 p){return fract(sin(dot(p,vec2(115.7,37.2)))*37541.31);}
float seam(vec2 p, float size){
 vec2 t=abs(fract(p+.5)-.5);
 vec2 w=fwidth(p)*.65+.00001;
 vec2 mask=1.-smoothstep(vec2(size)-w,vec2(size)+w,t);
 return max(mask.x,mask.y);
}
void main(){
 vec3 v=normalize(-viewPosition);
 vec3 n=normalize(cross(dFdx(viewPosition),dFdy(viewPosition)));
 vec3 ln=abs(normalize(cross(dFdx(local),dFdy(local))));
 vec3 l=normalize(vec3(-.55,.72,.68));
 vec3 p=local;
 vec2 uv=ln.x>ln.y && ln.x>ln.z?p.yz:ln.y>ln.z?p.xz:p.xy;
 vec2 cell=floor(uv*vec2(23.,15.));
 float seed=hash(cell);
 vec3 base=mix(vec3(.58,.64,.71),vec3(.97,.98,1.),seed);
 float spec=.44;
 bool panel=kind==0. && abs(p.x)>.32 && p.z<-.20;
 bool sat=kind==2. && abs(p.x-.1)<.67 && p.z>.18;
 if(panel || sat){
   if(ln.z>.8){
    vec2 c=panel?vec2((abs(p.x)-.325)*23.7,(p.y+.219)*18.3):(p.xy+vec2(.57,.61))*vec2(15.,19.);
    float wires=seam(c*vec2(1.,1.),.030);
    float frame=seam(c/vec2(4.,4.),.018);
    vec3 cellColor=mix(vec3(.048,.11,.27),vec3(.12,.30,.60),hash(floor(c))*.62+.22);
    cellColor+=.08*vec3(.5,.7,1.)*sin(c.y*7.);
    base=mix(cellColor,vec3(.54,.69,.86),wires*.76);
    base=mix(base,vec3(.85,.89,.9),frame*.90);
    spec=.64;
   }
 }else{
   float blocks=hash(floor(uv*vec2(7.,8.)));
   bool foil=kind==0. ? (p.z>-.21 && p.z<.108 && blocks>.09 || p.z>.11 && p.z<.33 && blocks>.58)
       : kind==1. ? p.y>-.2 && p.x>.25 && p.y<.27 && blocks>.32 : p.z<.09 && blocks>.35;
   if(foil){
     float crinkle=hash(floor(uv*180.));
     base=mix(vec3(.62,.28,.045),vec3(1.,.79,.36),.2+.35*crinkle+.36*seed);
     spec=.35;
   }else if(blocks<.16 && (kind!=1. || p.y>0.)){
     base=vec3(.105,.145,.19)+.12*seam(uv*vec2(16.,88.),.12);
   }
   base*=1.-.17*seam(uv*vec2(11.,8.),.019);
 }
 float sun=max(0.,dot(n,l));
 float rim=pow(1.-max(0.,dot(n,v)),3.);
 float shine=pow(max(0.,dot(n,normalize(l+v))),25.);
 vec3 light=vec3(.40,.47,.59)+vec3(.84,.78,.72)*sun+vec3(.05,.12,.26)*max(0.,-n.y);
 vec3 color=base*light+vec3(.38,.63,.99)*rim*.55+spec*shine;
 color+=vec3(.24,.44,.8)*pow(max(dot(n,normalize(vec3(.26,-.7,-.55))),0.),3.);
 gl_FragColor=vec4(min(color,vec3(.987)),1.);
}`;

export async function createScene(canvas) {
  const renderer = new THREE.WebGLRenderer({
    canvas,
    alpha: true,
    antialias: true,
    preserveDrawingBuffer: true,
  });
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(33, 1, 0.05, 40);
  const objects = {};
  for (const [kind, [name, blob]] of Object.entries(meshes).entries()) {
    const bytes = Uint8Array.from(atob(blob), (c) => c.charCodeAt(0));
    const buf = await new Response(
      new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip')),
    ).arrayBuffer();
    const count = new DataView(buf).getUint32(0, true);
    const attrs = new THREE.BufferAttribute(
      Float32Array.from(new Int16Array(buf, 4, count * 3), (v) => v / 32767),
      3,
    );
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', attrs);
    geometry.setIndex(new THREE.BufferAttribute(new Uint16Array(buf, 4 + 6 * count), 1));
    const material = new THREE.ShaderMaterial({
      vertexShader,
      fragmentShader,
      side: THREE.DoubleSide,
      uniforms: { kind: { value: kind } },
    });
    const mesh = new THREE.Mesh(geometry, material);
    mesh.visible = false;
    scene.add(mesh);
    // Deterministic farthest-point sampling for the geometry demonstration.
    const vertices = Array.from({ length: Math.ceil(count / 6) }, (_, i) =>
      new THREE.Vector3().fromBufferAttribute(attrs, i * 6),
    );
    const marks = [vertices[0]];
    const distances = vertices.map(() => Infinity);
    while (marks.length < 18) {
      let next = 0;
      vertices.forEach((v, i) => {
        distances[i] = Math.min(distances[i], v.distanceToSquared(marks.at(-1)));
        if (distances[i] > distances[next]) next = i;
      });
      marks.push(vertices[next]);
    }
    objects[name] = { mesh, marks, vertices };
  }
  const axis = new THREE.Vector3();
  const screen = new THREE.Vector3();
  let active,
    width,
    height,
    distance,
    zoom = 1;
  const defaults = {
    SOHO: [-0.85, 0.31, -0.23],
    Cassini: [0.46, -0.23, -0.38],
    Satty: [-0.52, 0.44, 0.27],
  };
  function reset() {
    zoom = 1;
    active.mesh.rotation.set(...defaults[active.name], 'ZXY');
  }
  function select(name) {
    if (active) active.mesh.visible = false;
    active = objects[name];
    active.name = name;
    active.mesh.visible = true;
    reset();
  }
  function rotate(dx, dy, dz = 0) {
    const angle = Math.hypot(dx, dy, dz);
    if (angle) active.mesh.rotateOnWorldAxis(axis.set(dy, dx, dz).normalize(), angle);
  }
  function resize(w, h, ratio = 1) {
    width = w;
    height = h;
    renderer.setPixelRatio(ratio);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  function render(plate = false) {
    const focal = height / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    const span = Math.min(width * 0.76, height * 1.13) * (active.name === 'Satty' ? 0.51 : 1) * zoom;
    distance = (2 * focal) / span;
    camera.position.set(0, 0, Math.max(1.63, distance));
    // Keep the model clear of the picker at default zoom, even for an asymmetric boom.
    const q = active.mesh.quaternion;
    const bounds = () => {
      let x0 = Infinity,
        y0 = Infinity,
        x1 = -Infinity,
        y1 = -Infinity;
      for (const point of active.vertices) {
        screen.copy(point).applyQuaternion(q);
        const factor = focal / (camera.position.z - screen.z),
          x = screen.x * factor,
          y = -screen.y * factor;
        x0 = Math.min(x0, x);
        x1 = Math.max(x1, x);
        y0 = Math.min(y0, y);
        y1 = Math.max(y1, y);
      }
      return { x: (x0 + x1) / 2, y: (y0 + y1) / 2, w: x1 - x0, h: y1 - y0 };
    };
    let box = bounds();
    const thumb = plate || height < 180;
    const targetY = thumb ? height / 2 : height / 2 - 28;
    const overflow =
      Math.max(box.h / Math.max(100, height - (thumb ? 10 : 177)), box.w / (width * 0.89)) /
      Math.max(1, zoom);
    if (overflow > 1) {
      camera.position.z *= overflow;
      box = bounds();
    }
    const cx = width / 2 - box.x,
      cy = targetY - box.y;
    camera.setViewOffset(width, height, width / 2 - cx, height / 2 - cy, width, height);
    renderer.render(scene, camera);
    return { focal, dist: camera.position.z, q: q.clone(), marks: active.marks, cx, cy };
  }

  // Reuse one WebGL context and one render per distinct target for the comparison grid.
  function plate(name, yaw, pitch, side) {
    if (width !== side || height !== side || renderer.getPixelRatio() !== 1) resize(side, side);
    select(name);
    rotate(yaw, pitch);
    if (name === 'SOHO') rotate(0, 0, 0.45);
    const { q, focal, dist, cx, cy, marks } = render(true);
    const project = (v) => {
      screen.copy(v).applyQuaternion(q);
      const s = focal / (dist - screen.z);
      return [cx + s * screen.x - side / 2, cy - s * screen.y - side / 2];
    };
    const points = marks.map(project);
    const bounds = [0, 0];
    for (const v of active.vertices) {
      const [x, y] = project(v);
      bounds[0] = Math.max(bounds[0], Math.abs(x));
      bounds[1] = Math.max(bounds[1], Math.abs(y));
    }
    return { canvas, points, bounds };
  }

  function thumbnails() {
    resize(200, 138);
    const pics = {};
    for (const name in objects) {
      select(name);
      zoom = 1.07;
      render();
      pics[name] = canvas.toDataURL();
    }
    return pics;
  }
  return {
    select,
    rotate,
    resize,
    render,
    reset,
    thumbnails,
    plate,
    get name() {
      return active.name;
    },
    scale(mult) {
      zoom = THREE.MathUtils.clamp(zoom * mult, 0.56, 1.75);
    },
  };
}

// A procedural backdrop, always excluded from the sensor measurements.
export function sky(canvas, w, h) {
  const c = canvas.getContext('2d');
  canvas.width = w;
  canvas.height = h;
  let seed = 142;
  const rnd = () => (seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296;
  const bg = c.createRadialGradient(w * 0.55, h * 0.48, 0, w * 0.55, h * 0.4, w * 0.75);
  bg.addColorStop(0, '#101e33');
  bg.addColorStop(0.68, '#060d19');
  bg.addColorStop(1, '#03060d');
  c.fillStyle = bg;
  c.fillRect(0, 0, w, h);
  for (let i = 0; i < w * h * 0.00165; i++) {
    const x = rnd() * w,
      y = rnd() * h,
      r = 0.2 + Math.pow(rnd(), 6) * 1.05;
    c.fillStyle = 'rgba(201,222,255,' + (0.17 + rnd() * 0.66) + ')';
    c.beginPath();
    c.arc(x, y, r, 0, Math.PI * 2);
    c.fill();
  }
  const radius = Math.max(w * 1.6, h * 1.7),
    left = w * 0.25,
    top = h * 0.785;
  const glow = c.createRadialGradient(left, top + radius, 0, left, top + radius, radius * 1.09);
  [
    [0, '#020714'],
    [0.83, '#061225'],
    [0.89, '#0c284b'],
    [0.91, '#14599a'],
    [0.916, '#388eda'],
    [0.9174, '#aadfff'],
    [0.919, '#2473bd'],
    [0.932, '#19529169'],
    [0.953, '#0f37652a'],
    [1, '#113b6600'],
  ].forEach(([d, col]) => glow.addColorStop(d, col));
  c.fillStyle = glow;
  c.fillRect(0, 0, w, h);
  // Atmospheric texture on the limb.
  const layer = document.createElement('canvas');
  layer.width = w;
  layer.height = h;
  const g = layer.getContext('2d');
  for (let i = 0; i < 9500; i++) {
    const x = rnd() * w,
      depth = Math.pow(rnd(), 2) * h * 0.25;
    const y = top + radius - Math.sqrt(radius ** 2 - (x - left) ** 2) + depth + 2;
    if (y > h) continue;
    const amount = Math.sin(x * 0.014 + depth * 0.13 + Math.sin(x * 0.01 - depth * 0.12)) * 0.5 + 0.5;
    g.fillStyle = 'rgba(157,209,251,' + amount * rnd() * 0.12 + ')';
    g.beginPath();
    g.ellipse(x, y, rnd() * w * 0.023 + 0.8, 0.6 + rnd() * 2, (x - left) / radius, 0, Math.PI * 2);
    g.fill();
  }
  c.drawImage(layer, 0, 0);
  const shade = c.createLinearGradient(0, 0, w, h * 0.05);
  shade.addColorStop(0, '#03071322');
  shade.addColorStop(0.35, '#01061114');
  shade.addColorStop(1, '#010610b3');
  c.fillStyle = shade;
  c.fillRect(0, 0, w, h);
  const bottom = c.createLinearGradient(0, h * 0.75, 0, h);
  bottom.addColorStop(0, '#03091400');
  bottom.addColorStop(1, '#040911e6');
  c.fillStyle = bottom;
  c.fillRect(0, 0, w, h);
}
