// The 3D stage behind the page: two "voice orbs" made of particles.
// Ice = the reference voice, ember = the clone. Each orb is shaped by the sound it is fed
// (microphone, a playing clip) through eight frequency bands; with no sound it breathes slowly.
import * as THREE from "three";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { OutputPass } from "three/addons/postprocessing/OutputPass.js";

const BANDS = 8;

// Simplex noise by Ian McEwan and Stefan Gustavson (Ashima Arts), MIT licence.
const NOISE = /* glsl */ `
vec3 mod289(vec3 x){return x-floor(x*(1./289.))*289.;} vec4 mod289(vec4 x){return x-floor(x*(1./289.))*289.;}
vec4 permute(vec4 x){return mod289(((x*34.)+1.)*x);} vec4 taylorInvSqrt(vec4 r){return 1.79284291400159-.85373472095314*r;}
float snoise(vec3 v){const vec2 C=vec2(1./6.,1./3.);const vec4 D=vec4(0.,.5,1.,2.);
vec3 i=floor(v+dot(v,C.yyy));vec3 x0=v-i+dot(i,C.xxx);vec3 g=step(x0.yzx,x0.xyz);vec3 l=1.-g;vec3 i1=min(g.xyz,l.zxy);vec3 i2=max(g.xyz,l.zxy);
vec3 x1=x0-i1+C.xxx;vec3 x2=x0-i2+C.yyy;vec3 x3=x0-D.yyy;i=mod289(i);
vec4 p=permute(permute(permute(i.z+vec4(0.,i1.z,i2.z,1.))+i.y+vec4(0.,i1.y,i2.y,1.))+i.x+vec4(0.,i1.x,i2.x,1.));
float n_=.142857142857;vec3 ns=n_*D.wyz-D.xzx;vec4 j=p-49.*floor(p*ns.z*ns.z);vec4 x_=floor(j*ns.z);vec4 y_=floor(j-7.*x_);
vec4 x=x_*ns.x+ns.yyyy;vec4 y=y_*ns.x+ns.yyyy;vec4 h=1.-abs(x)-abs(y);vec4 b0=vec4(x.xy,y.xy);vec4 b1=vec4(x.zw,y.zw);
vec4 s0=floor(b0)*2.+1.;vec4 s1=floor(b1)*2.+1.;vec4 sh=-step(h,vec4(0.));vec4 a0=b0.xzyw+s0.xzyw*sh.xxyy;vec4 a1=b1.xzyw+s1.xzyw*sh.zzww;
vec3 p0=vec3(a0.xy,h.x);vec3 p1=vec3(a0.zw,h.y);vec3 p2=vec3(a1.xy,h.z);vec3 p3=vec3(a1.zw,h.w);
vec4 norm=taylorInvSqrt(vec4(dot(p0,p0),dot(p1,p1),dot(p2,p2),dot(p3,p3)));p0*=norm.x;p1*=norm.y;p2*=norm.z;p3*=norm.w;
vec4 m=max(.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.);m=m*m;
return 42.*dot(m*m,vec4(dot(p0,x0),dot(p1,x1),dot(p2,x2),dot(p3,x3)));}
`;

const POINT_VERT = /* glsl */ `
uniform float uTime, uTurb, uSize, uPixel, uForm, uAmp;
uniform float uBands[${BANDS}];
attribute float aSeed;
varying float vLift; varying float vFace; varying float vSeed;
${NOISE}
void main(){
  vec3 dir = normalize(position);
  float n1 = snoise(dir * 1.35 + vec3(0., uTime * .11, uTime * .07));
  float n2 = snoise(dir * 3.4 - vec3(uTime * .19));
  float lat = clamp(dir.y * .5 + .5, 0., .999) * float(${BANDS - 1});
  int i0 = int(floor(lat));
  float band = mix(uBands[i0], uBands[min(i0 + 1, ${BANDS - 1})], fract(lat));
  float ripple = .55 + .45 * sin(atan(dir.z, dir.x) * 5. + lat * 2.2 + uTime * 1.6 + n1 * 2.5);
  float lift = (n1 * .2 + n2 * .06) * uTurb + band * ripple * .62 + uAmp * .07;
  float shell = mix(.8, 1., pow(aSeed, .28));
  vec3 p = dir * (1. + lift) * shell;
  vec3 far = dir * (2.6 + 5. * aSeed) + vec3(sin(aSeed * 91. + uTime * .31), cos(aSeed * 73. + uTime * .23), sin(aSeed * 57. - uTime * .19)) * .7;
  float form = smoothstep(0., 1., clamp(uForm * 1.7 - aSeed * .7, 0., 1.));
  p = mix(far, p, form);
  vec4 mv = modelViewMatrix * vec4(p, 1.);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = uSize * uPixel * (.55 + aSeed * .95) * (1. + band * .9) * mix(.7, 1., form) / -mv.z;
  vLift = lift; vSeed = aSeed;
  vFace = normalize(normalMatrix * dir).z;
}`;

const POINT_FRAG = /* glsl */ `
uniform vec3 uColA, uColB; uniform float uOpacity;
varying float vLift; varying float vFace; varying float vSeed;
void main(){
  vec2 c = gl_PointCoord - .5; float d = length(c);
  float soft = smoothstep(.5, .05, d);
  vec3 col = mix(uColA, uColB, smoothstep(-.12, .42, vLift));
  col = mix(col, vec3(1.), smoothstep(.55, 1.1, vLift) * .45);
  float a = soft * uOpacity * mix(.3, 1., smoothstep(-.6, .7, vFace)) * (.6 + vSeed * .6);
  gl_FragColor = vec4(col * a, a);
}`;

const CORE_VERT = /* glsl */ `varying vec3 vN; varying vec3 vV;
void main(){ vec4 mv = modelViewMatrix * vec4(position, 1.); vN = normalize(normalMatrix * normal); vV = normalize(-mv.xyz); gl_Position = projectionMatrix * mv; }`;
const CORE_FRAG = /* glsl */ `uniform vec3 uCol; uniform vec3 uColDeep; uniform float uOpacity; varying vec3 vN; varying vec3 vV;
void main(){ float f = pow(1. - max(dot(vN, vV), 0.), 3.2); vec3 c = mix(uColDeep, uCol, f); float a = (f * 1.25 + .05) * uOpacity; gl_FragColor = vec4(c * a, a); }`;

function fibonacciSphere(n) {
  const pos = new Float32Array(n * 3), seed = new Float32Array(n), g = Math.PI * (3 - Math.sqrt(5));
  for (let i = 0; i < n; i++) {
    const y = 1 - (i / (n - 1)) * 2, r = Math.sqrt(1 - y * y), t = g * i;
    pos[i * 3] = Math.cos(t) * r; pos[i * 3 + 1] = y; pos[i * 3 + 2] = Math.sin(t) * r;
    seed[i] = Math.random();
  }
  return { pos, seed };
}

class Voice {
  constructor(count, colA, colB, pixel) {
    this.group = new THREE.Group();
    const { pos, seed } = fibonacciSphere(count);
    const geo = new THREE.BufferGeometry();
    geo.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    geo.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));
    geo.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 9);
    this.uniforms = {
      uTime: { value: 0 }, uTurb: { value: 1 }, uSize: { value: 13 }, uPixel: { value: pixel }, uForm: { value: 0 },
      uAmp: { value: 0 }, uOpacity: { value: 0 }, uBands: { value: new Float32Array(BANDS) },
      uColA: { value: new THREE.Color(colA) }, uColB: { value: new THREE.Color(colB) },
    };
    this.points = new THREE.Points(geo, new THREE.ShaderMaterial({
      uniforms: this.uniforms, vertexShader: POINT_VERT, fragmentShader: POINT_FRAG,
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    this.coreUniforms = { uCol: { value: new THREE.Color(colB) }, uColDeep: { value: new THREE.Color(colA) }, uOpacity: { value: 0 } };
    this.core = new THREE.Mesh(new THREE.SphereGeometry(0.97, 48, 48), new THREE.ShaderMaterial({
      uniforms: this.coreUniforms, vertexShader: CORE_VERT, fragmentShader: CORE_FRAG,
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    }));
    // three thin rings that carry the live waveform
    this.rings = [];
    for (let k = 0; k < 3; k++) {
      const n = 256, g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(n * 3), 3));
      const ring = new THREE.LineLoop(g, new THREE.LineBasicMaterial({ color: colB, transparent: true, opacity: 0, blending: THREE.AdditiveBlending, depthWrite: false }));
      ring.rotation.set(Math.PI / 2 + (k - 1) * 0.5, k * 0.9, 0);
      ring.userData = { radius: 1.42 + k * 0.2, n };
      this.rings.push(ring); this.group.add(ring);
    }
    this.group.add(this.points, this.core);
    this.cur = { x: 0, y: 0, z: 0, scale: 1, form: 0, opacity: 0, turb: 1 };
    this.target = { ...this.cur };
    this.bands = new Float32Array(BANDS);
    this.analyser = null; this.freq = null; this.wave = null; this.amp = 0;
  }

  feed(analyser) {
    this.analyser = analyser;
    if (!analyser) { this.wave = null; return; }
    { this.freq = new Uint8Array(analyser.frequencyBinCount); this.wave = new Uint8Array(analyser.fftSize); }
  }

  update(t, dt, dim = 1) {
    const c = this.cur, g = this.target, k = 1 - Math.exp(-dt * 3.2);
    for (const key in c) c[key] += (g[key] - c[key]) * k;
    let energy = 0;
    if (this.analyser) {
      this.analyser.getByteFrequencyData(this.freq);
      this.analyser.getByteTimeDomainData(this.wave);
      // eight bands, spaced so speech (100 Hz to 6 kHz) fills them
      const edges = [2, 5, 9, 15, 24, 38, 60, 96, 150], n = this.freq.length;
      for (let b = 0; b < BANDS; b++) {
        let s = 0, lo = Math.min(edges[b], n - 1), hi = Math.min(edges[b + 1], n);
        for (let i = lo; i < hi; i++) s += this.freq[i];
        const v = Math.pow(s / Math.max(1, hi - lo) / 255, 1.5) * (1 + b * 0.22);
        this.bands[b] += (v - this.bands[b]) * (v > this.bands[b] ? 0.55 : 0.12);
        energy += this.bands[b];
      }
      energy /= BANDS;
    } else {
      for (let b = 0; b < BANDS; b++) {
        const v = 0.055 + 0.05 * Math.sin(t * 0.9 + b * 0.8) * Math.sin(t * 0.37 + b);
        this.bands[b] += (v - this.bands[b]) * 0.05;
      }
    }
    this.amp += (energy - this.amp) * 0.2;
    const u = this.uniforms;
    u.uTime.value = t; u.uForm.value = c.form; u.uOpacity.value = c.opacity * dim; u.uTurb.value = c.turb; u.uAmp.value = this.amp;
    u.uBands.value.set(this.bands);
    this.coreUniforms.uOpacity.value = c.opacity * c.form * dim * (0.5 + this.amp * 0.9);
    this.group.position.set(c.x, c.y, c.z);
    this.group.scale.setScalar(Math.max(0.0001, c.scale));
    this.points.rotation.y = t * 0.07; this.points.rotation.x = Math.sin(t * 0.13) * 0.18;
    this.rings.forEach((ring, k) => {
      const { radius, n } = ring.userData, p = ring.geometry.attributes.position.array;
      for (let i = 0; i < n; i++) {
        const a = (i / n) * Math.PI * 2;
        const w = this.wave ? (this.wave[(i * 4) % this.wave.length] - 128) / 128 : Math.sin(a * 9 + t * (1.5 + k)) * 0.02;
        const r = radius + w * 0.38 * (this.analyser ? 1 : 0.6);
        p[i * 3] = Math.cos(a) * r; p[i * 3 + 1] = Math.sin(a) * r; p[i * 3 + 2] = 0;
      }
      ring.geometry.attributes.position.needsUpdate = true;
      ring.rotation.z = t * (0.05 + k * 0.03) * (k % 2 ? -1 : 1);
      ring.material.opacity = c.opacity * c.form * dim * dim * (0.1 + this.amp * 0.9);
    });
  }
}

export function createScene(canvas) {
  const small = Math.min(window.innerWidth, window.innerHeight) < 700;
  const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: "high-performance" });
  const pixel = Math.min(window.devicePixelRatio || 1, 1.75);
  renderer.setPixelRatio(pixel);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x05060a);   // not setClearColor: a clear colour is not colour-managed in the composer
  scene.fog = new THREE.FogExp2(0x05060a, 0.035);
  const camera = new THREE.PerspectiveCamera(36, 1, 0.1, 80);
  camera.position.set(0, 0, 9.5);

  const root = new THREE.Group(); scene.add(root);
  const count = small ? 16000 : 44000;
  const ref = new Voice(count, "#2a78ff", "#aeeeff", pixel);
  const clone = new Voice(count, "#ff4320", "#ffc98a", pixel);
  root.add(ref.group, clone.group);

  // far dust, so the space has depth
  const dustN = small ? 700 : 1800, dustPos = new Float32Array(dustN * 3);
  for (let i = 0; i < dustN; i++) {
    const r = 6 + Math.random() * 22, a = Math.random() * Math.PI * 2, b = Math.acos(2 * Math.random() - 1);
    dustPos[i * 3] = r * Math.sin(b) * Math.cos(a); dustPos[i * 3 + 1] = r * Math.cos(b) * 0.6; dustPos[i * 3 + 2] = r * Math.sin(b) * Math.sin(a) - 6;
  }
  const dustGeo = new THREE.BufferGeometry(); dustGeo.setAttribute("position", new THREE.BufferAttribute(dustPos, 3));
  const dot = document.createElement("canvas"); dot.width = dot.height = 32;
  const dg = dot.getContext("2d"), grad = dg.createRadialGradient(16, 16, 0, 16, 16, 16);
  grad.addColorStop(0, "rgba(255,255,255,1)"); grad.addColorStop(1, "rgba(255,255,255,0)"); dg.fillStyle = grad; dg.fillRect(0, 0, 32, 32);
  const dust = new THREE.Points(dustGeo, new THREE.PointsMaterial({ color: 0x8fb0dc, size: 0.09, map: new THREE.CanvasTexture(dot), transparent: true, opacity: 0.5, depthWrite: false, blending: THREE.AdditiveBlending }));
  scene.add(dust);

  const composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.75, 0.55, 0.18);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());

  const state = { mode: "idle", progress: 0, layout: { x: 0, y: 0, scale: 1, dim: 1 }, layoutCur: { x: 0, y: 0, scale: 1, dim: 1 }, flash: 0, orbit: 0 };
  const pointer = { x: 0, y: 0, cx: 0, cy: 0 };
  window.addEventListener("pointermove", (e) => { pointer.x = (e.clientX / window.innerWidth) * 2 - 1; pointer.y = (e.clientY / window.innerHeight) * 2 - 1; }, { passive: true });

  function resize() {
    const w = canvas.clientWidth || window.innerWidth, h = canvas.clientHeight || window.innerHeight;
    renderer.setSize(w, h, false); composer.setSize(w, h);
    camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  window.addEventListener("resize", resize); resize();

  function applyMode() {
    const p = state.progress, narrow = camera.aspect < 1;
    const gap = narrow ? 0.85 : 1.08;
    if (state.mode === "clone") {
      Object.assign(ref.target, { x: -gap, y: 0, z: 0, scale: 0.78, form: 1, opacity: 1, turb: 1.5 });
      Object.assign(clone.target, { x: gap, y: 0, z: 0, scale: 0.42 + 0.36 * p, form: 0.3 + 0.7 * p, opacity: 0.45 + 0.55 * p, turb: 2.4 - 1.2 * p });
    } else if (state.mode === "result" || state.mode === "pair") {
      Object.assign(ref.target, { x: -gap, y: 0, z: 0, scale: 0.8, form: 1, opacity: 1, turb: 1 });
      Object.assign(clone.target, { x: gap, y: 0, z: 0, scale: 0.8, form: 1, opacity: 1, turb: 1 });
    } else {
      Object.assign(ref.target, { x: 0, y: 0, z: 0, scale: 1.18, form: 1, opacity: 1, turb: state.mode === "listen" ? 1.5 : 1 });
      Object.assign(clone.target, { x: 0, y: 0, z: -1.5, scale: 0.2, form: 0, opacity: 0, turb: 2 });
    }
  }
  applyMode();

  let last = performance.now(), elapsed = 0;
  let running = true, first = true, onFirst = null;
  function frame() {
    if (!running) return;
    requestAnimationFrame(frame);
    const now = performance.now(), dt = Math.min((now - last) / 1000, 0.05); last = now;
    tick(dt);
  }
  function tick(dt) {
    elapsed += dt;
    const t = elapsed * (reduced ? 0.35 : 1);
    const L = state.layoutCur, T = state.layout, k = 1 - Math.exp(-dt * 2.6);
    for (const key in L) L[key] += (T[key] - L[key]) * k;
    const narrow = camera.aspect < 1;
    root.position.set(narrow ? L.x * 0.15 : L.x, narrow ? L.y + 1.2 : L.y, 0);
    root.scale.setScalar(L.scale * (narrow ? 0.72 : 1));
    if (state.mode === "clone") state.orbit += dt * (0.5 + state.progress * 0.5);   // the pair sways while the clone forms
    root.rotation.y = state.mode === "clone" ? Math.sin(state.orbit) * 0.5 : root.rotation.y * 0.94;
    ref.update(t, dt, L.dim); clone.update(t + 40, dt, L.dim);
    pointer.cx += (pointer.x - pointer.cx) * 0.04; pointer.cy += (pointer.y - pointer.cy) * 0.04;
    if (!reduced) { camera.position.x = pointer.cx * 0.55; camera.position.y = -pointer.cy * 0.35; }
    camera.lookAt(0, 0, 0);
    dust.rotation.y = t * 0.012; dust.rotation.x = pointer.cy * 0.03;
    state.flash *= 0.94;
    bloom.strength = 0.75 + state.flash * 1.8 + (ref.amp + clone.amp) * 0.3;
    composer.render();
    if (first) { first = false; onFirst && onFirst(); }
  }
  document.addEventListener("visibilitychange", () => { running = !document.hidden; if (running) { last = performance.now(); frame(); } });
  requestAnimationFrame(frame);

  return {
    onFirstFrame(fn) { if (!first) fn(); else onFirst = fn; },
    setLayout(l) { Object.assign(state.layout, l); },
    setMode(mode) { state.mode = mode; applyMode(); },
    setProgress(p) { state.progress = Math.max(0, Math.min(1, p)); applyMode(); },
    feed(which, analyser) { (which === "clone" ? clone : ref).feed(analyser); },
    flash() { state.flash = 1; },
    /** World position (on the z = 0 plane) under a point of the window, for placing the orbs. */
    worldAt(px, py) {
      const halfH = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * camera.position.z, halfW = halfH * camera.aspect;
      return { x: ((px / window.innerWidth) * 2 - 1) * halfW, y: -((py / window.innerHeight) * 2 - 1) * halfH };
    },
    get mode() { return state.mode; },
    /** Step the animation by hand (used when the page is in the background, where frames do not run). */
    advance(seconds) { for (let i = 0, n = Math.round(seconds * 30); i < n; i++) tick(1 / 30); },
  };
}
