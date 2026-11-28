'use strict';
/* SNAP web client. Behaviour follows SNAP's iterative_gui_demo.py: right-click prompt points, N / F / E / T / C / M, live preview mask (light blue),
   finalized masks in random colours with "label (iou)", text search highlights one mask red, console panel. No libraries: a small WebGL point renderer. */

const $ = (id) => document.getElementById(id);
const S = {                         // all state, also exposed as window.__snap.state for tests
  info: null, tiles: [], overview: null, tileSel: null,
  sid: null, n: 0, xyz: null, rgb: null, origin: [0, 0, 0], zRange: [0, 1],
  shown: null, currentClicks: [], allSets: [], objects: [], preview: [], highlight: null, cacheReady: false, objSeq: 0,
  cam: { target: [0, 0, 0], dist: 100, yaw: -Math.PI / 2, pitch: 1.05 }, dirty: true, busy: 0, lastPick: null,
};
const ACTIVE = [0.5, 0.7, 1.0], RED = [1.0, 0.2, 0.2];
function fatal(msg) {                                           // a start-up failure must be visible on the page, not only in the console
  const b = $('banner'); b.hidden = false; b.className = 'fatal'; b.textContent = msg; $('loading').hidden = true; log('ERROR ' + msg);
}
window.addEventListener('error', (e) => { if ($('banner').className === 'fatal') return; if (!window.__snap || !window.__snap.ready) fatal('JavaScript error: ' + e.message + (e.filename ? ' (' + e.filename.split('/').pop() + ':' + e.lineno + ')' : '')); });
window.addEventListener('unhandledrejection', (e) => { if ($('banner').className === 'fatal') return; if (!window.__snap || !window.__snap.ready) fatal('Error: ' + (e.reason && e.reason.message || e.reason)); });

// ------------------------------------------------------------------------------------------------------------------------ utilities
function log(msg) { const c = $('console'); c.textContent += msg + '\n'; c.scrollTop = c.scrollHeight; }
function setBusy(d) { S.busy += d; $('busy').hidden = S.busy <= 0; }
async function api(path, body) {
  const opt = body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const ct = r.headers.get('Content-Type') || '';
  const data = ct.includes('json') ? await r.json() : await r.arrayBuffer();
  if (!r.ok) throw new Error((data && data.error) || ('HTTP ' + r.status));
  return data;
}
async function runJob(jobId) {                                   // poll a server job, stream its log lines to the console
  let since = 0;
  for (;;) {
    const j = await api(`/api/job/${jobId}?since=${since}`);
    j.log.forEach(log); since = j.n_log;
    if (j.state === 'done') return j.result;
    if (j.state === 'error') throw new Error(j.error);
    await new Promise((r) => setTimeout(r, 150));
  }
}
function decodeIdx(b64) { const s = atob(b64), u = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i); return new Int32Array(u.buffer); }
function randColor() { return [Math.random(), Math.random(), Math.random()].map((v) => v * 0.7 + 0.3); }
const guard = (fn) => async (...a) => { try { return await fn(...a); } catch (e) { log('ERROR ' + e.message); } };

// ------------------------------------------------------------------------------------------------------------------------ WebGL
const canvas = $('gl');
const gl = canvas.getContext('webgl', { antialias: false, preserveDrawingBuffer: true });
if (!gl) { fatal('WebGL is not available in this browser, so nothing can be drawn (hardware acceleration may be turned off: open chrome://gpu to check).'); throw new Error('WebGL unavailable'); }
function compile(type, src) { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s)); return s; }
const prog = gl.createProgram();
gl.attachShader(prog, compile(gl.VERTEX_SHADER, `attribute vec3 aPos; attribute vec3 aCol; uniform mat4 uMVP; uniform float uSize; varying vec3 vCol;
  void main(){ vec4 p = uMVP * vec4(aPos, 1.0); gl_Position = p; gl_PointSize = clamp(uSize * 40.0 / max(p.w, 0.1), 1.5, 26.0); vCol = aCol; }`));
gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, `precision mediump float; varying vec3 vCol; uniform float uRound;
  void main(){ vec2 c = gl_PointCoord - 0.5; if (uRound > 0.5 && dot(c, c) > 0.25) discard; gl_FragColor = vec4(vCol, 1.0); }`));
gl.linkProgram(prog);
if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
const loc = { pos: gl.getAttribLocation(prog, 'aPos'), col: gl.getAttribLocation(prog, 'aCol'), mvp: gl.getUniformLocation(prog, 'uMVP'), size: gl.getUniformLocation(prog, 'uSize'), round: gl.getUniformLocation(prog, 'uRound') };
const buf = { pos: gl.createBuffer(), col: gl.createBuffer(), cpos: gl.createBuffer(), ccol: gl.createBuffer() };

function mat4mul(a, b) { const o = new Float64Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) { let s = 0; for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k]; o[c * 4 + r] = s; } return o; }
function perspective(fovy, asp, n, f) { const t = 1 / Math.tan(fovy / 2), m = new Float64Array(16); m[0] = t / asp; m[5] = t; m[10] = (f + n) / (n - f); m[11] = -1; m[14] = 2 * f * n / (n - f); return m; }
function lookAt(e, c, u) {
  const z = [e[0] - c[0], e[1] - c[1], e[2] - c[2]]; let l = Math.hypot(...z); z[0] /= l; z[1] /= l; z[2] /= l;
  const x = [u[1] * z[2] - u[2] * z[1], u[2] * z[0] - u[0] * z[2], u[0] * z[1] - u[1] * z[0]]; l = Math.hypot(...x); x[0] /= l; x[1] /= l; x[2] /= l;
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return new Float64Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -(x[0] * e[0] + x[1] * e[1] + x[2] * e[2]), -(y[0] * e[0] + y[1] * e[1] + y[2] * e[2]), -(z[0] * e[0] + z[1] * e[1] + z[2] * e[2]), 1]);
}
function mvp() {
  const c = S.cam, cp = Math.cos(c.pitch), eye = [c.target[0] + c.dist * cp * Math.cos(c.yaw), c.target[1] + c.dist * cp * Math.sin(c.yaw), c.target[2] + c.dist * Math.sin(c.pitch)];
  const asp = canvas.clientWidth / Math.max(canvas.clientHeight, 1);
  return mat4mul(perspective(0.8, asp, Math.max(c.dist * 0.01, 0.1), c.dist * 20), lookAt(eye, c.target, [0, 0, 1]));
}
function fitCamera() {                                         // back the camera off until (almost) every voxel is on screen
  const W = canvas.clientWidth, H = canvas.clientHeight; if (!W || !H) return;
  for (let it = 0; it < 40; it++) {
    S._m = null; const m = mvp(); let inside = 0, tot = 0;
    for (let i = 0; i < S.n; i += 3) {
      const x = S.xyz[i * 3], y = S.xyz[i * 3 + 1], z = S.xyz[i * 3 + 2], w = m[3] * x + m[7] * y + m[11] * z + m[15]; tot++;
      if (w <= 0) continue; const sx = (m[0] * x + m[4] * y + m[8] * z + m[12]) / w, sy = (m[1] * x + m[5] * y + m[9] * z + m[13]) / w;
      if (Math.abs(sx) <= 0.97 && Math.abs(sy) <= 0.97) inside++;
    }
    if (inside / tot >= 0.999) break; S.cam.dist *= 1.07;
  }
  S._m = null; S.dirty = true;
}
function resize() {
  const d = window.devicePixelRatio || 1, w = Math.max(1, Math.round(canvas.clientWidth * d)), h = Math.max(1, Math.round(canvas.clientHeight * d));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; S.dirty = true; }
}
function draw() {
  resize(); gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  if (!S.n) return;
  gl.useProgram(prog); gl.uniformMatrix4fv(loc.mvp, false, new Float32Array(mvp()));
  const d = window.devicePixelRatio || 1; gl.uniform1f(loc.size, parseFloat($('point-size').value) * d); gl.uniform1f(loc.round, 1);
  gl.enable(gl.DEPTH_TEST);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf.pos); gl.enableVertexAttribArray(loc.pos); gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf.col); gl.enableVertexAttribArray(loc.col); gl.vertexAttribPointer(loc.col, 3, gl.UNSIGNED_BYTE, true, 0, 0);
  gl.drawArrays(gl.POINTS, 0, S.n);
  if (S.currentClicks.length + S.allSets.reduce((a, s) => a + s.length, 0)) {                       // prompt points: big yellow dots, always on top
    gl.disable(gl.DEPTH_TEST); gl.uniform1f(loc.size, 14 * d * 0.6);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.cpos); gl.vertexAttribPointer(loc.pos, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.ccol); gl.vertexAttribPointer(loc.col, 3, gl.UNSIGNED_BYTE, true, 0, 0);
    gl.drawArrays(gl.POINTS, 0, S.currentClicks.length + S.allSets.reduce((a, s) => a + s.length, 0));
  }
}
function uploadClicks() {
  const pts = S.allSets.flat().concat(S.currentClicks), p = new Float32Array(pts.length * 3), c = new Uint8Array(pts.length * 3);
  pts.forEach((q, i) => { p.set(q, i * 3); c.set([255, 214, 10], i * 3); });
  gl.bindBuffer(gl.ARRAY_BUFFER, buf.cpos); gl.bufferData(gl.ARRAY_BUFFER, p, gl.DYNAMIC_DRAW);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf.ccol); gl.bufferData(gl.ARRAY_BUFFER, c, gl.DYNAMIC_DRAW); S.dirty = true;
}
function heightColors() {                                                                          // simple blue -> green -> yellow -> red ramp over the tile's height range
  const out = new Uint8Array(S.n * 3), z0 = S.zRange[0], k = 1 / Math.max(S.zRange[1] - S.zRange[0], 1e-6);
  const ramp = [[0.19, 0.21, 0.58], [0.0, 0.6, 0.8], [0.3, 0.75, 0.3], [0.95, 0.85, 0.2], [0.85, 0.2, 0.15]];
  for (let i = 0; i < S.n; i++) {
    const t = Math.min(1, Math.max(0, (S.xyz[i * 3 + 2] - z0) * k)) * 4, a = Math.min(3, Math.floor(t)), f = t - a;
    for (let j = 0; j < 3; j++) out[i * 3 + j] = 255 * (ramp[a][j] * (1 - f) + ramp[a + 1][j] * f);
  }
  return out;
}
function recolor() {                                                                              // base colours, then finalized masks, then live preview, then text highlight
  if (!S.n) return;
  const base = $('color-mode').value === 'height' ? (S._height || (S._height = heightColors())) : S.rgb;
  S.shown = new Uint8Array(base);
  const paint = (idx, col) => { const r = col[0] * 255, g = col[1] * 255, b = col[2] * 255; for (let k = 0; k < idx.length; k++) { const i = idx[k] * 3; S.shown[i] = r; S.shown[i + 1] = g; S.shown[i + 2] = b; } };
  S.objects.forEach((o) => paint(o.idxArr, o.color));
  S.preview.forEach((o) => paint(o.idxArr, ACTIVE));
  if (S.highlight) paint(S.highlight.idxArr, RED);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf.col); gl.bufferData(gl.ARRAY_BUFFER, S.shown, gl.DYNAMIC_DRAW); S.dirty = true;
}

// ------------------------------------------------------------------------------------------------------------------------ picking and projection
function project(x, y, z) {                                                                       // model-frame point -> client pixel (relative to the canvas) and depth
  const m = S._m || (S._m = mvp()), cx = m[0] * x + m[4] * y + m[8] * z + m[12], cy = m[1] * x + m[5] * y + m[9] * z + m[13], cw = m[3] * x + m[7] * y + m[11] * z + m[15];
  return { x: (cx / cw + 1) / 2 * canvas.clientWidth, y: (1 - cy / cw) / 2 * canvas.clientHeight, w: cw };
}
function pickAt(px, py, radius = 9) {                                                             // nearest-to-camera point within `radius` px of the cursor (CPU, ~100k points: a few ms)
  if (!S.n) return -1;
  const m = mvp(), W = canvas.clientWidth, H = canvas.clientHeight, X = S.xyz, cand = [];
  let minW = Infinity;
  for (let i = 0; i < S.n; i++) {
    const x = X[i * 3], y = X[i * 3 + 1], z = X[i * 3 + 2], w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w <= 0) continue;
    const sx = (((m[0] * x + m[4] * y + m[8] * z + m[12]) / w) + 1) / 2 * W, sy = (1 - ((m[1] * x + m[5] * y + m[9] * z + m[13]) / w)) / 2 * H;
    const d2 = (sx - px) * (sx - px) + (sy - py) * (sy - py);
    if (d2 <= radius * radius) { cand.push(i, w, d2); if (w < minW) minW = w; }
  }
  let best = -1, bd = Infinity;
  const slack = S.cam.dist * 0.01 + 0.3;                                                          // among the front-most points, the one nearest the cursor
  for (let k = 0; k < cand.length; k += 3) if (cand[k + 1] <= minW + slack && cand[k + 2] < bd) { bd = cand[k + 2]; best = cand[k]; }
  return best;
}
function worldOf(p) { return [p[0] + S.origin[0], p[1] + S.origin[1], p[2] + S.origin[2]]; }

// ------------------------------------------------------------------------------------------------------------------------ actions (the GUI's buttons)
function enableActions(on) { ['btn-new', 'btn-finalize', 'btn-everything', 'btn-text', 'btn-clear-clicks', 'btn-clear-masks'].forEach((id) => { $(id).disabled = !on; }); }
function addObjects(list, source) {
  list.forEach((o) => { o.idxArr = decodeIdx(o.idx); delete o.idx; });
  return list;
}
function labelsRefresh() {
  const host = $('labels'); host.innerHTML = '';
  if (!S.n) return;
  const items = S.objects.concat(S.highlight ? [S.highlight] : []);
  items.forEach((o) => {
    if (!o.idxArr.length) return;
    let sx = 0, sy = 0, sz = 0, cnt = Math.min(o.idxArr.length, 2000), step = Math.max(1, Math.floor(o.idxArr.length / cnt)), n = 0;
    for (let k = 0; k < o.idxArr.length; k += step) { const i = o.idxArr[k] * 3; sx += S.xyz[i]; sy += S.xyz[i + 1]; sz += S.xyz[i + 2]; n++; }
    const p = project(sx / n, sy / n, sz / n); if (p.w <= 0) return;
    const d = document.createElement('div'); d.style.left = p.x + 'px'; d.style.top = p.y + 'px'; d.textContent = `${o.name || o.label} (${o.iou.toFixed(2)})`; host.appendChild(d);
  });
}
function objectsRender() {
  const ul = $('objects'); ul.innerHTML = '';
  S.objects.forEach((o) => {
    const li = document.createElement('li'); li.dataset.id = o.id; if (S.highlight && S.highlight.id === o.id) li.className = 'hl';
    li.innerHTML = `<input type="checkbox" checked title="include in export"><span class="sw" style="background:rgb(${o.color.map((v) => Math.round(v * 255)).join(',')})"></span><input class="nm" type="text" value="${(o.name || o.label).replace(/"/g, '&quot;')}"><span class="meta">${o.n} vox &middot; ${o.iou.toFixed(2)}</span><button class="x" title="remove">&times;</button>`;
    li.querySelector('.nm').addEventListener('input', (e) => { o.name = e.target.value; labelsRefresh(); });
    li.querySelector('.x').addEventListener('click', () => { S.objects = S.objects.filter((q) => q !== o); objectsRender(); recolor(); labelsRefresh(); });
    ul.appendChild(li);
  });
  $('obj-count').textContent = S.objects.length ? `(${S.objects.length})` : '';
  $('btn-export').disabled = !S.objects.length;
}
function pushFinal(list) { list.forEach((o) => { o.color = randColor(); o.name = o.label; S.objects.push(o); }); objectsRender(); recolor(); labelsRefresh(); }

let previewBusy = false, previewQueued = false;
async function updatePreview() {                                                                  // live mask for every click set, including the one being built (GUI: update_segmentation_preview)
  if (previewBusy) { previewQueued = true; return; }
  previewBusy = true;
  try {
    do {
      previewQueued = false;
      const sets = S.allSets.concat(S.currentClicks.length ? [S.currentClicks] : []);
      if (!sets.length) { S.preview = []; } else {
        const r = await api('/api/segment', { sid: S.sid, sets }); S.preview = addObjects(r.objects);
        const o = S.preview[S.preview.length - 1]; if (o) log(`preview: ${o.label} (${o.iou.toFixed(2)}), ${o.n} voxels`);
      }
      recolor();
    } while (previewQueued);
  } catch (e) { log('ERROR ' + e.message); } finally { previewBusy = false; }
}
function addClick(i) {
  if (i < 0) return;
  const p = [S.xyz[i * 3], S.xyz[i * 3 + 1], S.xyz[i * 3 + 2]]; S.currentClicks.push(p); S.lastPick = p;
  const w = worldOf(p); $('hud-click').textContent = `E ${w[0].toFixed(2)}  N ${w[1].toFixed(2)}  Z ${w[2].toFixed(2)}`;
  uploadClicks(); updatePreview();
}
function newObject() {
  if (S.currentClicks.length) { S.allSets.push(S.currentClicks.slice()); S.currentClicks = []; log(`Prompt set ${S.allSets.length} created. Click to start a new one.`); uploadClicks(); }
  else log('No new clicks to form an object. Click on the scene first.');
}
const finalize = guard(async () => {
  newObject();
  if (!S.allSets.length) { log("No prompt sets created. Please pick points and use 'New Object' first."); return; }
  setBusy(1);
  try {
    log(`Segmenting from ${S.allSets.length} prompt set(s)...`);
    const r = await api('/api/segment', { sid: S.sid, sets: S.allSets });
    S.allSets = []; S.currentClicks = []; S.preview = []; uploadClicks();
    pushFinal(addObjects(r.objects));                                                            // finalized masks accumulate (the GUI replaced them); M clears
  } finally { setBusy(-1); }
});
const everything = guard(async () => {
  clearMasks(); clearClicks(); setBusy(1);
  try {
    log("Running 'Segment Everything'...");
    const p = { init_voxel: +$('ev-voxel').value, max_iter: +$('ev-iter').value, min_pts: +$('ev-minpts').value, nms_iou: +$('ev-nms').value, iou_thresh: +$('ev-iou').value };
    const r = await runJob((await api('/api/everything', { sid: S.sid, params: p })).job);
    if (!r.objects.length) { log('Could not generate any masks.'); return; }
    S.cacheReady = true; pushFinal(addObjects(r.objects)); log(`Cached ${r.objects.length} masks for text search.`);
  } finally { setBusy(-1); }
});
const textSearch = guard(async () => {
  const q = $('text-prompt').value.trim();
  if (!q) { log('Warning: Text prompt is empty.'); $('text-prompt').focus(); return; }
  if (!S.cacheReady) { log("Cache is empty. Running 'Segment Everything' first to build it."); await everything(); if (!S.cacheReady) { log('Cache building failed. Cannot perform text search.'); return; } }
  const r = await api('/api/text', { sid: S.sid, prompt: q, topk: 5, template: $('wrap-query').checked });
  const best = r.results[0]; const o = S.objects.find((x) => x.id === best.id);
  log(`Best mask ${best.id} (${best.label}) with similarity ${best.similarity.toFixed(4)}   [embedded as "${r.embedded_as}"]`);
  r.results.slice(1).forEach((x) => log(`   next: ${x.id} (${x.label}) ${x.similarity.toFixed(4)}`));
  if (o) { S.highlight = Object.assign({}, o, { color: RED }); objectsRender(); recolor(); labelsRefresh(); }
});
function clearClicks() { S.currentClicks = []; S.allSets = []; S.preview = []; uploadClicks(); recolor(); }
function clearMasks() { S.objects = []; S.preview = []; S.highlight = null; S.cacheReady = false; objectsRender(); recolor(); labelsRefresh(); }
const exportObjects = guard(async () => {
  const items = [...$('objects').querySelectorAll('li')].filter((li) => li.querySelector('input[type=checkbox]').checked).map((li) => ({ id: li.dataset.id, name: li.querySelector('.nm').value }));
  const r = await api('/api/export', { sid: S.sid, items });
  log(`Exported ${r.instances} instances, ${r.points_labelled.toLocaleString()} of ${r.points.toLocaleString()} points labelled`);
  $('export-links').innerHTML = r.urls.map((u) => `<a href="${u}" download>${u.split('/').pop()}</a>`).join('<br>');
});

// ------------------------------------------------------------------------------------------------------------------------ tiles and loading
function drawMinimap() {
  const c = $('minimap'), g = c.getContext('2d'), W = c.width, H = c.height; g.clearRect(0, 0, W, H); g.fillStyle = '#fff'; g.fillRect(0, 0, W, H);
  const ov = S.overview; if (!ov) return;
  const [x0, y0, x1, y1] = ov.bounds, s = Math.min(W / (x1 - x0), H / (y1 - y0)), ox = (W - (x1 - x0) * s) / 2, oy = (H - (y1 - y0) * s) / 2;
  S._map = { x0, y1, s, ox, oy };
  const cw = (x1 - x0) / ov.nx * s, ch = (y1 - y0) / ov.ny * s, mx = Math.max(...ov.counts, 1);
  for (let r = 0; r < ov.ny; r++) for (let q = 0; q < ov.nx; q++) {
    const v = ov.counts[r * ov.nx + q]; if (!v) continue;
    const t = Math.log1p(v) / Math.log1p(mx); g.fillStyle = `rgb(${Math.round(230 - 150 * t)},${Math.round(236 - 110 * t)},${Math.round(245 - 40 * t)})`; g.fillRect(ox + q * cw, oy + r * ch, cw + 0.6, ch + 0.6);
  }
  g.lineWidth = 1;
  S.tiles.forEach((t) => {
    g.strokeStyle = (S.tileSel && S.tileSel.n === t.n) ? '#007AFF' : 'rgba(0,0,0,0.25)'; g.lineWidth = (S.tileSel && S.tileSel.n === t.n) ? 2 : 1;
    g.strokeRect(ox + (t.x0 - x0) * s, oy + (y1 - t.y1) * s, (t.x1 - t.x0) * s, (t.y1 - t.y0) * s);
  });
}
function tileAt(ev) {
  const r = $('minimap').getBoundingClientRect(), px = (ev.clientX - r.left) * ($('minimap').width / r.width), py = (ev.clientY - r.top) * ($('minimap').height / r.height), m = S._map;
  if (!m) return null; const x = m.x0 + (px - m.ox) / m.s, y = m.y1 - (py - m.oy) / m.s;
  let best = null, bd = Infinity;
  S.tiles.forEach((t) => { if (x >= t.x0 && x < t.x1 && y >= t.y0 && y < t.y1) { const d = Math.hypot(x - (t.x0 + t.x1) / 2, y - (t.y0 + t.y1) / 2); if (d < bd) { bd = d; best = t; } } });
  return best;
}
function selectTile(t) {
  S.tileSel = t; $('btn-load').disabled = !t; drawMinimap();
  $('tile-info').textContent = t ? `tile ${t.n} (row ${t.row}, col ${t.col}): E ${t.x0.toFixed(0)}..${t.x1.toFixed(0)}, N ${t.y0.toFixed(0)}..${t.y1.toFixed(0)}` : 'no tile selected';
}
const fetchTiles = guard(async () => {
  const size = +$('tile-size').value, stride = +$('tile-stride').value;
  S.tiles = (await api(`/api/tiles?size=${size}&stride=${stride}`)).tiles; S.tileSel = null; selectTile(null); log(`${S.tiles.length} tiles of ${size} m, stride ${stride} m`);
});
const loadTile = guard(async () => {
  if (!S.tileSel) return;
  setBusy(1); enableActions(false); $('btn-load').disabled = true;
  try {
    clearMasks(); S.currentClicks = []; S.allSets = []; uploadClicks();
    const res = await runJob((await api('/api/load', { tile: S.tileSel.n, size: +$('tile-size').value, stride: +$('tile-stride').value, grid: +$('tile-grid').value })).job);
    const [xyz, rgb] = await Promise.all([api(`/api/cloud/${res.sid}/xyz`), api(`/api/cloud/${res.sid}/rgb`)]);
    S.sid = res.sid; S.n = res.n_voxels; S.xyz = new Float32Array(xyz); S.rgb = new Uint8Array(rgb); S.origin = res.origin; S.zRange = res.z_range; S._height = null;
    let lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9]; for (let i = 0; i < S.n; i++) for (let j = 0; j < 3; j++) { const v = S.xyz[i * 3 + j]; if (v < lo[j]) lo[j] = v; if (v > hi[j]) hi[j] = v; }
    S.cam.target = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2]; S.cam.pitch = 1.05; S.cam.yaw = -Math.PI / 2; S.cam.dist = Math.max(hi[0] - lo[0], hi[1] - lo[1]) * 0.8; fitCamera(); $('hint').hidden = true;
    gl.bindBuffer(gl.ARRAY_BUFFER, buf.pos); gl.bufferData(gl.ARRAY_BUFFER, S.xyz, gl.STATIC_DRAW);
    recolor(); uploadClicks(); enableActions(true); log(`Model ready. You can now interact with the scene. (${S.n.toLocaleString()} voxels)`);
  } finally { setBusy(-1); $('btn-load').disabled = !S.tileSel; }
});

// ------------------------------------------------------------------------------------------------------------------------ input
(function wireMouse() {
  let drag = null;
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('mousedown', (e) => { drag = { b: e.button, x: e.clientX, y: e.clientY, sx: e.clientX, sy: e.clientY, shift: e.shiftKey, moved: false }; });
  window.addEventListener('mousemove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
    if (Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) > 4) drag.moved = true;
    if (!drag.moved) return;
    const c = S.cam;
    if (drag.b === 1 || (drag.b === 0 && drag.shift)) {                                           // pan in the view plane
      const k = c.dist * 0.0012, cy = Math.cos(c.yaw), sy = Math.sin(c.yaw), sp = Math.sin(c.pitch);
      c.target[0] += (dx * sy - dy * cy * sp) * k; c.target[1] += (-dx * cy - dy * sy * sp) * k; c.target[2] += dy * Math.cos(c.pitch) * k;
    } else if (drag.b === 0) { c.yaw -= dx * 0.005; c.pitch = Math.min(1.553, Math.max(-0.2, c.pitch + dy * 0.005)); }
    S.dirty = true;
  });
  window.addEventListener('mouseup', (e) => {
    if (!drag) return;
    const d = drag; drag = null;
    if (!d.moved && (d.b === 2 || (d.b === 0 && d.shift))) {                                       // right-click or shift-click: prompt point
      const r = canvas.getBoundingClientRect(); addClick(pickAt(e.clientX - r.left, e.clientY - r.top));
    }
  });
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); S.cam.dist = Math.min(5000, Math.max(2, S.cam.dist * Math.exp(e.deltaY * 0.001))); S.dirty = true; }, { passive: false });
})();
window.addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' && e.target.type === 'text') { if (e.key === 'Enter' && e.target.id === 'text-prompt') textSearch(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey || !S.sid) return;
  const k = e.key.toLowerCase();
  if (k === 'n') newObject(); else if (k === 'f') finalize(); else if (k === 'e') everything(); else if (k === 't') { $('text-prompt').focus(); e.preventDefault(); } else if (k === 'c') clearClicks(); else if (k === 'm') clearMasks();
});
$('btn-new').onclick = newObject; $('btn-finalize').onclick = finalize; $('btn-everything').onclick = everything; $('btn-text').onclick = textSearch;
$('btn-clear-clicks').onclick = clearClicks; $('btn-clear-masks').onclick = clearMasks; $('btn-export').onclick = exportObjects; $('btn-load').onclick = loadTile;
$('color-mode').onchange = () => recolor(); $('point-size').oninput = () => { S.dirty = true; };
$('tile-size').onchange = fetchTiles; $('tile-stride').onchange = fetchTiles;
$('minimap').addEventListener('click', (e) => selectTile(tileAt(e)));
$('minimap').addEventListener('dblclick', (e) => { const t = tileAt(e); if (t) { selectTile(t); loadTile(); } });
$('objects').addEventListener('click', (e) => {                                                   // click a row: highlight that mask in red
  const li = e.target.closest('li'); if (!li || e.target.closest('input,button')) return;
  const o = S.objects.find((x) => x.id === li.dataset.id); if (o) { S.highlight = Object.assign({}, o, { color: RED }); objectsRender(); recolor(); labelsRefresh(); }
});

// ------------------------------------------------------------------------------------------------------------------------ main loop and start
function frame() { if (S.dirty) { S._m = null; S.dirty = false; draw(); labelsRefresh(); } requestAnimationFrame(frame); }
new ResizeObserver(() => { S.dirty = true; }).observe(canvas);
(async function start() {
  try {
    S.info = await api('/api/info'); S.overview = await api('/api/overview');
    const d = S.info.everything_defaults;
    $('ev-voxel').value = d.init_voxel; $('ev-iter').value = d.max_iter; $('ev-minpts').value = d.min_pts; $('ev-nms').value = d.nms_iou; $('ev-iou').value = d.iou_thresh;
    $('tile-size').value = S.info.tile_size; $('tile-stride').value = S.info.stride; $('tile-grid').value = S.info.grid_size;
    if (S.info.engine === 'mock') { const b = $('banner'); b.hidden = false; b.textContent = 'MOCK ENGINE: a geometric stand-in, not SNAP. For testing the interface only.'; }
    log(`SNAP web: engine ${S.info.engine}, domain ${S.info.domain}, source ${S.info.source.name} (${S.info.source.points.toLocaleString()} points)`);
    const ck = S.info.checkpoint; if (ck && ck.total) log(`checkpoint: ${ck.missing} of ${ck.total} model keys missing, ${ck.unexpected} unexpected`);
    await fetchTiles(); drawMinimap();
    window.__snap.ready = true; $('loading').hidden = true; $('hint').hidden = false;
  } catch (e) { fatal('Could not start: ' + e.message + '. Is the server still running, and is this the address it printed?'); }
})();
window.__snap = { state: S, project, pickAt, recolor, ready: false, actions: { newObject, finalize, everything, textSearch, clearClicks, clearMasks, exportObjects, loadTile, selectTile } };
requestAnimationFrame(frame);
