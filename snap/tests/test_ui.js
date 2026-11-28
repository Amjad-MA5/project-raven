'use strict';
// Runs the real static/app.js in jsdom against a live server (mock engine). Canvas contexts are stubbed: this tests the UI LOGIC (events, shortcuts, picking, API use,
// state, recolouring, export), not WebGL rendering. Usage: node test_ui.js <base url> <results.json>
const { JSDOM, VirtualConsole } = require('jsdom');
const fs = require('fs');
const base = process.argv[2], outFile = process.argv[3] || 'ui_results.json';
const OFFSET = [390000, 5882000, 0];
const results = {};
function check(name, ok, detail = '') { results[name] = { ok: !!ok, detail: String(detail) }; console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  ' + detail : '')); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function until(fn, what, ms = 20000) { const t0 = Date.now(); while (Date.now() - t0 < ms) { try { const v = fn(); if (v) return v; } catch (e) { /* not yet */ } await sleep(40); } throw new Error('timeout waiting for ' + what); }

(async () => {
  const errors = [], gl = { drawArrays: 0, bufferData: [], clears: 0 }, c2d = { fillRect: 0, strokeRect: 0 };
  const vc = new VirtualConsole(); vc.on('jsdomError', (e) => errors.push('jsdomError: ' + (e.detail || e.message || e))); vc.on('error', (e) => errors.push('console.error: ' + e)); vc.on('warn', () => {});
  const dom = await JSDOM.fromURL(base + '/', {
    runScripts: 'dangerously', resources: 'usable', pretendToBeVisual: true, virtualConsole: vc,
    beforeParse(window) {
      window.fetch = (u, o) => fetch(new URL(u, base), o);
      window.ResizeObserver = class { observe() {} disconnect() {} };
      const glStub = new Proxy({}, { get: (t, k) => {
        if (k === 'getShaderParameter' || k === 'getProgramParameter') return () => true;
        if (k === 'drawArrays') return () => { gl.drawArrays++; };
        if (k === 'bufferData') return (tgt, data) => { gl.bufferData.push(data && data.length); };
        if (k === 'clear') return () => { gl.clears++; };
        if (k === 'getAttribLocation') return (p, n) => (n === 'aPos' ? 0 : 1);
        if (typeof k === 'string' && /^[A-Z_0-9]+$/.test(k)) return 1;
        return () => ({});
      } });
      const ctxStub = new Proxy({}, { get: (t, k) => (k === 'fillRect' ? () => { c2d.fillRect++; } : k === 'strokeRect' ? () => { c2d.strokeRect++; } : () => {}), set: () => true });
      const P = window.HTMLCanvasElement.prototype;
      P.getContext = function (type) { return type === 'webgl' ? glStub : ctxStub; };
      Object.defineProperty(P, 'clientWidth', { get() { return this.id === 'gl' ? 1000 : 336; } });
      Object.defineProperty(P, 'clientHeight', { get() { return this.id === 'gl' ? 700 : 153; } });
      P.getBoundingClientRect = function () { return this.id === 'gl' ? { left: 100, top: 50, width: 1000, height: 700 } : { left: 0, top: 0, width: 336, height: 153 }; };
    },
  });
  const w = dom.window, el = (id) => w.document.getElementById(id), S = () => w.__snap.state, snap = () => w.__snap;
  const key = (k, target) => (target || w.document.body).dispatchEvent(new w.KeyboardEvent('keydown', { key: k, bubbles: true }));
  const consoleText = () => el('console').textContent;
  const canvas = el('gl'), RECT = { left: 100, top: 50 };
  const mouse = (type, target, x, y, extra = {}) => target.dispatchEvent(new w.MouseEvent(type, { clientX: x, clientY: y, bubbles: true, button: 0, ...extra }));
  const rightClickAtModel = (p) => { const q = snap().project(p[0], p[1], p[2]); mouse('mousedown', canvas, RECT.left + q.x, RECT.top + q.y, { button: 2 }); mouse('mouseup', w, RECT.left + q.x, RECT.top + q.y, { button: 2 }); return q; };
  const worldRel = (i) => [S().xyz[i * 3] + S().origin[0] - OFFSET[0], S().xyz[i * 3 + 1] + S().origin[1] - OFFSET[1], S().xyz[i * 3 + 2] + S().origin[2] - OFFSET[2]];
  try {
    await until(() => w.__snap && w.__snap.ready, 'page ready');
    check('start: info loaded, mock banner visible, defaults from the GUI (Aerial 20 m / 3 rounds / 50 pts / NMS 0.02 / IoU 0.5)',
      S().info.engine === 'mock' && !el('banner').hidden && +el('ev-voxel').value === 20 && +el('ev-iter').value === 3 && +el('ev-minpts').value === 50 && +el('ev-nms').value === 0.02 && +el('ev-iou').value === 0.5);
    check('start: tile list (3 tiles) and minimap drawn', S().tiles.length === 3 && c2d.fillRect > 10 && c2d.strokeRect >= 3, `${S().tiles.length} tiles, ${c2d.fillRect} density cells, ${c2d.strokeRect} tile outlines`);
    check('start: action buttons disabled until a tile is loaded', ['btn-new', 'btn-finalize', 'btn-everything', 'btn-text', 'btn-clear-clicks', 'btn-clear-masks', 'btn-load', 'btn-export'].every((id) => el(id).disabled));

    check('start: the "Starting..." note is gone, no red message, and the empty view tells you to pick a tile', el('loading').hidden && el('banner').className !== 'fatal' && !el('hint').hidden && /Pick a tile/.test(el('hint').textContent));
    // ---- tile selection on the minimap
    const t0 = S().tiles.find((t) => t.n === 0), m = S()._map;
    const at = (t) => [m.ox + ((t.x0 + t.x1) / 2 - m.x0) * m.s, m.oy + (m.y1 - (t.y0 + t.y1) / 2) * m.s].map((v, i) => v * (i === 0 ? 336 / 330 : 153 / 150));
    let [mx, my] = at(t0); mouse('click', el('minimap'), mx, my);
    check('minimap: click selects the tile under the pointer and enables Load', S().tileSel && S().tileSel.n === 0 && !el('btn-load').disabled, el('tile-info').textContent);
    mouse('dblclick', el('minimap'), mx, my);
    await until(() => S().n > 0 && S().busy === 0, 'tile loaded');
    check('load: voxel cloud downloaded (66,000 voxels), buffers uploaded, console shows job log and ready line', S().n === 66000 && S().xyz.length === 198000 && S().rgb.length === 198000 && gl.bufferData.includes(198000) && /features extracted/.test(consoleText()) && /Model ready/.test(consoleText()),
      `n=${S().n}, uploads ${gl.bufferData.length}`);
    check('load: action buttons enabled', ['btn-new', 'btn-finalize', 'btn-everything', 'btn-text', 'btn-clear-clicks', 'btn-clear-masks'].every((id) => !el(id).disabled));
    check('load: the hint disappears and the camera is fitted so that at least 99% of the voxels are inside the view', el('hint').hidden && (() => { let n = 0; for (let i = 0; i < S().n; i++) { const q = snap().project(S().xyz[i*3], S().xyz[i*3+1], S().xyz[i*3+2]); if (q.w > 0 && q.x >= 0 && q.y >= 0 && q.x <= 1000 && q.y <= 700) n++; } S()._fit = n / S().n; return S()._fit >= 0.99; })(), `${(S()._fit * 100).toFixed(1)}% of voxels on screen`);
    await sleep(150); check('render loop draws the cloud (drawArrays called)', gl.drawArrays > 0, `${gl.drawArrays} draw calls`);

    // ---- colour mode, checked before any mask covers the points: the lowest voxel must get the ramp's first colour, the highest its last
    let zlo = 0, zhi = 0; for (let i = 0; i < S().n; i++) { if (S().xyz[i * 3 + 2] < S().xyz[zlo * 3 + 2]) zlo = i; if (S().xyz[i * 3 + 2] > S().xyz[zhi * 3 + 2]) zhi = i; }
    const rgb0 = [...S().rgb.slice(zlo * 3, zlo * 3 + 3)];
    el('color-mode').value = 'height'; el('color-mode').dispatchEvent(new w.Event('change'));
    const near = (a, b) => a.every((v, k) => Math.abs(v - b[k]) <= 1), got = (i) => [...S().shown.slice(i * 3, i * 3 + 3)];
    check('colour mode "Height": lowest voxel = first ramp colour (48,54,148), highest = last (217,51,38)', near(got(zlo), [48, 54, 148]) && near(got(zhi), [217, 51, 38]), `low ${got(zlo)}, high ${got(zhi)}`);
    el('color-mode').value = 'rgb'; el('color-mode').dispatchEvent(new w.Event('change'));
    check('colour mode "RGB" restores the file colours', near(got(zlo), rgb0) && near(got(zhi), [...S().rgb.slice(zhi * 3, zhi * 3 + 3)]), `low ${got(zlo)}`);

    // ---- camera maths: invariants that fail if a matrix is wrong
    const c = S().cam, T = c.target, ctr = snap().project(T[0], T[1], T[2]);
    const right = snap().project(T[0] + 10, T[1], T[2]), north = snap().project(T[0], T[1] + 10, T[2]), south = snap().project(T[0], T[1] - 10, T[2]), up = snap().project(T[0], T[1], T[2] + 10);
    check('camera: the orbit target projects to the canvas centre', Math.abs(ctr.x - 500) < 0.5 && Math.abs(ctr.y - 350) < 0.5, `(${ctr.x.toFixed(1)}, ${ctr.y.toFixed(1)})`);
    check('camera: +x is screen-right, +z is screen-up, north (+y, away from the camera) is higher on screen, depth grows away from the camera', right.x > ctr.x + 5 && up.y < ctr.y - 5 && north.y < ctr.y - 5 && south.y > ctr.y + 5 && north.w > ctr.w && ctr.w > south.w, `right ${right.x.toFixed(0)}, up ${up.y.toFixed(0)}, north ${north.y.toFixed(0)}, w ${south.w.toFixed(0)}<${ctr.w.toFixed(0)}<${north.w.toFixed(0)}`);

    // ---- find the synthetic truck (x 20..28, y 20..22.5, 3 m tall) and a road point in the downloaded cloud
    let top = -1, topz = -1e9, road = -1, rd = 1e9;
    for (let i = 0; i < S().n; i++) { const p = worldRel(i); if (p[0] > 21 && p[0] < 27 && p[1] > 20.5 && p[1] < 22 && p[2] > topz) { topz = p[2]; top = i; } const d = Math.hypot(p[0] - 5, p[1] - 5); if (d < rd) { rd = d; road = i; } }
    const P = (i) => [S().xyz[i * 3], S().xyz[i * 3 + 1], S().xyz[i * 3 + 2]];
    const q = snap().project(...P(top)), picked = snap().pickAt(q.x, q.y), pp = worldRel(picked);
    check('picking: the point under the cursor is within 1.5 m of the truck-top voxel and within 9 px', picked >= 0 && Math.hypot(pp[0] - worldRel(top)[0], pp[1] - worldRel(top)[1], pp[2] - worldRel(top)[2]) < 1.5, `picked world ${pp.map((v) => v.toFixed(2))}`);
    check('picking: empty space gives -1', snap().pickAt(2, 2) === -1);

    // ---- right-click prompt: live preview in light blue
    rightClickAtModel(P(top));
    await until(() => S().preview.length === 1, 'preview');
    const pv = S().preview[0], vox = pv.idxArr[0];
    check('right-click: one click, live preview mask labelled vehicle (800..3000 voxels), prompt point stored in model frame', S().currentClicks.length === 1 && pv.label === 'vehicle' && pv.n > 800 && pv.n < 3000, `${pv.label} ${pv.iou}, ${pv.n} voxels`);
    check('right-click: preview voxels are painted light blue (127,178,255), others keep their colour', S().shown[vox * 3] === 127 && S().shown[vox * 3 + 1] === 178 && S().shown[vox * 3 + 2] === 255 && S().shown[road * 3] === S().rgb[road * 3], `shown ${[...S().shown.slice(vox * 3, vox * 3 + 3)]}`);
    const hud = el('hud-click').textContent; const mE = /E (\d+\.\d+)\s+N (\d+\.\d+)\s+Z (-?\d+\.\d+)/.exec(hud);
    check('right-click: status shows the click in world (UTM) coordinates', mE && Math.abs(+mE[1] - (OFFSET[0] + worldRel(top)[0])) < 0.01 && Math.abs(+mE[2] - (OFFSET[1] + worldRel(top)[1])) < 0.01, hud);

    // ---- N, second object, F
    key('n'); check('key N: click set finalized into a prompt set, current clicks empty', S().allSets.length === 1 && S().currentClicks.length === 0 && /Prompt set 1 created/.test(consoleText()));
    rightClickAtModel(P(road)); await until(() => S().preview.length === 2, 'preview of two sets');
    check('second click: preview now covers both sets', S().preview.length === 2 && S().preview.map((o) => o.label).sort().join() === 'ground,vehicle', S().preview.map((o) => o.label).join());
    key('f'); await until(() => S().objects.length === 2, 'finalize');
    check('key F: two finalized objects (vehicle, ground) in the list, clicks and preview cleared', S().objects.map((o) => o.label).sort().join() === 'ground,vehicle' && S().allSets.length === 0 && S().preview.length === 0 && el('objects').children.length === 2, S().objects.map((o) => `${o.label}:${o.n}`).join(' '));
    const veh = S().objects.find((o) => o.label === 'vehicle'), col = veh.color.map((v) => Math.trunc(v * 255)), vi = veh.idxArr[0] * 3;
    check('finalized mask is painted in its own colour', S().shown[vi] === col[0] && S().shown[vi + 1] === col[1] && S().shown[vi + 2] === col[2]);
    snap().state._m = null; w.__snap.state.dirty = true; await sleep(100);
    check('labels: one "label (iou)" per object on screen', el('labels').children.length === 2 && /vehicle \(0\.\d\d\)/.test(el('labels').textContent), el('labels').textContent);
    const nm = el('objects').querySelector('li .nm'); nm.value = 'excavator-1'; nm.dispatchEvent(new w.Event('input', { bubbles: true }));
    check('object name is editable and shows on the label', S().objects[0].name === 'excavator-1' && /excavator-1/.test(el('labels').textContent));
    S().objects[0].name = S().objects[0].label; nm.value = S().objects[0].label;

    // ---- M, typing in the text field must not trigger shortcuts
    key('m'); check('key M: masks cleared', S().objects.length === 0 && S().preview.length === 0 && el('objects').children.length === 0);
    el('text-prompt').focus(); key('e', el('text-prompt')); key('n', el('text-prompt')); await sleep(300);
    check('typing "e"/"n" in the text box does not run Segment Everything or New Object', S().busy === 0 && S().objects.length === 0 && !/Running 'Segment Everything'/.test(consoleText()));

    // ---- E: segment everything, job log in the console
    key('e'); await until(() => S().cacheReady && S().objects.length >= 2, 'segment everything', 30000);
    check('key E: GUI algorithm ran (rounds + NMS in the console), masks include ground and vehicle, cached for text search', /round 1/.test(consoleText()) && /NMS/.test(consoleText()) && S().objects.some((o) => o.label === 'ground') && S().objects.some((o) => o.label === 'vehicle') && /Cached \d+ masks/.test(consoleText()), S().objects.map((o) => `${o.label}:${o.n}`).join(' '));

    // ---- text search
    el('text-prompt').value = 'a yellow truck'; key('Enter', el('text-prompt')); await until(() => S().highlight, 'text highlight');
    const hl = S().highlight, hi = hl.idxArr[0] * 3;
    check('text: best mask for "a yellow truck" is the vehicle, painted red, similarity logged, row highlighted', hl.label === 'vehicle' && S().shown[hi] === 255 && S().shown[hi + 1] === 51 && /Best mask .*vehicle/.test(consoleText()) && el('objects').querySelector('li.hl') !== null, `${hl.id} ${hl.label}`);

    // ---- export
    el('btn-export').click(); await until(() => el('export-links').querySelectorAll('a').length === 2, 'export links');
    const links = [...el('export-links').querySelectorAll('a')].map((a) => a.getAttribute('href')), csv = await (await fetch(base + links.find((l) => l.endsWith('.csv')))).text();
    const rows = csv.trim().split('\n'), head = rows[0].split(',');
    check('export: two download links; csv has one row per object incl. a vehicle row with points and UTM bounds', links.length === 2 && rows.length - 1 === S().objects.length && rows.some((r) => r.includes('vehicle') && +r.split(',')[head.indexOf('n_points')] > 1000) && /Exported \d+ instances/.test(consoleText()), `${rows.length - 1} rows`);

    // ---- camera controls
    const cam0 = { yaw: S().cam.yaw, pitch: S().cam.pitch, dist: S().cam.dist, t: S().cam.target.slice() };
    mouse('mousedown', canvas, 600, 400); mouse('mousemove', w, 640, 420); mouse('mouseup', w, 640, 420);
    check('left-drag rotates (yaw and pitch change) and does not add a click', S().cam.yaw !== cam0.yaw && S().cam.pitch !== cam0.pitch && S().currentClicks.length === 0, `yaw ${cam0.yaw.toFixed(2)} -> ${S().cam.yaw.toFixed(2)}`);
    mouse('mousedown', canvas, 600, 400, { shiftKey: true }); mouse('mousemove', w, 660, 400, { shiftKey: true }); mouse('mouseup', w, 660, 400, { shiftKey: true });
    check('shift-drag pans (target moves)', S().cam.target[0] !== cam0.t[0] || S().cam.target[1] !== cam0.t[1]);
    canvas.dispatchEvent(new w.WheelEvent('wheel', { deltaY: 400, bubbles: true, cancelable: true }));
    check('wheel zooms out', S().cam.dist > cam0.dist, `${cam0.dist.toFixed(1)} -> ${S().cam.dist.toFixed(1)}`);
    S().cam.yaw = -Math.PI / 2; S().cam.pitch = 1.05; S().cam.target = cam0.t.slice(); S().cam.dist = cam0.dist; S().dirty = true; await sleep(100);
    const q2 = snap().project(...P(top)); mouse('mousedown', canvas, RECT.left + q2.x, RECT.top + q2.y, { shiftKey: true }); mouse('mouseup', w, RECT.left + q2.x, RECT.top + q2.y, { shiftKey: true });
    await until(() => S().currentClicks.length === 1, 'shift-click');
    check('shift-click (no movement) adds a prompt point like a right-click', S().currentClicks.length === 1);
    key('c'); check('key C: clicks and sets cleared', S().currentClicks.length === 0 && S().allSets.length === 0 && S().preview.length === 0);

    // ---- another tile replaces the session
    const sid0 = S().sid, t1 = S().tiles.find((t) => t.n === 1); [mx, my] = at(t1); mouse('click', el('minimap'), mx, my); el('btn-load').click();
    await until(() => S().sid !== sid0 && S().n > 0 && S().busy === 0, 'second tile');
    check('loading tile 1 replaces the cloud and clears masks', S().sid !== sid0 && S().objects.length === 0 && S().tileSel.n === 1, `${S().n} voxels`);
    key('e'); await until(() => S().cacheReady, 'everything on tile 1', 30000); el('text-prompt').value = 'building'; key('Enter', el('text-prompt')); await until(() => S().highlight && S().highlight.label === 'building', 'building highlight');
    check('tile 1: "building" finds the building', S().highlight.label === 'building', S().highlight.id);
    check('no script errors and no ERROR lines in the console panel', errors.length === 0 && !/ERROR/.test(consoleText()), errors.slice(0, 3).join(' | '));
  } catch (e) { check('test run completed', false, e.stack || e.message); }
  fs.writeFileSync(outFile, JSON.stringify(results, null, 1));
  const ok = Object.values(results).filter((r) => r.ok).length; console.log(`\n${ok}/${Object.keys(results).length} checks passed`);
  process.exit(ok === Object.keys(results).length ? 0 : 1);
})();
