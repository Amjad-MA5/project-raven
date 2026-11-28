'use strict';
// Start-up failures must be VISIBLE on the page (a red message), never a silent stall. Runs the real static/app.js in jsdom against a live server with three things broken in turn:
// no WebGL, a shader that does not compile, and a server that cannot be reached. Usage: node test_ui_failures.js <base url> <results.json>
const { JSDOM, VirtualConsole } = require('jsdom');
const fs = require('fs');
const base = process.argv[2], outFile = process.argv[3] || 'ui_failures_results.json';
const results = {};
function check(name, ok, detail = '') { results[name] = { ok: !!ok, detail: String(detail) }; console.log((ok ? 'PASS ' : 'FAIL ') + name + (detail ? '  ' + detail : '')); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function scenario(name, { webgl, shaderOk = true, fetchBroken = false }) {
  const vc = new VirtualConsole(); vc.on('jsdomError', () => {}); vc.on('error', () => {}); vc.on('warn', () => {});
  const dom = await JSDOM.fromURL(base + '/', { runScripts: 'dangerously', resources: 'usable', pretendToBeVisual: true, virtualConsole: vc, beforeParse(w) {
    w.fetch = fetchBroken ? () => Promise.reject(new TypeError('Failed to fetch')) : (u, o) => fetch(new URL(u, base), o);
    w.ResizeObserver = class { observe() {} disconnect() {} };
    const gl = new Proxy({}, { get: (t, k) => {
      if (k === 'getShaderParameter') return () => shaderOk; if (k === 'getShaderInfoLog') return () => 'ERROR: 0:3: syntax error near gl_PointSize';
      if (k === 'getProgramParameter') return () => true; if (k === 'getAttribLocation') return () => 0;
      return /^[A-Z_0-9]+$/.test(String(k)) ? 1 : () => ({});
    } });
    const P = w.HTMLCanvasElement.prototype;
    P.getContext = function (t) { return t === 'webgl' ? (webgl ? gl : null) : new Proxy({}, { get: () => () => {}, set: () => true }); };
    Object.defineProperty(P, 'clientWidth', { get() { return 800; } }); Object.defineProperty(P, 'clientHeight', { get() { return 600; } });
  } });
  const w = dom.window, el = (id) => w.document.getElementById(id);
  const t0 = Date.now();
  while (Date.now() - t0 < 6000 && el('banner').className !== 'fatal') await sleep(50);
  const out = { fatal: el('banner').className === 'fatal', visible: !el('banner').hidden, text: el('banner').textContent, loadingHidden: el('loading').hidden, consolePanel: el('console').textContent, ready: !!(w.__snap && w.__snap.ready) };
  w.close(); return out;
}

(async () => {
  try {
    let r = await scenario('no webgl', { webgl: false });
    check('no WebGL: a red message on the page explains it and points to chrome://gpu; the "Starting" note is gone', r.fatal && r.visible && /WebGL is not available/.test(r.text) && /chrome:\/\/gpu/.test(r.text) && r.loadingHidden && !r.ready, r.text.slice(0, 110));
    check('no WebGL: the explicit message is not overwritten by a generic "JavaScript error" one', !/^JavaScript error/.test(r.text) && /ERROR WebGL is not available/.test(r.consolePanel));
    r = await scenario('shader error', { webgl: true, shaderOk: false });
    check('a shader that does not compile: the page shows the GLSL error text', r.fatal && r.visible && /JavaScript error/.test(r.text) && /syntax error near gl_PointSize/.test(r.text) && r.loadingHidden && !r.ready, r.text.slice(0, 130));
    r = await scenario('server unreachable', { webgl: true, fetchBroken: true });
    check('server unreachable: the page says it could not start and asks whether the server is running', r.fatal && r.visible && /Could not start/.test(r.text) && /server still running/.test(r.text) && r.loadingHidden && !r.ready, r.text.slice(0, 130));
    // control: the same page with everything working must NOT show the red message
    const vc = new VirtualConsole(); vc.on('jsdomError', () => {}); vc.on('error', () => {});
    const dom = await JSDOM.fromURL(base + '/', { runScripts: 'dangerously', resources: 'usable', pretendToBeVisual: true, virtualConsole: vc, beforeParse(w) {
      w.fetch = (u, o) => fetch(new URL(u, base), o); w.ResizeObserver = class { observe() {} disconnect() {} };
      const gl = new Proxy({}, { get: (t, k) => (k === 'getShaderParameter' || k === 'getProgramParameter') ? () => true : (k === 'getAttribLocation' ? () => 0 : (/^[A-Z_0-9]+$/.test(String(k)) ? 1 : () => ({}))) });
      const P = w.HTMLCanvasElement.prototype; P.getContext = function (t) { return t === 'webgl' ? gl : new Proxy({}, { get: () => () => {}, set: () => true }); };
      Object.defineProperty(P, 'clientWidth', { get() { return 800; } }); Object.defineProperty(P, 'clientHeight', { get() { return 600; } });
    } });
    const w = dom.window, t0 = Date.now(); while (Date.now() - t0 < 8000 && !(w.__snap && w.__snap.ready)) await sleep(50);
    const b = w.document.getElementById('banner');
    check('control (nothing broken): no red message, "Starting" note hidden, the hint tells you to pick a tile', !!(w.__snap && w.__snap.ready) && b.className !== 'fatal' && w.document.getElementById('loading').hidden && !w.document.getElementById('hint').hidden && /Pick a tile/.test(w.document.getElementById('hint').textContent));
    w.close();
  } catch (e) { check('test run completed', false, e.stack || e.message); }
  fs.writeFileSync(outFile, JSON.stringify(results, null, 1));
  const ok = Object.values(results).filter((r) => r.ok).length; console.log(`\n${ok}/${Object.keys(results).length} checks passed`);
  process.exit(ok === Object.keys(results).length ? 0 : 1);
})();
