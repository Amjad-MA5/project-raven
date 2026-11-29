'use strict';

window.createBoxEditor = function ({map, ctx, info, local, toRaster, toScreen, draw}) {
  document.body.classList.add('box-editor');
  document.title = 'TIFF annotator';
  document.querySelector('h1').textContent = document.title;
  const panel = document.createElement('section');
  panel.id = 'box-panel';
  panel.innerHTML = `
    <header><h2>Bounding boxes</h2><span id="box-count"></span></header>
    <div class="box-modes" role="group" aria-label="Map mode">
      <button id="box-label" aria-pressed="true">Label</button>
      <button id="box-navigate" aria-pressed="false">Navigate</button>
    </div>
    <p id="box-hint" class="muted"></p>
    <div class="box-class-tools">
      <label for="box-default-class">Class for new boxes</label>
      <button id="box-new-class" aria-controls="box-class-form" aria-expanded="false">+ New class</button>
    </div>
    <select id="box-default-class"><option value="">Unassigned</option></select>
    <form id="box-class-form" hidden>
      <label for="box-class-name">New class name</label>
      <div class="box-class-tools">
        <input id="box-class-name" maxlength="80" required autocomplete="off">
        <button type="submit">Add</button>
      </div>
    </form>
    <div class="box-details">
      <span id="box-selection" class="muted"></span>
      <button id="box-delete" title="Delete selected box (Delete)">Delete</button>
    </div>
    <div id="box-selected-class-row" hidden>
      <label class="box-angle-row">Rotation (°)
        <input id="box-angle" type="number" step="0.1" aria-label="Rotation in degrees">
      </label>
      <div id="box-angle-note" role="status" class="muted"></div>
      <label for="box-selected-class">Selected box class</label>
      <select id="box-selected-class"><option value="">Unassigned</option></select>
    </div>
    <div class="box-save"><span id="box-status" class="muted" role="status"></span>
      <button id="box-retry" hidden>Retry</button></div>
    <div id="box-model" hidden>
      <header><h2>Model boxes</h2><span id="box-model-count"></span></header>
      <p class="muted">Dashed boxes come from the detector and are not checked yet. Move, resize, rotate or
        reclassify one, or press <b>C</b>, to mark it checked (solid). <b>Delete</b> removes a wrong one.
        <b>]</b> / <b>[</b> select the next / previous unchecked box in the active class.</p>
      <div id="box-model-classes"></div>
      <div id="box-model-current" class="muted"></div>
    </div>`;
  document.querySelector('aside section').after(panel);
  const el = id => panel.querySelector('#box-' + id);
  const boxes = new Map();
  const classes = new Set();
  const defaultClass = el('default-class');
  const selectedClass = el('selected-class');
  const classForm = el('class-form');
  const className = el('class-name');
  const pending = [];
  let labeling = true, selected = null, gesture = null, lastSize = null;
  let imageId = null, saving = false, failure = '';
  let activeClass = null;
  const CLASS_COLORS = {manhole: '#4fd1e8', gully: '#ff9b54', 'pipe outlet': '#7ee081', unsure: '#c59bff'};
  const classColor = name => CLASS_COLORS[(name ?? '').toLowerCase()] ?? '#fff';
  const isModel = box => box?.source === 'model' || box?.source === 'model-checked';
  const unchecked = box => box?.source === 'model';

  function updatePanel() {
    el('count').textContent = String(boxes.size);
    const box = boxes.get(selected);
    el('selection').textContent = box ? box.width + ' × ' + box.height + ' px' : 'No box selected';
    el('delete').disabled = !box || !labeling;
    el('selected-class-row').hidden = !box || !labeling;
    selectedClass.value = box?.class ?? '';
    if (document.activeElement !== el('angle')) el('angle').value = box?.angle ?? 0;
    defaultClass.disabled = el('new-class').disabled = !imageId || !labeling;
    el('status').textContent = failure || (!imageId ? 'Loading labels…' : pending.length ? 'Saving…' : 'All edits saved');
    el('status').dataset.error = String(Boolean(failure));
    el('retry').hidden = !failure;
    updateModelPanel();
  }

  function modelClasses() {
    const names = new Map();
    for (const box of boxes.values()) if (isModel(box)) {
      const name = box.class ?? 'Unassigned', n = names.get(name) ?? {open: 0, all: 0};
      n.all++; if (unchecked(box)) n.open++; names.set(name, n);
    }
    return names;
  }

  function updateModelPanel() {
    const names = modelClasses(), list = el('model-classes');
    el('model').hidden = !names.size;
    if (!names.size) return;
    let open = 0, all = 0;
    for (const n of names.values()) { open += n.open; all += n.all; }
    el('model-count').textContent = `${open} to check / ${all}`;
    if (!activeClass || !names.has(activeClass)) activeClass = [...names].find(([, n]) => n.open)?.[0] ?? [...names.keys()][0];
    const key = [...names].map(([k, n]) => k + n.open + '/' + n.all).join('|') + activeClass;
    if (list.dataset.key === key) return;
    list.dataset.key = key;
    list.replaceChildren();
    for (const [name, n] of names) {
      const row = document.createElement('div');
      row.className = 'box-model-row' + (name === activeClass ? ' active' : '');
      row.innerHTML = '<span class="name"><i></i><span></span></span><span class="n"></span>'
        + '<button data-step="-1" title="Previous unchecked">‹</button><button data-step="1" title="Next unchecked">›</button>';
      row.querySelector('i').style.background = classColor(name === 'Unassigned' ? '' : name);
      row.querySelector('.name span').textContent = name;
      row.querySelector('.n').textContent = `${n.open} / ${n.all}`;
      for (const b of row.querySelectorAll('button')) b.onclick = () => { activeClass = name; step(+b.dataset.step); map.focus(); };
      list.append(row);
    }
  }

  // Select the next unchecked model box of the active class and centre the map on it.
  function step(direction) {
    const items = [...boxes.values()].filter(b => unchecked(b) && (b.class ?? 'Unassigned') === activeClass);
    if (!items.length) { el('model-current').textContent = `No unchecked ${activeClass} boxes left.`; updateModelPanel(); return; }
    const at = items.findIndex(b => b.id === selected);
    const box = items[at < 0 ? (direction > 0 ? 0 : items.length - 1) : (at + direction + items.length) % items.length];
    selected = box.id;
    const [a, b, c, d, e, f] = info.transform, cx = box.x + box.width / 2, cy = box.y + box.height / 2;
    const width = Math.max(8, 6 * Math.max(box.width, box.height) * info.resolution[0]);
    location.hash = `E=${(a * cx + b * cy + c).toFixed(2)}&N=${(d * cx + e * cy + f).toFixed(2)}&width=${width.toFixed(0)}`;
    el('model-current').textContent = `${activeClass}: ${items.indexOf(box) + 1} of ${items.length} unchecked`;
    updatePanel();
    draw();
  }

  function confirmSelected() {
    const before = boxes.get(selected);
    if (!labeling || gesture || !unchecked(before)) return;
    const after = {...before, source: 'model-checked'};
    boxes.set(before.id, after);
    enqueue({before, after});
  }

  async function loadBoxes() {
    failure = '';
    updatePanel();
    try {
      const response = await fetch('/api/annotations');
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || response.statusText);
      for (const name of data.classes ?? []) addOption(name);
      for (const box of data.boxes) boxes.set(box.id, box);
      imageId = data.image.id;
    } catch (error) {
      failure = 'Could not load labels. ' + error.message;
    }
    updatePanel();
    draw();
  }

  async function flush() {
    if (saving || failure) return;
    saving = true;
    try {
      while (pending.length) {
        const response = await fetch('/api/annotations', {
          method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(pending[0])
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || response.statusText);
        pending.shift();
      }
    } catch (error) {
      failure = 'Unsaved edits. ' + error.message;
    } finally {
      saving = false;
      updatePanel();
    }
  }

  function enqueue(edit) {
    pending.push({image: imageId, ...edit});
    updatePanel();
    flush();
    draw();
  }
  function commit(before, after) {
    if (after && unchecked(before)) {
      after = {...after, source: 'model-checked'};
      boxes.set(after.id, after);
    }
    enqueue({before, after});
  }

  function addOption(name) {
    classes.add(name);
    defaultClass.add(new Option(name, name));
    selectedClass.add(new Option(name, name));
  }

  function showClassForm(open) {
    classForm.hidden = !open;
    el('new-class').setAttribute('aria-expanded', String(open));
    if (open) className.focus();
  }

  el('new-class').onclick = () => showClassForm(classForm.hidden);
  className.oninput = () => className.setCustomValidity('');
  classForm.onsubmit = event => {
    event.preventDefault();
    const name = className.value.trim();
    if (!name || /[\p{Cc}\p{Cs}\p{Zl}\p{Zp}]/u.test(name)) {
      className.setCustomValidity('Enter a class name on one line.');
      className.reportValidity();
      return;
    }
    if (!classes.has(name)) {
      addOption(name);
      enqueue({add_class: name});
    }
    defaultClass.value = name;
    classForm.reset();
    showClassForm(false);
    map.focus();
  };
  selectedClass.onchange = () => {
    const before = boxes.get(selected);
    if (!before || !labeling || gesture) return;
    const after = {...before};
    if (selectedClass.value) after.class = selectedClass.value;
    else delete after.class;
    boxes.set(selected, after);
    commit(before, after);
    map.focus();
  };

  el('retry').onclick = () => {
    if (!imageId) return loadBoxes();
    failure = '';
    updatePanel();
    flush();
  };
  window.addEventListener('beforeunload', event => {
    if (pending.length) { event.preventDefault(); event.returnValue = ''; }
  });

  const clamp = (n, min, max) => Math.max(min, Math.min(max, Math.round(n)));
  const degrees = Math.PI / 180;
  const handleAxes = {nw: [-1, -1], ne: [1, -1], sw: [-1, 1], se: [1, 1],
                      n: [0, -1], s: [0, 1], w: [-1, 0], e: [1, 0]};
  function turn(x, y, angle = 0) {
    const c = Math.cos(angle * degrees), s = Math.sin(angle * degrees);
    return [c * x - s * y, s * x + c * y];
  }

  // Axis-aligned half extents of the oriented rectangle, in raster pixels.
  function extents(box) {
    const [c, s] = turn(1, 0, box.angle).map(Math.abs);
    return [(box.width * c + box.height * s) / 2, (box.width * s + box.height * c) / 2];
  }

  function position(box, cx, cy) {
    const [rx, ry] = extents(box);
    if (2 * rx > info.width + 1e-7 || 2 * ry > info.height + 1e-7) return null;
    return {...box, x: Math.max(rx, Math.min(cx, info.width - rx)) - box.width / 2,
                    y: Math.max(ry, Math.min(cy, info.height - ry)) - box.height / 2};
  }

  function rotated(box, angle) {
    const next = {...box};
    const tenths = ((Math.round(angle * 10) % 3600) + 3600) % 3600;
    if (tenths) next.angle = tenths / 10;
    else delete next.angle;
    const result = position(next, box.x + box.width / 2, box.y + box.height / 2);
    el('angle-note').textContent = result ? '' : 'This box is too large to fit at that angle.';
    return result;
  }

  el('angle').onchange = event => {
    const input = event.target, box = boxes.get(selected);
    if (!labeling || !box || gesture) return;
    const angle = input.valueAsNumber;
    const after = Number.isFinite(angle) ? rotated(box, angle % 360) : null;
    input.value = (after ?? box).angle ?? 0;
    if (after && after.angle !== box.angle) {
      boxes.set(box.id, after);
      commit(box, after);
    }
  };
  el('angle').onkeydown = e => { if (e.key === 'Enter') map.focus(); };

  // Grow one local axis while keeping its opposite edge anchored. Only the two
  // moving corners can reach a new image boundary when the rectangle expands.
  function resizeAxis(box, dimension, sign, distance) {
    if (!sign) return box;
    const [ux, uy] = turn(dimension === 'width' ? sign : 0, dimension === 'height' ? sign : 0, box.angle);
    const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
    const [rx, ry] = extents(box);
    function room(unit, center, radius, limit) {
      if (Math.abs(unit) < 1e-12) return Infinity;
      const gap = unit > 0 ? limit - center - radius : center - radius;
      return Math.max(0, gap) / Math.abs(unit);
    }
    const maxGrowth = Math.floor(Math.min(room(ux, cx, rx, info.width), room(uy, cy, ry, info.height)) + 1e-7);
    const delta = clamp(sign * distance, 1 - box[dimension], maxGrowth);
    const after = {...box, [dimension]: box[dimension] + delta};
    after.x = cx + ux * delta / 2 - after.width / 2;
    after.y = cy + uy * delta / 2 - after.height / 2;
    return after;
  }

  function handles(box) {
    const [cx, cy] = toScreen(box.x + box.width / 2, box.y + box.height / 2);
    const [x, y] = toScreen(box.x, box.y);
    function point(name, dx, dy) {
      const [u, v] = turn(dx, dy, box.angle);
      return [name, cx + u, cy + v];
    }
    const points = Object.entries(handleAxes).map(([name, [u, v]]) => point(name, u * (cx - x), v * (cy - y)));
    points.push(point('rotate', 0, y - cy - 24));
    return points;
  }

  function paint() {
    ctx.save();
    for (const box of boxes.values()) {
      const [rx, ry] = extents(box);
      const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
      const [x, y] = toScreen(cx - rx, cy - ry);
      const [r, b] = toScreen(cx + rx, cy + ry);
      if (r < -5 || b < -5 || x > map.clientWidth + 5 || y > map.clientHeight + 5) continue;
      const [sx, sy] = toScreen(cx, cy);
      const [ux, uy] = toScreen(box.x, box.y);
      const w = 2 * (sx - ux), h = 2 * (sy - uy);
      const color = box.id === selected ? '#ffcf71' : classColor(box.class);
      ctx.save(); ctx.translate(sx, sy); ctx.rotate((box.angle ?? 0) * degrees);
      ctx.strokeStyle = '#18212a'; ctx.lineWidth = 4;
      ctx.strokeRect(-w / 2, -h / 2, w, h);
      ctx.strokeStyle = color; ctx.lineWidth = 2;
      if (unchecked(box)) ctx.setLineDash([7, 4]);
      ctx.strokeRect(-w / 2, -h / 2, w, h);
      ctx.setLineDash([]);
      ctx.restore();
      if (box.class || isModel(box)) {
        const tag = (box.class ?? 'Unassigned') + (unchecked(box) ? ' · model?' : box.source === 'model-checked' ? ' · model ✓' : '');
        ctx.font = '600 12px system-ui, sans-serif';
        const tagWidth = Math.min(ctx.measureText(tag).width + 10, map.clientWidth);
        const left = Math.max(0, Math.min(x, map.clientWidth - tagWidth));
        const top = y >= 21 ? y - 20 : Math.max(0, y + 4);
        ctx.fillStyle = '#18212a';
        ctx.fillRect(left, top, tagWidth, 17);
        ctx.fillStyle = color;
        ctx.fillText(tag, left + 5, top + 12, tagWidth - 10);
      }
    }
    if (labeling && selected) {
      ctx.lineWidth = 1; ctx.fillStyle = '#ffcf71'; ctx.strokeStyle = '#18212a';
      const points = handles(boxes.get(selected));
      const [, nx, ny] = points.find(([name]) => name === 'n');
      const [, hx, hy] = points.pop();
      ctx.beginPath(); ctx.moveTo(nx, ny); ctx.lineTo(hx, hy);
      ctx.lineWidth = 3; ctx.stroke(); ctx.lineWidth = 1; ctx.strokeStyle = '#ffcf71'; ctx.stroke();
      ctx.strokeStyle = '#18212a';
      ctx.beginPath(); ctx.arc(hx, hy, 5, 0, 2 * Math.PI); ctx.fill(); ctx.stroke();
      for (const [, x, y] of points) {
        ctx.fillRect(x - 3, y - 3, 6, 6); ctx.strokeRect(x - 3, y - 3, 6, 6);
      }
    }
    ctx.restore();
  }

  function hit(sx, sy) {
    const current = boxes.get(selected);
    if (current) {
      let closest = 6, handle = null;
      for (const [name, x, y] of handles(current)) {
        const distance = Math.hypot(x - sx, y - sy);
        if (distance < closest) { closest = distance; handle = name; }
      }
      if (handle) return {box: current, action: handle};
    }
    const [x, y] = toRaster(sx, sy);
    // Prefer the topmost box when several overlap.
    let top = null;
    for (const box of boxes.values()) {
      const [u, v] = turn(x - box.x - box.width / 2, y - box.y - box.height / 2, -(box.angle ?? 0));
      if (Math.abs(u) <= box.width / 2 && Math.abs(v) <= box.height / 2) top = box;
    }
    return {box: top, action: top ? 'move' : 'place'};
  }

  function setCursor(action) {
    let cursor = {place: 'crosshair', move: 'move', rotate: 'grab'}[action];
    if (!cursor) {
      const [u, v] = turn(...handleAxes[action], boxes.get(selected)?.angle);
      const axis = (Math.round(Math.atan2(v, u) / (Math.PI / 4)) + 4) % 4;
      cursor = ['ew-resize', 'nwse-resize', 'ns-resize', 'nesw-resize'][axis];
    }
    map.style.cursor = labeling ? cursor : '';
  }
  function pointerDown(event) {
    if (!imageId || gesture || event.button !== 0 || !event.isPrimary) return;
    const screen = local(event);
    const {box, action} = hit(...screen);
    const [x, y] = toRaster(...screen);
    if (!box && (x < 0 || y < 0 || x >= info.width || y >= info.height)) return;
    selected = box?.id ?? null;
    el('angle-note').textContent = '';
    gesture = {pointer: event.pointerId, box, action, x, y, screen, moved: false};
    map.setPointerCapture(event.pointerId);
    setCursor(action);
    updatePanel();
    draw();
  }

  function pointerMove(event) {
    const [sx, sy] = local(event);
    if (!gesture) { setCursor(hit(sx, sy).action); return; }
    if (gesture.pointer !== event.pointerId) return;
    const {box, action, screen} = gesture;
    if (Math.hypot(sx - screen[0], sy - screen[1]) > 3) gesture.moved = true;
    if (!box || !gesture.moved) return;
    const [x, y] = toRaster(sx, sy);
    const dx = x - gesture.x, dy = y - gesture.y;
    let edited;
    const cx = box.x + box.width / 2, cy = box.y + box.height / 2;
    if (action === 'rotate') {
      if (Math.hypot(cx - x, cy - y) < 1e-7) return;
      const start = Math.atan2(gesture.y - cy, gesture.x - cx);
      const angle = (box.angle ?? 0) + (Math.atan2(y - cy, x - cx) - start) / degrees;
      edited = rotated(box, angle);
      if (!edited) return;
    } else if (action === 'move') {
      edited = position(box, cx + Math.round(dx), cy + Math.round(dy));
    } else {
      const [u, v] = turn(dx, dy, -(box.angle ?? 0));
      const [h, k] = handleAxes[action];
      edited = resizeAxis(box, 'width', h, u);
      edited = resizeAxis(edited, 'height', k, v);
    }
    boxes.set(box.id, edited);
    updatePanel();
    draw();
  }

  function pointerEnd(event, canceled = false) {
    if (!gesture || gesture.pointer !== event.pointerId) return;
    if (!canceled) pointerMove(event);
    const {box, action, x, y, moved} = gesture;
    gesture = null;
    if (canceled) {
      if (box) boxes.set(box.id, box);
    } else if (action === 'place' && !moved) {
      const [x0] = toRaster(0, 0), [x1] = toRaster(40, 0);
      const width = clamp(lastSize?.width ?? x1 - x0, 1, info.width);
      const height = clamp(lastSize?.height ?? x1 - x0, 1, info.height);
      selected = crypto.randomUUID();
      const placed = {id: selected, x: clamp(x - width / 2, 0, info.width - width),
                      y: clamp(y - height / 2, 0, info.height - height), width, height};
      if (defaultClass.value) placed.class = defaultClass.value;
      boxes.set(selected, placed);
      commit(null, placed);
    } else if (box) {
      const after = boxes.get(box.id);
      if (after.x !== box.x || after.y !== box.y || after.width !== box.width || after.height !== box.height || after.angle !== box.angle) {
        if (handleAxes[action]) lastSize = {width: after.width, height: after.height};
        commit(box, after);
      }
    }
    updatePanel();
    draw();
  }

  function remove() {
    if (!labeling || !selected || gesture) return;
    const box = boxes.get(selected);
    boxes.delete(selected);
    selected = null;
    commit(box, null);
  }

  function setMode(label) {
    if (gesture) pointerEnd({pointerId: gesture.pointer}, true);
    labeling = label;
    if (!label) showClassForm(false);
    el('label').setAttribute('aria-pressed', String(label));
    el('navigate').setAttribute('aria-pressed', String(!label));
    el('hint').textContent = label ? 'Click to place a box. Drag the round handle to rotate, a square to resize, or the box to move it.'
                                   : 'Drag to pan. Scroll to zoom or click the overview to move.';
    map.setAttribute('aria-label', 'Orthophoto map. ' + el('hint').textContent);
    setCursor('place');
    updatePanel();
    draw();
  }
  el('label').onclick = () => setMode(true);
  el('navigate').onclick = () => setMode(false);
  el('delete').onclick = remove;
  window.addEventListener('keydown', event => {
    if (event.target.matches('input, select, textarea') || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === ']' || event.key === '[') { if (activeClass) { event.preventDefault(); step(event.key === ']' ? 1 : -1); } }
    else if (event.key === 'c' || event.key === 'C') { event.preventDefault(); confirmSelected(); }
  });
  window.addEventListener('keydown', event => {
    if (event.key !== 'Delete' || event.target.matches('input, select, textarea') || !labeling || !selected) return;
    event.preventDefault();
    remove();
  });
  setMode(true);
  loadBoxes();
  return {get labeling() { return labeling; }, paint, pointerDown, pointerMove, pointerEnd};
};
