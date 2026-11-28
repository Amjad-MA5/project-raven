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
      <label for="box-selected-class">Selected box class</label>
      <select id="box-selected-class"><option value="">Unassigned</option></select>
    </div>
    <div class="box-save"><span id="box-status" class="muted" role="status"></span>
      <button id="box-retry" hidden>Retry</button></div>`;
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

  function updatePanel() {
    el('count').textContent = String(boxes.size);
    const box = boxes.get(selected);
    el('selection').textContent = box ? box.width + ' × ' + box.height + ' px' : 'No box selected';
    el('delete').disabled = !box || !labeling;
    el('selected-class-row').hidden = !box || !labeling;
    selectedClass.value = box?.class ?? '';
    defaultClass.disabled = el('new-class').disabled = !imageId || !labeling;
    el('status').textContent = failure || (!imageId ? 'Loading labels…' : pending.length ? 'Saving…' : 'All edits saved');
    el('status').dataset.error = String(Boolean(failure));
    el('retry').hidden = !failure;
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
  function handles(box) {
    const [x, y] = toScreen(box.x, box.y);
    const [r, b] = toScreen(box.x + box.width, box.y + box.height);
    const mx = (x + r) / 2, my = (y + b) / 2;
    return [['nw', x, y], ['ne', r, y], ['sw', x, b], ['se', r, b],
            ['n', mx, y], ['s', mx, b], ['w', x, my], ['e', r, my]];
  }

  function paint() {
    ctx.save();
    for (const box of boxes.values()) {
      const [x, y] = toScreen(box.x, box.y);
      const [r, b] = toScreen(box.x + box.width, box.y + box.height);
      if (r < -5 || b < -5 || x > map.clientWidth + 5 || y > map.clientHeight + 5) continue;
      ctx.strokeStyle = '#18212a'; ctx.lineWidth = 4;
      ctx.strokeRect(x, y, r - x, b - y);
      ctx.strokeStyle = box.id === selected ? '#ffcf71' : '#fff'; ctx.lineWidth = 2;
      ctx.strokeRect(x, y, r - x, b - y);
      if (box.class) {
        ctx.font = '600 12px system-ui, sans-serif';
        const tagWidth = Math.min(ctx.measureText(box.class).width + 10, map.clientWidth);
        const left = Math.max(0, Math.min(x, map.clientWidth - tagWidth));
        const top = y >= 21 ? y - 20 : Math.max(0, y + 4);
        ctx.fillStyle = '#18212a';
        ctx.fillRect(left, top, tagWidth, 17);
        ctx.fillStyle = ctx.strokeStyle;
        ctx.fillText(box.class, left + 5, top + 12, tagWidth - 10);
      }
    }
    if (labeling && selected) {
      ctx.lineWidth = 1; ctx.fillStyle = '#ffcf71'; ctx.strokeStyle = '#18212a';
      for (const [, x, y] of handles(boxes.get(selected))) {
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
      if (x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + box.height) top = box;
    }
    return {box: top, action: top ? 'move' : 'place'};
  }

  function setCursor(action) {
    map.style.cursor = !labeling ? '' : action === 'place' ? 'crosshair'
      : action === 'move' ? 'move' : action + '-resize';
  }
  function pointerDown(event) {
    if (!imageId || gesture || event.button !== 0 || !event.isPrimary) return;
    const screen = local(event);
    const {box, action} = hit(...screen);
    const [x, y] = toRaster(...screen);
    if (!box && (x < 0 || y < 0 || x >= info.width || y >= info.height)) return;
    selected = box?.id ?? null;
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
    if (action === 'move') {
      edited = {...box, x: clamp(box.x + dx, 0, info.width - box.width),
                        y: clamp(box.y + dy, 0, info.height - box.height)};
    } else {
      let left = box.x, top = box.y, right = left + box.width, bottom = top + box.height;
      if (action.includes('w')) left = clamp(left + dx, 0, right - 1);
      if (action.includes('e')) right = clamp(right + dx, left + 1, info.width);
      if (action.includes('n')) top = clamp(top + dy, 0, bottom - 1);
      if (action.includes('s')) bottom = clamp(bottom + dy, top + 1, info.height);
      edited = {...box, x: left, y: top, width: right - left, height: bottom - top};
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
      if (after.x !== box.x || after.y !== box.y || after.width !== box.width || after.height !== box.height) {
        if (action !== 'move') lastSize = {width: after.width, height: after.height};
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
    el('hint').textContent = label ? 'Click to place a box. Drag a handle to resize or the box to move it.'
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
    if (event.key !== 'Delete' || event.target.matches('input, select, textarea') || !labeling || !selected) return;
    event.preventDefault();
    remove();
  });
  setMode(true);
  loadBoxes();
  return {get labeling() { return labeling; }, paint, pointerDown, pointerMove, pointerEnd};
};
