'use strict';

const $ = (id) => document.getElementById(id);
const S = {
  info: null, tiles: [], selected: null, sid: null, rgb: null, overlay: null,
  boxes: [], drawing: null, overlayVisible: false, job: null, busy: false,
};
const COLORS = ['#ff5733', '#1db954', '#409cff', '#ffc400', '#cc66ff', '#00cdd1', '#ff69b4', '#95de64', '#ff8c00', '#7882ff', '#ccaa00', '#00aa82'];

function log(message) {
  const node = $('console');
  node.textContent += `${message}\n`;
  node.scrollTop = node.scrollHeight;
}

function showError(message) {
  const node = $('banner');
  node.hidden = false;
  node.textContent = message;
  log(`ERROR ${message}`);
}

async function request(path, body) {
  const options = body === undefined ? {} : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  };
  const response = await fetch(path, options);
  const data = response.headers.get('Content-Type')?.includes('json') ? await response.json() : await response.arrayBuffer();
  if (!response.ok) throw new Error(data?.error || `HTTP ${response.status}`);
  return data;
}

function setBusy(value, message = 'Working…') {
  S.busy = value;
  $('busy').hidden = !value;
  $('busy-text').textContent = message;
  $('run').disabled = value || !S.sid;
  $('run-auto').disabled = value || !S.sid;
  $('clear-boxes').disabled = value || !S.boxes.length;
  $('toggle-overlay').disabled = value || !S.overlay;
  $('load-tile').disabled = value || S.selected === null;
  $('refresh-tiles').disabled = value;
  $('tile-select').disabled = value || !S.tiles.length;
}

function gridParams() {
  return {
    size: Number($('tile-size').value),
    stride: Number($('tile-stride').value),
  };
}

async function refreshTiles() {
  const { size, stride } = gridParams();
  const result = await request(`/api/tiles?size=${encodeURIComponent(size)}&stride=${encodeURIComponent(stride)}`);
  S.tiles = result.tiles;
  const select = $('tile-select');
  select.replaceChildren();
  if (!S.tiles.length) {
    select.add(new Option('No populated tiles', ''));
    S.selected = null;
  } else {
    for (const tile of S.tiles) {
      const option = new Option(`Tile ${tile.number} · row ${tile.row}, col ${tile.col}`, String(tile.number));
      select.add(option);
    }
    const requested = S.info?.default_tile;
    S.selected = S.tiles.some((tile) => tile.number === requested) ? requested : S.tiles[0].number;
    select.value = String(S.selected);
  }
  drawTileMap();
  $('load-tile').disabled = !S.tiles.length || S.busy;
  $('tile-select').disabled = !S.tiles.length || S.busy;
  $('tile-info').textContent = `${S.tiles.length.toLocaleString()} populated tiles · ${size} m tiles, ${stride} m stride`;
}

function drawTileMap() {
  const canvas = $('tile-map');
  const ctx = canvas.getContext('2d');
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = '#111820'; ctx.fillRect(0, 0, w, h);
  if (!S.tiles.length) return;
  const rows = Math.max(...S.tiles.map((tile) => tile.row)) + 1;
  const cols = Math.max(...S.tiles.map((tile) => tile.col)) + 1;
  const pad = 8, cellW = (w - pad * 2) / cols, cellH = (h - pad * 2) / rows;
  ctx.fillStyle = '#53677a';
  for (const tile of S.tiles) {
    const x = pad + tile.col * cellW, y = pad + tile.row * cellH;
    ctx.fillRect(x, y, Math.max(1, cellW - 1), Math.max(1, cellH - 1));
  }
  const current = S.tiles.find((tile) => tile.number === S.selected);
  if (current) {
    const x = pad + current.col * cellW, y = pad + current.row * cellH;
    ctx.strokeStyle = '#b5ef72'; ctx.lineWidth = Math.max(1.5, Math.min(3, cellW / 3, cellH / 3));
    ctx.strokeRect(x - 1, y - 1, Math.max(3, cellW + 1), Math.max(3, cellH + 1));
  }
}

function selectTile(number) {
  if (!S.tiles.some((tile) => tile.number === number)) return;
  S.selected = number;
  $('tile-select').value = String(number);
  const tile = S.tiles.find((item) => item.number === number);
  const b = tile.bounds.map((value) => value.toFixed(2));
  $('tile-info').textContent = `Tile ${tile.number} · row ${tile.row}, col ${tile.col} · E ${b[0]}–${b[2]}, N ${b[1]}–${b[3]}`;
  drawTileMap();
  $('load-tile').disabled = S.busy;
}

async function loadTile() {
  if (S.selected === null) return;
  setBusy(true, 'Loading point tile and making the top view…');
  S.sid = null;
  S.rgb = null;
  S.overlay = null;
  S.boxes = [];
  $('empty-state').hidden = false;
  $('session-state').textContent = 'loading';
  $('session-state').classList.remove('ready');
  $('clear-boxes').disabled = true;
  $('toggle-overlay').disabled = true;
  $('mask-list').replaceChildren();
  $('mask-count').textContent = '—';
  $('result-summary').textContent = 'Loading tile…';
  $('downloads').replaceChildren();
  $('point-count').textContent = '0 points';
  $('raster-size').textContent = '—';
  drawImage();
  try {
    const { size, stride } = gridParams();
    const result = await request('/api/load', { tile: S.selected, size, stride });
    S.sid = result.sid;
    S.boxes = [];
    S.overlay = null;
    S.overlayVisible = false;
    $('toggle-overlay').textContent = 'Show masks';
    $('toggle-overlay').disabled = true;
    $('clear-boxes').disabled = true;
    $('session-state').textContent = 'tile loaded';
    $('session-state').classList.add('ready');
    $('point-count').textContent = `${result.points.toLocaleString()} points`;
    $('raster-size').textContent = `${result.width} × ${result.height} px · ${result.resolution} m/px`;
    $('view-title').textContent = `Tile ${result.tile.number}`;
    $('view-subtitle').textContent = `Row ${result.tile.row}, column ${result.tile.col} · E ${result.tile.bounds[0].toFixed(1)}–${result.tile.bounds[2].toFixed(1)} m`;
    $('empty-state').hidden = true;
    S.rgb = new Image();
    S.rgb.onload = drawImage;
    S.rgb.onerror = () => showError('Could not load the tile preview image.');
    S.rgb.src = `/api/image/${S.sid}/rgb.png?${Date.now()}`;
    $('run').disabled = false;
    $('run-auto').disabled = false;
    $('tile-info').textContent = `${result.points.toLocaleString()} points · RGB ${result.rgb.available ? `max ${result.rgb.max}` : 'not available'}`;
    $('mask-list').replaceChildren();
    $('mask-count').textContent = '—';
    $('result-summary').textContent = 'Draw a box, enter a text prompt, or use both.';
    $('downloads').replaceChildren();
    log(`Loaded tile ${result.tile.number}: ${result.points.toLocaleString()} points, ${result.width} × ${result.height} pixels.`);
  } catch (error) {
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

function imageRect() {
  if (!S.rgb?.complete || !S.rgb.naturalWidth) return null;
  const canvas = $('image-view');
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const scale = Math.min(w / S.rgb.naturalWidth, h / S.rgb.naturalHeight);
  const dw = S.rgb.naturalWidth * scale, dh = S.rgb.naturalHeight * scale;
  return { x: (w - dw) / 2, y: (h - dh) / 2, w: dw, h: dh, scale };
}

function drawImage() {
  const canvas = $('image-view');
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(rect.width * dpr)), h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, rect.width, rect.height);
  if (!S.rgb?.complete || !S.rgb.naturalWidth) return;
  const box = imageRect();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(S.rgb, box.x, box.y, box.w, box.h);
  if (S.overlayVisible && S.overlay?.complete && S.overlay.naturalWidth) {
    ctx.drawImage(S.overlay, box.x, box.y, box.w, box.h);
  }
  for (const [index, coords] of S.boxes.entries()) {
    const x = box.x + coords[0] * box.scale, y = box.y + coords[1] * box.scale;
    const w = (coords[2] - coords[0]) * box.scale, h = (coords[3] - coords[1]) * box.scale;
    ctx.fillStyle = '#b5ef7230'; ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = '#c9ff83'; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h);
    ctx.fillStyle = '#10151b'; ctx.font = '11px sans-serif'; ctx.fillText(`Box ${index + 1}`, x + 4, y + 14);
  }
}

function pointOnImage(event) {
  const box = imageRect();
  if (!box) return null;
  const rect = $('image-view').getBoundingClientRect();
  const x = (event.clientX - rect.left - box.x) / box.scale;
  const y = (event.clientY - rect.top - box.y) / box.scale;
  if (x < 0 || y < 0 || x >= S.rgb.naturalWidth || y >= S.rgb.naturalHeight) return null;
  return [x, y];
}

async function pollJob(jobId) {
  let since = 0;
  for (;;) {
    const job = await request(`/api/job/${jobId}?since=${since}`);
    job.log.forEach(log); since = job.n_log;
    if (job.state === 'done') return job.result;
    if (job.state === 'error') throw new Error(job.error);
    const last = job.log.at(-1);
    if (last) $('busy-text').textContent = last;
    await new Promise((resolve) => setTimeout(resolve, 650));
  }
}

function renderResults(result) {
  const summary = result.summary;
  const instances = summary.instances;
  $('mask-count').textContent = `${instances.length} ${instances.length === 1 ? 'mask' : 'masks'}`;
  $('result-summary').textContent = `${summary.labelled_points.toLocaleString()} of ${summary.points.toLocaleString()} points labelled · ${summary.elapsed_seconds.toFixed(1)} s`;
  const list = $('mask-list'); list.replaceChildren();
  for (const instance of instances) {
    const li = document.createElement('li');
    const swatch = document.createElement('span'); swatch.className = 'mask-swatch'; swatch.style.background = COLORS[(instance.id - 1) % COLORS.length];
    const name = document.createElement('span'); name.className = 'mask-name'; name.textContent = `Instance ${instance.id}`;
    const count = document.createElement('span'); count.className = 'mask-count'; count.textContent = `${instance.points.toLocaleString()} pts · ${instance.pixels.toLocaleString()} px`;
    li.append(swatch, name, count); list.append(li);
  }
  const links = $('downloads'); links.replaceChildren();
  for (const [key, href] of Object.entries(result.files)) {
    const anchor = document.createElement('a');
    anchor.href = href; anchor.download = ''; anchor.textContent = ({ segmented: 'segmented LAZ', overlay: 'overlay PNG', labels: 'labels GeoTIFF', rgb: 'RGB GeoTIFF', summary: 'summary JSON' })[key] || key;
    links.append(anchor);
  }
  S.overlay = new Image(); S.overlay.onload = drawImage; S.overlay.src = `/api/image/${S.sid}/overlay.png?${Date.now()}`;
  $('toggle-overlay').disabled = false;
  $('toggle-overlay').textContent = S.overlayVisible ? 'Hide masks' : 'Show masks';
  log(`Segmentation completed: ${instances.length} masks; ${summary.labelled_points.toLocaleString()} points labelled.`);
}

async function runSegmentation(mode = 'prompted') {
  if (!S.sid) return;
  const prompt = $('prompt').value.trim();
  if (mode === 'prompted' && !prompt && !S.boxes.length) return showError('Enter a text prompt or draw a box first.');
  if (mode === 'automatic') {
    S.boxes = [];
    $('clear-boxes').disabled = true;
  }
  $('banner').hidden = true;
  S.overlay = null;
  S.overlayVisible = false;
  $('toggle-overlay').textContent = 'Show masks';
  drawImage();
  setBusy(true, mode === 'automatic' ? 'Starting automatic mask generation…' : 'Starting prompted segmentation…');
  $('session-state').textContent = 'segmenting';
  try {
    const response = await request('/api/segment', {
      sid: S.sid,
      mode,
      prompt: mode === 'automatic' ? '' : prompt,
      boxes: mode === 'automatic' || !S.boxes.length ? null : S.boxes,
      score_threshold: Number($('score-threshold').value),
      mask_threshold: Number($('mask-threshold').value),
      automatic_settings: {
        points_per_crop: Number($('points-per-crop').value),
        points_per_batch: Number($('points-per-batch').value),
        pred_iou_thresh: Number($('pred-iou').value),
        stability_score_thresh: Number($('stability').value),
      },
    });
    const result = await pollJob(response.job);
    renderResults(result);
    $('session-state').textContent = 'complete';
    $('session-state').classList.add('ready');
  } catch (error) {
    $('session-state').textContent = 'error';
    showError(error.message);
  } finally {
    setBusy(false);
  }
}

function mapClick(event, load = false) {
  if (!S.tiles.length || S.busy) return;
  const canvas = $('tile-map'), rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) * (canvas.width / rect.width);
  const y = (event.clientY - rect.top) * (canvas.height / rect.height);
  const rows = Math.max(...S.tiles.map((tile) => tile.row)) + 1;
  const cols = Math.max(...S.tiles.map((tile) => tile.col)) + 1;
  const pad = 8, cellW = (canvas.width - pad * 2) / cols, cellH = (canvas.height - pad * 2) / rows;
  const col = Math.floor((x - pad) / cellW), row = Math.floor((y - pad) / cellH);
  const tile = S.tiles.find((item) => item.row === row && item.col === col);
  if (!tile) return;
  selectTile(tile.number);
  if (load) loadTile();
}

async function init() {
  try {
    S.info = await request('/api/info');
    $('source-name').textContent = S.info.name;
    $('source-name').title = `${S.info.name} · ${S.info.points.toLocaleString()} points${S.info.crs ? ` · ${S.info.crs}` : ''}`;
    $('tile-size').value = S.info.default_size;
    $('tile-stride').value = S.info.default_stride;
    await refreshTiles();
    $('loading').hidden = true;
    if (S.info.default_tile !== null && S.selected === S.info.default_tile) {
      selectTile(S.selected);
      await loadTile();
    }
    log(`Connected to ${S.info.name} (${S.info.points.toLocaleString()} points).`);
  } catch (error) {
    $('loading').hidden = true;
    showError(`Could not start the app: ${error.message}`);
  }
}

$('refresh-tiles').addEventListener('click', () => refreshTiles().catch((error) => showError(error.message)));
$('tile-select').addEventListener('change', () => selectTile(Number($('tile-select').value)));
$('load-tile').addEventListener('click', loadTile);
$('tile-map').addEventListener('click', (event) => mapClick(event, false));
$('tile-map').addEventListener('dblclick', (event) => mapClick(event, true));
$('run').addEventListener('click', () => runSegmentation('prompted'));
$('run-auto').addEventListener('click', () => runSegmentation('automatic'));
$('prompt').addEventListener('keydown', (event) => { if (event.key === 'Enter') runSegmentation('prompted'); });
$('clear-boxes').addEventListener('click', () => { S.boxes = []; S.drawing = null; drawImage(); $('clear-boxes').disabled = true; });
$('toggle-overlay').addEventListener('click', () => { S.overlayVisible = !S.overlayVisible; $('toggle-overlay').textContent = S.overlayVisible ? 'Hide masks' : 'Show masks'; drawImage(); });
$('tile-size').addEventListener('keydown', (event) => { if (event.key === 'Enter') $('refresh-tiles').click(); });
$('tile-stride').addEventListener('keydown', (event) => { if (event.key === 'Enter') $('refresh-tiles').click(); });

$('image-view').addEventListener('contextmenu', (event) => event.preventDefault());
$('image-view').addEventListener('pointerdown', (event) => {
  if (event.button !== 0 || !S.sid || S.busy) return;
  const point = pointOnImage(event);
  if (!point) return;
  S.drawing = point;
  $('image-view').setPointerCapture(event.pointerId);
});
$('image-view').addEventListener('pointerup', (event) => {
  if (!S.drawing) return;
  const end = pointOnImage(event), start = S.drawing; S.drawing = null;
  if (!end) return drawImage();
  const box = [Math.min(start[0], end[0]), Math.min(start[1], end[1]), Math.max(start[0], end[0]), Math.max(start[1], end[1])];
  if (box[2] - box[0] >= 3 && box[3] - box[1] >= 3) {
    S.boxes.push(box);
    $('clear-boxes').disabled = false;
    $('result-summary').textContent = `${S.boxes.length} positive box prompt${S.boxes.length === 1 ? '' : 's'} ready.`;
  }
  drawImage();
});
$('image-view').addEventListener('pointercancel', () => { S.drawing = null; drawImage(); });
window.addEventListener('resize', drawImage);

init();
