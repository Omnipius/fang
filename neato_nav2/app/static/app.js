const cv = document.getElementById('cv'), ctx = cv.getContext('2d'), mapWrap = document.getElementById('map_wrap');
let meta = null, mapImg = new Image(), cleanedImg = new Image(), st = {}, zones = {cleaning_zones:[], keepout_zones:[], brush_off_zones:[], room_dividers:[]}, S = 3;
let mode = 'select', selectedRooms = new Set(), polyPts = [], hoverWorld = null, preview = null, lastMapRefresh = 0, lastStackMode = 'standby';
let zoomFactor = 1.0, baseDispW = 0, baseDispH = 0, lastCleanedVer = -1, lastLiveEnvVer = -1;
let manualPreview = false, pollInFlight = false;
let animPose = null, animFrom = null, targetPose = null, animStartTs = 0, animRafId = 0;
const ANIM_DUR_MS = 220;
let mapLoadSeq = 0, cleanedLoadSeq = 0;
const MAP_LAYER_IDS = [
  ['legs', 'layer_legs_cb', true],
  ['lidar', 'layer_lidar_cb', false],
  ['ir_both', 'layer_ir_both_cb', false],
  ['ir_only', 'layer_ir_only_cb', false],
  ['glass', 'layer_glass_cb', false],
  ['low', 'layer_low_cb', false],
  ['recessed', 'layer_recessed_cb', false],
];
let mapLayers = Object.fromEntries(MAP_LAYER_IDS.map(([k, _id, def]) => [k, def]));

function buildMapUrl(extra) {
  const qs = MAP_LAYER_IDS.map(([k]) => `${k}=${mapLayers[k] ? 1 : 0}`);
  if (extra) qs.push(extra);
  return 'api/map.png?' + qs.join('&');
}
function toggleMapLayers() {
  for (const [k, id, def] of MAP_LAYER_IDS) {
    const el = document.getElementById(id);
    mapLayers[k] = el ? !!el.checked : def;
  }
  refreshMapImg(buildMapUrl('t=' + Date.now()));
}

function loadBufferedImg(url, seqRef, onReady) {
  const img = new Image();
  img.onload = () => { if (seqRef.ok()) { onReady(img); draw(); } };
  img.src = url;
}
function refreshMapImg(url) {
  const mySeq = ++mapLoadSeq;
  loadBufferedImg(url, { ok: () => mySeq === mapLoadSeq }, (img) => { mapImg = img; });
}
function refreshCleanedImg(url) {
  const mySeq = ++cleanedLoadSeq;
  loadBufferedImg(url, { ok: () => mySeq === cleanedLoadSeq }, (img) => { cleanedImg = img; });
}
function wrapAngle(a) {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}
function updateTargetPose(rawPose) {
  if (!rawPose || rawPose.length < 2) return;
  const nx = Number(rawPose[0] || 0), ny = Number(rawPose[1] || 0), nth = Number(rawPose[2] || 0);
  if (!animPose || Math.hypot(nx - animPose[0], ny - animPose[1]) > 0.8) {
    animPose = [nx, ny, nth];
    animFrom = [nx, ny, nth];
    targetPose = [nx, ny, nth];
    return;
  }
  if (targetPose && Math.hypot(nx - targetPose[0], ny - targetPose[1]) < 0.002 && Math.abs(wrapAngle(nth - targetPose[2])) < 0.004) {
    return;
  }
  animFrom = [animPose[0], animPose[1], animPose[2]];
  targetPose = [nx, ny, nth];
  animStartTs = performance.now();
  if (!animRafId) animRafId = requestAnimationFrame(stepAnim);
}
function stepAnim(now) {
  animRafId = 0;
  if (!animFrom || !targetPose) return;
  const u = Math.min(1, Math.max(0, (now - animStartTs) / ANIM_DUR_MS));
  const ease = u * (2 - u);
  animPose = [
    animFrom[0] + (targetPose[0] - animFrom[0]) * ease,
    animFrom[1] + (targetPose[1] - animFrom[1]) * ease,
    wrapAngle(animFrom[2] + wrapAngle(targetPose[2] - animFrom[2]) * ease),
  ];
  draw();
  if (u < 1) animRafId = requestAnimationFrame(stepAnim);
}
refreshMapImg(buildMapUrl());

function applyZoomLayout() {
  if (!cv.width || !cv.height) return;
  if (zoomFactor <= 1.001 && zoomFactor >= 0.999) {
    cv.style.width = 'auto'; cv.style.height = 'auto';
    cv.style.maxWidth = '100%'; cv.style.maxHeight = '70vh';
    const r = cv.getBoundingClientRect();
    if (r.width > 20 && r.height > 20) { baseDispW = r.width; baseDispH = r.height; }
  } else {
    if (!baseDispW || !baseDispH) {
      const r = cv.getBoundingClientRect();
      baseDispW = (r.width > 20 ? r.width : cv.width);
      baseDispH = (r.height > 20 ? r.height : cv.height);
    }
    cv.style.maxWidth = 'none'; cv.style.maxHeight = 'none';
    cv.style.width = Math.round(baseDispW * zoomFactor) + 'px';
    cv.style.height = Math.round(baseDispH * zoomFactor) + 'px';
  }
  const zl = document.getElementById('zoom_lbl');
  if (zl) zl.innerText = Math.round(zoomFactor * 100) + '%';
}
function setZoom(z) {
  zoomFactor = Math.max(0.5, Math.min(4.0, Math.round(z * 4) / 4));
  applyZoomLayout();
}
mapWrap.addEventListener('wheel', (ev) => {
  ev.preventDefault();
  setZoom(zoomFactor + (ev.deltaY < 0 ? 0.25 : -0.25));
}, {passive: false});
window.addEventListener('resize', () => { if (Math.abs(zoomFactor - 1.0) < 0.01) applyZoomLayout(); });

async function loadMeta() {
  meta = await (await fetch('api/meta')).json();
  S = Math.max(2, Math.min(4, Math.floor(1400 / Math.max(meta.width, meta.height))));
  cv.width = meta.width * S; cv.height = meta.height * S;
  cv.style.aspectRatio = `${cv.width} / ${cv.height}`;
  baseDispW = 0; baseDispH = 0;
  setTimeout(applyZoomLayout, 50);
}

async function init() {
  await loadMeta();
  await refreshZones();
  await poll();
  setInterval(poll, 750);
}

async function refreshZones() {
  zones = await (await fetch('api/zones')).json();
  const validIds = new Set((zones.cleaning_zones || []).map(z => z.id));
  for (const id of Array.from(selectedRooms)) {
    if (!validIds.has(id)) selectedRooms.delete(id);
  }
  renderLists();
  draw();
}

async function poll() {
  if (pollInFlight) return;
  pollInFlight = true;
  try {
    const resp = await fetch('api/state');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    st = await resp.json();
    const m = st.mission || {};
    const s = st.status || {};
    if (m.state === 'running') manualPreview = false;
    if (st.preview && st.preview.segments && st.preview.segments.length && (m.state === 'running' || (!manualPreview && !preview))) {
      preview = st.preview;
    }
    const cver = Number(m.cleaned_version || 0);
    if (cver !== lastCleanedVer) {
      lastCleanedVer = cver;
      if (cver > 0) {
        refreshCleanedImg('api/cleaned.png?v=' + cver + '_' + Date.now());
      } else {
        cleanedLoadSeq++;
        cleanedImg = new Image();
      }
    }
    const envVer = Number(s.live_env_version || 0);
    const now = Date.now();
    if (st.stack_mode === 'mapping' && (now - lastMapRefresh) > 2000) {
      lastMapRefresh = now;
      const m = await (await fetch('api/meta')).json();
      if (m && m.width && m.height && (!meta || m.width !== meta.width || m.height !== meta.height || m.origin[0] !== meta.origin[0] || m.origin[1] !== meta.origin[1])) {
        meta = m;
        S = Math.max(2, Math.min(4, Math.floor(1400 / Math.max(meta.width, meta.height))));
        if (cv.width !== meta.width * S || cv.height !== meta.height * S) { cv.width = meta.width * S; cv.height = meta.height * S; }
      }
      refreshMapImg(buildMapUrl('t=' + now));
    } else if ((lastStackMode === 'mapping' || lastStackMode === 'remap') && st.stack_mode !== lastStackMode) {
      await loadMeta();
      await refreshZones();
      refreshMapImg(buildMapUrl('t=' + now));
    } else if (envVer !== lastLiveEnvVer && lastLiveEnvVer >= 0) {
      refreshMapImg(buildMapUrl('e=' + envVer + '_' + now));
    }
    lastLiveEnvVer = envVer;
    lastStackMode = st.stack_mode || 'standby';
    updateTargetPose(s.amcl || s.odom || [0, 0, 0]);
    renderStatus();
    draw();
  } catch(e) {
    const foot = document.getElementById('foot');
    if (foot) foot.innerText = `Status poll error: ${e.message || e}`;
  } finally {
    pollInFlight = false;
  }
}

async function saveMap() {
  const r = await callApi('api/mapping/save', {});
  await loadMeta();
  refreshMapImg(buildMapUrl('t=' + Date.now()));
  if (r.dock_calibration) {
    document.getElementById('foot').innerText = `${r.message} | Dock cal: wall=${r.dock_calibration.dock_wall_target_m}m rear=${r.dock_calibration.dock_rear_angle_deg}deg`;
  }
}

async function eStop() {
  document.getElementById('foot').innerText = 'E-Stop sent...';
  await callApi('api/estop', {});
}

async function returnToDock() {
  document.getElementById('foot').innerText = 'Returning to dock...';
  await callApi('api/dock', {});
}

async function callApi(url, body=null, method='POST') {
  const opt = body ? {method, headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)} : {method};
  const r = await (await fetch(url, opt)).json();
  if (r && r.message) document.getElementById('foot').innerText = r.message;
  void poll();
  return r;
}

function setMode(m) {
  mode = m; polyPts = []; hoverWorld = null;
  ['m_select','m_nav','m_ko','m_bo','m_div'].forEach(id => { const el = document.getElementById(id); if (el) el.classList.remove('active'); });
  const mapBtn = {select:'m_select', nav:'m_nav', draw_ko:'m_ko', draw_bo:'m_bo', draw_divider:'m_div'};
  const btn = document.getElementById(mapBtn[m]);
  if (btn) btn.classList.add('active');
  const db = document.getElementById('drawbar');
  const isDraw = (m === 'draw_ko' || m === 'draw_bo' || m === 'draw_divider');
  db.classList.toggle('show', isDraw);
  const isDiv = (m === 'draw_divider');
  const hint = isDiv
    ? 'Click start & end points between walls to split a room (2 clicks)'
    : (m === 'draw_bo' ? 'Click brush-off corners (vacuum & nav stay ON, 3+ points)' : 'Click corners on map (3+ points)');
  document.getElementById('draw_hint').innerText = hint;
  document.getElementById('draw_name').style.display = isDiv ? 'none' : '';
  document.getElementById('draw_save_btn').style.display = isDiv ? 'none' : '';
  if (!isDiv) document.getElementById('draw_name').value = (m === 'draw_bo') ? 'Brush-Off' : 'Keep-Out';
  const foot = document.getElementById('foot');
  if (foot && isDraw) foot.innerText = hint;
  draw();
}

function worldToCanvas(wx, wy) {
  const col = (wx - meta.origin[0]) / meta.resolution;
  const rowFromTop = meta.height - 1 - ((wy - meta.origin[1]) / meta.resolution);
  return [col * S, rowFromTop * S];
}
function canvasToWorld(px, py) {
  const col = px / S;
  const rowFromTop = py / S;
  return [meta.origin[0] + col * meta.resolution, meta.origin[1] + (meta.height - 1 - rowFromTop) * meta.resolution];
}

function drawDockMarker(dock) {
  const wx = Number(dock.wall_x != null ? dock.wall_x : dock.x);
  const wy = Number(dock.wall_y != null ? dock.wall_y : dock.y);
  if (!Number.isFinite(wx) || !Number.isFinite(wy)) return;
  const yaw = Number(dock.yaw || 0);
  const hw = Number(dock.width_m || 0.25) / 2.0;
  const dep = Number(dock.depth_m || 0.065);
  const cth = Math.cos(yaw), sth = Math.sin(yaw);
  const pt = (lx, ly) => worldToCanvas(wx + lx * cth - ly * sth, wy + lx * sth + ly * cth);
  const corners = [pt(0, -hw), pt(dep, -hw), pt(dep, hw), pt(0, hw)];
  ctx.save();
  ctx.beginPath();
  corners.forEach(([x, y], i) => { if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y); });
  ctx.closePath();
  ctx.fillStyle = '#10b981';
  ctx.fill();
  ctx.strokeStyle = '#fde047';
  ctx.lineWidth = 2;
  ctx.stroke();
  const [lx, ly] = pt(dep + 0.04, hw + 0.14);
  ctx.fillStyle = '#fde047';
  ctx.strokeStyle = '#0f172a';
  ctx.lineWidth = 2.5;
  ctx.font = `bold ${Math.max(10, Math.round(S * 4.5))}px sans-serif`;
  ctx.textBaseline = 'middle';
  ctx.strokeText('DOCK', lx, ly);
  ctx.fillText('DOCK', lx, ly);
  ctx.restore();
}

function drawFurnitureOutlines(outlines) {
  if (!Array.isArray(outlines) || !outlines.length) return;
  const valid = outlines.filter(item => {
    const pts = item && item.corners;
    return Array.isArray(pts) && pts.length >= 3 && pts.every(p => Array.isArray(p) && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]));
  });
  if (!valid.length) return;
  ctx.save();
  // Pass 1: translucent fills so overlapping outlines blend evenly
  for (const item of valid) {
    ctx.beginPath();
    item.corners.forEach((p, i) => {
      const [cx, cy] = worldToCanvas(p[0], p[1]);
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.closePath();
    ctx.fillStyle = item.kind === 'tripod' ? 'rgba(168, 85, 247, 0.14)' : 'rgba(56, 189, 248, 0.14)';
    ctx.fill();
  }
  // Pass 2: crisp uninterrupted dashed borders connecting all detected legs even when overlapping
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  for (const item of valid) {
    ctx.beginPath();
    item.corners.forEach((p, i) => {
      const [cx, cy] = worldToCanvas(p[0], p[1]);
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.closePath();
    ctx.strokeStyle = item.kind === 'tripod' ? 'rgba(126, 34, 206, 0.78)' : 'rgba(2, 132, 199, 0.78)';
    ctx.stroke();
    if (Array.isArray(item.inferred_corner) && item.inferred_corner.length >= 2 && Number.isFinite(item.inferred_corner[0]) && Number.isFinite(item.inferred_corner[1])) {
      const [ix, iy] = worldToCanvas(item.inferred_corner[0], item.inferred_corner[1]);
      ctx.beginPath();
      ctx.arc(ix, iy, 3.5, 0, Math.PI * 2);
      ctx.stroke();
    }
  }
  ctx.restore();
}

function pointInPoly(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i][0], yi = poly[i][1], xj = poly[j][0], yj = poly[j][1];
    if (((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-9) + xi)) inside = !inside;
  }
  return inside;
}

cv.addEventListener('mousemove', (ev) => {
  const canHover = (mode === 'draw_divider' && polyPts.length === 1) || ((mode === 'draw_ko' || mode === 'draw_bo') && polyPts.length >= 1);
  if (!meta || !canHover) return;
  const r = cv.getBoundingClientRect();
  const px = (ev.clientX - r.left) * (cv.width / r.width);
  const py = (ev.clientY - r.top) * (cv.height / r.height);
  hoverWorld = canvasToWorld(px, py);
  draw();
});
cv.addEventListener('mouseleave', () => {
  if (hoverWorld) { hoverWorld = null; draw(); }
});

cv.addEventListener('click', async (ev) => {
  if (!meta) return;
  const r = cv.getBoundingClientRect();
  const px = (ev.clientX - r.left) * (cv.width / r.width);
  const py = (ev.clientY - r.top) * (cv.height / r.height);
  const [wx, wy] = canvasToWorld(px, py);
  if (mode === 'nav') {
    void callApi('api/navigate', {x: wx, y: wy, yaw: 0.0, has_yaw: false});
  } else if (mode === 'draw_ko' || mode === 'draw_bo') {
    polyPts.push([Number(wx.toFixed(3)), Number(wy.toFixed(3))]);
    draw();
  } else if (mode === 'draw_divider') {
    polyPts.push([Number(wx.toFixed(3)), Number(wy.toFixed(3))]);
    if (polyPts.length >= 2) {
      const pts = [polyPts[0], polyPts[1]];
      setMode('select');
      await callApi('api/zones/dividers', {points: pts});
      await refreshZones();
    } else {
      draw();
    }
  } else if (mode === 'select') {
    for (const z of zones.cleaning_zones) {
      if (pointInPoly(wx, wy, z.polygon)) {
        if (selectedRooms.has(z.id)) selectedRooms.delete(z.id); else selectedRooms.add(z.id);
        renderLists(); draw(); break;
      }
    }
  }
});

async function finishPoly() {
  if (polyPts.length < 3) { alert('Need at least 3 points'); return; }
  const isBo = (mode === 'draw_bo');
  const name = document.getElementById('draw_name').value.trim() || (isBo ? 'Brush-Off' : 'Keep-Out');
  const r = await callApi(isBo ? 'api/zones/brush_off' : 'api/zones/keepout', {name, enabled: true, polygon: polyPts});
  if (!r || r.success !== false) setMode('select');
  await refreshZones();
}

async function toggleKeepout(id) {
  await callApi(`api/zones/keepout/${encodeURIComponent(id)}/toggle`, {});
  await refreshZones();
}
async function delKeepout(id) {
  await callApi(`api/zones/keepout/${encodeURIComponent(id)}`, null, 'DELETE');
  await refreshZones();
}
async function toggleBrushOff(id) {
  await callApi(`api/zones/brush_off/${encodeURIComponent(id)}/toggle`, {});
  await refreshZones();
}
async function delBrushOff(id) {
  await callApi(`api/zones/brush_off/${encodeURIComponent(id)}`, null, 'DELETE');
  await refreshZones();
}
async function renameRoom(id, curName) {
  const nm = prompt('Room name:', curName || '');
  if (!nm || !nm.trim()) return;
  await callApi(`api/zones/rooms/${id}/rename`, {name: nm.trim()});
  await refreshZones();
}
async function delDivider(id) {
  await callApi(`api/zones/dividers/${id}`, null, 'DELETE');
  await refreshZones();
}
async function resetRooms() {
  if (!confirm('Remove all room dividers and merge into Whole Floor?')) return;
  selectedRooms.clear();
  await callApi('api/zones/reset_rooms', {});
  await refreshZones();
}
async function previewClean() {
  const ids = Array.from(selectedRooms);
  const res = await callApi('api/preview_coverage', {zone_ids: ids});
  preview = res;
  manualPreview = true;
  simPath = null;
  document.getElementById('preview_stats').innerText = '';
  document.getElementById('foot').innerText = 'Route preview updated on map.';
  draw();
}
let simPath = null;
async function simClean() {
  const ids = Array.from(selectedRooms);
  const res = await callApi('api/simulate_plan', {zone_ids: ids});
  if (res.preview) { preview = res.preview; manualPreview = true; }
  simPath = res.sim_path || null;
  const sm = res.summary || {};
  document.getElementById('preview_stats').innerText =
    `Sim: ${sm.dur_s||0}s, ${sm.dist_m||0}m, col=${sm.collisions||0}, mean=${sm.sim_mean_cm||0}cm, p90=${sm.sim_p90_cm||0}cm`;
  document.getElementById('foot').innerText = 'Kinematic simulation overlay rendered on map.';
  draw();
}
async function startClean(all) {
  if (!all && selectedRooms.size === 0) {
    document.getElementById('foot').innerText = 'Select at least one room before starting Clean Selected.';
    return;
  }
  const ids = all ? null : Array.from(selectedRooms);
  manualPreview = false;
  const quiet = !!document.getElementById('quiet_test_cb')?.checked;
  const res = await callApi('api/clean_zones', {zone_ids: ids, vacuum: !quiet, brush: !quiet, dock_after: true});
  if (res.stats) document.getElementById('preview_stats').innerText = `Cleaning ${res.stats.waypoint_count} pts`;
}

function syncSelectAllBox() {
  const sa = document.getElementById('rooms_select_all');
  if (!sa) return;
  const total = (zones.cleaning_zones || []).length;
  const sel = selectedRooms.size;
  sa.checked = (total > 0 && sel === total);
  sa.indeterminate = (sel > 0 && sel < total);
}
function toggleAllRooms(checked) {
  selectedRooms.clear();
  if (checked) {
    for (const z of (zones.cleaning_zones || [])) selectedRooms.add(z.id);
  }
  renderLists();
  draw();
}

function renderLists() {
  document.getElementById('rooms_cnt').innerText = (zones.cleaning_zones || []).length;
  document.getElementById('div_cnt').innerText = (zones.room_dividers || []).length;
  document.getElementById('ko_cnt').innerText = (zones.keepout_zones || []).length;
  const rl = document.getElementById('rooms_list'); rl.innerHTML = '';
  for (const z of zones.cleaning_zones) {
    const chk = selectedRooms.has(z.id) ? 'checked' : '';
    const d = document.createElement('div'); d.className = 'item';
    const lbl = document.createElement('label');
    const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = !!chk;
    cb.onchange = () => { if (cb.checked) selectedRooms.add(z.id); else selectedRooms.delete(z.id); syncSelectAllBox(); draw(); };
    const dot = document.createElement('span'); dot.className = 'dot'; dot.style.background = z.color || '#38bdf8';
    lbl.appendChild(cb); lbl.appendChild(dot);
    lbl.appendChild(document.createTextNode(z.area_m2 ? `${z.name} (${z.area_m2}m\u00b2)` : z.name));
    const btn = document.createElement('button'); btn.className = 'sm'; btn.textContent = 'Rename';
    btn.onclick = () => renameRoom(z.id, z.name);
    d.appendChild(lbl); d.appendChild(btn);
    rl.appendChild(d);
  }
  syncSelectAllBox();
  const dl = document.getElementById('div_list'); dl.innerHTML = '';
  (zones.room_dividers || []).forEach((dv, idx) => {
    const d = document.createElement('div'); d.className = 'item';
    const sp = document.createElement('span'); sp.style.flex = '1';
    const p0 = (dv.points || [[0,0]])[0], p1 = (dv.points || [[0,0]])[1] || p0;
    sp.textContent = `Divider ${idx+1} (${p0[0].toFixed(1)},${p0[1].toFixed(1)}\u2192${p1[0].toFixed(1)},${p1[1].toFixed(1)})`;
    const btn = document.createElement('button'); btn.className = 'danger sm'; btn.textContent = 'X';
    btn.onclick = () => delDivider(dv.id);
    d.appendChild(sp); d.appendChild(btn);
    dl.appendChild(d);
  });
  const kl = document.getElementById('ko_list'); kl.innerHTML = '';
  for (const k of zones.keepout_zones) {
    const d = document.createElement('div'); d.className = 'item';
    const on = k.enabled !== false;
    const nm = document.createElement('span'); nm.style.flex = '1'; nm.textContent = k.name || 'Keep-Out';
    const tbtn = document.createElement('button'); tbtn.className = (on ? 'ok' : 'sm') + ' sm'; tbtn.textContent = on ? 'ON' : 'OFF';
    tbtn.onclick = () => toggleKeepout(k.id);
    const dbtn = document.createElement('button'); dbtn.className = 'danger sm'; dbtn.textContent = 'X';
    dbtn.onclick = () => delKeepout(k.id);
    d.appendChild(nm); d.appendChild(tbtn); d.appendChild(dbtn);
    kl.appendChild(d);
  }
  const boZones = zones.brush_off_zones || [];
  document.getElementById('bo_cnt').innerText = boZones.length;
  const bl = document.getElementById('bo_list'); bl.innerHTML = '';
  for (const b of boZones) {
    const d = document.createElement('div'); d.className = 'item';
    const on = b.enabled !== false;
    const nm = document.createElement('span'); nm.style.flex = '1'; nm.textContent = b.name || 'Brush-Off';
    const tbtn = document.createElement('button'); tbtn.className = (on ? 'ok' : 'sm') + ' sm'; tbtn.textContent = on ? 'ON' : 'OFF';
    tbtn.onclick = () => toggleBrushOff(b.id);
    const dbtn = document.createElement('button'); dbtn.className = 'danger sm'; dbtn.textContent = 'X';
    dbtn.onclick = () => delBrushOff(b.id);
    d.appendChild(nm); d.appendChild(tbtn); d.appendChild(dbtn);
    bl.appendChild(d);
  }
}

function renderStatus() {
  const s = st.status || {};
  const m = st.mission || {};
  const ks = st.keepout_sync || {};
  const err = st.error_state || null;
  const navLbl = err ? 'ERROR' : ((st.nav_state === 'standby' || !st.nav_state) ? 'Standby' : st.nav_state);
  document.getElementById('badges').innerHTML =
    `<span class="badge">v${st.version||'?'}</span>` +
    `<span class="badge ${s.engaged?'ok':''}">Engaged: ${!!s.engaged}</span>` +
    `<span class="badge">Battery: ${Math.round(s.fuel_pct||0)}%${s.raw_fuel_pct ? ' (raw ' + Math.round(s.raw_fuel_pct) + '%)' : ''} ${s.ext_pwr?'(Docked)':''}</span>` +
    `<span class="badge ${err?'warn':''}">Nav: ${navLbl}</span>` +
    `<span class="badge">Vac/Brush: ${s.vac_rpm||0}/${s.brush_rpm||0} RPM</span>` +
    `<span class="badge">LDS: ${s.valid_rays||0} (${s.lds_hz||0}Hz${s.lds_source && s.lds_source !== 'unknown' ? ' ' + s.lds_source : ''})</span>`;
  document.getElementById('mission_txt').innerText = `${m.state||'idle'} - ${m.message||''}`;
  const lm = st.last_motion || null;
  document.getElementById('motion_txt').innerText = lm
    ? `Motion: ${lm.smoothness_grade} | dist=${lm.distance_m}m | stops=${lm.stop_count} (${lm.stops_per_min}/min) | stopped=${lm.stopped_pct}%`
    : '';
  const eb = document.getElementById('err_banner');
  const missionFault = !err && (m.state === 'fault' || m.state === 'error');
  if (err) {
    const q = err.clearances || {};
    const p = err.pose || [];
    eb.style.display = 'flex';
    document.getElementById('err_txt').innerText =
      `[${err.code}] ${err.message} | pose=[${(p[0]||0).toFixed(2)}, ${(p[1]||0).toFixed(2)}] ` +
      `| clr(f/l/r/b)=${q.fwd??'-'}/${q.left??'-'}/${q.right??'-'}/${q.rear??'-'}m`;
  } else if (missionFault) {
    eb.style.display = 'flex';
    document.getElementById('err_txt').innerText = m.message || 'Mission fault';
  } else {
    eb.style.display = 'none';
  }
  const kb = document.getElementById('ko_sync');
  kb.innerText = ks.ok ? (st.nav_state === 'standby' ? 'Standby' : 'Nav2 Synced') : (ks.message || 'Pending');
  kb.className = 'badge ' + (ks.ok ? 'ok' : 'warn');
}

function drawPoly(poly, fill, stroke, dash=[]) {
  if (!poly || poly.length < 2) return;
  ctx.save(); ctx.beginPath();
  poly.forEach((p, idx) => { const [x,y] = worldToCanvas(p[0], p[1]); if(idx===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
  if (poly.length >= 3) ctx.closePath();
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  ctx.setLineDash(dash); ctx.strokeStyle = stroke; ctx.lineWidth = 2; ctx.stroke();
  ctx.restore();
}

function segPhaseRank(ph) {
  if (ph === 'edge' || ph === 'edge_rev' || ph === 'edge_reengage' || ph === 'transit') return 0;
  if (ph === 'furniture' || ph === 'furniture_rev' || ph === 'furniture_reengage' || ph === 'transit_furniture') return 1;
  if (ph === 'stripe' || ph === 'transit_stripe') return 2;
  return -1;
}

function isSegCompleted(seg, m) {
  if (manualPreview) return false;
  if (!m || !m.actual_path || !m.actual_path.length) return false;
  if (m.state === 'done') return true;
  const ph = seg[2] || '';
  const zid = seg[3] || '';
  const wseq = Number(seg[4] ?? -1);
  if (zid && Array.isArray(m.completed_zones) && m.completed_zones.includes(zid)) return true;
  if (zid && zid === m.active_zone_id) {
    const actMap = { edge: 0, furniture: 1, stripe: 2, done: 3 };
    const actRank = (m.active_phase in actMap) ? actMap[m.active_phase] : -1;
    if (actRank < 0) return false;
    if (actRank === 3) return true;
    const segRank = segPhaseRank(ph);
    if (segRank < 0) return false;
    if (segRank < actRank) return true;
    if (segRank > actRank) return false;
    return (wseq >= 0) ? (wseq < Number(m.phase_wp_seq || 0)) : (Number(m.phase_wp_seq || 0) > 0);
  }
  return false;
}

function draw() {
  if (!meta) return;
  const s = st.status || {};
  const m = st.mission || {};
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (mapImg.complete) {
    ctx.save();
    ctx.imageSmoothingEnabled = false; ctx.drawImage(mapImg, 0, 0, cv.width, cv.height); ctx.restore();
  }
  if (cleanedImg.complete && cleanedImg.naturalWidth > 0 && Number(m.cleaned_version || 0) > 0) {
    ctx.save();
    ctx.imageSmoothingEnabled = false; ctx.drawImage(cleanedImg, 0, 0, cv.width, cv.height); ctx.restore();
  }
  for (const z of zones.cleaning_zones) {
    const sel = selectedRooms.has(z.id);
    const col = z.color || '#38bdf8';
    drawPoly(z.polygon, sel ? col+'55' : col+'22', sel ? '#ffffff' : col, sel ? [] : [4,4]);
    const lx = (z.label_xy && z.label_xy.length >= 2) ? z.label_xy[0] : z.polygon.reduce((a,p)=>a+p[0],0)/z.polygon.length;
    const ly = (z.label_xy && z.label_xy.length >= 2) ? z.label_xy[1] : z.polygon.reduce((a,p)=>a+p[1],0)/z.polygon.length;
    const [tx, ty] = worldToCanvas(lx, ly);
    ctx.save(); ctx.font = 'bold 12px Inter,sans-serif'; ctx.textAlign = 'center';
    ctx.strokeStyle = 'rgba(7,13,24,0.85)'; ctx.lineWidth = 3; ctx.strokeText(z.name, tx, ty);
    ctx.fillStyle = '#e2e8f0'; ctx.fillText(z.name, tx, ty);
    ctx.restore();
  }
  for (const dv of (zones.room_dividers || [])) {
    const pts = dv.points || [];
    if (pts.length < 2) continue;
    ctx.save(); ctx.beginPath();
    pts.forEach((pt, idx) => { const [x,y] = worldToCanvas(pt[0], pt[1]); if(idx===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
    ctx.setLineDash([6,4]); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.5; ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = '#facc15';
    pts.forEach(pt => { const [x,y] = worldToCanvas(pt[0], pt[1]); ctx.beginPath(); ctx.arc(x,y,3.5,0,Math.PI*2); ctx.fill(); });
    ctx.restore();
  }
  for (const k of zones.keepout_zones) {
    const on = k.enabled !== false;
    drawPoly(k.polygon, on ? 'rgba(239,68,68,0.38)' : 'rgba(148,163,184,0.12)', on ? '#ef4444' : '#64748b', on ? [] : [5,5]);
  }
  for (const b of (zones.brush_off_zones || [])) {
    const on = b.enabled !== false;
    drawPoly(b.polygon, on ? 'rgba(245,158,11,0.30)' : 'rgba(148,163,184,0.12)', on ? '#f59e0b' : '#64748b', on ? [6,4] : [5,5]);
  }
  const hasActiveNav = st.nav_state === 'navigating' && Array.isArray(s.active_nav_path) && s.active_nav_path.length >= 2;
  if (preview && preview.segments) {
    ctx.save(); ctx.lineWidth = 1.6;
    for (const seg of preview.segments) {
      if (isSegCompleted(seg, m)) continue;
      const segSeq = Number(seg[4] ?? -1);
      if (hasActiveNav && seg[3] === m.active_zone_id && segSeq === Number(m.phase_wp_seq || -2) && segPhaseRank(seg[2] || '') === ({edge:0,furniture:1,stripe:2}[m.active_phase] ?? -2)) continue;
      const [x1,y1] = worldToCanvas(seg[0][0], seg[0][1]);
      const [x2,y2] = worldToCanvas(seg[1][0], seg[1][1]);
      const ph = seg[2] || '';
      ctx.setLineDash((ph.startsWith('transit') || ph.endsWith('_rev')) ? [3,3] : []);
      ctx.strokeStyle = (ph === 'edge' || ph === 'furniture') ? '#f59e0b' : ((ph === 'edge_rev' || ph === 'furniture_rev') ? '#fb923c' : ((ph === 'edge_reengage' || ph === 'furniture_reengage') ? '#2dd4bf' : (ph.startsWith('transit') ? '#64748b' : '#22d3ee')));
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    }
    ctx.restore();
  }
  if (st.nav_state === 'navigating' && Array.isArray(s.active_nav_path) && s.active_nav_path.length >= 2) {
    ctx.save();
    ctx.setLineDash([5,3]); ctx.lineWidth = 2.0; ctx.strokeStyle = '#f472b6';
    ctx.beginPath();
    s.active_nav_path.forEach((pt, i) => { const [x,y] = worldToCanvas(pt[0], pt[1]); if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
    ctx.stroke();
    ctx.restore();
  }
  if (simPath && simPath.length >= 2) {
    ctx.save();
    ctx.setLineDash([4,2]); ctx.lineWidth = 1.8; ctx.strokeStyle = 'rgba(251,146,60,0.85)';
    ctx.beginPath();
    simPath.forEach((pt, i) => { const [x,y] = worldToCanvas(pt[0], pt[1]); if (i===0) ctx.moveTo(x,y); else ctx.lineTo(x,y); });
    ctx.stroke();
    ctx.restore();
  }
  if (m.actual_path && m.actual_path.length >= 2) {
    ctx.save();
    for (let i = 1; i < m.actual_path.length; i++) {
      const a = m.actual_path[i - 1], b = m.actual_path[i];
      const [x1,y1] = worldToCanvas(a[0], a[1]);
      const [x2,y2] = worldToCanvas(b[0], b[1]);
      const isClean = (b[2] === 1 || a[2] === 1);
      ctx.setLineDash(isClean ? [] : [3,3]);
      ctx.lineWidth = isClean ? 2.2 : 1.3;
      ctx.strokeStyle = isClean ? '#4ade80' : '#94a3b8';
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    }
    ctx.restore();
  }
  if (mode === 'draw_divider' && polyPts.length === 1) {
    const [x1,y1] = worldToCanvas(polyPts[0][0], polyPts[0][1]);
    ctx.save(); ctx.fillStyle = '#facc15'; ctx.beginPath(); ctx.arc(x1,y1,4,0,Math.PI*2); ctx.fill();
    if (hoverWorld) {
      const [x2,y2] = worldToCanvas(hoverWorld[0], hoverWorld[1]);
      ctx.setLineDash([5,4]); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.5;
      ctx.beginPath(); ctx.moveTo(x1,y1); ctx.lineTo(x2,y2); ctx.stroke();
    }
    ctx.restore();
  } else if (polyPts.length) {
    const isBo = (mode === 'draw_bo');
    const strokeCol = isBo ? '#f59e0b' : '#38bdf8';
    const fillCol = isBo ? 'rgba(245,158,11,0.22)' : 'rgba(56,189,248,0.2)';
    const dash = isBo ? [4, 3] : [3, 3];
    drawPoly(polyPts, fillCol, strokeCol, dash);
    ctx.save();
    ctx.fillStyle = strokeCol;
    for (const pt of polyPts) {
      const [px, py] = worldToCanvas(pt[0], pt[1]);
      ctx.beginPath(); ctx.arc(px, py, 4, 0, Math.PI * 2); ctx.fill();
    }
    if (hoverWorld && (mode === 'draw_ko' || isBo)) {
      const [hx, hy] = worldToCanvas(hoverWorld[0], hoverWorld[1]);
      const [lx, ly] = worldToCanvas(polyPts[polyPts.length - 1][0], polyPts[polyPts.length - 1][1]);
      ctx.setLineDash(dash); ctx.strokeStyle = strokeCol; ctx.lineWidth = 1.8;
      ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(hx, hy); ctx.stroke();
      if (polyPts.length >= 2) {
        const [fx, fy] = worldToCanvas(polyPts[0][0], polyPts[0][1]);
        ctx.globalAlpha = 0.55;
        ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(fx, fy); ctx.stroke();
      }
    }
    ctx.restore();
  }

  const p = animPose || s.amcl || s.odom || [0,0,0];
  const th = p[2] || 0;
  const scanAge = (s.scan_age_s !== undefined && s.scan_age_s !== null) ? Number(s.scan_age_s) : 0;
  if (scanAge <= 3.0) {
    ctx.save();
    ctx.globalAlpha = (scanAge > 1.5) ? 0.4 : 1.0;
    ctx.fillStyle = '#38bdf8';
    for (const pt of (st.scan || [])) {
      const [sx, sy] = worldToCanvas(pt[0], pt[1]);
      ctx.fillRect(sx-1.5, sy-1.5, 3, 3);
    }
    ctx.restore();
  }
  if (document.getElementById('layer_outlines_cb')?.checked && meta && Array.isArray(meta.furniture_outlines)) {
    drawFurnitureOutlines(meta.furniture_outlines);
  }
  if (meta && meta.dock) drawDockMarker(meta.dock);
  const cth = Math.cos(th), sth = Math.sin(th);
  const botPt = (lx, ly) => worldToCanvas(p[0] + lx*cth - ly*sth, p[1] + lx*sth + ly*cth);
  const hull = [
    [0.162, 0.145], [0.162, -0.145], [0.145, -0.168], [0.0, -0.168],
    [-0.062, -0.150], [-0.115, -0.115], [-0.150, -0.062], [-0.162, 0.0],
    [-0.150, 0.062], [-0.115, 0.115], [-0.062, 0.150], [0.0, 0.168], [0.145, 0.168]
  ];
  ctx.save(); ctx.beginPath();
  hull.forEach((pt, i) => { const [hx, hy] = botPt(pt[0], pt[1]); if(i===0) ctx.moveTo(hx,hy); else ctx.lineTo(hx,hy); });
  ctx.closePath();
  ctx.fillStyle = '#f43f5e'; ctx.fill();
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; ctx.stroke();
  const brush = [[0.085, 0.135], [0.135, 0.135], [0.135, -0.135], [0.085, -0.135]];
  ctx.beginPath();
  brush.forEach((pt, i) => { const [bx, by] = botPt(pt[0], pt[1]); if(i===0) ctx.moveTo(bx,by); else ctx.lineTo(bx,by); });
  ctx.closePath();
  ctx.fillStyle = '#38bdf8'; ctx.fill();
  const [rx, ry] = worldToCanvas(p[0], p[1]);
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(rx, ry, 2.2, 0, Math.PI*2); ctx.fill();
  const [ax, ay] = botPt(0.24, 0.0);
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(ax, ay); ctx.stroke();
  ctx.restore();
}

let calibTimer = null;
function openCalib() {
  document.getElementById('calib_modal').style.display = 'block';
  void refreshCalib();
}
function closeCalib() {
  document.getElementById('calib_modal').style.display = 'none';
  if (calibTimer) { clearTimeout(calibTimer); calibTimer = null; }
}
function toggleCpp() {
  const el = document.getElementById('calib_cpp');
  el.style.display = (el.style.display === 'none') ? 'block' : 'none';
}
async function refreshCalib() {
  try {
    const c = await (await fetch('api/calibration')).json();
    const d = c.draft || {};
    document.getElementById('cal_rw').innerText = d.right_wall ? `${d.right_wall.wall_sensor_zero_mm} mm` : '--';
    document.getElementById('cal_fw').innerText = d.front_wall ? `${d.front_wall.turret_to_front_mm} mm` : '--';
    document.getElementById('cal_bw').innerText = d.rear_wall ? `${d.rear_wall.turret_to_rear_mm} mm` : '--';
    document.getElementById('cal_sp').innerText = d.spin ? `RMS ${d.spin.rms_residual_mm} mm` : '--';
    const stEl = document.getElementById('calib_status');
    stEl.innerText = c.error ? `ERROR: ${c.error}` : (c.active ? `${c.message} (${c.progress}/${c.total_steps})` : c.message);
    stEl.style.color = c.error ? '#fca5a5' : (c.active ? '#fde68a' : '#86efac');
    const k = c.preview || c.saved || {};
    document.getElementById('calib_summary').innerText =
      `ACTIVE/PREVIEW: wb=${k.wheel_base_m}m  front_x=${k.d_front_x}m  half_w=${k.d_half_w}m  rear_r=${k.d_rear_r}m\n` +
      `LASER: x_off=${k.laser_x_offset}m  y_off=${k.laser_y_offset}m  turret_front=${k.turret_to_front_m}m  turret_rear=${k.turret_to_rear_m}m  wall0=${k.wall_sensor_zero_mm}mm  cw=${k.lds_is_cw}\n` +
      `CMD: ${c.geom_cmd || ''}`;
    document.getElementById('calib_cpp').innerText = c.cpp_snippet || '';
    if (c.active && document.getElementById('calib_modal').style.display !== 'none') {
      calibTimer = setTimeout(refreshCalib, 800);
    }
  } catch (e) {}
}
async function runCalibStep(step) {
  const r = await (await fetch('api/calibration/step', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify({step})
  })).json();
  if (r.error) document.getElementById('calib_status').innerText = 'ERROR: ' + r.error;
  void refreshCalib();
}
async function applyCalib() {
  const r = await (await fetch('api/calibration/apply', {method:'POST'})).json();
  document.getElementById('calib_status').innerText = r.error ? ('ERROR: ' + r.error) : 'Saved kinematics & queued #GEOM apply on next Engage.';
  void refreshCalib();
}
async function resetCalib() {
  await fetch('api/calibration/reset', {method:'POST'});
  void refreshCalib();
}

void init();
