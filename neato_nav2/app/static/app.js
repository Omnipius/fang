const cv = document.getElementById('cv'), ctx = cv.getContext('2d'), mapWrap = document.getElementById('map_wrap');
let meta = null, mapImg = new Image(), cleanedImg = new Image(), st = {};
let zones = { cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [] }, S = 3;
let mode = 'select', selectedRooms = new Set(), polyPts = [], hoverWorld = null, preview = null;
let lastMapRefresh = 0, lastStackMode = 'standby', zoomFactor = 1.0, baseDispW = 0, baseDispH = 0;
let lastCleanedVer = -1, lastLiveEnvVer = -1, manualPreview = false, pollInFlight = false;
let pollTimer = null, accumulatedPath = [], simPath = null, calibTimer = null;
let animPose = null, animFrom = null, targetPose = null, animStartTs = 0, animRafId = 0;
let mapLoadSeq = 0, cleanedLoadSeq = 0, busyIds = new Set(), activeCalibFlag = false;
let dragVertexIdx = -1, panState = null, pinchStartDist = 0, pinchStartZoom = 1, pinchPrevMid = null, pinchAnchor = null, touchPinching = false, suppressClickOnce = false, suppressClickUntil = 0;
let lastRunId = -1, lastPathRev = -1, lastZonesVer = -1, lastActiveFloor = '';
let viewRotated = false, activeDialogPromise = null, toastTimer = null, lastSrKey = '';
let hasCalibDraft = false, highlightedItem = null, showOutlines = true, lastWinW = (typeof window !== 'undefined' && window.innerWidth) ? window.innerWidth : 0;
const activePointers = new Map();
const ANIM_DUR_MS = 220, LAYER_PREFS_KEY = 'neato_nav2_layers_v2', UI_PREFS_KEY = 'neato_nav2_ui_v1';
const ROOM_PALETTE = ['#38bdf8', '#a855f7', '#22c55e', '#f59e0b', '#ef4444', '#14b8a6', '#f472b6', '#eab308'];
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

const SEG_PHASE_RANKS = {
  edge: 0, edge_rev: 0, edge_reengage: 0, transit: 0,
  furniture: 1, furniture_rev: 1, furniture_reengage: 1, transit_furniture: 1,
  stripe: 2, transit_stripe: 2,
};
const ACTIVE_PHASE_RANKS = { edge: 0, furniture: 1, stripe: 2, done: 3 };
const MODE_BTN_IDS = { select: 'm_select', nav: 'm_nav', draw_ko: 'm_ko', draw_bo: 'm_bo', draw_divider: 'm_div' };
const BOT_HULL_PTS = [
  [0.162, 0.145], [0.162, -0.145], [0.145, -0.168], [0.0, -0.168],
  [-0.062, -0.150], [-0.115, -0.115], [-0.150, -0.062], [-0.162, 0.0],
  [-0.150, 0.062], [-0.115, 0.115], [-0.062, 0.150], [0.0, 0.168], [0.145, 0.168],
];
const BOT_BRUSH_PTS = [[0.085, 0.135], [0.135, 0.135], [0.135, -0.135], [0.085, -0.135]];
const FAULT_HINTS = [
  ['LOCALIZATION', 'Move the robot to a recognizable wall or dock and press Clear Error, then re-engage.'],
  ['UART', 'Wait a moment for serial recovery or power-cycle the vacuum if the fault repeats.'],
  ['CLIFF', 'Check for dark rugs or drop-offs; add a Keep-Out zone around problem ledges before resuming.'],
  ['WHEEL', 'Place the robot flat on the floor so both wheels touch, then clear the fault.'],
  ['BRUSH', 'Inspect the main brush for tangled hair or rug tassels before restarting.'],
  ['STUCK', 'Free the robot from obstacles, consider adding a Keep-Out zone, then clear the fault.'],
];

function setFoot(msg) {
  const foot = document.getElementById('foot');
  if (foot) foot.innerText = msg;
}
function setApiBanner(msg) {
  const b = document.getElementById('api_banner');
  if (!b) return;
  b.hidden = !msg;
  const txt = document.getElementById('api_err_txt');
  if (txt && msg) txt.innerText = msg;
}
function showToast(msg, ms = 5000) {
  const box = document.getElementById('toast_box');
  const txt = document.getElementById('toast_txt');
  if (!box || !txt) return;
  txt.innerText = msg || '';
  box.hidden = !msg;
  if (toastTimer) { clearTimeout(toastTimer); toastTimer = null; }
  if (msg && ms > 0) toastTimer = setTimeout(() => { box.hidden = true; toastTimer = null; }, ms);
}
function hideToast() {
  const box = document.getElementById('toast_box');
  if (box) box.hidden = true;
  if (toastTimer) { clearTimeout(toastTimer); toastTimer = null; }
}
function applyTheme(theme) {
  const root = document.documentElement;
  if (!root || typeof root.setAttribute !== 'function') return;
  if (theme === 'dark' || theme === 'light') root.setAttribute('data-theme', theme);
  else root.removeAttribute?.('data-theme');
}
function syncCanvasDimensions() {
  if (!meta) return;
  const mw = meta.width * S, mh = meta.height * S;
  const nw = viewRotated ? mh : mw, nh = viewRotated ? mw : mh;
  if (cv.width !== nw || cv.height !== nh) { cv.width = nw; cv.height = nh; }
  cv.style.aspectRatio = `${nw} / ${nh}`;
  baseDispW = 0; baseDispH = 0;
}
function recomputeZoomLayout(preserveAnchor = true) {
  if (!cv.width || !cv.height) return;
  const anchor = (preserveAnchor && zoomFactor > 1.01) ? captureZoomAnchor() : null;
  const prevZoom = zoomFactor;
  zoomFactor = 1.0;
  applyUnitZoomLayout();
  zoomFactor = prevZoom;
  applyZoomLayout();
  if (anchor) restoreZoomAnchor(anchor);
}
function applyViewRotation() {
  const btn = document.getElementById('btn_rotate_view');
  if (btn) {
    btn.classList?.toggle('active', viewRotated);
    btn.setAttribute?.('aria-pressed', String(viewRotated));
  }
  if (cv && cv.style) cv.style.transform = '';
  syncCanvasDimensions();
  recomputeZoomLayout(false);
  draw();
}
function loadUiPrefs() {
  const store = getStorage();
  if (!store) return;
  try {
    const saved = JSON.parse(store.getItem(UI_PREFS_KEY) || '{}');
    if (!saved || typeof saved !== 'object') return;
    const th = saved.theme === 'dark' || saved.theme === 'light' ? saved.theme : 'auto';
    const sel = document.getElementById('theme_select');
    if (sel) sel.value = th;
    applyTheme(th);
    viewRotated = !!saved.rotated;
    applyViewRotation();
  } catch { /* ignore corrupt ui prefs */ }
}
function saveUiPrefs() {
  const store = getStorage();
  if (!store) return;
  try {
    const sel = document.getElementById('theme_select');
    store.setItem(UI_PREFS_KEY, JSON.stringify({ theme: sel ? sel.value : 'auto', rotated: viewRotated }));
  } catch { /* ignore quota/privacy errors */ }
}
function toggleViewRotation() {
  viewRotated = !viewRotated;
  applyViewRotation();
  saveUiPrefs();
}
function clearChildren(el) {
  if (!el) return;
  if (typeof el.replaceChildren === 'function') el.replaceChildren();
  else el.children.length = 0;
}
function appendChildren(el, nodes) {
  if (!el) return;
  if (typeof el.replaceChildren === 'function') { el.replaceChildren(...nodes); return; }
  clearChildren(el);
  nodes.forEach(n => el.appendChild(n));
}

function getStorage() {
  try { return typeof localStorage !== 'undefined' ? localStorage : null; } catch { return null; }
}
function syncOutlinesCheckbox() {
  const outEl = document.getElementById('layer_outlines_cb');
  if (outEl) outEl.checked = showOutlines;
}
function loadLayerPrefs() {
  showOutlines = true;
  const store = getStorage();
  if (!store) { syncOutlinesCheckbox(); return; }
  try {
    const saved = JSON.parse(store.getItem(LAYER_PREFS_KEY) || '{}');
    if (saved && typeof saved === 'object') {
      for (const [k, id] of MAP_LAYER_IDS) {
        if (k in saved) {
          mapLayers[k] = !!saved[k];
          const el = document.getElementById(id);
          if (el) el.checked = mapLayers[k];
        }
      }
      if ('outlines' in saved) showOutlines = !!saved.outlines;
    }
  } catch { /* ignore corrupt prefs */ }
  syncOutlinesCheckbox();
}
function saveLayerPrefs() {
  const store = getStorage();
  if (!store) return;
  try {
    store.setItem(LAYER_PREFS_KEY, JSON.stringify({ ...mapLayers, outlines: showOutlines }));
  } catch { /* ignore quota/privacy errors */ }
}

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
  const outEl = document.getElementById('layer_outlines_cb');
  if (outEl) showOutlines = !!outEl.checked;
  saveLayerPrefs();
  refreshMapImg(buildMapUrl('t=' + Date.now()));
}

function loadBufferedImg(url, seqRef, onReady) {
  const img = new Image();
  img.onload = () => {
    if (!seqRef.ok()) return;
    onReady(img);
    draw();
  };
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
function isOriginPose(x, y, th) {
  return Math.abs(x) < 1e-4 && Math.abs(y) < 1e-4 && Math.abs(th) < 1e-4;
}
function shouldSnapPose(nx, ny) {
  return !animPose || Math.hypot(nx - animPose[0], ny - animPose[1]) > 0.8;
}
function poseUnchanged(nx, ny, nth) {
  if (!targetPose) return false;
  return Math.hypot(nx - targetPose[0], ny - targetPose[1]) < 0.002 && Math.abs(wrapAngle(nth - targetPose[2])) < 0.004;
}
function updateTargetPose(rawPose) {
  if (!rawPose || rawPose.length < 2) return;
  const nx = Number(rawPose[0] || 0), ny = Number(rawPose[1] || 0), nth = Number(rawPose[2] || 0);
  if (isOriginPose(nx, ny, nth) && animPose && !isOriginPose(animPose[0], animPose[1], animPose[2]) && !st.status?.engaged) return;
  if (shouldSnapPose(nx, ny)) {
    animPose = [nx, ny, nth]; animFrom = [nx, ny, nth]; targetPose = [nx, ny, nth];
    return;
  }
  if (poseUnchanged(nx, ny, nth)) return;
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

function ensureBaseDispSize() {
  if (baseDispW && baseDispH) return;
  const r = cv.getBoundingClientRect();
  baseDispW = r.width > 20 ? r.width : cv.width;
  baseDispH = r.height > 20 ? r.height : cv.height;
}
function applyUnitZoomLayout() {
  cv.style.width = 'auto'; cv.style.height = 'auto';
  cv.style.maxWidth = '100%'; cv.style.maxHeight = '70vh';
  const r = cv.getBoundingClientRect();
  if (r.width > 20 && r.height > 20) { baseDispW = r.width; baseDispH = r.height; }
}
function applyScaledZoomLayout() {
  ensureBaseDispSize();
  cv.style.maxWidth = 'none'; cv.style.maxHeight = 'none';
  cv.style.width = Math.round(baseDispW * zoomFactor) + 'px';
  cv.style.height = Math.round(baseDispH * zoomFactor) + 'px';
}
function applyZoomLayout() {
  if (!cv.width || !cv.height) return;
  if (zoomFactor <= 1.001 && zoomFactor >= 0.999) applyUnitZoomLayout();
  else applyScaledZoomLayout();
  const zl = document.getElementById('zoom_lbl');
  if (zl) zl.innerText = Math.round(zoomFactor * 100) + '%';
}
function clampZoom(z, smooth) {
  const raw = Math.max(0.5, Math.min(4.0, z));
  return smooth ? Math.round(raw * 100) / 100 : Math.round(raw * 4) / 4;
}
function captureZoomAnchor(clientX, clientY) {
  const wr = mapWrap.getBoundingClientRect ? mapWrap.getBoundingClientRect() : null;
  const cr = cv.getBoundingClientRect ? cv.getBoundingClientRect() : null;
  if (!wr || !cr || cr.width <= 0 || cr.height <= 0) return null;
  const ax = clientX !== null && clientX !== undefined ? clientX : wr.left + wr.width / 2;
  const ay = clientY !== null && clientY !== undefined ? clientY : wr.top + wr.height / 2;
  return {
    u: (ax - cr.left) / cr.width,
    v: (ay - cr.top) / cr.height,
    viewX: ax - wr.left,
    viewY: ay - wr.top,
  };
}
function restoreZoomAnchor(anchor) {
  if (!anchor) return;
  const wr = mapWrap.getBoundingClientRect ? mapWrap.getBoundingClientRect() : null;
  const cr = cv.getBoundingClientRect ? cv.getBoundingClientRect() : null;
  if (!wr || !cr || cr.width <= 0 || cr.height <= 0) return;
  const curLeft = cr.left - wr.left + (mapWrap.scrollLeft || 0);
  const curTop = cr.top - wr.top + (mapWrap.scrollTop || 0);
  mapWrap.scrollLeft = Math.max(0, curLeft + anchor.u * cr.width - anchor.viewX);
  mapWrap.scrollTop = Math.max(0, curTop + anchor.v * cr.height - anchor.viewY);
}
function setZoom(z, clientX = null, clientY = null, smooth = false) {
  const anchor = captureZoomAnchor(clientX, clientY);
  zoomFactor = clampZoom(z, smooth);
  applyZoomLayout();
  restoreZoomAnchor(anchor);
}

function computeScale(m) {
  return Math.max(2, Math.min(4, Math.floor(1400 / Math.max(m.width, m.height))));
}
async function apiRequest(url, body = null, method = 'POST') {
  const opt = body !== null
    ? { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }
    : { method };
  const resp = await fetch(url, opt);
  let data = null;
  try { data = await resp.json(); } catch { data = null; }
  if (!resp.ok) {
    const errMsg = (data && (data.error || data.message)) || `HTTP ${resp.status}`;
    throw new Error(errMsg);
  }
  setApiBanner('');
  return data || {};
}
async function callApi(url, body = null, method = 'POST') {
  try {
    const r = await apiRequest(url, body, method);
    if (r && r.success === false) {
      const msg = r.message || r.error || `Action failed (${url})`;
      setFoot(msg);
      showToast(msg);
    } else if (r && r.message) {
      setFoot(r.message);
    }
    void poll();
    return r;
  } catch (e) {
    const msg = `Request failed (${url}): ${e.message || e}`;
    setFoot(msg);
    showToast(msg);
    return { success: false, error: msg, message: msg };
  }
}
async function withBusy(btnId, fn) {
  const btn = document.getElementById(btnId);
  if (busyIds.has(btnId)) return null;
  busyIds.add(btnId);
  if (btn) { btn.disabled = true; btn.classList?.add('busy'); }
  try {
    return await fn();
  } finally {
    busyIds.delete(btnId);
    if (btn) btn.classList?.remove('busy');
    syncButtonStates();
  }
}

function setBtnDisabled(id, dis) {
  const el = document.getElementById(id);
  if (el) el.disabled = !!dis || busyIds.has(id);
}
function syncMissionButtons(msState) {
  const active = msState === 'running' || msState === 'paused' || msState === 'recharging';
  const stopping = msState === 'stopping';
  const inMap = st.stack_mode === 'mapping' || st.stack_mode === 'remap';
  const unmapped = !!(meta && meta.has_real_map === false);
  const docking = !!st.docking_active;
  const pauseBtn = document.getElementById('btn_pause_resume');
  if (pauseBtn) pauseBtn.innerText = msState === 'paused' ? 'Resume' : 'Pause';
  setBtnDisabled('btn_pause_resume', !(msState === 'running' || msState === 'paused'));
  setBtnDisabled('btn_stop_clean', !active && !docking && st.nav_state !== 'navigating' && !(st.status && st.status.engaged));
  setBtnDisabled('btn_clean_sel', active || stopping || inMap || unmapped || selectedRooms.size === 0);
  setBtnDisabled('btn_clean_all', active || stopping || inMap || unmapped || (zones.cleaning_zones || []).length === 0);
  setBtnDisabled('btn_preview', unmapped || inMap);
  setBtnDisabled('btn_sim', unmapped || inMap);
  setBtnDisabled('btn_quiet_remap', unmapped || active || inMap);
  setBtnDisabled('btn_dock', inMap || docking || (!!(st.status && st.status.engaged && st.status.ext_pwr)));
  setBtnDisabled('rooms_select_all', (zones.cleaning_zones || []).length === 0);
}
function syncButtonStates() {
  const s = st.status || {}, m = st.mission || {};
  const inMap = st.stack_mode === 'mapping' || st.stack_mode === 'remap';
  const engaged = !!s.engaged;
  syncMissionButtons(m.state || 'idle');
  setBtnDisabled('btn_save_map', !inMap);
  setBtnDisabled('btn_stop_map', !inMap);
  setBtnDisabled('btn_undock', !engaged || !s.ext_pwr);
  setBtnDisabled('btn_disengage', !engaged);
  setBtnDisabled('btn_engage', engaged);
  ['btn_cal_rw', 'btn_cal_fw', 'btn_cal_bw', 'btn_cal_sp'].forEach(id => {
    setBtnDisabled(id, activeCalibFlag || engaged);
  });
  setBtnDisabled('btn_calib_reset', activeCalibFlag);
  setBtnDisabled('btn_calib_apply', activeCalibFlag || !hasCalibDraft);
  syncDrawButtons();
  const cBtn = document.getElementById('btn_calib_cancel');
  if (cBtn) { cBtn.hidden = !activeCalibFlag; cBtn.disabled = !activeCalibFlag; }
}
function syncDrawButtons() {
  const minPts = mode === 'draw_divider' ? 2 : 3;
  setBtnDisabled('draw_save_btn', polyPts.length < minPts);
  setBtnDisabled('draw_undo_btn', polyPts.length === 0);
}

function resolveFallbackDialog(msg, opts) {
  if (opts.mode === 'prompt') return Promise.resolve(prompt(msg, opts.value || ''));
  if (opts.mode === 'confirm') return Promise.resolve(confirm(msg));
  alert(msg);
  return Promise.resolve(true);
}
function runModalDialog(dlg, title, msg, opts) {
  return new Promise((resolve) => {
    const inp = document.getElementById('ui_dlg_input');
    const cancelBtn = document.getElementById('ui_dlg_cancel');
    const okBtn = document.getElementById('ui_dlg_ok');
    const form = document.getElementById('ui_dlg_form');
    document.getElementById('ui_dlg_title').innerText = title;
    document.getElementById('ui_dlg_msg').innerText = msg;
    inp.hidden = opts.mode !== 'prompt';
    inp.value = opts.value || '';
    cancelBtn.hidden = opts.mode === 'alert';
    const done = (val) => {
      okBtn.onclick = null; cancelBtn.onclick = null; dlg.oncancel = null;
      if (form) form.onsubmit = null;
      dlg.close();
      activeDialogPromise = null;
      resolve(val);
    };
    const submitFn = (ev) => { ev?.preventDefault?.(); done(opts.mode === 'prompt' ? inp.value : true); };
    okBtn.onclick = submitFn;
    if (form) form.onsubmit = submitFn;
    cancelBtn.onclick = () => done(opts.mode === 'prompt' ? null : false);
    dlg.oncancel = (ev) => { ev.preventDefault(); done(opts.mode === 'prompt' ? null : false); };
    dlg.showModal();
    if (!inp.hidden && inp.focus) inp.focus();
  });
}
function showUiDialog(title, msg, opts = {}) {
  const dlg = document.getElementById('ui_dialog');
  if (!dlg || typeof dlg.showModal !== 'function') return resolveFallbackDialog(msg, opts);
  if (activeDialogPromise || dlg.open) return Promise.resolve(opts.mode === 'prompt' ? null : false);
  activeDialogPromise = runModalDialog(dlg, title, msg, opts);
  return activeDialogPromise;
}
function uiAlert(msg) { return showUiDialog('Notice', msg, { mode: 'alert' }); }
function uiConfirm(msg) { return showUiDialog('Please Confirm', msg, { mode: 'confirm' }); }
function uiPrompt(msg, val) { return showUiDialog('Rename', msg, { mode: 'prompt', value: val }); }

async function loadMeta() {
  meta = await apiRequest('api/meta', null, 'GET');
  S = computeScale(meta);
  syncCanvasDimensions();
  setTimeout(recomputeZoomLayout, 50);
  renderOnboarding();
}
function scheduleNextPoll() {
  if (pollTimer) clearTimeout(pollTimer);
  if (document.hidden) return;
  const active = !!(st.status?.engaged || st.stack_mode === 'mapping' || st.stack_mode === 'remap' || st.mission?.state === 'running');
  pollTimer = setTimeout(poll, active ? 750 : 2500);
}
function closeMenus(exceptId = '') {
  ['menu_mapping', 'menu_robot'].forEach((id) => {
    if (id === exceptId) return;
    const el = document.getElementById(id);
    if (el) el.open = false;
  });
}
async function loadFloors() {
  const sel = document.getElementById('floor_select');
  if (!sel) return;
  try {
    const res = await apiRequest('api/floors', null, 'GET');
    const floors = Array.isArray(res.floors) ? res.floors : [];
    const activeId = res.active_floor || res.active_floor_id;
    const opts = floors.map((fl) => {
      const opt = document.createElement('option');
      opt.value = fl.id;
      opt.textContent = fl.name || fl.id;
      opt.selected = fl.id === activeId;
      return opt;
    });
    appendChildren(sel, opts);
  } catch { /* floor API optional in legacy test stubs */ }
}
function resetFloorUiState() {
  accumulatedPath = [];
  lastRunId = -1; lastPathRev = -1;
  preview = null; simPath = null; selectedRooms.clear();
  highlightedItem = null;
  animPose = null; animFrom = null; targetPose = null;
  lastCleanedVer = -1; cleanedImg = new Image();
  clearPreviewStats();
}
async function switchFloor(floorId) {
  if (!floorId) return;
  closeMenus();
  const res = await callApi(`api/floors/${encodeURIComponent(floorId)}/activate`, {});
  if (!res || res.success === false) {
    await loadFloors();
    return;
  }
  resetFloorUiState();
  await loadMeta();
  await refreshZones();
  refreshMapImg(buildMapUrl('t=' + Date.now()));
}
async function createFloor() {
  closeMenus();
  const name = await showUiDialog('Add Floor', 'Name for the new floor:', { mode: 'prompt', value: 'Upstairs' });
  if (!name || !name.trim()) return;
  const res = await callApi('api/floors', { name: name.trim() });
  if (res && res.success !== false) await loadFloors();
}
async function renameFloor() {
  const sel = document.getElementById('floor_select');
  const fid = sel?.value;
  if (!fid) return;
  closeMenus();
  const curName = sel.options?.[sel.selectedIndex]?.textContent || fid;
  const name = await showUiDialog('Rename Floor', 'New floor name:', { mode: 'prompt', value: curName });
  if (!name || !name.trim()) return;
  const res = await callApi(`api/floors/${encodeURIComponent(fid)}`, { name: name.trim() }, 'PATCH');
  if (res && res.success !== false) await loadFloors();
}
async function deleteFloor() {
  const sel = document.getElementById('floor_select');
  const fid = sel?.value;
  if (!fid) return;
  closeMenus();
  const ok = await showUiDialog('Delete Floor', `Delete floor "${sel.options?.[sel.selectedIndex]?.textContent || fid}" and its map/zones?`, { mode: 'confirm' });
  if (!ok) return;
  const res = await callApi(`api/floors/${encodeURIComponent(fid)}`, null, 'DELETE');
  if (res && res.success !== false) await loadFloors();
}
async function init() {
  loadLayerPrefs();
  loadUiPrefs();
  bindUiEvents();
  refreshMapImg(buildMapUrl());
  try {
    await loadMeta();
    await refreshZones();
    await loadFloors();
  } catch (e) {
    const msg = `Startup failed: ${e.message || e}. Retrying...`;
    setFoot(msg);
    setApiBanner(msg);
  }
  await poll();
}
function pruneSelectedRooms(validIds) {
  for (const id of Array.from(selectedRooms)) {
    if (!validIds.has(id)) selectedRooms.delete(id);
  }
}
function highlightCollection(kind) {
  if (kind === 'divider') return zones.room_dividers || [];
  if (kind === 'keepout') return zones.keepout_zones || [];
  if (kind === 'brush_off') return zones.brush_off_zones || [];
  return [];
}
function isHighlighted(kind, id) {
  return !!(highlightedItem && highlightedItem.kind === kind && highlightedItem.id === id);
}
function toggleHighlight(kind, id) {
  highlightedItem = isHighlighted(kind, id) ? null : { kind, id };
  renderLists();
  draw();
}
function pruneHighlight() {
  if (!highlightedItem) return;
  if (!highlightCollection(highlightedItem.kind).some(item => item.id === highlightedItem.id)) highlightedItem = null;
}
async function refreshZones() {
  zones = await apiRequest('api/zones', null, 'GET');
  pruneSelectedRooms(new Set((zones.cleaning_zones || []).map(z => z.id)));
  pruneHighlight();
  renderLists();
  renderOnboarding();
  syncButtonStates();
  draw();
}

function shouldAdoptServerPreview(m) {
  const segs = st.preview && st.preview.segments;
  if (!segs || !segs.length) return false;
  return m.state === 'running' || (!manualPreview && !preview);
}
function syncCleanedFromState(m) {
  const cver = Number(m.cleaned_version || 0);
  if (cver === lastCleanedVer) return;
  lastCleanedVer = cver;
  if (cver > 0) { refreshCleanedImg('api/cleaned.png?v=' + cver + '_' + Date.now()); return; }
  cleanedLoadSeq++;
  cleanedImg = new Image();
}
function mergeMissionPath(m) {
  if (!m || !Array.isArray(m.actual_path)) return false;
  const rid = Number(m.run_id ?? -1);
  const prev = Number(m.path_rev ?? -1);
  const resetDue = (lastRunId >= 0 && rid !== lastRunId) || (lastPathRev >= 0 && prev !== lastPathRev);
  lastRunId = rid; lastPathRev = prev;
  if (typeof m.actual_path_offset === 'number') {
    if (resetDue && m.actual_path_offset > 0) {
      accumulatedPath = [];
      return true;
    }
    if (m.actual_path_offset === 0) accumulatedPath = m.actual_path.slice();
    else if (m.actual_path_offset === accumulatedPath.length) accumulatedPath.push(...m.actual_path);
    else accumulatedPath = m.actual_path.slice();
    m.actual_path = accumulatedPath;
    return false;
  }
  accumulatedPath = m.actual_path.slice();
  return false;
}
function metaChanged(m) {
  if (!m || !m.width || !m.height) return false;
  if (!meta || m.width !== meta.width || m.height !== meta.height) return true;
  return m.origin[0] !== meta.origin[0] || m.origin[1] !== meta.origin[1];
}
function applyPolledMeta(m) {
  if (!metaChanged(m)) return;
  meta = m;
  S = computeScale(meta);
  syncCanvasDimensions();
  recomputeZoomLayout();
}
async function refreshMappingMap(now) {
  lastMapRefresh = now;
  applyPolledMeta(await apiRequest('api/meta', null, 'GET'));
  refreshMapImg(buildMapUrl('t=' + now));
}
function exitedMappingStack() {
  return (lastStackMode === 'mapping' || lastStackMode === 'remap') && st.stack_mode !== lastStackMode;
}
function isMappingStackMode(sm) {
  return sm === 'mapping' || sm === 'remap';
}
async function syncMapFromPoll(envVer, now) {
  if (isMappingStackMode(st.stack_mode) && (now - lastMapRefresh) > 2000) {
    await refreshMappingMap(now);
  } else if (exitedMappingStack()) {
    await loadMeta();
    await refreshZones();
    refreshMapImg(buildMapUrl('t=' + now));
  } else if (envVer !== lastLiveEnvVer && lastLiveEnvVer >= 0) {
    refreshMapImg(buildMapUrl('e=' + envVer + '_' + now));
  }
}
function handlePollError(e) {
  const msg = `Status poll error: ${e.message || e}`;
  setFoot(msg);
  setApiBanner(msg);
}
async function fetchAndApplyState() {
  const qs = accumulatedPath.length > 0 ? `?since_path_idx=${accumulatedPath.length}` : '';
  st = await apiRequest('api/state' + qs, null, 'GET');
  let m = st.mission || {}, s = st.status || {};
  if (mergeMissionPath(m)) {
    st = await apiRequest('api/state?since_path_idx=0', null, 'GET');
    m = st.mission || {}; s = st.status || {};
    mergeMissionPath(m);
  }
  const zver = Number(st.zones_version ?? -1);
  if (zver >= 0 && lastZonesVer >= 0 && zver !== lastZonesVer) await refreshZones();
  if (zver >= 0) lastZonesVer = zver;
  const afl = String(st.active_floor || '');
  if (afl && lastActiveFloor && afl !== lastActiveFloor) {
    resetFloorUiState();
    await loadFloors(); await loadMeta(); await refreshZones();
    refreshMapImg(buildMapUrl('t=' + Date.now()));
  }
  if (afl) lastActiveFloor = afl;
  if (m.state === 'running') manualPreview = false;
  if (shouldAdoptServerPreview(m)) preview = st.preview;
  syncCleanedFromState(m);
  const envVer = Number(s.live_env_version || 0);
  await syncMapFromPoll(envVer, Date.now());
  lastLiveEnvVer = envVer;
  lastStackMode = st.stack_mode || 'standby';
  updateTargetPose(s.amcl || s.odom || [0, 0, 0]);
  renderStatus();
  renderOnboarding();
  syncButtonStates();
  draw();
}
async function poll() {
  if (pollInFlight) return;
  pollInFlight = true;
  try {
    await fetchAndApplyState();
  } catch (e) {
    handlePollError(e);
  } finally {
    pollInFlight = false;
    scheduleNextPoll();
  }
}

async function startMapping(modeName) {
  closeMenus();
  const label = modeName === 'quiet_remap' ? 'Quiet Auto-Map' : 'Map Home';
  if (!(await uiConfirm(`Start ${label}? The robot will undock and drive to map your floor.`))) return;
  await callApi('api/mapping/start', { mode: modeName });
}
async function stopMapping() {
  closeMenus();
  if (!(await uiConfirm('Stop the active mapping run? Unsaved progress may be lost.'))) return;
  await callApi('api/mapping/stop', {});
}
async function saveMap() {
  closeMenus();
  await withBusy('btn_save_map', async () => {
    const r = await callApi('api/mapping/save', {});
    await loadMeta();
    refreshMapImg(buildMapUrl('t=' + Date.now()));
    if (r.dock_calibration) {
      setFoot(`${r.message} | Dock cal: wall=${r.dock_calibration.dock_wall_target_m}m rear=${r.dock_calibration.dock_rear_angle_deg}deg`);
    }
  });
}
async function pauseOrResumeClean() {
  const isPaused = st.mission?.state === 'paused';
  await callApi(isPaused ? 'api/resume' : 'api/pause', {});
}
async function stopClean() {
  setFoot('Stopping cleaning mission...');
  await callApi('api/stop', {});
}
async function returnToDock() {
  setFoot('Returning to dock...');
  await callApi('api/dock', {});
}

function clearModeButtons() {
  Object.values(MODE_BTN_IDS).forEach(id => {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('active');
    el.setAttribute?.('aria-pressed', 'false');
  });
}
function modeHintText(m) {
  if (m === 'nav') return 'Click anywhere on the floor to send the robot to that spot';
  if (m === 'draw_divider') return 'Click 2+ points wall-to-wall to split a room (Save Divider / Enter)';
  if (m === 'draw_bo') return 'Click brush-off corners (vacuum & nav stay ON, 3+ points; drag vertices to adjust)';
  return 'Click corners on map (3+ points; drag vertices to adjust)';
}
function updateDrawbarUI(m) {
  const isDraw = m === 'draw_ko' || m === 'draw_bo' || m === 'draw_divider';
  const isDiv = m === 'draw_divider';
  const hint = modeHintText(m);
  document.getElementById('drawbar').classList.toggle('show', isDraw);
  document.getElementById('draw_hint').innerText = hint;
  document.getElementById('draw_name').style.display = isDiv ? 'none' : '';
  const saveBtn = document.getElementById('draw_save_btn');
  saveBtn.style.display = '';
  saveBtn.innerText = isDiv ? 'Save Divider' : 'Save Zone';
  if (!isDiv) document.getElementById('draw_name').value = m === 'draw_bo' ? 'Brush-Off' : 'Keep-Out';
  syncDrawButtons();
  if (isDraw || m === 'nav') setFoot(hint);
}
function setMode(m) {
  mode = m; polyPts = []; hoverWorld = null; dragVertexIdx = -1;
  clearModeButtons();
  const btn = document.getElementById(MODE_BTN_IDS[m]);
  if (btn) {
    btn.classList.add('active');
    btn.setAttribute?.('aria-pressed', 'true');
  }
  updateDrawbarUI(m);
  draw();
}

function worldToCanvas(wx, wy) {
  const col = (wx - meta.origin[0]) / meta.resolution;
  const rowFromTop = meta.height - 1 - ((wy - meta.origin[1]) / meta.resolution);
  return [col * S, rowFromTop * S];
}
function canvasToWorld(px, py) {
  const col = px / S, rowFromTop = py / S;
  return [meta.origin[0] + col * meta.resolution, meta.origin[1] + (meta.height - 1 - rowFromTop) * meta.resolution];
}
function tracePathPts(pts, mapFn, closed) {
  ctx.beginPath();
  pts.forEach((p, i) => {
    const [x, y] = mapFn(p);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  if (closed) ctx.closePath();
}

function drawUprightText(x, y, fn) {
  ctx.save();
  ctx.translate(x, y);
  if (viewRotated) ctx.rotate(-Math.PI / 2);
  fn();
  ctx.restore();
}
function drawDockMarker(dock) {
  const wx = Number(dock.wall_x != null ? dock.wall_x : dock.x);
  const wy = Number(dock.wall_y != null ? dock.wall_y : dock.y);
  if (!Number.isFinite(wx) || !Number.isFinite(wy)) return;
  const yaw = Number(dock.yaw || 0), hw = Number(dock.width_m || 0.25) / 2.0, dep = Number(dock.depth_m || 0.065);
  const cth = Math.cos(yaw), sth = Math.sin(yaw);
  const pt = (lx, ly) => worldToCanvas(wx + lx * cth - ly * sth, wy + lx * sth + ly * cth);
  ctx.save();
  tracePathPts([pt(0, -hw), pt(dep, -hw), pt(dep, hw), pt(0, hw)], p => p, true);
  ctx.fillStyle = '#10b981'; ctx.fill();
  ctx.strokeStyle = '#fde047'; ctx.lineWidth = 2; ctx.stroke();
  const [lx, ly] = pt(dep + 0.04, hw + 0.14);
  drawUprightText(lx, ly, () => {
    ctx.fillStyle = '#fde047'; ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 2.5;
    ctx.font = `bold ${Math.max(10, Math.round(S * 4.5))}px sans-serif`;
    ctx.textBaseline = 'middle';
    ctx.strokeText('DOCK', 0, 0); ctx.fillText('DOCK', 0, 0);
  });
  ctx.restore();
}

function isFinitePair(p) {
  return Array.isArray(p) && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]);
}
function isValidOutline(item) {
  const pts = item && item.corners;
  return Array.isArray(pts) && pts.length >= 3 && pts.every(isFinitePair);
}
function drawOutlineFill(item) {
  tracePathPts(item.corners, p => worldToCanvas(p[0], p[1]), true);
  ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
  ctx.fill();
}
function drawOutlineInferred(item) {
  if (!isFinitePair(item.inferred_corner)) return;
  const [ix, iy] = worldToCanvas(item.inferred_corner[0], item.inferred_corner[1]);
  ctx.beginPath(); ctx.arc(ix, iy, 3.5, 0, Math.PI * 2); ctx.stroke();
}
function drawOutlineStroke(item) {
  tracePathPts(item.corners, p => worldToCanvas(p[0], p[1]), true);
  ctx.strokeStyle = 'rgba(2, 132, 199, 0.78)';
  ctx.stroke();
  drawOutlineInferred(item);
}
function drawFurnitureOutlines(outlines) {
  if (!Array.isArray(outlines) || !outlines.length) return;
  const valid = outlines.filter(isValidOutline);
  if (!valid.length) return;
  ctx.save();
  valid.forEach(drawOutlineFill);
  ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
  valid.forEach(drawOutlineStroke);
  ctx.restore();
}

function rayCrossesEdge(x, y, a, b) {
  const xi = a[0], yi = a[1], xj = b[0], yj = b[1];
  return ((yi > y) !== (yj > y)) && (x < (xj - xi) * (y - yi) / ((yj - yi) || 1e-9) + xi);
}
function pointInPoly(x, y, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    if (rayCrossesEdge(x, y, poly[i], poly[j])) inside = !inside;
  }
  return inside;
}
function displayPxToMapPx(dx, dy) {
  return viewRotated ? [dy, cv.width - dx] : [dx, dy];
}
function eventWorldXY(ev) {
  const r = cv.getBoundingClientRect();
  const [mx, my] = displayPxToMapPx((ev.clientX - r.left) * (cv.width / r.width), (ev.clientY - r.top) * (cv.height / r.height));
  return canvasToWorld(mx, my);
}
function cssToMapRatio() {
  const r = cv.getBoundingClientRect ? cv.getBoundingClientRect() : null;
  const denom = viewRotated ? r?.height : r?.width;
  const mapW = viewRotated ? cv.height : cv.width;
  return (denom > 0 && mapW > 0) ? (mapW / denom) : 1;
}
function findDraftVertexAt(wx, wy, maxCssPx = 12) {
  if ((mode !== 'draw_ko' && mode !== 'draw_bo') || !polyPts.length) return -1;
  const maxPx = maxCssPx * cssToMapRatio();
  const [cx, cy] = worldToCanvas(wx, wy);
  for (let i = 0; i < polyPts.length; i++) {
    const [vx, vy] = worldToCanvas(polyPts[i][0], polyPts[i][1]);
    if (Math.hypot(vx - cx, vy - cy) <= maxPx) return i;
  }
  return -1;
}
function pointToSegDistPx(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const len2 = dx * dx + dy * dy;
  if (len2 <= 1e-9) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}
function findDividerAtWorld(wx, wy, maxCssPx = 10) {
  const maxPx = maxCssPx * cssToMapRatio();
  const [cx, cy] = worldToCanvas(wx, wy);
  let bestId = null, bestD = maxPx;
  for (const dv of (zones.room_dividers || [])) {
    const pts = dv.points || [];
    for (let i = 1; i < pts.length; i++) {
      const [ax, ay] = worldToCanvas(pts[i - 1][0], pts[i - 1][1]);
      const [bx, by] = worldToCanvas(pts[i][0], pts[i][1]);
      const d = pointToSegDistPx(cx, cy, ax, ay, bx, by);
      if (d <= bestD) { bestD = d; bestId = dv.id; }
    }
  }
  return bestId;
}
function canHoverDraft() {
  return (mode === 'draw_divider' || mode === 'draw_ko' || mode === 'draw_bo') && polyPts.length >= 1;
}

function handleDividerClick(wx, wy) {
  polyPts.push([Number(wx.toFixed(3)), Number(wy.toFixed(3))]);
  syncDrawButtons();
  draw();
}
function toggleRoomSelection(zid) {
  if (selectedRooms.has(zid)) selectedRooms.delete(zid);
  else selectedRooms.add(zid);
  renderLists(); syncButtonStates(); draw();
}
function findPolyZoneAt(items, wx, wy) {
  return (items || []).find(z => Array.isArray(z.polygon) && z.polygon.length >= 3 && pointInPoly(wx, wy, z.polygon));
}
function handleSelectRoomClick(wx, wy) {
  const hitDiv = findDividerAtWorld(wx, wy, 10);
  if (hitDiv) { toggleHighlight('divider', hitDiv); return; }
  const hitKo = findPolyZoneAt(zones.keepout_zones, wx, wy);
  if (hitKo) { toggleHighlight('keepout', hitKo.id); return; }
  const hitBo = findPolyZoneAt(zones.brush_off_zones, wx, wy);
  if (hitBo) { toggleHighlight('brush_off', hitBo.id); return; }
  const hitRoom = findPolyZoneAt(zones.cleaning_zones, wx, wy);
  if (hitRoom) { highlightedItem = null; toggleRoomSelection(hitRoom.id); return; }
  if (highlightedItem) { highlightedItem = null; renderLists(); draw(); }
}

function clearPreviewStats() {
  const ps = document.getElementById('preview_stats');
  if (ps) ps.innerText = '';
}
async function finishDivider() {
  if (polyPts.length < 2) { await uiAlert('Need at least 2 points to save a divider.'); return; }
  await withBusy('draw_save_btn', async () => {
    const r = await callApi('api/zones/dividers', { points: polyPts });
    if (!r || r.success === false) return;
    setMode('select');
    clearPreviewStats();
    await refreshZones();
  });
}
async function finishPoly() {
  if (mode === 'draw_divider') { await finishDivider(); return; }
  if (polyPts.length < 3) { await uiAlert('Need at least 3 points to save a zone.'); return; }
  await withBusy('draw_save_btn', async () => {
    const isBo = mode === 'draw_bo';
    const name = document.getElementById('draw_name').value.trim() || (isBo ? 'Brush-Off' : 'Keep-Out');
    const r = await callApi(isBo ? 'api/zones/brush_off' : 'api/zones/keepout', { name, enabled: true, polygon: polyPts });
    if (!r || r.success !== false) setMode('select');
    clearPreviewStats();
    await refreshZones();
  });
}
async function toggleKeepout(id) {
  await callApi(`api/zones/keepout/${encodeURIComponent(id)}/toggle`, {});
  clearPreviewStats();
  await refreshZones();
}
async function delKeepout(id) {
  if (!(await uiConfirm('Delete this Keep-Out zone?'))) return;
  await callApi(`api/zones/keepout/${encodeURIComponent(id)}`, null, 'DELETE');
  clearPreviewStats();
  await refreshZones();
}
async function toggleBrushOff(id) {
  await callApi(`api/zones/brush_off/${encodeURIComponent(id)}/toggle`, {});
  clearPreviewStats();
  await refreshZones();
}
async function delBrushOff(id) {
  if (!(await uiConfirm('Delete this Brush-Off zone?'))) return;
  await callApi(`api/zones/brush_off/${encodeURIComponent(id)}`, null, 'DELETE');
  clearPreviewStats();
  await refreshZones();
}
async function renameRoom(id, curName) {
  const nm = await uiPrompt('Room name:', curName || '');
  if (!nm || !nm.trim()) return;
  await callApi(`api/zones/rooms/${encodeURIComponent(id)}/rename`, { name: nm.trim() });
  await refreshZones();
}
async function delDivider(id) {
  if (!(await uiConfirm('Delete this room divider and re-partition rooms?'))) return;
  await callApi(`api/zones/dividers/${encodeURIComponent(id)}`, null, 'DELETE');
  clearPreviewStats();
  await refreshZones();
}
async function previewClean() {
  await withBusy('btn_preview', async () => {
    const res = await callApi('api/preview_coverage', { zone_ids: Array.from(selectedRooms) });
    if (!res || res.success === false) { setFoot(res?.message || 'Route preview failed.'); return; }
    if (!Array.isArray(res.segments) || !res.segments.length) {
      preview = null; manualPreview = false; simPath = null; clearPreviewStats();
      setFoot('No reachable cleaning path found for the selected rooms.');
      draw();
      return;
    }
    preview = res;
    manualPreview = true; simPath = null;
    clearPreviewStats();
    setFoot('Route preview updated on map.');
    draw();
  });
}
function formatSimSummary(sm) {
  const dur = Math.round(Number(sm.dur_s || 0));
  const mins = Math.floor(dur / 60), secs = dur % 60;
  return `Est. ${mins}m ${secs}s · ${sm.dist_m || 0} m · ${sm.collisions || 0} collisions · ${sm.sim_mean_cm || 0} cm avg error`;
}
async function simClean() {
  await withBusy('btn_sim', async () => {
    const res = await callApi('api/simulate_plan', { zone_ids: Array.from(selectedRooms) });
    if (!res || res.success === false) { setFoot(res?.message || 'Simulation failed.'); return; }
    if (!Array.isArray(res.sim_path) || !res.sim_path.length) {
      preview = null; simPath = null; clearPreviewStats();
      setFoot('No reachable cleaning path found to simulate.');
      draw();
      return;
    }
    if (res.preview) { preview = res.preview; manualPreview = true; }
    simPath = res.sim_path;
    document.getElementById('preview_stats').innerText = formatSimSummary(res.summary || {});
    setFoot('Simulation overlay rendered on map.');
    draw();
  });
}
async function startClean(all) {
  if (!all && selectedRooms.size === 0) {
    setFoot('Select at least one room before starting Clean Selected.');
    return;
  }
  await withBusy(all ? 'btn_clean_all' : 'btn_clean_sel', async () => {
    manualPreview = false;
    const quiet = !!document.getElementById('quiet_test_cb')?.checked;
    const res = await callApi('api/clean_zones', { zone_ids: all ? null : Array.from(selectedRooms), vacuum: !quiet, brush: !quiet, dock_after: true });
    if (res.stats) document.getElementById('preview_stats').innerText = `Cleaning ${res.stats.waypoint_count} waypoints`;
  });
}

function syncSelectAllBox() {
  const sa = document.getElementById('rooms_select_all');
  if (!sa) return;
  const total = (zones.cleaning_zones || []).length, sel = selectedRooms.size;
  sa.checked = total > 0 && sel === total;
  sa.indeterminate = sel > 0 && sel < total;
}
function toggleAllRooms(checked) {
  selectedRooms.clear();
  if (checked) (zones.cleaning_zones || []).forEach(z => selectedRooms.add(z.id));
  renderLists(); syncButtonStates(); draw();
}
function distinctRoomColor(z, idx, used) {
  const raw = (z && z.color ? String(z.color) : '').toLowerCase();
  if (raw && !used.has(raw)) { used.add(raw); return raw; }
  const pick = ROOM_PALETTE.find(c => !used.has(c)) || ROOM_PALETTE[idx % ROOM_PALETTE.length];
  used.add(pick);
  return pick;
}
function nearestRoomToPoint(pt) {
  const list = zones.cleaning_zones || [];
  const inside = list.find(z => Array.isArray(z.polygon) && z.polygon.length >= 3 && pointInPoly(pt[0], pt[1], z.polygon));
  if (inside) return inside;
  let best = null, bestD = Infinity;
  for (const z of list) {
    const c = roomLabelXY(z);
    const d = Math.hypot(c[0] - pt[0], c[1] - pt[1]);
    if (d < bestD) { bestD = d; best = z; }
  }
  return best;
}
function longestSegment(pts) {
  if (!Array.isArray(pts) || pts.length < 2) return [pts?.[0] || [0, 0], pts?.[0] || [0, 0]];
  let best = [pts[0], pts[1]], bestLen = -1;
  for (let i = 1; i < pts.length; i++) {
    const len = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    if (len > bestLen) { bestLen = len; best = [pts[i - 1], pts[i]]; }
  }
  return best;
}
function dividerLabel(dv, idx) {
  const [p0, p1] = longestSegment(dv.points || [[0, 0]]);
  const mx = 0.5 * (p0[0] + p1[0]), my = 0.5 * (p0[1] + p1[1]);
  const dx = p1[0] - p0[0], dy = p1[1] - p0[1], len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len, ny = dx / len;
  const a = nearestRoomToPoint([mx + nx * 0.6, my + ny * 0.6]);
  const b = nearestRoomToPoint([mx - nx * 0.6, my - ny * 0.6]);
  if (a && b && a.id !== b.id) {
    const pair = [a.name, b.name].sort((x, y) => String(x).localeCompare(String(y)));
    return `${pair[0]} \u2194 ${pair[1]}`;
  }
  return `Divider ${idx + 1}`;
}

function isButtonClickTarget(target) {
  if (!target) return false;
  if (String(target.tagName || '').toUpperCase() === 'BUTTON') return true;
  return typeof target.closest === 'function' && !!target.closest('button');
}
function bindSelectableRow(d, kind, id) {
  const hl = isHighlighted(kind, id);
  d.className = hl ? 'item selectable highlighted' : 'item selectable';
  d.setAttribute('tabindex', '0');
  d.setAttribute('aria-pressed', String(hl));
  d.onclick = (ev) => { if (!isButtonClickTarget(ev?.target)) toggleHighlight(kind, id); };
  d.onkeydown = (ev) => {
    if (isButtonClickTarget(ev?.target)) return;
    if (ev.key === 'Enter' || ev.key === ' ') {
      ev.preventDefault?.();
      toggleHighlight(kind, id);
    }
  };
}
function makeRoomRow(z, color) {
  const d = document.createElement('div'); d.className = selectedRooms.has(z.id) ? 'item selected' : 'item';
  const lbl = document.createElement('label');
  const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = selectedRooms.has(z.id);
  cb.onchange = () => toggleRoomSelection(z.id);
  const dot = document.createElement('span'); dot.className = 'dot'; dot.style.background = color;
  lbl.appendChild(cb); lbl.appendChild(dot);
  lbl.appendChild(document.createTextNode(z.area_m2 ? `${z.name} (${z.area_m2}m\u00b2)` : z.name));
  const btn = document.createElement('button'); btn.className = 'sm'; btn.textContent = 'Rename';
  btn.onclick = () => renameRoom(z.id, z.name);
  d.appendChild(lbl); d.appendChild(btn);
  return d;
}
function makeDividerRow(dv, idx) {
  const d = document.createElement('div');
  bindSelectableRow(d, 'divider', dv.id);
  const sp = document.createElement('span'); sp.style.flex = '1';
  sp.textContent = dividerLabel(dv, idx);
  const btn = document.createElement('button'); btn.className = 'danger sm'; btn.textContent = 'X';
  btn.setAttribute('aria-label', `Delete divider ${sp.textContent}`);
  btn.onclick = () => delDivider(dv.id);
  d.appendChild(sp); d.appendChild(btn);
  return d;
}
async function renameToggleZone(kind, item, fallbackName) {
  const nm = await uiPrompt(`${fallbackName} name:`, item.name || fallbackName);
  if (!nm || !nm.trim()) return;
  const url = kind === 'brush_off' ? 'api/zones/brush_off' : 'api/zones/keepout';
  await callApi(url, { id: item.id, name: nm.trim(), enabled: item.enabled !== false, polygon: item.polygon });
  await refreshZones();
}
function makeToggleZoneRow(item, fallbackName, kind, onToggle, onDel) {
  const d = document.createElement('div');
  bindSelectableRow(d, kind, item.id);
  const on = item.enabled !== false, label = item.name || fallbackName;
  const nm = document.createElement('span'); nm.style.flex = '1'; nm.textContent = label;
  const rbtn = document.createElement('button'); rbtn.className = 'sm'; rbtn.textContent = 'Rename';
  rbtn.setAttribute('aria-label', `Rename ${label}`);
  rbtn.onclick = () => renameToggleZone(kind, item, fallbackName);
  const tbtn = document.createElement('button'); tbtn.className = on ? 'ok sm' : 'sm'; tbtn.textContent = on ? 'ON' : 'OFF';
  tbtn.setAttribute('aria-label', `${on ? 'Disable' : 'Enable'} ${label}`);
  tbtn.onclick = () => onToggle(item.id);
  const dbtn = document.createElement('button'); dbtn.className = 'danger sm'; dbtn.textContent = 'X';
  dbtn.setAttribute('aria-label', `Delete ${label}`);
  dbtn.onclick = () => onDel(item.id);
  d.appendChild(nm); d.appendChild(rbtn); d.appendChild(tbtn); d.appendChild(dbtn);
  return d;
}
function renderToggleZoneList(listId, items, fallbackName, kind, onToggle, onDel) {
  const el = document.getElementById(listId);
  appendChildren(el, items.map(item => makeToggleZoneRow(item, fallbackName, kind, onToggle, onDel)));
}
function renderLists() {
  const boZones = zones.brush_off_zones || [];
  const usedCols = new Set();
  document.getElementById('rooms_cnt').innerText = (zones.cleaning_zones || []).length;
  document.getElementById('div_cnt').innerText = (zones.room_dividers || []).length;
  document.getElementById('ko_cnt').innerText = (zones.keepout_zones || []).length;
  document.getElementById('bo_cnt').innerText = boZones.length;
  const roomRows = (zones.cleaning_zones || []).map((z, idx) => makeRoomRow(z, distinctRoomColor(z, idx, usedCols)));
  appendChildren(document.getElementById('rooms_list'), roomRows);
  syncSelectAllBox();
  appendChildren(document.getElementById('div_list'), (zones.room_dividers || []).map((dv, idx) => makeDividerRow(dv, idx)));
  renderToggleZoneList('ko_list', zones.keepout_zones || [], 'Keep-Out', 'keepout', toggleKeepout, delKeepout);
  renderToggleZoneList('bo_list', boZones, 'Brush-Off', 'brush_off', toggleBrushOff, delBrushOff);
}

function renderOnboarding() {
  const card = document.getElementById('onboarding_card');
  if (!card) return;
  const unmapped = !!meta && (meta.has_real_map === false || (meta.has_real_map === undefined && meta.width <= 160 && meta.height <= 160 && (zones.cleaning_zones || []).length === 0));
  card.hidden = !unmapped;
}
function formatNavLabel(err) {
  if (err) return 'ERROR';
  return (st.nav_state === 'standby' || !st.nav_state) ? 'Standby' : st.nav_state;
}
function formatHeaderStatus(s, err) {
  if (err) return ['Fault', 'warn'];
  if (isMappingStackMode(st.stack_mode)) return ['Mapping', 'ok'];
  if (st.mission?.state === 'running') return ['Cleaning', 'ok'];
  if (st.mission?.state === 'paused') return ['Paused', 'warn'];
  if (st.docking_active) return ['Docking', 'ok'];
  if (st.nav_state === 'navigating') return ['Navigating', 'ok'];
  return s.engaged ? ['Ready', 'ok'] : ['Standby', ''];
}
function batteryStatusSuffix(s) {
  if (s.charging_active || (!s.engaged && st.last_known_charging === 1)) return ' (Charging)';
  if (s.ext_pwr || st.last_known_ext_pwr === 1) return ' (Docked)';
  return '';
}
function formatBatteryBadge(s) {
  const suffix = batteryStatusSuffix(s);
  if (!s.fuel_valid) {
    if (st.last_known_fuel_pct == null) return `Battery: --${suffix}`;
    const pfx = st.standby_fuel_live ? '' : 'Last ';
    return `Battery: ${pfx}${Math.round(st.last_known_fuel_pct)}%${suffix}`;
  }
  return `Battery: ${Math.round(s.fuel_pct || 0)}%${suffix}`;
}
function formatLdsBadge(s) {
  const src = s.lds_source && s.lds_source !== 'unknown' ? ' ' + s.lds_source : '';
  return `LDS: ${s.valid_rays || 0} (${s.lds_hz || 0}Hz${src})`;
}
function makeBadgeSpan(text, cls = '') {
  const sp = document.createElement('span');
  sp.className = cls ? `badge ${cls}` : 'badge';
  sp.textContent = text;
  return sp;
}
function renderBadges(s, err) {
  const host = document.getElementById('badges');
  if (host) {
    const [statusTxt, statusCls] = formatHeaderStatus(s, err);
    appendChildren(host, [makeBadgeSpan(statusTxt, statusCls), makeBadgeSpan(formatBatteryBadge(s))]);
  }
  const diagVer = document.getElementById('diag_ver');
  if (diagVer) diagVer.textContent = `v${st.version || '?'}`;
  const diagHost = document.getElementById('diag_badges');
  if (diagHost) {
    const diagNodes = [
      makeBadgeSpan(`Engaged: ${!!s.engaged}`, s.engaged ? 'ok' : ''),
      makeBadgeSpan(`Nav: ${formatNavLabel(err)}`, err ? 'warn' : ''),
    ];
    const rawPct = (s.fuel_valid && s.raw_fuel_pct) ? s.raw_fuel_pct : (!s.engaged ? st.last_known_raw_fuel_pct : null);
    if (rawPct) diagNodes.push(makeBadgeSpan(`Raw Fuel: ${Math.round(rawPct)}%`));
    diagNodes.push(makeBadgeSpan(`Vac/Brush: ${s.vac_rpm || 0}/${s.brush_rpm || 0} RPM`));
    diagNodes.push(makeBadgeSpan(formatLdsBadge(s)));
    appendChildren(diagHost, diagNodes);
  }
  const srEl = document.getElementById('sr_status');
  const navLbl = formatNavLabel(err);
  const srKey = `${!!s.engaged}|${navLbl}|${err?.code || ''}`;
  if (srEl && srKey !== lastSrKey) {
    lastSrKey = srKey;
    srEl.textContent = `Engaged: ${!!s.engaged}. Nav: ${navLbl}${err ? `. Fault: ${err.message || err.code}` : ''}.`;
  }
}
function formatMotionText(lm) {
  if (!lm) return '';
  return `Motion: ${lm.smoothness_grade} | dist=${lm.distance_m}m | stops=${lm.stop_count} (${lm.stops_per_min}/min) | stopped=${lm.stopped_pct}%`;
}
function formatErrDetails(err) {
  const q = err.clearances || {}, p = err.pose || [];
  return `[${err.code}] ${err.message} | pose=[${(p[0] || 0).toFixed(2)}, ${(p[1] || 0).toFixed(2)}] ` +
    `| clr(f/l/r/b)=${q.fwd ?? '-'}/${q.left ?? '-'}/${q.right ?? '-'}/${q.rear ?? '-'}m`;
}
function faultRecoveryHint(err, m) {
  const hay = `${err?.code || ''} ${err?.message || ''} ${m?.message || ''}`.toUpperCase();
  const hit = FAULT_HINTS.find(([key]) => hay.includes(key));
  return hit ? hit[1] : 'Inspect the robot, clear any obstruction, then press Clear Error.';
}
function renderErrorBanner(err, m) {
  const eb = document.getElementById('err_banner');
  const missionFault = !err && (m.state === 'fault' || m.state === 'error');
  if (!err && !missionFault) { eb.style.display = 'none'; return; }
  eb.style.display = 'flex';
  document.getElementById('err_txt').innerText = err ? formatErrDetails(err) : (m.message || 'Mission fault');
  const hintEl = document.getElementById('err_hint');
  if (hintEl) hintEl.innerText = faultRecoveryHint(err, m);
}
function renderKeepoutBadge(ks) {
  const kb = document.getElementById('ko_sync');
  const okTxt = st.nav_state === 'standby' ? 'Standby' : 'Nav2 Synced';
  kb.innerText = ks.ok ? okTxt : (ks.message || 'Pending');
  kb.className = 'badge badge-xs ' + (ks.ok ? 'ok' : 'warn');
}
function formatMissionText(m) {
  const stName = String(m.state || 'idle').trim();
  const msg = String(m.message || '').trim();
  if (!msg || msg.toLowerCase() === stName.toLowerCase()) return stName.charAt(0).toUpperCase() + stName.slice(1);
  return `${stName} - ${msg}`;
}
function renderStatus() {
  const s = st.status || {}, m = st.mission || {}, err = st.error_state || null;
  renderBadges(s, err);
  document.getElementById('mission_txt').innerText = formatMissionText(m);
  document.getElementById('motion_txt').innerText = formatMotionText(st.last_motion || null);
  renderErrorBanner(err, m);
  renderKeepoutBadge(st.keepout_sync || {});
}

function drawPoly(poly, fill, stroke, dash = [], lineWidth = 2) {
  if (!poly || poly.length < 2) return;
  ctx.save();
  tracePathPts(poly, p => worldToCanvas(p[0], p[1]), poly.length >= 3);
  if (fill) { ctx.fillStyle = fill; ctx.fill(); }
  ctx.setLineDash(dash); ctx.strokeStyle = stroke; ctx.lineWidth = lineWidth; ctx.stroke();
  ctx.restore();
}
function segPhaseRank(ph) {
  return (ph in SEG_PHASE_RANKS) ? SEG_PHASE_RANKS[ph] : -1;
}
function compareActiveSegDone(ph, wseq, actRank, phaseWpSeq) {
  const segRank = segPhaseRank(ph);
  if (segRank < 0 || segRank > actRank) return false;
  if (segRank < actRank) return true;
  return wseq >= 0 ? wseq < phaseWpSeq : phaseWpSeq > 0;
}
function isActiveZoneSegDone(ph, wseq, m) {
  const actRank = (m.active_phase in ACTIVE_PHASE_RANKS) ? ACTIVE_PHASE_RANKS[m.active_phase] : -1;
  if (actRank < 0) return false;
  if (actRank === 3) return true;
  return compareActiveSegDone(ph, wseq, actRank, Number(m.phase_wp_seq || 0));
}
function isSegCompleted(seg, m) {
  if (manualPreview || !m || !m.actual_path || !m.actual_path.length) return false;
  if (m.state === 'done') return true;
  const ph = seg[2] || '', zid = seg[3] || '', wseq = Number(seg[4] ?? -1);
  if (zid && Array.isArray(m.completed_zones) && m.completed_zones.includes(zid)) return true;
  return (zid && zid === m.active_zone_id) ? isActiveZoneSegDone(ph, wseq, m) : false;
}
function drawCrispImage(img) {
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, 0, 0, meta.width * S, meta.height * S);
  ctx.restore();
}
function drawBackgroundLayers(m) {
  if (mapImg.complete) drawCrispImage(mapImg);
  if (cleanedImg.complete && cleanedImg.naturalWidth > 0 && Number(m.cleaned_version || 0) > 0) drawCrispImage(cleanedImg);
}
function roomLabelXY(z) {
  if (z.label_xy && z.label_xy.length >= 2) return z.label_xy;
  const n = z.polygon.length;
  return [z.polygon.reduce((a, p) => a + p[0], 0) / n, z.polygon.reduce((a, p) => a + p[1], 0) / n];
}
function drawOneRoomZone(z, col) {
  const sel = selectedRooms.has(z.id);
  drawPoly(z.polygon, sel ? col + '55' : col + '22', sel ? '#ffffff' : col, sel ? [] : [4, 4]);
  const [lx, ly] = roomLabelXY(z);
  const [tx, ty] = worldToCanvas(lx, ly);
  drawUprightText(tx, ty, () => {
    ctx.font = 'bold 12px Inter,sans-serif'; ctx.textAlign = 'center';
    ctx.strokeStyle = 'rgba(7,13,24,0.85)'; ctx.lineWidth = 3; ctx.strokeText(z.name, 0, 0);
    ctx.fillStyle = '#e2e8f0'; ctx.fillText(z.name, 0, 0);
  });
}
function drawDotAtWorld(pt, r) {
  const [x, y] = worldToCanvas(pt[0], pt[1]);
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
}
function drawOneDivider(dv) {
  const pts = dv.points || [];
  if (pts.length < 2) return;
  const hl = isHighlighted('divider', dv.id);
  ctx.save();
  if (hl) {
    tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
    ctx.setLineDash([]); ctx.strokeStyle = 'rgba(250,204,21,0.45)'; ctx.lineWidth = 8; ctx.stroke();
    tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
    ctx.setLineDash([6, 4]); ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 3.5; ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = '#fde047';
    pts.forEach(pt => drawDotAtWorld(pt, 5.5));
  } else {
    tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
    ctx.setLineDash([6, 4]); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.5; ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = '#facc15';
    pts.forEach(pt => drawDotAtWorld(pt, 3.5));
  }
  ctx.restore();
}
function drawPolyLabel(poly, label, color) {
  if (!label || !Array.isArray(poly) || poly.length < 3) return;
  const cx = poly.reduce((a, p) => a + p[0], 0) / poly.length;
  const cy = poly.reduce((a, p) => a + p[1], 0) / poly.length;
  const [tx, ty] = worldToCanvas(cx, cy);
  drawUprightText(tx, ty, () => {
    ctx.font = 'bold 10px Inter,sans-serif'; ctx.textAlign = 'center';
    ctx.strokeStyle = 'rgba(7,13,24,0.85)'; ctx.lineWidth = 2.5; ctx.strokeText(label, 0, 0);
    ctx.fillStyle = color; ctx.fillText(label, 0, 0);
  });
}
function drawToggleZoneItem(z, kind) {
  const on = z.enabled !== false, isBo = kind === 'brush_off';
  const hl = isHighlighted(kind, z.id);
  const fillOn = isBo ? (hl ? 'rgba(245,158,11,0.52)' : 'rgba(245,158,11,0.30)') : (hl ? 'rgba(239,68,68,0.58)' : 'rgba(239,68,68,0.38)');
  const fillOff = hl ? 'rgba(148,163,184,0.30)' : 'rgba(148,163,184,0.12)';
  const stroke = hl ? '#ffffff' : (on ? (isBo ? '#f59e0b' : '#ef4444') : '#64748b');
  const dash = on ? (isBo ? [6, 4] : []) : [5, 5];
  const lblCol = hl ? '#ffffff' : (on ? (isBo ? '#fde68a' : '#fecaca') : '#94a3b8');
  drawPoly(z.polygon, on ? fillOn : fillOff, stroke, dash, hl ? 3.5 : 2);
  drawPolyLabel(z.polygon, z.name, lblCol);
}
function drawZoneOverlays() {
  const usedCols = new Set();
  (zones.cleaning_zones || []).forEach((z, idx) => drawOneRoomZone(z, distinctRoomColor(z, idx, usedCols)));
  (zones.room_dividers || []).forEach(drawOneDivider);
  (zones.keepout_zones || []).forEach(k => drawToggleZoneItem(k, 'keepout'));
  (zones.brush_off_zones || []).forEach(b => drawToggleZoneItem(b, 'brush_off'));
}
function segStrokeColor(ph) {
  return (ph.startsWith('transit') || ph.endsWith('_rev')) ? '#64748b' : '#06b6d4';
}
function isSegSupersededByNav(seg, m, hasActiveNav) {
  if (!hasActiveNav || seg[3] !== m.active_zone_id) return false;
  if (Number(seg[4] ?? -1) !== Number(m.phase_wp_seq || -2)) return false;
  const actRank = (m.active_phase in ACTIVE_PHASE_RANKS) ? ACTIVE_PHASE_RANKS[m.active_phase] : -2;
  return segPhaseRank(seg[2] || '') === actRank;
}
function drawOnePreviewSeg(seg, m, hasActiveNav) {
  if (isSegCompleted(seg, m) || isSegSupersededByNav(seg, m, hasActiveNav)) return;
  const [x1, y1] = worldToCanvas(seg[0][0], seg[0][1]), [x2, y2] = worldToCanvas(seg[1][0], seg[1][1]);
  const ph = seg[2] || '';
  ctx.setLineDash((ph.startsWith('transit') || ph.endsWith('_rev')) ? [3, 3] : []);
  ctx.strokeStyle = segStrokeColor(ph);
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
}
function drawStrokePath(pts, dash, lw, color) {
  if (!Array.isArray(pts) || pts.length < 2) return;
  ctx.save();
  ctx.setLineDash(dash); ctx.lineWidth = lw; ctx.strokeStyle = color;
  tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
  ctx.stroke();
  ctx.restore();
}
function drawActualSeg(a, b) {
  const [x1, y1] = worldToCanvas(a[0], a[1]), [x2, y2] = worldToCanvas(b[0], b[1]);
  const isClean = b[2] === 1 || a[2] === 1;
  ctx.setLineDash(isClean ? [] : [3, 3]);
  ctx.lineWidth = isClean ? 2.2 : 1.3;
  ctx.strokeStyle = isClean ? '#22c55e' : '#64748b';
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
}
function drawRouteLayers(s, m) {
  const hasActiveNav = st.nav_state === 'navigating' && Array.isArray(s.active_nav_path) && s.active_nav_path.length >= 2;
  if (preview && preview.segments) {
    ctx.save(); ctx.lineWidth = 1.6;
    preview.segments.forEach(seg => drawOnePreviewSeg(seg, m, hasActiveNav));
    ctx.restore();
  }
  if (hasActiveNav) drawStrokePath(s.active_nav_path, [5, 3], 2.0, '#a855f7');
  drawStrokePath(simPath, [4, 2], 1.8, '#a855f7');
  if (!m.actual_path || m.actual_path.length < 2) return;
  ctx.save();
  for (let i = 1; i < m.actual_path.length; i++) drawActualSeg(m.actual_path[i - 1], m.actual_path[i]);
  ctx.restore();
}
function drawDividerDraft() {
  ctx.save();
  if (polyPts.length >= 2) {
    tracePathPts(polyPts, p => worldToCanvas(p[0], p[1]), false);
    ctx.setLineDash([6, 4]); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.5; ctx.stroke();
  }
  if (hoverWorld) {
    const [lx, ly] = worldToCanvas(polyPts[polyPts.length - 1][0], polyPts[polyPts.length - 1][1]);
    const [hx, hy] = worldToCanvas(hoverWorld[0], hoverWorld[1]);
    ctx.setLineDash([5, 4]); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(hx, hy); ctx.stroke();
  }
  ctx.setLineDash([]); ctx.fillStyle = '#facc15';
  polyPts.forEach(pt => drawDotAtWorld(pt, 5));
  ctx.restore();
}
function drawPolyHover(strokeCol, dash) {
  if (!hoverWorld || (mode !== 'draw_ko' && mode !== 'draw_bo')) return;
  const [hx, hy] = worldToCanvas(hoverWorld[0], hoverWorld[1]);
  const [lx, ly] = worldToCanvas(polyPts[polyPts.length - 1][0], polyPts[polyPts.length - 1][1]);
  ctx.setLineDash(dash); ctx.strokeStyle = strokeCol; ctx.lineWidth = 1.8;
  ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(hx, hy); ctx.stroke();
  if (polyPts.length < 2) return;
  const [fx, fy] = worldToCanvas(polyPts[0][0], polyPts[0][1]);
  ctx.globalAlpha = 0.55;
  ctx.beginPath(); ctx.moveTo(hx, hy); ctx.lineTo(fx, fy); ctx.stroke();
}
function drawPolyDraft() {
  const isBo = mode === 'draw_bo';
  const strokeCol = isBo ? '#f59e0b' : '#38bdf8';
  const fillCol = isBo ? 'rgba(245,158,11,0.22)' : 'rgba(56,189,248,0.2)';
  const dash = isBo ? [4, 3] : [3, 3];
  drawPoly(polyPts, fillCol, strokeCol, dash);
  ctx.save(); ctx.fillStyle = strokeCol;
  polyPts.forEach(pt => drawDotAtWorld(pt, 5));
  drawPolyHover(strokeCol, dash);
  ctx.restore();
}
function drawActiveDrawing() {
  if (mode === 'draw_divider' && polyPts.length >= 1) drawDividerDraft();
  else if (polyPts.length) drawPolyDraft();
}
function drawLiveScan(s) {
  const scanAge = (s.scan_age_s !== undefined && s.scan_age_s !== null) ? Number(s.scan_age_s) : 0;
  if (scanAge > 3.0) return;
  ctx.save();
  ctx.globalAlpha = scanAge > 1.5 ? 0.4 : 1.0;
  ctx.fillStyle = '#38bdf8';
  (st.scan || []).forEach(pt => {
    const [sx, sy] = worldToCanvas(pt[0], pt[1]);
    ctx.fillRect(sx - 1.5, sy - 1.5, 3, 3);
  });
  ctx.restore();
}
function drawRobotHull(s) {
  const p = animPose || s.amcl || s.odom || [0, 0, 0], th = p[2] || 0;
  const cth = Math.cos(th), sth = Math.sin(th);
  const botPt = (pt) => worldToCanvas(p[0] + pt[0] * cth - pt[1] * sth, p[1] + pt[0] * sth + pt[1] * cth);
  const isRound = String(meta?.chassis_shape || '').toLowerCase() === 'round';
  ctx.save();
  if (isRound) {
    const rM = Number(meta?.chassis_radius_m || 0.168);
    const [cx, cy] = worldToCanvas(p[0], p[1]);
    const [ex, ey] = botPt([rM, 0]);
    ctx.beginPath(); ctx.arc(cx, cy, Math.max(4, Math.hypot(ex - cx, ey - cy)), 0, Math.PI * 2);
  } else {
    tracePathPts(BOT_HULL_PTS, botPt, true);
  }
  ctx.fillStyle = '#f43f5e'; ctx.fill();
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; ctx.stroke();
  if (!isRound) {
    tracePathPts(BOT_BRUSH_PTS, botPt, true);
    ctx.fillStyle = '#38bdf8'; ctx.fill();
  }
  const [rx, ry] = worldToCanvas(p[0], p[1]), [ax, ay] = botPt([0.24, 0.0]);
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(rx, ry, 2.2, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(ax, ay); ctx.stroke();
  ctx.restore();
}
function draw() {
  if (!meta) return;
  const s = st.status || {}, m = st.mission || {};
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (viewRotated) { ctx.save(); ctx.translate(cv.width, 0); ctx.rotate(Math.PI / 2); }
  drawBackgroundLayers(m);
  drawZoneOverlays();
  drawRouteLayers(s, m);
  drawActiveDrawing();
  drawLiveScan(s);
  const outEl = document.getElementById('layer_outlines_cb');
  const outlinesOn = outEl ? outEl.checked : showOutlines;
  if (outlinesOn && Array.isArray(meta.furniture_outlines)) {
    drawFurnitureOutlines(meta.furniture_outlines);
  }
  if (meta.dock) drawDockMarker(meta.dock);
  drawRobotHull(s);
  if (viewRotated) ctx.restore();
}

function beginPinch(ax, ay, bx, by) {
  const midX = (ax + bx) / 2, midY = (ay + by) / 2;
  pinchStartDist = Math.hypot(bx - ax, by - ay) || 1;
  pinchStartZoom = zoomFactor;
  pinchPrevMid = { x: midX, y: midY };
  pinchAnchor = captureZoomAnchor(midX, midY);
  dragVertexIdx = -1;
  panState = null;
  suppressClickUntil = Date.now() + 400;
}
function movePinch(ax, ay, bx, by) {
  const midX = (ax + bx) / 2, midY = (ay + by) / 2;
  zoomFactor = clampZoom(pinchStartZoom * (Math.hypot(bx - ax, by - ay) / pinchStartDist), true);
  applyZoomLayout();
  const wr = mapWrap.getBoundingClientRect ? mapWrap.getBoundingClientRect() : null;
  if (pinchAnchor && wr) restoreZoomAnchor({ ...pinchAnchor, viewX: midX - wr.left, viewY: midY - wr.top });
  pinchPrevMid = { x: midX, y: midY };
  suppressClickOnce = true;
  suppressClickUntil = Date.now() + 400;
}
function endPinch() {
  pinchStartDist = 0; pinchPrevMid = null; pinchAnchor = null; touchPinching = false;
}
function resetPointerState() {
  activePointers.clear();
  endPinch();
  dragVertexIdx = -1;
  panState = null;
  suppressClickOnce = false;
}
function handlePointerDown(ev) {
  if (!meta) return;
  if ((!ev.pointerType || ev.pointerType === 'mouse') && typeof ev.button === 'number' && ev.button !== 0) return;
  activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (activePointers.size === 2 && !touchPinching) {
    const [a, b] = Array.from(activePointers.values());
    beginPinch(a.x, a.y, b.x, b.y);
    return;
  }
  const [wx, wy] = eventWorldXY(ev);
  const hitTol = ev.pointerType === 'touch' ? 20 : 12;
  const vIdx = findDraftVertexAt(wx, wy, hitTol);
  if (vIdx >= 0) {
    dragVertexIdx = vIdx;
    suppressClickOnce = true;
    cv.setPointerCapture?.(ev.pointerId);
    return;
  }
  if (zoomFactor > 1.01 && (!ev.pointerType || ev.pointerType === 'mouse')) {
    panState = { x: ev.clientX, y: ev.clientY, sl: mapWrap.scrollLeft || 0, st: mapWrap.scrollTop || 0, moved: false };
    cv.setPointerCapture?.(ev.pointerId);
  }
}
function handlePointerMove(ev) {
  if (activePointers.has(ev.pointerId)) activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (activePointers.size === 2 && !touchPinching && pinchStartDist > 0) {
    const [a, b] = Array.from(activePointers.values());
    movePinch(a.x, a.y, b.x, b.y);
    return;
  }
  if (dragVertexIdx >= 0 && meta) {
    const [wx, wy] = eventWorldXY(ev);
    polyPts[dragVertexIdx] = [Number(wx.toFixed(3)), Number(wy.toFixed(3))];
    suppressClickOnce = true;
    draw();
    return;
  }
  if (panState) {
    const dx = ev.clientX - panState.x, dy = ev.clientY - panState.y;
    if (Math.hypot(dx, dy) > 6) {
      panState.moved = true;
      suppressClickOnce = true;
      mapWrap.scrollLeft = Math.max(0, panState.sl - dx);
      mapWrap.scrollTop = Math.max(0, panState.st - dy);
    }
  }
}
function handlePointerUp(ev) {
  activePointers.delete(ev.pointerId);
  if (activePointers.size < 2 && !touchPinching) endPinch();
  dragVertexIdx = -1;
  panState = null;
  if (suppressClickOnce && activePointers.size === 0) {
    suppressClickUntil = Date.now() + 400;
    suppressClickOnce = false;
  }
}

function openCalib() {
  closeMenus();
  const dlg = document.getElementById('calib_modal');
  if (dlg && typeof dlg.showModal === 'function') dlg.showModal();
  else if (dlg) dlg.style.display = 'block';
  void refreshCalib();
}
function closeCalib() {
  const dlg = document.getElementById('calib_modal');
  if (dlg && typeof dlg.close === 'function') dlg.close();
  else if (dlg) dlg.style.display = 'none';
  if (calibTimer) { clearTimeout(calibTimer); calibTimer = null; }
}
function toggleCpp() {
  const el = document.getElementById('calib_cpp');
  el.style.display = el.style.display === 'none' ? 'block' : 'none';
}
function formatCalibStatus(c) {
  if (c.error) return [`ERROR: ${c.error}`, 'var(--calib-err)'];
  return c.active ? [`${c.message} (${c.progress}/${c.total_steps})`, 'var(--calib-warn)'] : [c.message, 'var(--calib-ok)'];
}
function formatCalibUserSummary(k) {
  if (!k || k.wheel_base_m == null) return '';
  const shape = String(k.chassis_shape || 'd_shape').toLowerCase() === 'round' ? 'Round' : 'D-shape';
  return `${shape} · Wheelbase ${Number(k.wheel_base_m).toFixed(3)} m · Width ${(Number(k.d_half_w || 0) * 2).toFixed(3)} m`;
}
function updateCalibWallCopy(k) {
  const ws = String(k?.wall_sensor || meta?.wall_sensor || 'right').toLowerCase();
  const t = document.getElementById('cal_rw_title');
  const d = document.getElementById('cal_rw_desc');
  const b = document.getElementById('btn_cal_rw');
  if (ws === 'left') {
    if (t) t.innerText = '1. Left Side Flush';
    if (d) d.innerText = "Place the robot's left side flat against a wall.";
    if (b) b.innerText = 'Measure Left';
  } else if (ws === 'none') {
    if (t) t.innerText = '1. Side Wall (Optional)';
    if (d) d.innerText = 'No side IR wall sensor configured; skip if unused.';
    if (b) b.innerText = 'Measure Side';
  } else {
    if (t) t.innerText = '1. Right Side Flush';
    if (d) d.innerText = "Place the robot's right side flat against a wall.";
    if (b) b.innerText = 'Measure Right';
  }
}
function formatCalibSummary(k, c) {
  return (
    `ACTIVE/PREVIEW: wb=${k.wheel_base_m}m  front_x=${k.d_front_x}m  half_w=${k.d_half_w}m  rear_r=${k.d_rear_r}m\n` +
    `LASER: x_off=${k.laser_x_offset}m  y_off=${k.laser_y_offset}m  turret_front=${k.turret_to_front_m}m  turret_rear=${k.turret_to_rear_m}m  wall0=${k.wall_sensor_zero_mm}mm  cw=${k.lds_is_cw}\n` +
    `CMD: ${c.geom_cmd || ''}`
  );
}
function calibModalVisible() {
  const dlg = document.getElementById('calib_modal');
  if (!dlg) return false;
  return typeof dlg.open === 'boolean' ? dlg.open : dlg.style.display !== 'none';
}
function renderCalibData(c) {
  const d = c.draft || {}, stEl = document.getElementById('calib_status');
  hasCalibDraft = Object.keys(d).length > 0;
  activeCalibFlag = !!c.active;
  document.getElementById('cal_rw').innerText = d.right_wall ? `${d.right_wall.wall_sensor_zero_mm} mm` : '--';
  document.getElementById('cal_fw').innerText = d.front_wall ? `${d.front_wall.turret_to_front_mm} mm` : '--';
  document.getElementById('cal_bw').innerText = d.rear_wall ? `${d.rear_wall.turret_to_rear_mm} mm` : '--';
  document.getElementById('cal_sp').innerText = d.spin ? `RMS ${d.spin.rms_residual_mm} mm` : '--';
  const [txt, col] = formatCalibStatus(c);
  stEl.innerText = txt; stEl.style.color = col;
  const eff = c.preview || c.saved || {};
  const us = document.getElementById('calib_user_summary');
  if (us) us.innerText = formatCalibUserSummary(eff);
  updateCalibWallCopy(eff);
  document.getElementById('calib_summary').innerText = formatCalibSummary(eff, c);
  document.getElementById('calib_cpp').innerText = c.cpp_snippet || '';
  syncButtonStates();
  setBtnDisabled('btn_calib_apply', activeCalibFlag || !hasCalibDraft);
  if (calibTimer) { clearTimeout(calibTimer); calibTimer = null; }
  if (c.active && calibModalVisible()) calibTimer = setTimeout(refreshCalib, 800);
}
async function refreshCalib() {
  try {
    renderCalibData(await apiRequest('api/calibration', null, 'GET'));
  } catch (e) {
    const stEl = document.getElementById('calib_status');
    if (stEl) { stEl.innerText = `ERROR: ${e.message || e}`; stEl.style.color = 'var(--calib-err)'; }
  }
}
const CALIB_BTN_IDS = { right_wall: 'btn_cal_rw', front_wall: 'btn_cal_fw', rear_wall: 'btn_cal_bw', spin: 'btn_cal_sp' };
async function runCalibStep(step) {
  const btnId = CALIB_BTN_IDS[step] || `btn_cal_${step}`;
  await withBusy(btnId, async () => {
    try {
      await apiRequest('api/calibration/step', { step });
      await refreshCalib();
    } catch (e) {
      const stEl = document.getElementById('calib_status');
      if (stEl) { stEl.innerText = `ERROR: ${e.message || e}`; stEl.style.color = 'var(--calib-err)'; }
    }
  });
}
async function cancelCalib() {
  await withBusy('btn_calib_cancel', async () => {
    try {
      await apiRequest('api/calibration/cancel', {});
      const stEl = document.getElementById('calib_status');
      if (stEl) stEl.innerText = 'Cancelling calibration...';
      await refreshCalib();
    } catch (e) {
      const stEl = document.getElementById('calib_status');
      if (stEl) stEl.innerText = `ERROR: ${e.message || e}`;
    }
  });
}
async function applyCalib() {
  await withBusy('btn_calib_apply', async () => {
    try {
      await apiRequest('api/calibration/apply', {});
      const stEl = document.getElementById('calib_status');
      if (stEl) stEl.innerText = 'Calibration saved. It will apply on next Engage.';
      await refreshCalib();
    } catch (e) {
      const stEl = document.getElementById('calib_status');
      if (stEl) stEl.innerText = `ERROR: ${e.message || e}`;
    }
  });
}
async function resetCalib() {
  if (!(await uiConfirm('Reset calibration geometry back to factory defaults?'))) return;
  await withBusy('btn_calib_reset', async () => {
    try {
      await apiRequest('api/calibration/reset', {});
      await refreshCalib();
    } catch (e) {
      const stEl = document.getElementById('calib_status');
      if (stEl) stEl.innerText = `ERROR: ${e.message || e}`;
    }
  });
}

function bindClick(id, fn) {
  const el = document.getElementById(id);
  if (el) el.addEventListener('click', fn);
}
function bindUiEvents() {
  const clicks = [
    ['btn_api_retry', () => { setApiBanner(''); void poll(); }],
    ['btn_toast_close', hideToast],
    ['btn_clear_err', () => withBusy('btn_clear_err', () => callApi('api/error/clear'))],
    ['m_select', () => setMode('select')], ['m_nav', () => setMode('nav')],
    ['m_ko', () => setMode('draw_ko')], ['m_bo', () => setMode('draw_bo')],
    ['m_div', () => setMode('draw_divider')],
    ['btn_map_home', () => withBusy('btn_map_home', () => startMapping('stock_clean'))],
    ['btn_quiet_remap', () => withBusy('btn_quiet_remap', () => startMapping('quiet_remap'))],
    ['btn_save_map', saveMap], ['btn_stop_map', stopMapping],
    ['btn_engage', () => withBusy('btn_engage', () => { closeMenus(); return callApi('api/engage'); })],
    ['btn_undock', () => withBusy('btn_undock', () => { closeMenus(); return callApi('api/undock'); })],
    ['btn_disengage', () => withBusy('btn_disengage', () => { closeMenus(); return callApi('api/disengage'); })],
    ['btn_calib', openCalib],
    ['btn_floor_add', createFloor], ['btn_floor_rename', renameFloor], ['btn_floor_del', deleteFloor],
    ['btn_onboard_calib', openCalib], ['btn_onboard_map', () => withBusy('btn_onboard_map', () => startMapping('stock_clean'))],
    ['btn_rotate_view', toggleViewRotation],
    ['btn_zoom_out', () => setZoom(zoomFactor - 0.25)],
    ['btn_zoom_in', () => setZoom(zoomFactor + 0.25)],
    ['btn_zoom_reset', () => setZoom(1)],
    ['btn_pause_resume', pauseOrResumeClean], ['btn_stop_clean', stopClean],
    ['btn_dock', returnToDock],
    ['draw_save_btn', finishPoly], ['draw_undo_btn', () => { polyPts.pop(); syncDrawButtons(); draw(); }],
    ['draw_cancel_btn', () => setMode('select')],
    ['btn_preview', previewClean], ['btn_sim', simClean],
    ['btn_clean_sel', () => startClean(false)], ['btn_clean_all', () => startClean(true)],
    ['btn_calib_close', closeCalib], ['btn_calib_apply', applyCalib],
    ['btn_calib_cancel', cancelCalib], ['btn_calib_reset', resetCalib],
    ['btn_calib_cpp', toggleCpp],
    ['btn_cal_rw', () => runCalibStep('right_wall')],
    ['btn_cal_fw', () => runCalibStep('front_wall')],
    ['btn_cal_bw', () => runCalibStep('rear_wall')],
    ['btn_cal_sp', () => runCalibStep('spin')],
  ];
  clicks.forEach(([id, fn]) => bindClick(id, fn));
  MAP_LAYER_IDS.forEach(([_k, id]) => document.getElementById(id)?.addEventListener('change', toggleMapLayers));
  document.getElementById('layer_outlines_cb')?.addEventListener('change', (ev) => { showOutlines = !!ev?.target?.checked; saveLayerPrefs(); draw(); });
  document.getElementById('rooms_select_all')?.addEventListener('change', (ev) => toggleAllRooms(ev.target.checked));
  document.getElementById('floor_select')?.addEventListener('change', (ev) => switchFloor(ev.target.value));
  document.getElementById('theme_select')?.addEventListener('change', (ev) => { applyTheme(ev.target.value); saveUiPrefs(); });
  document.getElementById('calib_modal')?.addEventListener('close', () => { if (calibTimer) { clearTimeout(calibTimer); calibTimer = null; } });
  document.addEventListener?.('visibilitychange', () => { if (document.hidden) resetPointerState(); else void poll(); });
  window.addEventListener?.('blur', resetPointerState);
  ['menu_mapping', 'menu_robot'].forEach((id) => {
    const el = document.getElementById(id);
    el?.addEventListener('toggle', () => { if (el.open) closeMenus(id); });
  });
  document.addEventListener?.('click', (ev) => {
    const t = ev.target;
    ['menu_mapping', 'menu_robot'].forEach((id) => {
      const el = document.getElementById(id);
      if (el && el.open && typeof el.contains === 'function' && !el.contains(t)) el.open = false;
    });
  });
  document.addEventListener?.('keydown', handleKeydown);
}
function isInteractiveTarget(target) {
  const tag = String(target?.tagName || '').toUpperCase();
  return tag === 'BUTTON' || tag === 'SUMMARY' || tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'A';
}
function handleKeydown(ev) {
  if (calibModalVisible() || document.getElementById('ui_dialog')?.open) return;
  if (ev.key === 'Escape') {
    closeMenus();
    if (mode !== 'select' && mode !== 'nav') setMode('select');
    else if (mode === 'select' && highlightedItem) { highlightedItem = null; renderLists(); draw(); }
    return;
  }
  if (mode !== 'draw_ko' && mode !== 'draw_bo' && mode !== 'draw_divider') return;
  const minPts = mode === 'draw_divider' ? 2 : 3;
  if ((ev.ctrlKey || ev.metaKey) && String(ev.key).toLowerCase() === 'z' && polyPts.length > 0 && !isInteractiveTarget(ev.target)) {
    ev.preventDefault?.(); polyPts.pop(); syncDrawButtons(); draw();
  } else if (ev.key === 'Enter' && polyPts.length >= minPts && !isInteractiveTarget(ev.target)) {
    ev.preventDefault?.(); void finishPoly();
  }
}

mapWrap.addEventListener('wheel', (ev) => {
  ev.preventDefault();
  setZoom(zoomFactor + (ev.deltaY < 0 ? 0.25 : -0.25), ev.clientX, ev.clientY, false);
}, { passive: false });
cv.addEventListener('touchstart', (ev) => {
  if (!meta || !ev.touches) return;
  if (ev.touches.length === 2) {
    ev.preventDefault();
    touchPinching = true;
    beginPinch(ev.touches[0].clientX, ev.touches[0].clientY, ev.touches[1].clientX, ev.touches[1].clientY);
  } else if (ev.touches.length === 1) {
    const t = ev.touches[0];
    const [wx, wy] = eventWorldXY({ clientX: t.clientX, clientY: t.clientY });
    if (findDraftVertexAt(wx, wy, 20) >= 0) ev.preventDefault();
  }
}, { passive: false });
cv.addEventListener('touchmove', (ev) => {
  if (ev.touches && ev.touches.length === 2) {
    ev.preventDefault();
    if (!touchPinching) {
      touchPinching = true;
      beginPinch(ev.touches[0].clientX, ev.touches[0].clientY, ev.touches[1].clientX, ev.touches[1].clientY);
    } else if (pinchStartDist > 0) {
      movePinch(ev.touches[0].clientX, ev.touches[0].clientY, ev.touches[1].clientX, ev.touches[1].clientY);
    }
  } else if (dragVertexIdx >= 0) {
    ev.preventDefault();
  }
}, { passive: false });
const onTouchEnd = (ev) => {
  if (touchPinching && (!ev.touches || ev.touches.length < 2)) endPinch();
};
cv.addEventListener('touchend', onTouchEnd);
cv.addEventListener('touchcancel', onTouchEnd);
window.addEventListener('resize', () => {
  const nw = window.innerWidth || 0;
  const onlyHeightShift = zoomFactor > 1.01 && Math.abs(nw - lastWinW) < 2;
  lastWinW = nw;
  if (!onlyHeightShift) recomputeZoomLayout(true);
});
cv.addEventListener('pointerdown', handlePointerDown);
cv.addEventListener('pointermove', handlePointerMove);
window.addEventListener('pointerup', handlePointerUp);
window.addEventListener('pointercancel', handlePointerUp);
cv.addEventListener('mousemove', (ev) => {
  if (!meta || !canHoverDraft() || dragVertexIdx >= 0) return;
  hoverWorld = eventWorldXY(ev);
  draw();
});
cv.addEventListener('mouseleave', () => {
  if (!hoverWorld) return;
  hoverWorld = null; draw();
});
cv.addEventListener('click', async (ev) => {
  if (suppressClickOnce || Date.now() < suppressClickUntil) { suppressClickOnce = false; return; }
  if (!meta) return;
  const [wx, wy] = eventWorldXY(ev);
  if (mode === 'nav') void callApi('api/navigate', { x: wx, y: wy, yaw: 0.0, has_yaw: false });
  else if (mode === 'draw_ko' || mode === 'draw_bo') { polyPts.push([Number(wx.toFixed(3)), Number(wy.toFixed(3))]); syncDrawButtons(); draw(); }
  else if (mode === 'draw_divider') await handleDividerClick(wx, wy);
  else if (mode === 'select') handleSelectRoomClick(wx, wy);
});

void init();
