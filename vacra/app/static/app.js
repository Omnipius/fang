const cv = document.getElementById('cv'), ctx = cv.getContext('2d'), mapWrap = document.getElementById('map_wrap');
let meta = null, mapImg = new Image(), cleanedImg = new Image(), st = {};
let zones = { cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [] }, S = 3;
let mode = 'select', selectedRooms = new Set(), polyPts = [], hoverWorld = null, preview = null;
let lastMapRefresh = 0, lastStackMode = 'standby', zoomFactor = 1.0, baseDispW = 0, baseDispH = 0;
let lastCleanedVer = -1, lastLiveEnvVer = -1, manualPreview = false, pollInFlight = false;
let pollTimer = null, accumulatedPath = [], simPath = null, calibTimer = null;
let animPose = null, animFrom = null, targetPose = null, animStartTs = 0, animRafId = 0;
let mapLoadSeq = 0, mapLoadFailed = false, mapLoadInFlight = false, mapLoadStartedAt = 0, activeMapImgReq = null, activeCleanedImgReq = null, cleanedLoadSeq = 0, metaLoadSeq = 0, zonesLoadSeq = 0, floorsLoadSeq = 0, calibLoadSeq = 0, drawEpoch = 0, busyIds = new Set(), activeCalibFlag = false;
let dragVertexIdx = -1, editDividerId = null, selectedVertexIdx = -1, panState = null, pinchStartDist = 0, pinchStartZoom = 1, pinchAnchor = null, touchPinching = false, suppressClickOnce = false, suppressClickUntil = 0;
let lastRunId = -1, lastPathRev = -1, lastZonesVer = -1, lastActiveFloor = '', lastPreviewGen = -1, overlayZonesVer = -1;
let viewRotated = false, activeDialogPromise = null, toastTimer = null, lastSrKey = '';
let hasCalibDraft = false, highlightedItem = null, showOutlines = true, showLiveScan = true, lastPointerType = 'mouse';
let calibPreserveErr = false, calibActionsInFlight = 0, calibActionSeq = 0, calibLoading = false, dismissedPreviewRunId = null, calibModalEpoch = 0;
let calibCancelPending = false, calibPollErrShown = false, calibPreReopenInFlight = 0, pinchResidualTouch = false;
let dragPointerId = null, panPointerId = null;
let metaLoaded = false, zonesLoaded = false, floorsLoaded = false, floorsCrudRefreshDirty = false, lastPoseFixSeq = -1;
let startupLoadError = '', pollLoadError = '', calibWallSensor = 'right', floorSwitchInFlight = false;
let knownFloors = [], activeFloorId = '', pollEpoch = 0, floorReloadDirty = false;
let planOverlaySeq = 0, activeMissionStatsShown = false, cleanDispatchEpoch = 0, pollPending = false;
let activePlanReq = null, planBusyKind = '', planElapsedTimer = null, dialogColorDirty = false;
let poseDraft = null, robotEditId = '', robotsData = { active_robot: '', robots: [], models: [], tuning_schema: [] };
let calibManualDirty = false, calibModelDirty = false, tuningModelDefaults = {}, poseCommitSeq = 0;
let tuningModalEpoch = 0, tuningBusy = false, robotModalEpoch = 0, defaultFloorReqSeq = 0;
let autoCalActive = false, robotsLoadSeq = 0, tuningRobotId = '', tuningBusyEpoch = 0, tuningOpsInFlight = 0, tuningWriteSeq = 0, tuningCommitEpoch = 0, tuningGlobalResetEpoch = 0, tuningFetchSeq = 0, lastTuningCommit = null, tuningLoaded = false, robotActionsBusy = false, calibBlockedHintShown = false, deleteOpInFlight = false, robotModalWasD8 = false;
const tuningResetEpoch = {};
const ROBOT_BACKEND_OPTS = [{ id: 'esp32_bridge', label: 'Vac\'Ra Bridge (TCP:9100)' }, { id: 'ros2_cmd_vel', label: 'ROS 2 Transport (/cmd_vel)' }];
function robotBackendLabel(id) {
  const norm = defaultRobotBackend(id);
  return (ROBOT_BACKEND_OPTS.find((o) => o.id === norm) || ROBOT_BACKEND_OPTS[0]).label;
}
function isRos2BackendState() {
  return String(st?.robot_backend || '').trim().toLowerCase() === 'ros2_cmd_vel';
}
let robotsLoaded = false, defaultFloorInFlight = false, calibPreserveStatus = false, calibPreserveWasBlocked = false, robotsLoadErr = '', robotsRetryAfter = 0, robotsLoadPromise = null, activeRobotsLoadSeq = 0, robotsCommittedSeq = 0, lastTuningOpenFailEp = -1, calibReturnFocusEl = null;
let calibManualEditSeq = 0, calibModelEditSeq = 0, apiRetryInFlight = false;
const MANUAL_KIN_LABELS = {
  wheel_base_m: 'Wheelbase (m)', chassis_radius_m: 'Radius (m)', d_front_x: 'Front Extent (m)',
  d_half_w: 'Half Width (m)', d_rear_r: 'Rear Extent (m)', corner_r: 'Corner Radius (m)',
  laser_x_offset: 'LiDAR X Offset (m)', laser_y_offset: 'LiDAR Y Offset (m)',
  brush_width_m: 'Brush Width (m)', brush_offset_x_m: 'Brush X Offset (m)', wall_sensor_zero_mm: 'Wall Sensor Zero (mm)',
};
const MENU_IDS = ['menu_mapping', 'menu_robot', 'menu_settings'];
const MANUAL_KIN_KEYS = ['wheel_base_m', 'chassis_radius_m', 'd_front_x', 'd_half_w', 'd_rear_r', 'corner_r', 'laser_x_offset', 'laser_y_offset', 'brush_width_m', 'brush_offset_x_m', 'wall_sensor_zero_mm'];
const SET_POSE_HINT = 'Click & drag (or tap, then aim & tap) to place robot and set orientation. Esc cancels.';
let lastWinW = (typeof window !== 'undefined' && window.innerWidth) ? window.innerWidth : 0;
const activePointers = new Map(), zoneOpsInFlight = new Set();
const ANIM_DUR_MS = 220, LAYER_PREFS_KEY = 'neato_nav2_layers_v2', UI_PREFS_KEY = 'neato_nav2_ui_v1';
const DEFAULT_FOOT_HINT = 'Click the map to select zones, draw keep-out areas, set robot pose, or set a navigation goal.';
const MAP_LOAD_ERR_MSG = 'Map image failed to load; retrying on next refresh.';
const NAV_MODE_HINT = 'Click anywhere on the floor to send the robot there.';
const MAP_INFLIGHT_STALL_MS = 15000;
const ROOM_PALETTE = ['#38bdf8', '#a855f7', '#22c55e', '#f59e0b', '#ef4444', '#14b8a6', '#f472b6', '#eab308'];
const TOP_SERVER_LAYERS = new Set(['legs', 'live_obs']);
const MAP_LAYER_IDS = [
  ['legs', 'layer_legs_cb', true],
  ['live_obs', 'layer_live_obs_cb', true],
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
const MODE_BTN_IDS = { select: 'm_select', nav: 'm_nav', set_pose: 'm_pose', draw_ko: 'm_ko', draw_bo: 'm_bo', draw_divider: 'm_div' };
const BOT_HULL_PTS = [
  [0.162, 0.145], [0.162, -0.145], [0.145, -0.168], [0.0, -0.168],
  [-0.062, -0.150], [-0.115, -0.115], [-0.150, -0.062], [-0.162, 0.0],
  [-0.150, 0.062], [-0.115, 0.115], [-0.062, 0.150], [0.0, 0.168], [0.145, 0.168],
];
const BOT_BRUSH_PTS = [[0.085, 0.135], [0.135, 0.135], [0.135, -0.135], [0.085, -0.135]];
const FAULT_HINTS = [
  ['LOCALIZATION', 'Move the robot to a recognizable wall or dock and press Clear Error, then reconnect the bridge.'],
  ['UART', 'Wait a moment for serial recovery or power-cycle the vacuum if the fault repeats.'],
  ['CLIFF', 'Check for dark rugs or drop-offs; add a Keep-Out zone around problem ledges before resuming.'],
  ['WHEEL', 'Place the robot flat on the floor so both wheels touch, then clear the fault.'],
  ['BRUSH', 'Inspect the main brush for tangled hair or rug tassels before restarting.'],
  ['STUCK', 'Free the robot from obstacles, consider adding a Keep-Out zone, then clear the fault.'],
];

function setFoot(msg) {
  const foot = document.getElementById('foot');
  if (foot && foot.innerText !== msg) foot.innerText = msg;
}
function setApiBanner(msg) {
  if (apiRetryInFlight) return;
  const b = document.getElementById('api_banner');
  if (!b) return;
  if (!msg && b.contains?.(document.activeElement)) {
    fallbackFocusEl()?.focus?.();
  }
  b.hidden = !msg;
  const txt = document.getElementById('api_err_txt');
  if (txt && msg && txt.innerText !== msg) txt.innerText = msg;
}
function syncApiBanner() {
  setApiBanner(startupLoadError || pollLoadError || robotsLoadErr);
}
function clearToastTimer() {
  if (!toastTimer) return;
  clearTimeout(toastTimer);
  toastTimer = null;
}
function isDialogElOpen(id, el) {
  return id === 'calib_modal' ? calibModalVisible() : Boolean(el?.open || isFallbackDlgOpen(el));
}
function isModalIdOpen(id) {
  return isDialogElOpen(id, document.getElementById(id));
}
function openDialogModalEl() {
  for (const id of ['ui_dialog', 'tuning_modal', 'robot_modal', 'calib_modal']) {
    const el = document.getElementById(id);
    if (isDialogElOpen(id, el)) return el;
  }
  return null;
}
function restoreToastFocus(box, hadFocus) {
  if (hadFocus) document.getElementById('btn_toast_close')?.focus?.();
}
function toastHostEl() {
  const dlg = openDialogModalEl();
  if (!dlg || dlg.getAttribute?.('data-fallback-open') === '1') return document.body;
  return dlg;
}
function syncToastHost(box) {
  const hadFocus = !!box.contains?.(document.activeElement);
  const host = toastHostEl() || document.body;
  if (!host || typeof host.appendChild !== 'function' || box.parentElement === host) return { moved: false, hadFocus };
  host.appendChild(box);
  return { moved: true, hadFocus };
}
function restoreToastHost() {
  const box = document.getElementById('toast_box');
  if (!box) return;
  const { moved, hadFocus } = syncToastHost(box);
  if (moved && !box.hidden) {
    showToastPopover(box);
    restoreToastFocus(box, hadFocus);
  }
}
function hideToastPopover(box) {
  if (typeof box.hidePopover === 'function') {
    try { box.hidePopover(); } catch {}
  }
}
function showToastPopover(box) {
  if (typeof box.showPopover === 'function') {
    hideToastPopover(box);
    try { box.showPopover(); } catch {}
  }
}
function hideToastBox(box) {
  if (!box) return;
  if (box.contains?.(document.activeElement)) fallbackFocusEl()?.focus?.();
  hideToastPopover(box);
  box.hidden = true;
}
function scheduleToastHide(box, ms) {
  clearToastTimer();
  if (ms > 0) toastTimer = setTimeout(() => { hideToastBox(box); toastTimer = null; }, ms);
}
function showToast(msg, ms = 5000) {
  const box = document.getElementById('toast_box');
  const txt = document.getElementById('toast_txt');
  if (!box || !txt) return;
  txt.innerText = msg || '';
  if (!msg) { hideToastBox(box); clearToastTimer(); return; }
  const { hadFocus } = syncToastHost(box);
  box.hidden = false;
  showToastPopover(box);
  restoreToastFocus(box, hadFocus);
  scheduleToastHide(box, ms);
}
function hideToast() {
  hideToastBox(document.getElementById('toast_box'));
  clearToastTimer();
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
function applySavedTheme(saved) {
  const th = (saved.theme === 'dark' || saved.theme === 'light') ? saved.theme : 'auto';
  const sel = document.getElementById('theme_select');
  if (sel) sel.value = th;
  applyTheme(th);
}
function loadUiPrefs() {
  const store = getStorage();
  if (!store) return;
  try {
    const saved = JSON.parse(store.getItem(UI_PREFS_KEY) || '{}');
    if (!saved || typeof saved !== 'object') return;
    applySavedTheme(saved);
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
function syncClientLayerCheckboxes() {
  const outEl = document.getElementById('layer_outlines_cb');
  if (outEl) outEl.checked = showOutlines;
  const scanEl = document.getElementById('layer_live_scan_cb');
  if (scanEl) scanEl.checked = showLiveScan;
}
function applySavedLayerEntry(saved, key, id) {
  if (!(key in saved)) return;
  mapLayers[key] = !!saved[key];
  const el = document.getElementById(id);
  if (el) el.checked = mapLayers[key];
}
function applySavedLayerMap(saved) {
  if (!saved || typeof saved !== 'object') return;
  for (const [k, id] of MAP_LAYER_IDS) applySavedLayerEntry(saved, k, id);
  if ('outlines' in saved) showOutlines = !!saved.outlines;
  if ('live_scan' in saved) showLiveScan = !!saved.live_scan;
}
function syncDiagLayersOpen() {
  const diagOpen = MAP_LAYER_IDS.some(([k]) => !TOP_SERVER_LAYERS.has(k) && mapLayers[k]);
  const diagSec = document.getElementById('sec_diag_layers');
  if (diagSec && diagOpen) diagSec.open = true;
}
function loadLayerPrefs() {
  showOutlines = true;
  showLiveScan = true;
  const store = getStorage();
  if (!store) { syncClientLayerCheckboxes(); return; }
  try {
    applySavedLayerMap(JSON.parse(store.getItem(LAYER_PREFS_KEY) || '{}'));
  } catch { /* ignore corrupt prefs */ }
  syncClientLayerCheckboxes();
  syncDiagLayersOpen();
}
function saveLayerPrefs() {
  const store = getStorage();
  if (!store) return;
  try {
    store.setItem(LAYER_PREFS_KEY, JSON.stringify({ ...mapLayers, outlines: showOutlines, live_scan: showLiveScan }));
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
  const scanEl = document.getElementById('layer_live_scan_cb');
  if (scanEl) showLiveScan = !!scanEl.checked;
  saveLayerPrefs();
  refreshMapImgAt(buildMapUrl('t=' + Date.now()));
}

function abortPendingImg(img) {
  if (!img) return;
  img.onload = null;
  img.onerror = null;
  img.src = '';
}
function loadBufferedImg(url, seqRef, onReady, onErr) {
  const img = new Image();
  img.onload = () => {
    if (!seqRef.ok()) return;
    onReady(img);
    draw();
  };
  img.onerror = () => {
    if (seqRef.ok() && onErr) onErr();
  };
  img.src = url;
  return img;
}
function activeModeFootHint() {
  if (mode === 'set_pose') return SET_POSE_HINT;
  if (mode === 'nav') return NAV_MODE_HINT;
  return isDrawMode(mode) ? modeHintText(mode) : DEFAULT_FOOT_HINT;
}
function restoreFootAfterRecovery(pred) {
  const el = document.getElementById('foot');
  if (!el || !pred(el.innerText || '')) return;
  setFoot(mapLoadFailed ? MAP_LOAD_ERR_MSG : activeModeFootHint());
}
const SWITCH_ASSETS_FALLBACK_ERR = 'Robot switched, but failed to reload map/zones.';
function isFloorListErrTxt(txt) {
  return txt.startsWith('Floor list refresh failed:') || txt.startsWith('Floor list refresh failed.');
}
function isFloorSwitchReloadErrTxt(txt) {
  return txt.startsWith('Switched to ') && txt.includes('reloading map/zones failed:');
}
function isFloorAssetErrTxt(txt) {
  return txt.startsWith('Map metadata refresh failed:') || txt.startsWith('Zone refresh failed:')
    || txt.startsWith('Floor asset reload failed:') || txt === SWITCH_ASSETS_FALLBACK_ERR
    || isFloorSwitchReloadErrTxt(txt);
}
function isFloorListRecovered(prevPollErr, recoveredFloor) {
  return floorsLoaded && (recoveredFloor || isFloorListErrTxt(prevPollErr));
}
function isFloorRecoveryFootErr(txt, prevPollErr, recoveredFloor) {
  if (recoveredFloor && isFloorAssetErrTxt(txt)) return true;
  if (isFloorListErrTxt(txt)) return isFloorListRecovered(prevPollErr, recoveredFloor);
  return isFloorSwitchReloadErrTxt(txt);
}
function isRecoveredPollFootErr(txt, prevPollErr = '', recoveredFloor = false) {
  if (txt.startsWith('Status poll error:') || txt.startsWith('Floor asset reload failed:') || txt === SWITCH_ASSETS_FALLBACK_ERR) return true;
  if (txt.startsWith('Startup failed: ')) return startupDataReady() && !startupLoadError;
  return isFloorRecoveryFootErr(txt, prevPollErr, recoveredFloor);
}
function isMapLoadStalled(now) {
  return mapLoadInFlight && mapLoadStartedAt > 0 && (now - mapLoadStartedAt) > MAP_INFLIGHT_STALL_MS;
}
function isMapLoadBusy(now) {
  if (!mapLoadInFlight) return false;
  if (!mapLoadStartedAt) return true;
  return (now - mapLoadStartedAt) <= MAP_INFLIGHT_STALL_MS;
}
function noteStalledMapLoad(now) {
  if (!isMapLoadStalled(now)) return;
  mapLoadFailed = true;
  setFoot(MAP_LOAD_ERR_MSG);
}
function dispatchMapRetry(now) {
  refreshMapImgAt(buildMapUrl('r=' + now), now);
}
function refreshMapImgAt(url, now = Date.now()) {
  lastMapRefresh = now;
  refreshMapImg(url, now);
}
function refreshMapImg(url, reqTs = 0) {
  abortPendingImg(activeMapImgReq);
  const mySeq = ++mapLoadSeq;
  mapLoadInFlight = true;
  mapLoadStartedAt = reqTs || Date.now();
  activeMapImgReq = loadBufferedImg(url, { ok: () => mySeq === mapLoadSeq }, (img) => {
    activeMapImgReq = null; mapLoadInFlight = false; mapLoadStartedAt = 0; mapLoadFailed = false; mapImg = img;
    restoreFootAfterRecovery((t) => t === MAP_LOAD_ERR_MSG);
  }, () => {
    activeMapImgReq = null; mapLoadInFlight = false; mapLoadStartedAt = 0; mapLoadFailed = true;
    setFoot(MAP_LOAD_ERR_MSG);
  });
}
function refreshCleanedImg(url, onErr) {
  abortPendingImg(activeCleanedImgReq);
  const mySeq = ++cleanedLoadSeq;
  activeCleanedImgReq = loadBufferedImg(url, { ok: () => mySeq === cleanedLoadSeq }, (img) => {
    activeCleanedImgReq = null; cleanedImg = img;
  }, () => {
    activeCleanedImgReq = null;
    if (onErr) onErr();
  });
}
function wrapAngle(a) {
  while (a > Math.PI) a -= 2 * Math.PI;
  while (a < -Math.PI) a += 2 * Math.PI;
  return a;
}
function isOriginPose(x, y, th) {
  return Math.abs(x) < 1e-4 && Math.abs(y) < 1e-4 && Math.abs(th) < 1e-4;
}
function isFiniteNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}
function isFinitePose(p) {
  return Array.isArray(p) && p.length >= 2 && isFiniteNum(p[0]) && isFiniteNum(p[1]) && (p[2] == null || isFiniteNum(p[2]));
}
function parseFinitePose(p) {
  return isFinitePose(p) ? [Number(p[0]), Number(p[1]), Number(p[2] || 0)] : null;
}
function isNonOriginPose(p) {
  return !!p && !isOriginPose(p[0], p[1], p[2]);
}
function pickDisplayPose(s) {
  const amcl = parseFinitePose(s.amcl);
  const odom = parseFinitePose(s.odom);
  if (isNonOriginPose(amcl)) return amcl;
  if (isNonOriginPose(odom)) return odom;
  return amcl || odom || [0, 0, 0];
}
function shouldSkipOriginPose(nx, ny, nth) {
  if (!isOriginPose(nx, ny, nth) || !animPose || isOriginPose(animPose[0], animPose[1], animPose[2])) return false;
  const pseq = Number(st.status?.pose_fix_seq || 0);
  return !st.status?.engaged || (lastPoseFixSeq >= 0 && pseq === lastPoseFixSeq);
}
function shouldSnapPose(nx, ny) {
  return !animPose || Math.hypot(nx - animPose[0], ny - animPose[1]) > 0.8;
}
function poseUnchanged(nx, ny, nth) {
  if (!targetPose) return false;
  return Math.hypot(nx - targetPose[0], ny - targetPose[1]) < 0.002 && Math.abs(wrapAngle(nth - targetPose[2])) < 0.004;
}
function recordPoseFixSeq(nx, ny, nth) {
  const pseq = Number(st.status?.pose_fix_seq || 0);
  if (!isOriginPose(nx, ny, nth) && pseq > 0) lastPoseFixSeq = pseq;
}
function startPoseAnim(nx, ny, nth) {
  animFrom = [animPose[0], animPose[1], animPose[2]];
  targetPose = [nx, ny, nth];
  animStartTs = performance.now();
  if (!animRafId) animRafId = requestAnimationFrame(stepAnim);
}
function updateTargetPose(rawPose) {
  if (!isFinitePose(rawPose)) return;
  const nx = Number(rawPose[0]), ny = Number(rawPose[1]), nth = Number(rawPose[2] || 0);
  if (shouldSkipOriginPose(nx, ny, nth)) return;
  recordPoseFixSeq(nx, ny, nth);
  if (shouldSnapPose(nx, ny)) {
    animPose = [nx, ny, nth]; animFrom = [nx, ny, nth]; targetPose = [nx, ny, nth];
    return;
  }
  if (!poseUnchanged(nx, ny, nth)) startPoseAnim(nx, ny, nth);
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
  cv.style.maxWidth = '100%'; cv.style.maxHeight = '';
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
function getZoomRects() {
  const wr = mapWrap.getBoundingClientRect ? mapWrap.getBoundingClientRect() : null;
  const cr = cv.getBoundingClientRect ? cv.getBoundingClientRect() : null;
  if (!wr || !cr || cr.width <= 0 || cr.height <= 0) return null;
  return { wr, cr };
}
function captureZoomAnchor(clientX, clientY) {
  const rects = getZoomRects();
  if (!rects) return null;
  const { wr, cr } = rects;
  const ax = clientX ?? (wr.left + wr.width / 2);
  const ay = clientY ?? (wr.top + wr.height / 2);
  return {
    u: (ax - cr.left) / cr.width,
    v: (ay - cr.top) / cr.height,
    viewX: ax - wr.left,
    viewY: ay - wr.top,
  };
}
function restoreZoomAnchor(anchor) {
  if (!anchor) return;
  const rects = getZoomRects();
  if (!rects) return;
  const { wr, cr } = rects;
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
function buildFetchOptions(body, method, signal = null) {
  const opts = body === null ? { method } : { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
  if (signal) opts.signal = signal;
  return opts;
}
function isAbortError(e) {
  return e?.name === 'AbortError';
}
function extractResponseError(data, status) {
  return data?.error || data?.message || `HTTP ${status}`;
}
async function parseJsonSafe(resp) {
  if (typeof resp.json !== 'function') return { data: null, parseErr: false };
  try { return { data: await resp.json(), parseErr: false }; } catch { return { data: null, parseErr: true }; }
}
async function apiRequest(url, body = null, method = 'POST', reqOpts = {}) {
  const resp = await fetch(url, buildFetchOptions(body, method, reqOpts.signal || null));
  const { data, parseErr } = await parseJsonSafe(resp);
  if (!resp.ok) {
    const err = new Error(extractResponseError(data, resp.status));
    err.status = resp.status;
    throw err;
  }
  if (parseErr) throw new Error('Invalid JSON response');
  if (!apiRetryInFlight) syncApiBanner();
  return data || {};
}
function handleCallApiError(url, e, silentToast = false) {
  if (isAbortError(e)) return { success: false, aborted: true };
  const msg = `Request failed (${url}): ${e.message || e}`;
  if (!silentToast) { setFoot(msg); showToast(msg); }
  if (e?.status === 409) void poll();
  return { success: false, error: msg, message: msg, status: e?.status };
}
function formatFailMsg(url, r) {
  const base = r.message || r.error || `Action failed (${url})`;
  const hasDockErr = r.docking === false && r.dock_error && !base.includes(r.dock_error);
  return hasDockErr ? `${base} — ${r.dock_error}` : base;
}
function handleCallApiFail(url, r, silentToast) {
  const msg = formatFailMsg(url, r);
  if (!silentToast) { setFoot(msg); showToast(msg); }
}
function handleStopDockError(r, silentToast) {
  if (!r || r.docking !== false || !r.dock_error) return false;
  const hasPrefix = r.message && !r.message.includes(r.dock_error);
  const msg = hasPrefix ? `${r.message} — ${r.dock_error}` : (r.message || r.dock_error);
  if (!silentToast) { setFoot(msg); showToast(msg); }
  return true;
}
function surfaceCallApiRes(url, r, suppressUi) {
  if (r && r.success === false) handleCallApiFail(url, r, suppressUi);
  else if (!handleStopDockError(r, suppressUi) && r && r.message && !suppressUi) setFoot(r.message);
}
async function callApi(url, body = null, method = 'POST', reqOpts = {}) {
  const silentToast = !!reqOpts.silentToast, myEp = reqOpts.epoch ?? pollEpoch;
  try {
    const r = await apiRequest(url, body, method, reqOpts);
    surfaceCallApiRes(url, r, silentToast || myEp !== pollEpoch);
    void poll();
    return r;
  } catch (e) {
    return handleCallApiError(url, e, silentToast || myEp !== pollEpoch);
  }
}
function isClosedContainer(p) {
  const tag = String(p.tagName || '').toUpperCase();
  if (tag === 'DIALOG' && p.getAttribute?.('data-fallback-open') === '1') return false;
  return (tag === 'DETAILS' || tag === 'DIALOG') && p.open === false;
}
function isDrawbarHiddenEl(el) {
  const isBar = el.id === 'drawbar' || !!el.classList?.contains?.('drawbar');
  return isBar && !el.classList?.contains?.('show');
}
function isElDisplayedHidden(el) {
  return Boolean(el.hidden || el.style?.display === 'none' || isDrawbarHiddenEl(el));
}
function isElSelfHidden(el) {
  return isElDisplayedHidden(el) || isClosedContainer(el);
}
function isParentHidden(p) {
  return !!p && isElSelfHidden(p);
}
function isOwnDetailsSummary(el, parent) {
  if (!el || !parent || parent !== el.parentElement) return false;
  return String(el.tagName || '').toUpperCase() === 'SUMMARY' && String(parent.tagName || '').toUpperCase() === 'DETAILS';
}
function isOwnDetailsHidden(el) {
  return isOwnDetailsSummary(el, el?.parentElement) && isElDisplayedHidden(el.parentElement);
}
function hideCheckStart(el) {
  const parent = el?.parentElement;
  return isOwnDetailsSummary(el, parent) ? parent.parentElement : el;
}
function hasHiddenAncestor(el) {
  const first = hideCheckStart(el);
  let cur = first === el ? el?.parentElement : first;
  while (cur) {
    if (isParentHidden(cur)) return true;
    cur = cur.parentElement;
  }
  return false;
}
function isElHidden(el) {
  if (!el || isElSelfHidden(el) || isOwnDetailsHidden(el)) return true;
  const start = hideCheckStart(el);
  if (start?.closest?.('[hidden], details:not([open]), dialog:not([open]):not([data-fallback-open="1"]), .drawbar:not(.show), [style*="display:none"], [style*="display: none"]')) return true;
  return hasHiddenAncestor(el);
}
function uiDialogFallbackBtn() {
  const cancel = document.getElementById('ui_dlg_cancel');
  return isFocusableEl(cancel) ? cancel : document.getElementById('ui_dlg_ok');
}
function activeModalFallbackBtn() {
  if (isModalIdOpen('ui_dialog')) return uiDialogFallbackBtn();
  if (tuningModalOpen()) return document.getElementById('btn_tuning_close');
  if (isModalIdOpen('robot_modal')) return document.getElementById('rd_cancel');
  return calibModalVisible() ? document.getElementById('btn_calib_close') : null;
}
function fallbackFocusEl() {
  const modalBtn = activeModalFallbackBtn();
  return isFocusableEl(modalBtn) ? modalBtn : document.getElementById('m_select');
}
function isFocusableEl(el) {
  return !!el && el.isConnected !== false && !isElHidden(el) && !el.disabled;
}
function isClosedDetailsTag(el) {
  return String(el?.tagName || '').toUpperCase() === 'DETAILS' && el.open === false;
}
function outermostClosedDetails(btn) {
  let cur = btn?.parentElement, found = null;
  while (cur) {
    if (isClosedDetailsTag(cur)) found = cur;
    cur = cur.parentElement;
  }
  return found || btn?.closest?.('details:not([open])') || null;
}
function closedDetailsSummary(btn) {
  const det = outermostClosedDetails(btn);
  return det?.querySelector?.(':scope > summary') || det?.querySelector?.('summary') || null;
}
function activeModalEl() {
  for (const id of ['ui_dialog', 'tuning_modal', 'robot_modal', 'calib_modal']) {
    const el = document.getElementById(id);
    if (isDialogElOpen(id, el)) return el;
  }
  return null;
}
function focusFallbackInActiveModal() {
  const fb = fallbackFocusEl();
  if (isFocusableEl(fb)) fb.focus?.();
}
function isOutsideModal(modal, btn) {
  return !!(modal && typeof modal.contains === 'function' && !modal.contains(btn));
}
function focusBtnOrFallback(btn) {
  if (isOutsideModal(activeModalEl(), btn)) { focusFallbackInActiveModal(); return; }
  if (isFocusableEl(btn)) { btn.focus?.(); return; }
  const sum = closedDetailsSummary(btn);
  const fb = isFocusableEl(sum) ? sum : fallbackFocusEl();
  if (isFocusableEl(fb)) fb.focus?.();
}
function restoreBusyBtnFocus(btn, hadFocus) {
  if (!btn || !hadFocus) return;
  const ae = document.activeElement;
  if (!ae || ae === document.body) focusBtnOrFallback(btn);
}
async function withBusy(btnId, fn, opts = {}) {
  const btn = document.getElementById(btnId);
  if (busyIds.has(btnId)) return null;
  const hadFocus = !!btn && document.activeElement === btn;
  busyIds.add(btnId);
  if (btn) { btn.disabled = true; btn.classList?.add('busy'); }
  syncButtonStates();
  try {
    return await fn();
  } finally {
    busyIds.delete(btnId);
    if (btn) { btn.classList?.remove('busy'); btn.disabled = false; }
    syncButtonStates();
    if (!opts.skipFocusRestore) restoreBusyBtnFocus(btn, hadFocus);
  }
}

function setBtnDisabled(id, dis) {
  const el = document.getElementById(id);
  if (el) el.disabled = !!dis || busyIds.has(id);
}
function isAutoCalBusy() {
  return st.status?.busy === 'auto_cal';
}
function bridgeOpBusy() {
  return !!st.nav_starting || !!st.undock_active || busyIds.has('btn_engage') || busyIds.has('btn_disengage') || busyIds.has('btn_undock');
}
function missionActionFlags(msState) {
  const status = st.status || {};
  const active = msState === 'running' || msState === 'paused' || msState === 'recharging';
  const stopping = msState === 'stopping';
  const inMap = isMappingStackMode(st.stack_mode);
  const docking = !!st.docking_active;
  const calibOn = activeCalibFlag || !!st.calib_active || isAutoCalBusy();
  const floorPending = floorSwitchInFlight || floorReloadDirty;
  const navigating = st.nav_state === 'navigating';
  const bridgeBusy = bridgeOpBusy();
  return {
    msState, active, stopping, inMap, docking, calibOn, floorPending, navigating, bridgeBusy,
    mapBlocked: active || stopping || inMap || docking || calibOn || floorPending || navigating || bridgeBusy,
    unmapped: meta?.has_real_map === false,
    engaged: !!status.engaged,
    dockedEngaged: !!(status.engaged && isRobotDocked(status)),
    zoneCount: cleanZoneItems(zones.cleaning_zones).length,
  };
}
function syncMapButtons(f) {
  const r2MapBlock = isRos2BackendState();
  setBtnDisabled('btn_quiet_remap', f.unmapped || f.mapBlocked || r2MapBlock);
  setBtnDisabled('btn_map_home', f.mapBlocked || r2MapBlock);
  setBtnDisabled('btn_onboard_map', f.mapBlocked || r2MapBlock);
  const msg = r2MapBlock ? 'Mapping is not supported on ROS 2 transport' : '';
  ['btn_quiet_remap', 'btn_map_home', 'btn_onboard_map'].forEach((id) => setBtnTitle(id, msg));
}
function syncCleanButtons(f) {
  const blocked = f.active || f.stopping || f.inMap || f.unmapped || f.docking || f.calibOn || f.floorPending || f.navigating || f.bridgeBusy;
  setBtnDisabled('btn_clean_sel', blocked || !selectedRooms.size);
  setBtnDisabled('btn_clean_all', blocked || !f.zoneCount);
  setBtnDisabled('btn_preview', blocked || !f.zoneCount || !!planBusyKind);
  setBtnDisabled('btn_sim', blocked || !f.zoneCount || !!planBusyKind);
  syncMapButtons(f);
  setBtnDisabled('rooms_select_all', !f.zoneCount);
}
function syncStopButtonLabel(inMap) {
  const stopBtn = document.getElementById('btn_stop_clean');
  if (!stopBtn) return;
  stopBtn.innerText = inMap ? 'Stop Map' : 'Stop';
  stopBtn.title = inMap ? 'Stop active mapping run (unsaved progress may be lost)' : 'Stop active cleaning, navigation, and motors';
}
function setBtnTitle(id, title) {
  const el = document.getElementById(id);
  if (el) el.title = title;
}
function dockBtnTitle(f, dockDis) {
  if (isRos2BackendState() && !st.ros2_dock_service) return 'Dock requires a configured ROS 2 service';
  if (f.docking || busyIds.has('btn_dock')) return 'Returning to dock...';
  if (!dockDis) return 'Send the robot back to its charging dock';
  if (f.dockedEngaged) return 'Robot is already on the dock';
  return busyLockMsg('returning to dock');
}
function pauseBtnTitle(msState, canPause) {
  if (!canPause) return 'Start a cleaning mission to pause or resume';
  return msState === 'paused' ? 'Resume the paused cleaning mission' : 'Pause the active cleaning mission';
}
function isDockBtnDisabled(f) {
  if (isRos2BackendState() && !st.ros2_dock_service) return true;
  return f.inMap || f.docking || f.dockedEngaged || f.calibOn || f.floorPending || f.bridgeBusy || deleteOpInFlight;
}
function syncNavControlButtons(f) {
  const pauseBtn = document.getElementById('btn_pause_resume');
  if (pauseBtn) pauseBtn.innerText = f.msState === 'paused' ? 'Resume' : 'Pause';
  const canPause = f.msState === 'running' || f.msState === 'paused';
  const canStop = f.active || f.docking || f.inMap || st.nav_state === 'navigating' || f.engaged;
  const dockDis = isDockBtnDisabled(f);
  syncStopButtonLabel(f.inMap);
  setBtnDisabled('btn_pause_resume', !canPause);
  setBtnTitle('btn_pause_resume', pauseBtnTitle(f.msState, canPause));
  setBtnDisabled('btn_stop_clean', !canStop);
  setBtnDisabled('btn_dock', dockDis);
  setBtnTitle('btn_dock', dockBtnTitle(f, dockDis));
}
function syncMissionButtons(msState) {
  const flags = missionActionFlags(msState);
  syncNavControlButtons(flags);
  syncCleanButtons(flags);
}
function isMissionBusyForCalib(ms) {
  return ms === 'running' || ms === 'recharging' || ms === 'paused' || ms === 'stopping';
}
function isCalibActionInFlight() {
  return calibActionsInFlight > 0;
}
function isCalibJobBlocked() {
  return isMappingStackMode(st.stack_mode) || st.nav_state === 'navigating' ||
    isMissionBusyForCalib(st.mission?.state) || !!st.docking_active || bridgeOpBusy();
}
function isCalibStackAwake() {
  return !!st.nav_state && st.nav_state !== 'standby';
}
function isCalibEnvBlocked() {
  return isCalibOn() || isCalibActionInFlight() || calibLoading || isCalibJobBlocked();
}
function isCalibBlocked(engaged) {
  return isCalibEnvBlocked() || !!engaged || isCalibStackAwake();
}
function calibAwakeHint(engaged, r2) {
  if (r2) return 'Robot active — return to Standby before changing calibration values.';
  return engaged ? 'Bridge connected — sleep bridge for manual steps, or run Auto-Calibrate All.' : 'Sleep bridge for manual steps, or run Auto-Calibrate All.';
}
function calibBlockedHint(engaged) {
  if (bridgeOpBusy()) return 'Wait for bridge operation to finish before calibrating.';
  if (isCalibJobBlocked()) return 'Stop active job before calibrating.';
  if (engaged || isCalibStackAwake()) return calibAwakeHint(engaged, isRos2BackendState());
  return isRos2BackendState() ? 'ROS 2 transport — use Manual Calibration or Load Model Defaults.' : '';
}
function isCalibHardBlocked(engaged) {
  return bridgeOpBusy() || isCalibJobBlocked() || !!engaged || isCalibStackAwake();
}
function keepCalibPreservedStatus(engaged) {
  if (!calibPreserveStatus) return false;
  if (!isCalibHardBlocked(engaged)) { calibPreserveWasBlocked = false; return true; }
  if (calibPreserveWasBlocked) return true;
  calibPreserveStatus = false;
  return false;
}
function syncCalibBlockedHint(engaged) {
  const el = document.getElementById('calib_status');
  if (!el || !calibModalVisible() || calibBusyOrLoading() || calibPreserveErr || calibPollErrShown || keepCalibPreservedStatus(engaged)) return;
  const hint = calibBlockedHint(engaged);
  if (hint) { calibBlockedHintShown = true; el.innerText = hint; el.style.color = 'var(--calib-warn)'; return; }
  if (calibBlockedHintShown) { calibBlockedHintShown = false; el.innerText = 'Ready'; el.style.color = 'var(--calib-ok)'; }
}
function busyLockMsg(action, allowDirtyFloor = false) {
  if (bridgeOpBusy()) return `Wait for bridge operation to finish before ${action}`;
  if (floorBlocksBridge(allowDirtyFloor)) return `Wait for floor reload or delete operation to finish before ${action}`;
  return `Stop active job before ${action}`;
}
function floorDeleteTitle(floorLocked, inactiveCount, totalCount = knownFloors.length, hasActive = true) {
  if (floorLocked) return busyLockMsg('deleting floors');
  if (!hasActive) return 'Floor list unavailable';
  if (totalCount <= 1) return 'Add another floor before deleting';
  return inactiveCount > 0 ? 'Delete an inactive floor' : 'Switch to another floor before deleting';
}
function floorRenameTitle(floorLocked, hasActive) {
  if (floorLocked) return busyLockMsg('renaming floors');
  return hasActive ? 'Rename the active floor' : 'Floor list unavailable';
}
function syncFloorDeleteButton() {
  const btn = document.getElementById('btn_floor_del');
  const floorLocked = floorSwitchInFlight || floorReloadDirty || robotActionsBusy;
  const hasActive = knownFloors.some((fl) => fl.id === activeFloorId);
  setBtnDisabled('btn_floor_add', floorLocked);
  setBtnTitle('btn_floor_add', floorLocked ? busyLockMsg('adding floors') : 'Add a new floor');
  setBtnDisabled('btn_floor_rename', floorLocked || !hasActive);
  setBtnTitle('btn_floor_rename', floorRenameTitle(floorLocked, hasActive));
  if (!btn) return;
  const inactiveCount = hasActive ? knownFloors.filter((fl) => fl.id !== activeFloorId).length : 0;
  setBtnDisabled('btn_floor_del', inactiveCount === 0 || floorLocked);
  btn.title = floorDeleteTitle(floorLocked, inactiveCount, knownFloors.length, hasActive);
}
function isCalibOn() {
  return activeCalibFlag || !!st.calib_active || isAutoCalBusy();
}
function calibBusyOrLoading() {
  return isCalibOn() || isCalibActionInFlight() || calibLoading;
}
function relocateFocusFromCalibCancel(cBtn, calibOn) {
  if (calibOn || !cBtn || document.activeElement !== cBtn) return;
  const target = [document.getElementById('btn_calib_close'), document.getElementById('cal_model_select'), activeModalFallbackBtn(), fallbackFocusEl()]
    .find((el) => isFocusableEl(el));
  target?.focus?.();
}
function syncCalibStepButtons(r2, blocked) {
  ['btn_cal_rw', 'btn_cal_fw', 'btn_cal_bw', 'btn_cal_sp'].forEach((id) => {
    setBtnDisabled(id, r2 || blocked || (id === 'btn_cal_rw' && calibWallSensor === 'none'));
  });
}
function syncCalibButtons(engaged) {
  const r2 = isRos2BackendState();
  const envBlocked = isCalibEnvBlocked(), blocked = envBlocked || !!engaged || isCalibStackAwake();
  const busy = calibBusyOrLoading(), calibOn = isCalibOn();
  const writeBlocked = blocked || busy;
  syncCalibStepButtons(r2, blocked);
  setBtnDisabled('btn_cal_auto_all', r2 || envBlocked);
  setBtnDisabled('btn_cal_load_preset', writeBlocked);
  setBtnDisabled('btn_cal_save_manual', writeBlocked);
  setBtnDisabled('btn_calib_reset', writeBlocked);
  setBtnDisabled('btn_calib_apply', writeBlocked || !hasCalibDraft);
  const cBtn = document.getElementById('btn_calib_cancel');
  relocateFocusFromCalibCancel(cBtn, calibOn);
  if (cBtn) cBtn.hidden = !calibOn;
  setBtnDisabled('btn_calib_cancel', !calibOn);
  syncCalibBlockedHint(engaged);
}
function syncMapStopButtons(inMap) {
  const stopBusy = busyIds.has('btn_stop_map') || busyIds.has('btn_stop_clean');
  const saveBusy = busyIds.has('btn_save_map');
  setBtnDisabled('btn_save_map', !inMap || stopBusy);
  setBtnDisabled('btn_stop_map', !inMap || saveBusy || busyIds.has('btn_stop_clean'));
  if (inMap && (saveBusy || busyIds.has('btn_stop_map'))) setBtnDisabled('btn_stop_clean', true);
}
function setRobotBtnState(id, disabled, title) {
  const btn = document.getElementById(id);
  if (!btn) return;
  btn.disabled = disabled;
  btn.title = title;
}
function robotDeleteTitle(busy, onlyOne) {
  if (busy) return busyLockMsg('deleting robots');
  return onlyOne ? 'Add another robot before deleting' : 'Delete an inactive robot';
}
function robotEditTitle(busy, hasActive) {
  if (busy) return busyLockMsg('editing the active robot');
  return hasActive ? 'Edit active robot' : 'Robot profiles unavailable';
}
const ROBOT_ACTION_TITLES = [
  ['btn_robot_add', 'adding robots', 'Add a new robot profile'],
  ['btn_calib', 'calibrating robot', 'Open robot calibration'],
  ['btn_tuning', 'editing robot tuning', 'Open robot tuning settings'],
  ['btn_onboard_calib', 'calibrating robot', 'Open robot calibration'],
];
function syncRobotAddBtn() {
  const addDis = floorSwitchInFlight || floorReloadDirty || deleteOpInFlight;
  ROBOT_ACTION_TITLES.forEach(([id, action, idleTitle]) => {
    setBtnDisabled(id, addDis);
    setBtnTitle(id, addDis ? busyLockMsg(action) : idleTitle);
  });
}
function syncRobotActionButtons() {
  const onlyOne = (Array.isArray(robotsData.robots) ? robotsData.robots : []).length <= 1;
  const hasActive = !!currentRobotObj();
  setRobotBtnState('btn_robot_del', onlyOne || robotActionsBusy, robotDeleteTitle(robotActionsBusy, onlyOne));
  setRobotBtnState('btn_robot_edit', robotActionsBusy || !hasActive, robotEditTitle(robotActionsBusy, hasActive));
  const dfSel = document.getElementById('robot_default_floor');
  if (dfSel) dfSel.disabled = !hasActive || robotActionsBusy || defaultFloorInFlight;
  syncRobotAddBtn();
}
function syncFloorSelectLock(flags) {
  const busy = floorSwitchInFlight || floorReloadDirty || deleteOpInFlight || flags.active || flags.stopping || flags.inMap || flags.docking || flags.calibOn || flags.navigating || bridgeOpBusy();
  robotActionsBusy = busy;
  setFloorSelectDisabled(busy);
  const rSel = document.getElementById('robot_select');
  if (rSel) rSel.disabled = busy;
  syncRobotActionButtons();
}
function syncTuningIfOpen() {
  if (tuningModalOpen()) syncTuningButtons(tuningBusy);
}
function syncDeleteOpLock() {
  if (!deleteOpInFlight) return;
  ['btn_clean_sel', 'btn_clean_all', 'btn_map_home', 'btn_quiet_remap', 'btn_onboard_map', 'draw_save_btn', 'btn_dock', 'btn_preview', 'btn_sim'].forEach((id) => setBtnDisabled(id, true));
}
function floorBlocksBridge(allowDirtyFloor) {
  return floorSwitchInFlight || deleteOpInFlight || (!allowDirtyFloor && floorReloadDirty);
}
function sleepBridgeBlocked(inMap, flags, allowDirtyFloor = false) {
  return inMap || flags.active || flags.stopping || flags.docking || flags.calibOn || flags.navigating || floorBlocksBridge(allowDirtyFloor) || bridgeOpBusy();
}
function canSleepIdleBridge(engaged, inMap, flags) {
  if (sleepBridgeBlocked(inMap, flags, isBridgeSwitchDirtyStandby())) return false;
  return engaged || isCalibStackAwake() || !!st.bridge_switch_dirty;
}
function engageIdleTitle(r2) {
  return r2 ? 'Wake Nav2 and connect to the ROS 2 robot transport' : 'Wake Nav2 and connect to the robot in Test Mode for live scan diagnostics';
}
function engageBtnTitle(engaged, blocked) {
  const r2 = isRos2BackendState();
  if (engaged) return r2 ? 'Robot is already connected' : 'Bridge is already connected';
  return blocked ? busyLockMsg(r2 ? 'connecting robot' : 'connecting bridge') : engageIdleTitle(r2);
}
function undockReadyTitle(s, engaged, r2) {
  if (!engaged) return r2 ? 'Connect robot first to undock' : 'Connect bridge first to undock';
  return isRobotDocked(s) ? 'Drive straight off the charging dock' : 'Robot is not on the dock';
}
function undockBtnTitle(s, engaged, blocked) {
  const r2 = isRos2BackendState();
  if (r2 && !st.ros2_undock_service) return 'Undock requires a configured ROS 2 service';
  return blocked ? busyLockMsg('undocking') : undockReadyTitle(s, engaged, r2);
}
function isBridgeSwitchDirtyStandby() {
  return !!st.bridge_switch_dirty && !st.status?.engaged && !isCalibStackAwake();
}
function disengageActionTitle(retrySw, r2) {
  if (retrySw) return 'Retry turning off the bridge switch';
  return r2 ? 'Return Nav2 to low-CPU standby' : 'Release Test Mode and return Nav2 to low-CPU standby';
}
function disengageBlockedTitle(retrySw, r2) {
  const op = retrySw ? 'retrying switch off' : (r2 ? 'returning to standby' : 'sleeping bridge');
  return busyLockMsg(op, retrySw);
}
function disengageBtnTitle(canSleep, inMap, flags) {
  const retrySw = isBridgeSwitchDirtyStandby(), r2 = isRos2BackendState();
  if (canSleep) return disengageActionTitle(retrySw, r2);
  if (sleepBridgeBlocked(inMap, flags, retrySw)) return disengageBlockedTitle(retrySw, r2);
  return r2 ? 'Robot is already in standby' : 'Bridge is already in standby';
}
function sleepBtnLabel(r2) {
  if (isBridgeSwitchDirtyStandby()) return 'Retry Switch Off';
  return r2 ? 'Standby' : 'Sleep Bridge';
}
function syncBridgeButtonLabels() {
  const r2 = isRos2BackendState();
  const engBtn = document.getElementById('btn_engage'), disBtn = document.getElementById('btn_disengage');
  if (engBtn) engBtn.innerText = r2 ? 'Connect Robot' : 'Connect Bridge';
  if (disBtn) disBtn.innerText = sleepBtnLabel(r2);
}
function syncBridgeButtons(s, engaged, inMap, flags) {
  const blocked = sleepBridgeBlocked(inMap, flags);
  const canSleep = canSleepIdleBridge(engaged, inMap, flags);
  const r2NoUndock = isRos2BackendState() && !st.ros2_undock_service;
  setBtnDisabled('btn_undock', r2NoUndock || !engaged || !isRobotDocked(s) || blocked);
  setBtnTitle('btn_undock', undockBtnTitle(s, engaged, blocked));
  setBtnDisabled('btn_disengage', !canSleep);
  setBtnTitle('btn_disengage', disengageBtnTitle(canSleep, inMap, flags));
  syncBridgeButtonLabels();
  setBtnDisabled('btn_engage', engaged || blocked);
  setBtnTitle('btn_engage', engageBtnTitle(engaged, blocked));
}
function syncButtonStates() {
  const s = st.status || {}, m = st.mission || {};
  const flags = missionActionFlags(m.state || 'idle');
  const engaged = !!s.engaged;
  syncMissionButtons(m.state || 'idle');
  syncMapStopButtons(flags.inMap);
  syncDeleteOpLock();
  syncBridgeButtons(s, engaged, flags.inMap, flags);
  syncFloorSelectLock(flags);
  syncCalibButtons(engaged);
  syncFloorDeleteButton();
  syncDrawButtons();
  syncTuningIfOpen();
}
function removePtDisabledReason() {
  if (mode !== 'edit_divider') return '';
  if (polyPts.length <= 2) return 'A divider needs at least 2 points';
  if (selectedVertexIdx < 0 || selectedVertexIdx >= polyPts.length) return 'Select a point to remove';
  return '';
}
function syncRemovePointButton() {
  const btn = document.getElementById('draw_remove_pt_btn');
  if (!btn) return;
  const reason = removePtDisabledReason();
  btn.disabled = mode !== 'edit_divider' || Boolean(reason);
  btn.title = reason || 'Remove selected point (Delete)';
}
function syncDrawButtons() {
  const minPts = isDividerDrawMode(mode) ? 2 : 3;
  setBtnDisabled('draw_save_btn', polyPts.length < minPts || floorSwitchInFlight || deleteOpInFlight || floorReloadDirty);
  setBtnDisabled('draw_undo_btn', polyPts.length === 0);
  syncRemovePointButton();
}

function isHexColor(v) {
  return typeof v === 'string' && /^#[0-9a-fA-F]{6}$/.test(v);
}
function normalizeHexColor(v, fallback = ROOM_PALETTE[0]) {
  const s = typeof v === 'string' ? v.trim().toLowerCase() : '';
  return isHexColor(s) ? s : fallback;
}
function applySwatchState(btn, on, focusable) {
  btn.classList?.toggle('selected', on);
  btn.setAttribute?.('aria-checked', on ? 'true' : 'false');
  btn.setAttribute?.('tabindex', focusable ? '0' : '-1');
}
function swatchButtons(swWrap) {
  return swWrap?.children ? Array.from(swWrap.children) : [];
}
function syncDialogColorSwatches(swWrap, curColor) {
  if (!swWrap) return;
  const want = normalizeHexColor(curColor, '');
  const list = swatchButtons(swWrap);
  const matchIdx = list.findIndex((b) => b.getAttribute?.('data-color') === want);
  const focusIdx = matchIdx >= 0 ? matchIdx : 0;
  list.forEach((btn, i) => applySwatchState(btn, i === matchIdx, i === focusIdx));
}
function selectDialogSwatch(colorEl, swWrap, hex) {
  dialogColorDirty = true;
  if (colorEl) colorEl.value = hex;
  syncDialogColorSwatches(swWrap, hex);
}
const SWATCH_ARROW_DELTAS = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 };
function onSwatchKeydown(ev, swWrap, colorEl) {
  const delta = SWATCH_ARROW_DELTAS[ev?.key];
  const list = swatchButtons(swWrap);
  if (!delta || !list.length) return;
  ev.preventDefault?.();
  const curIdx = Math.max(0, list.findIndex((b) => b.getAttribute?.('tabindex') === '0'));
  const next = list[(curIdx + delta + list.length) % list.length];
  selectDialogSwatch(colorEl, swWrap, next.getAttribute?.('data-color') || ROOM_PALETTE[0]);
  next.focus?.();
}
function makeDialogSwatch(hex, colorEl, swWrap) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'dlg-swatch';
  b.style.background = hex;
  b.setAttribute('role', 'radio');
  b.setAttribute('data-color', hex);
  b.setAttribute('aria-label', `Color ${hex}`);
  b.onclick = () => selectDialogSwatch(colorEl, swWrap, hex);
  return b;
}
function configureDialogColor(modeName, opts) {
  const wrap = document.getElementById('ui_dlg_color_wrap');
  const swWrap = document.getElementById('ui_dlg_swatches');
  const colorEl = document.getElementById('ui_dlg_color');
  const show = modeName === 'room_edit';
  dialogColorDirty = false;
  if (wrap) wrap.hidden = !show;
  if (!show) return;
  const cur = normalizeHexColor(opts.color, ROOM_PALETTE[0]);
  if (colorEl) {
    colorEl.value = cur;
    colorEl.oninput = () => { dialogColorDirty = true; syncDialogColorSwatches(swWrap, colorEl.value); };
  }
  if (!swWrap) return;
  appendChildren(swWrap, ROOM_PALETTE.map((hex) => makeDialogSwatch(hex, colorEl, swWrap)));
  swWrap.onkeydown = (ev) => onSwatchKeydown(ev, swWrap, colorEl);
  syncDialogColorSwatches(swWrap, cur);
}
function readDialogColor() {
  const colorEl = document.getElementById('ui_dlg_color');
  return colorEl ? normalizeHexColor(colorEl.value, '') : '';
}
function roomEditDialogValue(inp) {
  return { name: inp ? inp.value : '', color: dialogColorDirty ? readDialogColor() : '' };
}
function fallbackRoomEditDialog(msg, opts) {
  const name = prompt(msg === 'Room name & color:' ? 'Room name:' : msg, opts.value || '');
  if (name === null) return Promise.resolve(null);
  return Promise.resolve({ name, color: '' });
}
const NULL_CANCEL_MODES = new Set(['prompt', 'select', 'room_edit']);
const TEXT_INPUT_MODES = new Set(['prompt', 'room_edit']);
function configureDialogInput(modeName, opts, inp, sel) {
  if (inp) { inp.hidden = !TEXT_INPUT_MODES.has(modeName); inp.value = opts.value || ''; }
  configureDialogColor(modeName, opts);
  if (!sel) return;
  const isSel = modeName === 'select';
  sel.hidden = !isSel;
  if (!isSel) return;
  appendChildren(sel, (opts.options || []).map((o) => {
    const opt = document.createElement('option');
    opt.value = o.id; opt.textContent = o.name || o.id;
    return opt;
  }));
}
function dialogCancelValue(modeName) {
  return NULL_CANCEL_MODES.has(modeName) ? null : false;
}
function dialogSubmitValue(modeName, inp, sel) {
  if (modeName === 'room_edit') return roomEditDialogValue(inp);
  if (modeName === 'prompt') return inp.value;
  if (modeName === 'select') return sel ? sel.value : null;
  return true;
}
function fallbackSelectDialog(_msg, opts) {
  const options = opts.options || [];
  if (options.length > 1) { showToast('Selection dialog unavailable.'); return Promise.resolve(null); }
  return Promise.resolve(options[0]?.id || null);
}
const FALLBACK_DIALOG_HANDLERS = {
  room_edit: fallbackRoomEditDialog,
  prompt: (msg, opts) => Promise.resolve(prompt(msg, opts.value || '')),
  select: fallbackSelectDialog,
  confirm: (msg) => Promise.resolve(confirm(msg)),
};
function resolveFallbackDialog(msg, opts) {
  const handler = FALLBACK_DIALOG_HANDLERS[opts.mode];
  if (handler) return handler(msg, opts);
  alert(msg);
  return Promise.resolve(true);
}
function populateModalDialog(title, msg, opts, inp, sel, cancelBtn) {
  document.getElementById('ui_dlg_title').innerText = title;
  document.getElementById('ui_dlg_msg').innerText = msg;
  configureDialogInput(opts.mode, opts, inp, sel);
  cancelBtn.hidden = opts.mode === 'alert';
}
function clearModalColorHandlers() {
  const colorEl = document.getElementById('ui_dlg_color');
  if (colorEl) colorEl.oninput = null;
  const swWrap = document.getElementById('ui_dlg_swatches');
  if (swWrap) swWrap.onkeydown = null;
}
function openUiDialogEl(dlg, focusEl) {
  if (typeof dlg.showModal === 'function') { dlg.showModal(); return; }
  openFallbackDialog(dlg, focusEl, true);
}
function closeUiDialogEl(dlg, retFocus = null) {
  if (typeof dlg.close === 'function' && !isFallbackDlgOpen(dlg)) { dlg.close(); return; }
  closeFallbackDialog(dlg, true);
  restoreMenuModalFocus(retFocus);
}
function captureFallbackDialogOpener(dlg) {
  const act = document.activeElement;
  return (act && act !== document.body && !dlg?.contains?.(act)) ? act : null;
}
function uiDialogFocusTarget(inp, sel, okBtn) {
  if (inp && !inp.hidden) return inp;
  return (sel && !sel.hidden) ? sel : okBtn;
}
function bindModalHandlers(dlg, opts, inp, sel, okBtn, cancelBtn, form, resolve, retFocus = null) {
  const cancelVal = dialogCancelValue(opts.mode);
  const done = (val) => {
    okBtn.onclick = null; cancelBtn.onclick = null; dlg.oncancel = null;
    if (form) form.onsubmit = null;
    clearModalColorHandlers();
    closeUiDialogEl(dlg, retFocus);
    activeDialogPromise = null;
    resolve(val);
  };
  const submitFn = (ev) => { ev?.preventDefault?.(); done(dialogSubmitValue(opts.mode, inp, sel)); };
  okBtn.onclick = submitFn;
  if (form) form.onsubmit = submitFn;
  cancelBtn.onclick = () => done(cancelVal);
  dlg.oncancel = (ev) => { ev?.preventDefault?.(); done(cancelVal); };
}
function runModalDialog(dlg, title, msg, opts) {
  return new Promise((resolve) => {
    const inp = document.getElementById('ui_dlg_input');
    const sel = document.getElementById('ui_dlg_select');
    const cancelBtn = document.getElementById('ui_dlg_cancel');
    const okBtn = document.getElementById('ui_dlg_ok');
    const form = document.getElementById('ui_dlg_form');
    const retFocus = typeof dlg.showModal !== 'function' ? captureFallbackDialogOpener(dlg) : null;
    populateModalDialog(title, msg, opts, inp, sel, cancelBtn);
    bindModalHandlers(dlg, opts, inp, sel, okBtn, cancelBtn, form, resolve, retFocus);
    const focusEl = uiDialogFocusTarget(inp, sel, okBtn);
    openUiDialogEl(dlg, focusEl);
    restoreToastHost();
    if (typeof dlg.showModal === 'function' && (focusEl === inp || focusEl === sel)) focusEl?.focus?.();
  });
}
function useFallbackUiDialog(dlg, opts) {
  return !dlg || (typeof dlg.showModal !== 'function' && opts.mode !== 'select');
}
function showUiDialog(title, msg, opts = {}) {
  const dlg = document.getElementById('ui_dialog');
  if (useFallbackUiDialog(dlg, opts)) return resolveFallbackDialog(msg, opts);
  if (activeDialogPromise || dlg.open || isFallbackDlgOpen(dlg)) return Promise.resolve(dialogCancelValue(opts.mode));
  activeDialogPromise = runModalDialog(dlg, title, msg, opts);
  return activeDialogPromise;
}
function uiAlert(msg) { return showUiDialog('Notice', msg, { mode: 'alert' }); }
function uiConfirm(msg) { return showUiDialog('Please Confirm', msg, { mode: 'confirm' }); }
function uiPrompt(msg, val) { return showUiDialog('Rename', msg, { mode: 'prompt', value: val }); }
function uiPromptRoom(msg, val, color) { return showUiDialog('Edit Room', msg, { mode: 'room_edit', value: val, color }); }

async function loadMeta() {
  const mySeq = ++metaLoadSeq, myEp = pollEpoch;
  const m = await apiRequest('api/meta', null, 'GET');
  if (mySeq !== metaLoadSeq || myEp !== pollEpoch) return false;
  if (!isValidMeta(m)) throw new Error('Invalid map metadata');
  meta = m;
  metaLoaded = true;
  if (!floorReloadDirty) restoreFootAfterRecovery((t) => t.startsWith('Map metadata refresh failed:'));
  if (m.wall_sensor) calibWallSensor = String(m.wall_sensor).toLowerCase();
  S = computeScale(meta);
  syncCanvasDimensions();
  recomputeZoomLayout(true);
  renderOnboarding();
  return true;
}
function scheduleNextPoll() {
  if (pollTimer) clearTimeout(pollTimer);
  if (document.hidden) return;
  const active = !!(st.status?.engaged || st.stack_mode === 'mapping' || st.stack_mode === 'remap' || st.mission?.state === 'running');
  pollTimer = setTimeout(poll, active ? 750 : 2500);
}
function menuControlBusy(id) {
  if (id === 'menu_robot') return defaultFloorInFlight || robotActionsBusy;
  return id === 'menu_mapping' && (floorSwitchInFlight || robotActionsBusy);
}
function menuHadClosingFocus(id, el, allowBusyRestore = true) {
  const ae = document.activeElement;
  if (el.contains?.(ae)) return true;
  return allowBusyRestore && menuControlBusy(id) && (!ae || ae === document.body);
}
function closeOneMenu(id, allowBusyRestore = true) {
  const el = document.getElementById(id);
  if (!el?.open) return false;
  const hadFocus = menuHadClosingFocus(id, el, allowBusyRestore);
  el.open = false;
  if (hadFocus) el.querySelector?.('summary')?.focus?.();
  return true;
}
function closeMenus(exceptId = '') {
  let closed = false;
  MENU_IDS.forEach((id) => {
    if (id !== exceptId && closeOneMenu(id, !exceptId)) closed = true;
  });
  return closed;
}
function makeFloorOption(fl, activeId) {
  const opt = document.createElement('option');
  opt.value = fl.id;
  opt.textContent = trimOrFallbackFloor(fl.name, fl.id);
  opt.selected = fl.id === activeId;
  return opt;
}
function isMissingFloorsErr(e) {
  return e?.status === 404;
}
function handleDirtyFloorListErr(msg, prefix = 'Floor list refresh failed') {
  if (prefix === 'Floor list refresh failed') floorsLoaded = false;
  const full = `${prefix}: ${msg}`;
  setFoot(full);
  if (pollLoadError !== full) { pollLoadError = full; showToast(full); }
  syncApiBanner();
  return false;
}
function handleQuietFloorsErr() {
  if (floorsCrudRefreshDirty) { floorsLoaded = false; floorsCrudRefreshDirty = false; }
  return false;
}
function handleLoadFloorsError(e, quiet = false) {
  if (isMissingFloorsErr(e)) { floorsLoaded = true; floorsCrudRefreshDirty = false; return true; }
  if (quiet) return handleQuietFloorsErr();
  const msg = e.message || e;
  if (floorReloadDirty) return handleDirtyFloorListErr(msg);
  if (!floorsLoaded) { startupLoadError = `Startup load error: ${msg}`; setApiBanner(startupLoadError); return false; }
  setFoot(`Floor list refresh failed: ${msg}`);
  showToast(`Floor list refresh failed: ${msg}`);
  return false;
}
function isValidFloorItem(fl) {
  return Boolean(fl && typeof fl === 'object' && !Array.isArray(fl) && typeof fl.id === 'string' && fl.id.trim().length > 0 && fl.id === fl.id.trim());
}
function hasNonEmptyFloorVal(v) {
  if (v === undefined || v === null) return false;
  return typeof v !== 'string' || v.trim().length > 0;
}
function resolveRawActiveFloor(res) {
  const raw = hasNonEmptyFloorVal(res.active_floor) ? res.active_floor : res.active_floor_id;
  if (raw === undefined || raw === null || raw === '') return '';
  return (typeof raw === 'string' && raw.trim().length > 0) ? raw.trim() : null;
}
function isValidFloorsPayload(res) {
  if (!res || typeof res !== 'object' || Array.isArray(res) || !Array.isArray(res.floors)) return false;
  if (!res.floors.every(isValidFloorItem)) return false;
  const active = resolveRawActiveFloor(res);
  if (active === null) return false;
  return !active || res.floors.some((fl) => fl.id === active);
}
function clearRecoveredFloorListErr() {
  if (isFloorListErrTxt(pollLoadError)) { pollLoadError = ''; syncApiBanner(); }
  restoreFootAfterRecovery((t) => isFloorListErrTxt(t));
}
function applyFloorsResponse(sel, res) {
  const nextActive = resolveRawActiveFloor(res) || '';
  const opts = res.floors.map((fl) => makeFloorOption(fl, nextActive));
  knownFloors = res.floors;
  activeFloorId = nextActive;
  appendChildren(sel, opts);
  floorsLoaded = true;
  floorsCrudRefreshDirty = false;
  if (metaLoaded && zonesLoaded) { startupLoadError = ''; syncApiBanner(); }
  if (!floorReloadDirty) clearRecoveredFloorListErr();
  syncFloorDeleteButton();
  renderRobotControls();
}
function floorLoadStale(mySeq, myEp) {
  return mySeq !== floorsLoadSeq || myEp !== pollEpoch;
}
function handleFloorsCatch(e, mySeq, myEp, opts) {
  if (floorLoadStale(mySeq, myEp)) return false;
  if (opts.rethrow && !isMissingFloorsErr(e)) throw e;
  return handleLoadFloorsError(e, !!opts.quiet);
}
async function loadFloors(opts = {}) {
  const sel = document.getElementById('floor_select');
  if (!sel) { floorsLoaded = true; return true; }
  const mySeq = ++floorsLoadSeq, myEp = pollEpoch;
  try {
    const res = await apiRequest('api/floors', null, 'GET');
    if (floorLoadStale(mySeq, myEp)) return false;
    if (!isValidFloorsPayload(res)) throw new Error('Invalid floors payload');
    applyFloorsResponse(sel, res);
    return true;
  } catch (e) {
    return handleFloorsCatch(e, mySeq, myEp, opts);
  }
}
function syncFloorSelectVal() {
  const sel = document.getElementById('floor_select');
  if (sel && activeFloorId) sel.value = activeFloorId;
}
function setFloorSelectDisabled(disabled) {
  const sel = document.getElementById('floor_select');
  if (sel) sel.disabled = !!disabled;
}
function clearStFloorOverlays() {
  if (!st || typeof st !== 'object') return;
  st.scan = [];
  st.preview = null;
  if (st.status) { st.status.active_nav_path = []; st.status.amcl = null; st.status.odom = null; }
  if (st.mission) st.mission.actual_path = [];
}
function clearPollTimer() {
  if (pollTimer) { clearTimeout(pollTimer); pollTimer = null; }
  pollPending = false;
}
function clearCalibTimer() {
  if (calibTimer) { clearTimeout(calibTimer); calibTimer = null; }
}
function clearDragPanState() {
  dragVertexIdx = -1; dragPointerId = null;
  panState = null; panPointerId = null;
}
function resetFloorUiState() {
  abortActivePlanReq();
  pollEpoch++; planOverlaySeq++;
  mapLoadSeq++; cleanedLoadSeq++; metaLoadSeq++; zonesLoadSeq++; floorsLoadSeq++;
  lastLiveEnvVer = -1; lastZonesVer = -1; lastPreviewGen = -1; overlayZonesVer = -1; dismissedPreviewRunId = null;
  zones = { cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [] };
  zonesLoaded = false; meta = null; metaLoaded = false;
  clearStFloorOverlays();
  accumulatedPath = [];
  lastRunId = -1; lastPathRev = -1;
  preview = null; simPath = null; manualPreview = false; selectedRooms.clear();
  highlightedItem = null;
  polyPts = []; hoverWorld = null; clearDragPanState();
  if (mode !== 'select') setMode('select');
  if (animRafId) { cancelAnimationFrame(animRafId); animRafId = 0; }
  lastMapRefresh = 0;
  animPose = null; animFrom = null; targetPose = null; lastPoseFixSeq = -1;
  abortPendingImg(activeMapImgReq); activeMapImgReq = null;
  abortPendingImg(activeCleanedImgReq); activeCleanedImgReq = null;
  lastCleanedVer = -1; mapLoadFailed = false; mapLoadInFlight = false; mapLoadStartedAt = 0; mapImg = new Image(); cleanedImg = new Image();
  restoreFootAfterRecovery((t) => t === MAP_LOAD_ERR_MSG);
  if (cv && cv.width && cv.height) ctx.clearRect(0, 0, cv.width, cv.height);
  clearPreviewStats();
  renderLists();
  renderOnboarding();
}
function trimOrFallbackFloor(val, fallback) {
  return (typeof val === 'string' && val.trim()) ? val.trim() : fallback;
}
function clearFloorPollLoadErr(includeFloorList = true) {
  if (!pollLoadError || pollLoadError.startsWith('Status poll error:')) return;
  if (!includeFloorList && isFloorListErrTxt(pollLoadError)) return;
  pollLoadError = '';
  syncApiBanner();
}
async function applyActivatedFloor(floorId, res) {
  resetFloorUiState();
  if (floorsCrudRefreshDirty) { floorsLoaded = false; floorsCrudRefreshDirty = false; }
  floorReloadDirty = true;
  activeFloorId = trimOrFallbackFloor(res.active_floor, floorId);
  syncButtonStates();
  if (!(await loadMeta()) || !(await refreshZones())) return;
  lastActiveFloor = activeFloorId;
  floorReloadDirty = false;
  clearFloorPollLoadErr(floorsLoaded);
  restoreFootAfterRecovery((t) => isFloorAssetErrTxt(t) || (floorsLoaded && isFloorListErrTxt(t)));
  syncFloorSelectVal();
  syncButtonStates();
  refreshMapImgAt(buildMapUrl('t=' + Date.now()));
}
function reportFloorSwitchErr(msg) {
  setFoot(msg);
  showToast(msg);
}
async function reloadActivatedFloor(floorId, res) {
  try {
    await applyActivatedFloor(floorId, res || {});
  } catch (e) {
    reportFloorSwitchErr(`Switched to ${floorId}, but reloading map/zones failed: ${e.message || e}. Retrying.`);
  }
}
async function rollbackFloorSelect() {
  await loadFloors({ quiet: true });
  syncFloorSelectVal();
}
async function switchFloor(floorId) {
  if (!floorId || floorSwitchInFlight) { syncFloorSelectVal(); return; }
  closeMenus();
  floorSwitchInFlight = true;
  setFloorSelectDisabled(true);
  syncButtonStates();
  try {
    const res = await apiRequest(`api/floors/${encodeURIComponent(floorId)}/activate`, {});
    if (res?.success === false) { reportFloorSwitchErr(res.message || 'Floor switch failed.'); await rollbackFloorSelect(); return; }
    await reloadActivatedFloor(floorId, res);
  } catch (e) {
    reportFloorSwitchErr(`Floor switch failed: ${e.message || e}`);
    await rollbackFloorSelect();
  } finally {
    floorSwitchInFlight = false;
    setFloorSelectDisabled(false);
    syncButtonStates();
    void poll();
  }
}
function floorPromptInvalid(name, myEp) {
  return !name || !name.trim() || floorSwitchInFlight || floorReloadDirty || robotActionsBusy || floorChangedAbort(myEp);
}
async function refreshFloorsAfterCrud(myEp) {
  const quiet = myEp !== pollEpoch;
  if (quiet && floorReloadDirty) { floorsLoaded = false; return; }
  floorsCrudRefreshDirty = true;
  const reqEp = pollEpoch, reqSeq = floorsLoadSeq;
  if (!(await loadFloors({ quiet })) && pollEpoch === reqEp && floorsLoadSeq <= reqSeq + 1) {
    floorsLoaded = false;
    floorsCrudRefreshDirty = false;
  }
}
async function createFloor() {
  closeMenus();
  const myEp = pollEpoch;
  if (floorSwitchInFlight || floorReloadDirty || robotActionsBusy) return;
  const name = await showUiDialog('Add Floor', 'Name for the new floor:', { mode: 'prompt', value: 'Upstairs' });
  if (floorPromptInvalid(name, myEp)) return;
  const res = await callApi('api/floors', { name: name.trim() }, 'POST', { epoch: myEp });
  if (res && res.success !== false) await refreshFloorsAfterCrud(myEp);
}
async function renameFloor() {
  const sel = document.getElementById('floor_select'), fid = sel?.value;
  if (!fid || floorSwitchInFlight || floorReloadDirty || robotActionsBusy) return;
  closeMenus();
  const myEp = pollEpoch, curName = sel.options?.[sel.selectedIndex]?.textContent || fid;
  const name = await showUiDialog('Rename Floor', 'New floor name:', { mode: 'prompt', value: curName });
  if (floorPromptInvalid(name, myEp)) return;
  const res = await callApi(`api/floors/${encodeURIComponent(fid)}`, { name: name.trim() }, 'PATCH', { epoch: myEp });
  if (res && res.success !== false) await refreshFloorsAfterCrud(myEp);
}
async function pickInactiveFloorToDelete(inactive) {
  if (inactive.length === 1) return inactive[0].id;
  return showUiDialog('Delete Floor', 'Choose an inactive floor to delete:', { mode: 'select', options: inactive });
}
function inactiveFloorsList() {
  return knownFloors.some((fl) => fl.id === activeFloorId)
    ? knownFloors.filter((fl) => fl.id !== activeFloorId) : [];
}
function deleteActionBlocked() {
  return floorSwitchInFlight || floorReloadDirty || robotActionsBusy || deleteOpInFlight;
}
async function runLockedDelete(fn) {
  deleteOpInFlight = true;
  syncButtonStates();
  try { await fn(); } finally { deleteOpInFlight = false; syncButtonStates(); }
}
async function execDeleteFloorReq(fid, myEp) {
  const res = await callApi(`api/floors/${encodeURIComponent(fid)}`, null, 'DELETE', { epoch: myEp });
  if (res && res.success !== false) await refreshFloorsAfterCrud(myEp);
}
async function confirmAndDeleteFloor(fid, inactive, myEp) {
  const target = inactive.find((fl) => fl.id === fid) || { id: fid, name: fid };
  const ok = await showUiDialog('Delete Floor', `Delete floor "${target.name || fid}" and its map/zones?`, { mode: 'confirm' });
  if (!ok || deleteActionBlocked() || floorChangedAbort(myEp)) return;
  await runLockedDelete(() => execDeleteFloorReq(fid, myEp));
}
async function deleteFloor() {
  closeMenus();
  if (deleteActionBlocked()) return;
  const myEp = pollEpoch, inactive = inactiveFloorsList();
  if (!inactive.length) { showToast('Switch to another floor before deleting the active floor.'); return; }
  const fid = await pickInactiveFloorToDelete(inactive);
  if (!fid || deleteActionBlocked() || floorChangedAbort(myEp)) return;
  await confirmAndDeleteFloor(fid, inactive, myEp);
}
async function init() {
  loadLayerPrefs();
  loadUiPrefs();
  bindUiEvents();
  refreshMapImgAt(buildMapUrl());
  try {
    await loadMeta();
    await refreshZones();
    await loadFloors();
    await loadRobots();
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
  if (kind === 'divider') return cleanZoneItems(zones.room_dividers);
  if (kind === 'keepout') return cleanZoneItems(zones.keepout_zones);
  if (kind === 'brush_off') return cleanZoneItems(zones.brush_off_zones);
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
function isValidZoneItem(z) {
  return Boolean(z && typeof z === 'object' && !Array.isArray(z) && typeof z.id === 'string' && z.id.trim().length > 0);
}
function cleanZoneItems(raw) {
  return Array.isArray(raw) ? raw.filter(isValidZoneItem) : [];
}
const ZONE_KEYS = ['cleaning_zones', 'keepout_zones', 'brush_off_zones', 'room_dividers'];
function isValidZonesPayload(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return false;
  const present = ZONE_KEYS.filter(k => Object.prototype.hasOwnProperty.call(raw, k));
  return present.length > 0 && present.every(k => Array.isArray(raw[k]));
}
function normalizeZonesPayload(raw) {
  return {
    cleaning_zones: cleanZoneItems(raw?.cleaning_zones),
    keepout_zones: cleanZoneItems(raw?.keepout_zones),
    brush_off_zones: cleanZoneItems(raw?.brush_off_zones),
    room_dividers: cleanZoneItems(raw?.room_dividers),
  };
}
function pruneHighlight() {
  if (!highlightedItem) return;
  if (!highlightCollection(highlightedItem.kind).some(item => item && item.id === highlightedItem.id)) highlightedItem = null;
}
function pruneEditDivider() {
  if (mode !== 'edit_divider') return;
  if (cleanZoneItems(zones.room_dividers).some(d => d.id === editDividerId)) return;
  setMode('select');
  setFoot('Edited divider no longer exists.');
}
function syncZonesVerFromFetch(nextZones) {
  if (nextZones.zones_version == null || !Number.isFinite(Number(nextZones.zones_version))) return;
  const zv = Number(nextZones.zones_version);
  if (overlayZonesVer >= 0 && zv > overlayZonesVer && !isRobotBusyForPlan()) clearPlanOverlays();
  lastZonesVer = Math.max(lastZonesVer, zv);
}
async function refreshZones() {
  const mySeq = ++zonesLoadSeq, myEp = pollEpoch;
  const nextZones = await apiRequest('api/zones', null, 'GET');
  if (mySeq !== zonesLoadSeq || myEp !== pollEpoch) return false;
  if (!isValidZonesPayload(nextZones)) throw new Error('Invalid zones payload');
  zones = normalizeZonesPayload(nextZones);
  syncZonesVerFromFetch(nextZones);
  zonesLoaded = true;
  if (!floorReloadDirty) restoreFootAfterRecovery((t) => t.startsWith('Zone refresh failed:'));
  pruneSelectedRooms(new Set(zones.cleaning_zones.map(z => z.id)));
  pruneHighlight();
  pruneEditDivider();
  renderLists();
  renderOnboarding();
  syncButtonStates();
  draw();
  return true;
}

function isPreviewDismissed(m) {
  return dismissedPreviewRunId !== null && Number(m.run_id ?? -1) === dismissedPreviewRunId;
}
function shouldAdoptServerPreview(m) {
  const segs = st.preview && st.preview.segments;
  if (!segs || !segs.length) return false;
  if (m.state === 'running') { dismissedPreviewRunId = null; return true; }
  return !isPreviewDismissed(m) && !manualPreview && !preview;
}
function syncCleanedFromState(m) {
  const cver = Number(m.cleaned_version || 0);
  if (cver === lastCleanedVer) return;
  lastCleanedVer = cver;
  if (cver > 0) {
    refreshCleanedImg('api/cleaned.png?v=' + cver + '_' + Date.now(), () => { if (lastCleanedVer === cver) lastCleanedVer = -1; });
    return;
  }
  abortPendingImg(activeCleanedImgReq);
  activeCleanedImgReq = null;
  cleanedLoadSeq++;
  cleanedImg = new Image();
}
function appendPathPoints(pts) {
  for (let i = 0; i < pts.length; i++) accumulatedPath.push(pts[i]);
}
function applyPathDelta(m, resetDue) {
  if (resetDue && m.actual_path_offset > 0) {
    accumulatedPath = [];
    return true;
  }
  if (m.actual_path_offset === 0) accumulatedPath = m.actual_path.slice();
  else if (m.actual_path_offset === accumulatedPath.length) appendPathPoints(m.actual_path);
  else { accumulatedPath = []; return true; }
  m.actual_path = accumulatedPath;
  return false;
}
function mergeMissionPath(m) {
  if (!m || !Array.isArray(m.actual_path)) return false;
  const rid = Number(m.run_id ?? -1);
  const prev = Number(m.path_rev ?? -1);
  const resetDue = (lastRunId >= 0 && rid !== lastRunId) || (lastPathRev >= 0 && prev !== lastPathRev);
  lastRunId = rid; lastPathRev = prev;
  if (typeof m.actual_path_offset === 'number') return applyPathDelta(m, resetDue);
  accumulatedPath = m.actual_path.slice();
  return false;
}
function isPosNum(v) {
  return typeof v === 'number' && Number.isFinite(v) && v > 0;
}
function isPosIntDim(v) {
  return isPosNum(v) && Number.isInteger(v) && v <= 1e6;
}
function isValidMeta(m) {
  return Boolean(m && isPosIntDim(m.width) && isPosIntDim(m.height) && isPosNum(m.resolution) && isFinitePair(m.origin));
}
function originChanged(a, b) {
  return a[0] !== b[0] || a[1] !== b[1];
}
function metaChanged(m) {
  if (!isValidMeta(m)) return false;
  if (!isValidMeta(meta)) return true;
  if (m.width !== meta.width || m.height !== meta.height) return true;
  return Number(m.resolution) !== Number(meta.resolution) || originChanged(m.origin, meta.origin);
}
function applyPolledMeta(m) {
  if (!metaChanged(m)) return;
  meta = m;
  S = computeScale(meta);
  syncCanvasDimensions();
  recomputeZoomLayout();
}
async function refreshMappingMap(now, expectedEp) {
  lastMapRefresh = now;
  const m = await apiRequest('api/meta', null, 'GET');
  if (expectedEp !== undefined && expectedEp !== pollEpoch) return;
  applyPolledMeta(m);
  if (lastMapRefresh <= now && !isMapLoadBusy(now)) refreshMapImg(buildMapUrl('t=' + now));
}
function exitedMappingStack() {
  return (lastStackMode === 'mapping' || lastStackMode === 'remap') && st.stack_mode !== lastStackMode;
}
function isMappingStackMode(sm) {
  return sm === 'mapping' || sm === 'remap';
}
function epochStale(expectedEp) {
  return expectedEp !== undefined && expectedEp !== pollEpoch;
}
async function refreshExitedMappingMap(now, expectedEp) {
  await loadMeta();
  if (epochStale(expectedEp)) return false;
  await refreshZones();
  if (epochStale(expectedEp)) return false;
  if (lastMapRefresh > now) return true;
  if (isMapLoadBusy(now)) return false;
  const ts = Math.max(now, Date.now());
  lastMapRefresh = ts;
  refreshMapImg(buildMapUrl('t=' + ts));
  return true;
}
function shouldRefreshMappingMap(now) {
  return !isMapLoadBusy(now) && isMappingStackMode(st.stack_mode) && (now - lastMapRefresh) > 2000;
}
function shouldRefreshLiveObsMap(envVer, now = Date.now()) {
  return !isMapLoadBusy(now) && envVer !== lastLiveEnvVer && lastLiveEnvVer >= 0 && mapLayers.live_obs;
}
function shouldRetryMapImg(now) {
  if (isMapLoadStalled(now)) return true;
  return mapLoadFailed && !isMapLoadBusy(now) && (now - lastMapRefresh) > 3000;
}
async function syncMapFromPoll(envVer, now, expectedEp) {
  noteStalledMapLoad(now);
  if (shouldRefreshMappingMap(now)) {
    await refreshMappingMap(now, expectedEp);
    return true;
  }
  if (exitedMappingStack()) {
    return refreshExitedMappingMap(now, expectedEp);
  }
  if (shouldRefreshLiveObsMap(envVer, now)) {
    refreshMapImgAt(buildMapUrl('e=' + envVer + '_' + now), now);
    return true;
  }
  if (shouldRetryMapImg(now)) {
    dispatchMapRetry(now);
  }
  return false;
}
function handlePollError(e) {
  const msg = `Status poll error: ${e.message || e}`;
  pollLoadError = msg;
  setFoot(msg);
  syncApiBanner();
}
function needsRobotsReload() {
  return (!robotsLoaded || !!robotsLoadErr) && Date.now() >= robotsRetryAfter;
}
async function ensureOptionalStartupLists() {
  if (!floorsLoaded && !floorReloadDirty) await loadFloors();
  if (needsRobotsReload()) await loadRobots();
}
function resetRobotsBackoffIfRecovered(hadCoreFail) {
  if (hadCoreFail && metaLoaded && zonesLoaded) robotsRetryAfter = 0;
}
async function loadCoreStartupAssets() {
  if (floorReloadDirty) return;
  if (!metaLoaded) await loadMeta();
  if (!zonesLoaded) await refreshZones();
}
async function ensureStartupLoaded() {
  const hadCoreFail = !metaLoaded || !zonesLoaded;
  try {
    await loadCoreStartupAssets();
  } catch (e) {
    startupLoadError = `Startup load error: ${e.message || e}`;
    setApiBanner(startupLoadError);
  }
  resetRobotsBackoffIfRecovered(hadCoreFail);
  await ensureOptionalStartupLists();
  if (startupDataReady()) { startupLoadError = ''; syncApiBanner(); }
}
async function commitMergedState(nextSt, ep) {
  if (!mergeMissionPath(nextSt.mission || {})) return nextSt;
  const fullSt = await apiRequest('api/state?since_path_idx=0', null, 'GET');
  if (ep !== pollEpoch) return null;
  mergeMissionPath(fullSt.mission || {});
  return fullSt;
}
async function fetchMissionState(ep) {
  const qs = accumulatedPath.length > 0 ? `?since_path_idx=${accumulatedPath.length}` : '';
  const nextSt = await apiRequest('api/state' + qs, null, 'GET');
  if (ep !== pollEpoch) return false;
  const finalSt = await commitMergedState(nextSt, ep);
  if (!finalSt) return false;
  st = finalSt;
  return true;
}
function shouldClearOnZonesVer(zver, prevVer) {
  return prevVer >= 0 && !isRobotBusyForPlan() && (overlayZonesVer < 0 || zver > overlayZonesVer);
}
function commitSyncedZonesVer(zver, prevVer, ep) {
  if (epochStale(ep)) return;
  lastZonesVer = zver;
  if (shouldClearOnZonesVer(zver, prevVer)) clearPlanOverlays();
}
function syncPreviewGenFromPoll() {
  if (st.preview_gen == null || !Number.isFinite(Number(st.preview_gen))) return;
  const pg = Number(st.preview_gen);
  if (lastPreviewGen >= 0 && pg > lastPreviewGen && !isRobotBusyForPlan()) clearPlanOverlays();
  lastPreviewGen = pg;
}
async function syncZonesVersionFromPoll(ep) {
  const zver = Number(st.zones_version ?? -1);
  if (zver < 0 || zver === lastZonesVer) return;
  const prevVer = lastZonesVer;
  const ok = (prevVer >= 0 || zver > 0) ? await refreshZones() : true;
  if (ok) commitSyncedZonesVer(zver, prevVer, ep);
}
async function ensureFloorStep(needed, loader, ep) {
  if (!needed) return true;
  return (await loader()) && ep === pollEpoch;
}
async function loadMissingFloorAssets(switched, newEpoch) {
  if (!(await ensureFloorStep(switched || !floorsLoaded, loadFloors, newEpoch))) return false;
  if (!(await ensureFloorStep(!metaLoaded, loadMeta, newEpoch))) return false;
  return ensureFloorStep(!zonesLoaded, refreshZones, newEpoch);
}
async function tryLoadMissingFloorAssets(switched, newEpoch) {
  try {
    return await loadMissingFloorAssets(switched, newEpoch);
  } catch (e) {
    if (newEpoch === pollEpoch) handleDirtyFloorListErr(e.message || e, 'Floor asset reload failed');
    return false;
  }
}
async function reloadActiveFloorFromPoll(afl = '') {
  const switched = !floorReloadDirty || (!!afl && afl !== activeFloorId);
  if (switched) resetFloorUiState();
  const newEpoch = pollEpoch;
  floorReloadDirty = true;
  syncButtonStates();
  if (!(await tryLoadMissingFloorAssets(switched, newEpoch))) return null;
  floorReloadDirty = false;
  syncButtonStates();
  refreshMapImgAt(buildMapUrl('t=' + Date.now()));
  return newEpoch;
}
function floorReloadNeeded(afl) {
  return floorReloadDirty || (!!afl && !!lastActiveFloor && afl !== lastActiveFloor);
}
async function commitReloadedFloor(afl) {
  const newEpoch = await reloadActiveFloorFromPoll(afl);
  if (newEpoch === null || newEpoch !== pollEpoch) return null;
  const loaded = activeFloorId || afl;
  if (loaded) lastActiveFloor = loaded;
  return newEpoch;
}
async function syncActiveFloorFromPoll() {
  const afl = trimOrFallbackFloor(st.active_floor, '');
  if (floorReloadNeeded(afl)) return commitReloadedFloor(afl);
  if (afl) lastActiveFloor = afl;
  return null;
}
function abortRunningPlanReq() {
  if (activePlanReq) planOverlaySeq++;
  abortActivePlanReq();
}
function syncRunningPreviewState(m, dispatchStale = false) {
  if (m.state === 'running') {
    abortRunningPlanReq();
    if (!activeMissionStatsShown) clearPreviewStats();
    preview = null; manualPreview = false; simPath = null;
    return;
  }
  if (!dispatchStale && !isMissionBusyForCalib(m.state) && activeMissionStatsShown && !simPath) clearPreviewStats();
}
function applyPolledUiState(m, s, dEp = cleanDispatchEpoch) {
  syncPreviewGenFromPoll();
  syncRunningPreviewState(m, dEp !== cleanDispatchEpoch);
  if (shouldAdoptServerPreview(m)) preview = st.preview;
  syncCleanedFromState(m);
  updateTargetPose(pickDisplayPose(s));
  renderStatus();
  renderOnboarding();
  syncButtonStates();
  draw();
}
function startupDataReady() {
  return metaLoaded && zonesLoaded && floorsLoaded;
}
function shouldAdvanceLiveEnvVer(mapDispatched) {
  return mapDispatched || !mapLayers.live_obs || lastLiveEnvVer < 0;
}
function shouldAdvanceStackMode(mapDispatched) {
  return !exitedMappingStack() || mapDispatched;
}
function commitSyncedMapState(envVer, mapDispatched) {
  if (shouldAdvanceLiveEnvVer(mapDispatched)) lastLiveEnvVer = envVer;
  if (shouldAdvanceStackMode(mapDispatched)) lastStackMode = st.stack_mode || 'standby';
}
async function finishSyncedState(expectedEp, dEp = cleanDispatchEpoch) {
  const m = st.mission || {}, s = st.status || {};
  const envVer = Number(s.live_env_version || 0);
  const mapDispatched = await syncMapFromPoll(envVer, Date.now(), expectedEp);
  if (expectedEp !== pollEpoch) return;
  commitSyncedMapState(envVer, mapDispatched);
  applyPolledUiState(m, s, dEp);
}
function clearStartupErrIfReady() {
  if (startupDataReady() && startupLoadError) startupLoadError = '';
}
async function resolveSyncedFloorEpoch(ep) {
  const newEp = await syncActiveFloorFromPoll();
  if (floorReloadDirty) return null;
  const expectedEp = newEp !== null ? newEp : ep;
  if (expectedEp !== pollEpoch) return null;
  if (newEp === null) await syncZonesVersionFromPoll(expectedEp);
  return expectedEp === pollEpoch ? expectedEp : null;
}
function applyDirtyFloorTelemetry() {
  renderStatus();
  syncButtonStates();
  if (!pollLoadError && !startupLoadError) {
    pollLoadError = 'Floor reload failed; retrying...';
    syncApiBanner();
  }
}
function clearRecoveredPollErr(recoveredFloor = false) {
  const prevPollErr = pollLoadError;
  clearStartupErrIfReady();
  if (floorsLoaded || !isFloorListErrTxt(prevPollErr)) pollLoadError = '';
  syncApiBanner();
  restoreFootAfterRecovery((t) => isRecoveredPollFootErr(t, prevPollErr, recoveredFloor));
}
async function applySyncedState(ep, dEp = cleanDispatchEpoch) {
  if (ep !== pollEpoch) return;
  const wasFloorDirty = floorReloadDirty;
  const expectedEp = await resolveSyncedFloorEpoch(ep);
  if (expectedEp === null) {
    if (floorReloadDirty) applyDirtyFloorTelemetry();
    return;
  }
  await finishSyncedState(expectedEp, dEp);
  if (expectedEp === pollEpoch) clearRecoveredPollErr(wasFloorDirty);
}
async function syncStartupLists() {
  if (!startupDataReady()) await ensureStartupLoaded();
  else if (needsRobotsReload()) await loadRobots();
}
async function fetchAndApplyState(opts = {}) {
  if (!opts.skipStartup) await syncStartupLists();
  const ep = pollEpoch, dEp = cleanDispatchEpoch;
  if (!(await fetchMissionState(ep))) return;
  if (startupLoadError) setApiBanner(startupLoadError);
  await applySyncedState(ep, dEp);
}
function finishPollCycle() {
  pollInFlight = false;
  if (pollPending && !document.hidden) { pollPending = false; void poll(); return; }
  pollPending = false;
  scheduleNextPoll();
}
async function poll() {
  if (floorSwitchInFlight) return;
  if (pollInFlight) { pollPending = true; return; }
  pollInFlight = true;
  try {
    await fetchAndApplyState();
  } catch (e) {
    handlePollError(e);
  } finally {
    finishPollCycle();
  }
}

async function startMapping(modeName) {
  closeMenus();
  const myEp = pollEpoch;
  const label = modeName === 'quiet_remap' ? 'Quiet Auto-Map' : 'Map Home';
  if (!(await uiConfirm(`Start ${label}? The robot will undock and drive to map your floor.`)) || floorChangedAbort(myEp)) return;
  const r = await callApi('api/mapping/start', { mode: modeName }, 'POST', { epoch: myEp });
  if (r && r.success !== false) warnKeepoutSync(r, myEp);
}
async function stopMapping() {
  closeMenus();
  const myEp = pollEpoch;
  if (!(await uiConfirm('Stop the active mapping run? Unsaved progress may be lost.')) || floorChangedAbort(myEp)) return;
  if (!isMappingStackMode(st.stack_mode)) {
    const msg = 'Mapping run already ended.';
    setFoot(msg); showToast(msg); return;
  }
  await withBusy('btn_stop_map', async () => {
    const r = await callApi('api/mapping/stop', {}, 'POST', { epoch: myEp });
    if (r && r.success !== false) warnKeepoutSync(r, myEp);
  });
}
function keepoutSyncWarnMsg(r) {
  if (!r || (r.keepout_sync_ok !== false && r.nav2_reload_ok !== false)) return '';
  if (r.keepout_sync_msg) return r.keepout_sync_msg;
  return r.keepout_sync_ok === false ? 'Keep-out mask sync failed' : (r.message || 'Keep-out mask sync failed');
}
function joinToastParts(parts) {
  return parts.filter(Boolean).join(' · ');
}
function formatRefreshToast(msg, opts) {
  return opts?.toastPrefix ? `${opts.toastPrefix} · ${msg}` : msg;
}
function reportRefreshErr(msg, myEp, opts = {}) {
  if (myEp !== pollEpoch) return;
  setFoot(msg);
  if (!opts.silentToast) showToast(formatRefreshToast(msg, opts));
}
async function loadMetaSafe(myEp = pollEpoch, opts = {}) {
  try { return await loadMeta(); }
  catch (e) { reportRefreshErr(`Map metadata refresh failed: ${e.message || e}`, myEp, opts); return false; }
}
async function refreshZonesSafe(myEp = pollEpoch, opts = {}) {
  try { return await refreshZones(); }
  catch (e) { reportRefreshErr(`Zone refresh failed: ${e.message || e}`, myEp, opts); return false; }
}
async function reloadMetaForSave(myEp = pollEpoch, opts = {}) {
  try { await loadMeta(); return true; }
  catch (e) { reportRefreshErr(`Map metadata refresh failed: ${e.message || e}`, myEp, opts); return false; }
}
async function reloadMetaForSaveWithErr(myEp) {
  try { await loadMeta(); return { ok: true, err: '' }; }
  catch (e) {
    const err = `Map metadata refresh failed: ${e.message || e}`;
    reportRefreshErr(err, myEp, { silentToast: true });
    return { ok: false, err };
  }
}
function formatSavedDockCalMsg(baseMsg, dc) {
  if (!dc) return '';
  if (dc.warning) return `${baseMsg} | Dock cal warning: ${dc.warning}`;
  if (Number.isFinite(dc.dock_wall_target_m) && Number.isFinite(dc.dock_rear_angle_deg)) {
    return `${baseMsg} | Dock cal: wall=${dc.dock_wall_target_m}m rear=${dc.dock_rear_angle_deg}deg`;
  }
  return '';
}
function finishSavedMapFeedback(r, metaOk, metaErr) {
  const koWarn = keepoutSyncWarnMsg(r);
  const dockWarn = r.dock_calibration?.warning ? `Dock calibration warning: ${r.dock_calibration.warning}` : '';
  const combinedToast = joinToastParts([koWarn, dockWarn, metaErr]);
  if (combinedToast) showToast(combinedToast);
  const calMsg = metaOk ? formatSavedDockCalMsg(r.message, r.dock_calibration) : '';
  if (calMsg) setFoot(calMsg);
}
async function finishSavedMap(r, myEp) {
  const { ok: metaOk, err: metaErr } = await reloadMetaForSaveWithErr(myEp);
  if (myEp !== pollEpoch) return;
  refreshMapImgAt(buildMapUrl('t=' + Date.now()));
  finishSavedMapFeedback(r, metaOk, metaErr);
}
async function saveMap() {
  closeMenus();
  const myEp = pollEpoch;
  await withBusy('btn_save_map', async () => {
    const r = await callApi('api/mapping/save', {}, 'POST', { epoch: myEp });
    if (r && r.success !== false && myEp === pollEpoch) await finishSavedMap(r, myEp);
  });
}
async function pauseOrResumeClean() {
  const isPaused = st.mission?.state === 'paused';
  await withBusy('btn_pause_resume', () => callApi(isPaused ? 'api/resume' : 'api/pause', {}));
}
async function runStopCleanApi(inMap, myEp = pollEpoch) {
  const r = await callApi(inMap ? 'api/mapping/stop' : 'api/stop', {}, 'POST', { epoch: myEp });
  if (inMap && r && r.success !== false) warnKeepoutSync(r, myEp);
}
async function stopClean() {
  const inMap = isMappingStackMode(st.stack_mode);
  const myEp = pollEpoch;
  if (inMap && (!(await uiConfirm('Stop the active mapping run? Unsaved progress may be lost.')) || floorChangedAbort(myEp))) return;
  if (inMap && !isMappingStackMode(st.stack_mode)) {
    const msg = 'Mapping run already ended.';
    setFoot(msg); showToast(msg); return;
  }
  setFoot(inMap ? 'Stopping mapping run...' : 'Stopping cleaning mission...');
  await withBusy('btn_stop_clean', () => runStopCleanApi(inMap, myEp));
}
async function returnToDock() {
  setFoot('Returning to dock...');
  await withBusy('btn_dock', () => callApi('api/dock', {}));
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
  if (m === 'nav') return NAV_MODE_HINT;
  if (m === 'edit_divider') return 'Drag points to move, click segment or + to add, select point + Remove/Right-click to delete (Save Changes / Enter)';
  if (m === 'draw_divider') return 'Click 2+ points wall-to-wall to split a room (Save Divider / Enter)';
  if (m === 'draw_bo') return 'Click brush-off corners (vacuum & nav stay ON, 3+ points; drag vertices to adjust)';
  return 'Click corners on map (3+ points; drag vertices to adjust)';
}
function isDividerDrawMode(m) {
  return m === 'draw_divider' || m === 'edit_divider';
}
function isDrawMode(m) {
  return m === 'draw_ko' || m === 'draw_bo' || isDividerDrawMode(m);
}
function syncDrawNameInput(m, isDiv) {
  document.getElementById('draw_name').style.display = isDiv ? 'none' : '';
  if (!isDiv) document.getElementById('draw_name').value = m === 'draw_bo' ? 'Brush-Off' : 'Keep-Out';
}
function setElDisplay(id, show) {
  const el = document.getElementById(id);
  if (el?.style) el.style.display = show ? '' : 'none';
}
function drawSaveBtnLabel(isEdit, isDiv) {
  if (isEdit) return 'Save Changes';
  return isDiv ? 'Save Divider' : 'Save Zone';
}
function updateDrawbarUI(m) {
  const isDraw = isDrawMode(m), isDiv = isDividerDrawMode(m), isEdit = m === 'edit_divider', hint = modeHintText(m);
  document.getElementById('drawbar').classList.toggle('show', isDraw);
  document.getElementById('draw_hint').innerText = hint;
  syncDrawNameInput(m, isDiv);
  setElDisplay('draw_undo_btn', !isEdit);
  setElDisplay('draw_remove_pt_btn', isEdit);
  const saveBtn = document.getElementById('draw_save_btn');
  saveBtn.style.display = '';
  saveBtn.innerText = drawSaveBtnLabel(isEdit, isDiv);
  syncDrawButtons();
  if (isDraw) setFoot(hint);
}
function canRestoreDrawbarFocus() {
  const ae = document.activeElement;
  return !ae || ae === document.body || !!document.getElementById('drawbar')?.contains?.(ae);
}
function restoreDrawbarFocus(m, prevMode, fromDrawbar, prevEditId = null) {
  if (m !== 'select' || !fromDrawbar || !canRestoreDrawbarFocus()) return;
  if (prevMode === 'edit_divider' && prevEditId) {
    (findByFocusKey(`divider:${prevEditId}:edit`) || document.getElementById('m_select'))?.focus?.();
    return;
  }
  document.getElementById(MODE_BTN_IDS[prevMode] || 'm_select')?.focus?.();
}
function applyModeHint(m) {
  const hints = { select: DEFAULT_FOOT_HINT, set_pose: SET_POSE_HINT, nav: NAV_MODE_HINT };
  if (hints[m]) { setFoot(hints[m]); return; }
  if (isDrawMode(m)) cv?.focus?.();
}
function resetDraftState(m) {
  mode = m; polyPts = []; hoverWorld = null; dragVertexIdx = -1; dragPointerId = null; poseDraft = null;
  editDividerId = null; selectedVertexIdx = -1;
  suppressClickOnce = false; suppressClickUntil = 0;
  if (cv?.style) cv.style.touchAction = m === 'set_pose' ? 'none' : '';
}
function activateModeButton(m) {
  clearModeButtons();
  const btn = document.getElementById(MODE_BTN_IDS[m]);
  if (!btn) return;
  btn.classList.add('active');
  btn.setAttribute?.('aria-pressed', 'true');
}
function setMode(m, forceFocusReturn = false) {
  const prevMode = mode, prevEditId = editDividerId;
  const fromDrawbar = forceFocusReturn || !!document.getElementById('drawbar')?.contains?.(document.activeElement);
  drawEpoch++;
  resetDraftState(m);
  activateModeButton(m);
  updateDrawbarUI(m);
  applyModeHint(m);
  if (prevMode === 'edit_divider' && m !== 'edit_divider') renderLists();
  restoreDrawbarFocus(m, prevMode, fromDrawbar, prevEditId);
  draw();
}
function startEditDivider(id) {
  const dv = cleanZoneItems(zones.room_dividers).find(d => d.id === id);
  const pts = finitePts(dv?.points);
  if (!dv || pts.length < 2) { setFoot('Divider not found.'); return; }
  setMode('edit_divider');
  editDividerId = dv.id; selectedVertexIdx = -1;
  polyPts = pts.map(p => [Number(p[0].toFixed(3)), Number(p[1].toFixed(3))]);
  highlightedItem = { kind: 'divider', id: dv.id };
  syncDrawButtons(); renderLists(); draw();
}
function undoDraftPoint() {
  const undoFocused = document.activeElement === document.getElementById('draw_undo_btn');
  dragVertexIdx = -1; dragPointerId = null;
  polyPts.pop();
  drawEpoch++;
  syncDrawButtons();
  if (undoFocused && polyPts.length === 0) document.getElementById('draw_cancel_btn')?.focus?.();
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

function canvasDisplayScale() {
  const r = cv?.getBoundingClientRect?.();
  const dispW = Number(r?.width) || 0;
  const mapW = Number(cv?.width) || 0;
  if (dispW <= 0 || mapW <= 0) return 1;
  return dispW / mapW;
}
function canvasLabelPx(basePx, minPx, maxPx) {
  const scale = Math.max(0.32, Math.min(1.0, canvasDisplayScale()));
  return Math.round(Math.max(minPx, Math.min(maxPx, basePx / scale)));
}
function drawUprightText(x, y, fn) {
  ctx.save();
  ctx.translate(x, y);
  if (viewRotated) ctx.rotate(-Math.PI / 2);
  fn();
  ctx.restore();
}
function dockWorldOrigin(dock) {
  const wx = dock?.wall_x ?? dock?.x;
  const wy = dock?.wall_y ?? dock?.y;
  return (isFiniteNum(wx) && isFiniteNum(wy)) ? [wx, wy] : null;
}
function drawDockMarker(dock) {
  const origin = dockWorldOrigin(dock);
  if (!origin) return;
  const [wx, wy] = origin;
  const yaw = isFiniteNum(dock.yaw) ? dock.yaw : 0;
  const hw = (isFiniteNum(dock.width_m) && dock.width_m > 0 ? dock.width_m : 0.25) / 2.0;
  const dep = isFiniteNum(dock.depth_m) && dock.depth_m > 0 ? dock.depth_m : 0.065;
  const cth = Math.cos(yaw), sth = Math.sin(yaw);
  const pt = (lx, ly) => worldToCanvas(wx + lx * cth - ly * sth, wy + lx * sth + ly * cth);
  ctx.save();
  tracePathPts([pt(0, -hw), pt(dep, -hw), pt(dep, hw), pt(0, hw)], p => p, true);
  ctx.fillStyle = '#10b981'; ctx.fill();
  ctx.strokeStyle = '#fde047'; ctx.lineWidth = 2; ctx.stroke();
  const [lx, ly] = pt(dep + 0.04, hw + 0.14);
  drawUprightText(lx, ly, () => {
    ctx.fillStyle = '#fde047'; ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 2.5;
    ctx.font = `bold ${Math.max(canvasLabelPx(10, 10, 20), Math.round(S * 4.5))}px sans-serif`;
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
  if (!r || !(r.width > 0) || !(r.height > 0) || !Number.isFinite(ev?.clientX) || !Number.isFinite(ev?.clientY)) return null;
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
  if (!isDrawMode(mode) || !polyPts.length) return -1;
  const maxPx = maxCssPx * cssToMapRatio();
  const [cx, cy] = worldToCanvas(wx, wy);
  for (let i = 0; i < polyPts.length; i++) {
    const [vx, vy] = worldToCanvas(polyPts[i][0], polyPts[i][1]);
    if (Math.hypot(vx - cx, vy - cy) <= maxPx) return i;
  }
  return -1;
}
function findDraftMidpointAt(wx, wy, maxCssPx = 12) {
  if (mode !== 'edit_divider' || polyPts.length < 2) return -1;
  const [cx, cy] = worldToCanvas(wx, wy);
  let bestIdx = -1, bestD = maxCssPx * cssToMapRatio();
  for (let i = 0; i < polyPts.length - 1; i++) {
    const [mx, my] = worldToCanvas(0.5 * (polyPts[i][0] + polyPts[i + 1][0]), 0.5 * (polyPts[i][1] + polyPts[i + 1][1]));
    const d = Math.hypot(mx - cx, my - cy);
    if (d <= bestD) { bestD = d; bestIdx = i; }
  }
  return bestIdx;
}
function findDraftSegmentAt(wx, wy, maxCssPx = 14) {
  if (mode !== 'edit_divider' || polyPts.length < 2) return -1;
  const [cx, cy] = worldToCanvas(wx, wy);
  let bestIdx = -1, bestD = maxCssPx * cssToMapRatio();
  for (let i = 0; i < polyPts.length - 1; i++) {
    const [ax, ay] = worldToCanvas(polyPts[i][0], polyPts[i][1]);
    const [bx, by] = worldToCanvas(polyPts[i + 1][0], polyPts[i + 1][1]);
    const d = pointToSegDistPx(cx, cy, ax, ay, bx, by);
    if (d <= bestD) { bestD = d; bestIdx = i; }
  }
  return bestIdx;
}
function hasInteractiveDraftHandleAt(wx, wy, maxCssPx = 20) {
  return findDraftVertexAt(wx, wy, maxCssPx) >= 0 || findDraftMidpointAt(wx, wy, maxCssPx) >= 0;
}
function pointToSegDistPx(px, py, ax, ay, bx, by) {
  const dx = bx - ax, dy = by - ay;
  const len2 = dx * dx + dy * dy;
  if (len2 <= 1e-9) return Math.hypot(px - ax, py - ay);
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2));
  return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
}
function minDistToDividerPts(cx, cy, pts) {
  let best = Infinity;
  for (let i = 1; i < pts.length; i++) {
    const [ax, ay] = worldToCanvas(pts[i - 1][0], pts[i - 1][1]);
    const [bx, by] = worldToCanvas(pts[i][0], pts[i][1]);
    best = Math.min(best, pointToSegDistPx(cx, cy, ax, ay, bx, by));
  }
  return best;
}
function findDividerAtWorld(wx, wy, maxCssPx = 10) {
  const [cx, cy] = worldToCanvas(wx, wy);
  let bestId = null, bestD = maxCssPx * cssToMapRatio();
  for (const dv of cleanZoneItems(zones.room_dividers)) {
    const d = minDistToDividerPts(cx, cy, finitePts(dv.points));
    if (d <= bestD) { bestD = d; bestId = dv.id; }
  }
  return bestId;
}
function canHoverDraft() {
  return (mode === 'draw_divider' || mode === 'draw_ko' || mode === 'draw_bo') && polyPts.length >= 1;
}

function handleDividerClick(wx, wy) {
  drawEpoch++;
  polyPts.push([Number(wx.toFixed(3)), Number(wy.toFixed(3))]);
  syncDrawButtons();
  draw();
}
function insertEditPointAt(idx, wx, wy) {
  polyPts.splice(idx, 0, [Number(wx.toFixed(3)), Number(wy.toFixed(3))]);
  selectedVertexIdx = idx;
  drawEpoch++;
  syncDrawButtons();
  draw();
}
function endpointInsertIndex(pts, wx, wy) {
  if (pts.length < 2) return pts.length;
  const d0 = Math.hypot(wx - pts[0][0], wy - pts[0][1]);
  const d1 = Math.hypot(wx - pts[pts.length - 1][0], wy - pts[pts.length - 1][1]);
  return d0 < d1 ? 0 : pts.length;
}
function handleEditDividerClick(wx, wy) {
  const vTol = lastPointerType === 'touch' ? 20 : 12;
  const segTol = lastPointerType === 'touch' ? 22 : 14;
  const vIdx = findDraftVertexAt(wx, wy, vTol);
  if (vIdx >= 0) { selectedVertexIdx = vIdx; syncDrawButtons(); draw(); return; }
  const segIdx = findDraftSegmentAt(wx, wy, segTol);
  insertEditPointAt(segIdx >= 0 ? segIdx + 1 : endpointInsertIndex(polyPts, wx, wy), wx, wy);
}
function restoreFocusAfterRemovePt() {
  (document.getElementById('draw_save_btn') || document.getElementById('draw_cancel_btn'))?.focus?.();
}
function removeDraftPoint(idx = selectedVertexIdx) {
  if (mode !== 'edit_divider' || idx < 0 || idx >= polyPts.length) return;
  if (polyPts.length <= 2) { setFoot('A divider needs at least 2 points.'); return; }
  const rmFocused = document.activeElement === document.getElementById('draw_remove_pt_btn');
  dragVertexIdx = -1; dragPointerId = null;
  polyPts.splice(idx, 1); selectedVertexIdx = -1; drawEpoch++;
  syncDrawButtons();
  if (rmFocused) restoreFocusAfterRemovePt();
  draw();
}
function clearStalePlanOnRoomChange() {
  abortActivePlanReq();
  if (!isRobotBusyForPlan()) { clearPlanOverlays(); return; }
  planOverlaySeq++;
  if (!activeMissionStatsShown) clearPreviewStats();
}
function toggleRoomSelection(zid) {
  highlightedItem = null;
  clearStalePlanOnRoomChange();
  if (selectedRooms.has(zid)) selectedRooms.delete(zid);
  else selectedRooms.add(zid);
  renderLists(); syncButtonStates(); draw();
}
function findPolyZoneAt(items, wx, wy) {
  const list = cleanZoneItems(items);
  for (let i = list.length - 1; i >= 0; i--) {
    const pts = finitePts(list[i].polygon);
    if (pts.length >= 3 && pointInPoly(wx, wy, pts)) return list[i];
  }
  return null;
}
function handleSelectRoomClick(wx, wy) {
  const hitBo = findPolyZoneAt(zones.brush_off_zones, wx, wy);
  if (hitBo) { toggleHighlight('brush_off', hitBo.id); return; }
  const hitKo = findPolyZoneAt(zones.keepout_zones, wx, wy);
  if (hitKo) { toggleHighlight('keepout', hitKo.id); return; }
  const hitDiv = findDividerAtWorld(wx, wy, lastPointerType === 'touch' ? 20 : 10);
  if (hitDiv) { toggleHighlight('divider', hitDiv); return; }
  const hitRoom = findPolyZoneAt(zones.cleaning_zones, wx, wy);
  if (hitRoom) { highlightedItem = null; toggleRoomSelection(hitRoom.id); return; }
  if (highlightedItem) { highlightedItem = null; renderLists(); draw(); }
}

function clearPreviewStats() {
  activeMissionStatsShown = false;
  const ps = document.getElementById('preview_stats');
  if (ps) ps.innerText = '';
}
function clearPlanOverlays() {
  abortActivePlanReq();
  planOverlaySeq++;
  dismissedPreviewRunId = Number(st.mission?.run_id ?? -1);
  if (st) st.preview = null;
  preview = null; simPath = null; manualPreview = false; overlayZonesVer = -1;
  clearPreviewStats();
}
async function withZoneOp(key, fn) {
  if (floorSwitchInFlight || floorReloadDirty || deleteOpInFlight) {
    const msg = deleteOpInFlight ? 'Delete operation in progress; wait before editing zones.' : 'Floor reload in progress; wait before editing zones.';
    setFoot(msg);
    showToast(msg);
    return;
  }
  const scopedKey = `${activeFloorId || '__default__'}:${key}`;
  if (zoneOpsInFlight.has(scopedKey)) {
    const msg = 'Action already in progress for this zone.';
    setFoot(msg);
    showToast(msg);
    return;
  }
  zoneOpsInFlight.add(scopedKey);
  try { await fn(); } finally { zoneOpsInFlight.delete(scopedKey); }
}
async function runZonesRefreshForMutation(myEp, koWarn = '') {
  let threw = false;
  try { await refreshZones(); }
  catch (e) { threw = true; reportRefreshErr(`Zone refresh failed: ${e.message || e}`, myEp, { toastPrefix: koWarn }); }
  if (!threw && koWarn && myEp === pollEpoch) showToast(koWarn);
}
async function finishZoneMutation(myEp, koWarn = '') {
  if (myEp !== pollEpoch) return;
  clearPlanOverlays();
  await runZonesRefreshForMutation(myEp, koWarn);
}
async function refreshZonesIfSameFloor(myEp, koWarn = '') {
  if (myEp === pollEpoch) await runZonesRefreshForMutation(myEp, koWarn);
}
function isFocusInDrawbar() {
  return !!document.getElementById('drawbar')?.contains?.(document.activeElement);
}
function restoreSaveBtnFocusIfLost(fromDrawbar) {
  const ae = document.activeElement;
  if (fromDrawbar && (!ae || ae === document.body)) {
    document.getElementById('draw_save_btn')?.focus?.();
  }
}
function restoreDrawSavedFoot(myEp, myDrawEp, fromDrawbar, msg) {
  if (myEp !== pollEpoch || drawEpoch !== myDrawEp) return;
  setMode('select', fromDrawbar);
  if (msg) setFoot(msg);
}
async function saveDrawnDivider(myDrawEp, fromDrawbar) {
  const myEp = pollEpoch;
  const r = await callApi('api/zones/dividers', { points: polyPts }, 'POST', { epoch: myEp });
  if (!r || r.success === false) return false;
  restoreDrawSavedFoot(myEp, myDrawEp, fromDrawbar, r.message);
  await finishZoneMutation(myEp);
  return true;
}
function guardDrawFloorReady() {
  if (!floorSwitchInFlight && !deleteOpInFlight && !floorReloadDirty) return true;
  const msg = deleteOpInFlight ? 'Delete operation in progress; wait before saving.' : 'Floor reload in progress; wait before saving.';
  setFoot(msg); showToast(msg);
  return false;
}
async function finishDivider() {
  if (!guardDrawFloorReady()) return;
  if (polyPts.length < 2) { await uiAlert('Need at least 2 points to save a divider.'); return; }
  const myDrawEp = drawEpoch, fromDrawbar = isFocusInDrawbar();
  let ok = true;
  await withBusy('draw_save_btn', async () => { ok = await saveDrawnDivider(myDrawEp, fromDrawbar); });
  if (!ok) restoreSaveBtnFocusIfLost(fromDrawbar);
}
function buildDrawnZoneReq() {
  const isBo = mode === 'draw_bo';
  const name = document.getElementById('draw_name').value.trim() || (isBo ? 'Brush-Off' : 'Keep-Out');
  return [isBo ? 'api/zones/brush_off' : 'api/zones/keepout', { name, enabled: true, polygon: polyPts }];
}
async function saveDrawnZone(myDrawEp, fromDrawbar) {
  const myEp = pollEpoch;
  const [url, payload] = buildDrawnZoneReq();
  const r = await callApi(url, payload, 'POST', { epoch: myEp });
  if (!r || r.success === false) return false;
  restoreDrawSavedFoot(myEp, myDrawEp, fromDrawbar, r.message);
  await finishZoneMutation(myEp, keepoutSyncWarnMsg(r));
  return true;
}
async function saveEditedDivider(myDrawEp, fromDrawbar) {
  const myEp = pollEpoch, did = editDividerId;
  const r = await callApi(`api/zones/dividers/${encodeURIComponent(did)}`, { points: polyPts }, 'PATCH', { epoch: myEp });
  if (!r || r.success === false) {
    if (r?.status === 404 && myEp === pollEpoch) { setMode('select', fromDrawbar); clearPlanOverlays(); await refreshZonesSafe(myEp); }
    return false;
  }
  restoreDrawSavedFoot(myEp, myDrawEp, fromDrawbar, r.message);
  await finishZoneMutation(myEp);
  return true;
}
async function finishEditDivider() {
  if (!guardDrawFloorReady() || !editDividerId) return;
  if (polyPts.length < 2) { await uiAlert('Need at least 2 points to save a divider.'); return; }
  const myDrawEp = drawEpoch, fromDrawbar = isFocusInDrawbar();
  let ok = false;
  await withZoneOp(`zone:divider:${editDividerId}`, () => withBusy('draw_save_btn', async () => { ok = await saveEditedDivider(myDrawEp, fromDrawbar); }));
  if (!ok) restoreSaveBtnFocusIfLost(fromDrawbar);
}
async function finishPoly() {
  if (mode === 'edit_divider') { await finishEditDivider(); return; }
  if (mode === 'draw_divider') { await finishDivider(); return; }
  if (!guardDrawFloorReady()) return;
  if (polyPts.length < 3) { await uiAlert('Need at least 3 points to save a zone.'); return; }
  const myDrawEp = drawEpoch, fromDrawbar = isFocusInDrawbar();
  let ok = true;
  await withBusy('draw_save_btn', async () => { ok = await saveDrawnZone(myDrawEp, fromDrawbar); });
  if (!ok) restoreSaveBtnFocusIfLost(fromDrawbar);
}
async function toggleKeepout(id) {
  const myEp = pollEpoch;
  await withZoneOp(`zone:keepout:${id}`, async () => {
    const r = await callApi(`api/zones/keepout/${encodeURIComponent(id)}/toggle`, {}, 'POST', { epoch: myEp });
    if (!r || r.success === false) return;
    await finishZoneMutation(myEp, keepoutSyncWarnMsg(r));
  });
}
function floorChangedAbort(myEp) {
  if (myEp === pollEpoch) return false;
  setFoot('Floor changed; action cancelled.');
  return true;
}
function warnKeepoutSync(r, myEp = pollEpoch) {
  if (myEp !== pollEpoch) return;
  const msg = keepoutSyncWarnMsg(r);
  if (msg) showToast(msg);
}
async function finishZoneDel(r, myEp) {
  if (r && r.success !== false) { await finishZoneMutation(myEp, keepoutSyncWarnMsg(r)); return; }
  if (r?.status === 404 && myEp === pollEpoch) { clearPlanOverlays(); await refreshZonesSafe(myEp); }
}
async function delKeepout(id) {
  const myEp = pollEpoch;
  if (!(await uiConfirm('Delete this Keep-Out zone?')) || floorChangedAbort(myEp)) return;
  await withZoneOp(`zone:keepout:${id}`, async () => {
    await finishZoneDel(await callApi(`api/zones/keepout/${encodeURIComponent(id)}`, null, 'DELETE', { epoch: myEp }), myEp);
  });
}
async function toggleBrushOff(id) {
  const myEp = pollEpoch;
  await withZoneOp(`zone:brush_off:${id}`, async () => {
    const r = await callApi(`api/zones/brush_off/${encodeURIComponent(id)}/toggle`, {}, 'POST', { epoch: myEp });
    if (!r || r.success === false) return;
    await finishZoneMutation(myEp);
  });
}
async function delBrushOff(id) {
  const myEp = pollEpoch;
  if (!(await uiConfirm('Delete this Brush-Off zone?')) || floorChangedAbort(myEp)) return;
  await withZoneOp(`zone:brush_off:${id}`, async () => {
    await finishZoneDel(await callApi(`api/zones/brush_off/${encodeURIComponent(id)}`, null, 'DELETE', { epoch: myEp }), myEp);
  });
}
async function submitRoomRename(id, name, color = '', myEp = pollEpoch) {
  const payload = color ? { name, color } : { name };
  const r = await callApi(`api/zones/rooms/${encodeURIComponent(id)}/rename`, payload, 'POST', { epoch: myEp });
  if (r && r.success !== false) await refreshZonesIfSameFloor(myEp);
}
async function renameRoom(id, curName, curColor = '') {
  const myEp = pollEpoch;
  const res = await uiPromptRoom('Room name & color:', curName || '', curColor);
  if (!res || typeof res.name !== 'string' || !res.name.trim() || floorChangedAbort(myEp)) return;
  const col = normalizeHexColor(res.color, '');
  await withZoneOp(`zone:room:${id}`, () => submitRoomRename(id, res.name.trim(), col, myEp));
}
async function delDivider(id) {
  const myEp = pollEpoch;
  if (!(await uiConfirm('Delete this room divider and re-partition rooms?')) || floorChangedAbort(myEp)) return;
  await withZoneOp(`zone:divider:${id}`, async () => {
    await finishZoneDel(await callApi(`api/zones/dividers/${encodeURIComponent(id)}`, null, 'DELETE', { epoch: myEp }), myEp);
  });
}
function recordOverlayVersions(res) {
  if (res?.zones_version != null && Number.isFinite(Number(res.zones_version))) {
    overlayZonesVer = Number(res.zones_version);
    lastZonesVer = Math.max(lastZonesVer, overlayZonesVer);
  }
  if (res?.preview_gen != null && Number.isFinite(Number(res.preview_gen))) {
    lastPreviewGen = Math.max(lastPreviewGen, Number(res.preview_gen));
  }
}
function handleStalePlanRes(msg) {
  clearPlanOverlays();
  draw();
  setPlanStatsLive('polite');
  setFoot(msg);
}
function applyPreviewResponse(res) {
  if (res?.stale === true) { handleStalePlanRes('Zones or settings changed; route preview discarded.'); return; }
  if (!res || res.success === false) {
    clearPreviewStats();
    setPlanStatsLive('polite');
    setFoot(res?.message || 'Route preview failed.');
    return;
  }
  if (!Array.isArray(res.segments) || !res.segments.length) {
    preview = null; manualPreview = false; simPath = null; clearPreviewStats();
    setFoot('No reachable cleaning path found for the selected rooms.');
    draw();
    return;
  }
  recordOverlayVersions(res);
  preview = res; manualPreview = true; simPath = null;
  clearPreviewStats();
  setFoot('Route preview updated on map.');
  draw();
}
function isRobotBusyForNav() {
  return isMissionBusyForCalib(st.mission?.state) || isMappingStackMode(st.stack_mode) || !!st.docking_active || isCalibOn() || bridgeOpBusy();
}
function isRobotBusyForPlan() {
  return isRobotBusyForNav() || st.nav_state === 'navigating';
}
function isPlanOverlayStale(mySeq, myEp) {
  return mySeq !== planOverlaySeq || myEp !== pollEpoch || isRobotBusyForPlan();
}
function setPlanStatsLive(live) {
  const ps = document.getElementById('preview_stats');
  if (ps) ps.setAttribute?.('aria-live', live);
}
function setPlanStatsMsg(msg, live = 'polite') {
  const ps = document.getElementById('preview_stats');
  if (!ps) return;
  ps.setAttribute?.('aria-live', live);
  ps.innerText = msg;
}
function clearPlanElapsedTimer() {
  if (planElapsedTimer) { clearInterval(planElapsedTimer); planElapsedTimer = null; }
}
function abortActivePlanReq() {
  clearPlanElapsedTimer();
  setPlanStatsLive('polite');
  const req = activePlanReq;
  activePlanReq = null;
  planBusyKind = '';
  if (req?.timerId) clearTimeout(req.timerId);
  if (req?.ctrl) req.ctrl.abort();
}
function tickPlanElapsed(req, startMsg, t0) {
  if (activePlanReq !== req) return;
  setPlanStatsMsg(`${startMsg} (${Math.floor((Date.now() - t0) / 1000)}s)`, 'off');
}
function startPlanWait(btnId, waitLabel, startMsg, req) {
  const btn = document.getElementById(btnId);
  const orig = btn ? btn.innerText : '';
  if (btn) { btn.innerText = waitLabel; btn.setAttribute?.('aria-busy', 'true'); }
  const t0 = Date.now();
  if (req) req.startMsg = startMsg;
  setPlanStatsMsg(startMsg, 'polite');
  setFoot(startMsg);
  if (typeof setInterval === 'function') {
    planElapsedTimer = setInterval(() => tickPlanElapsed(req, startMsg, t0), 1000);
  }
  return orig;
}
function restorePlanBtn(btnId, origLabel) {
  const btn = document.getElementById(btnId);
  if (!btn) return;
  if (origLabel) btn.innerText = origLabel;
  btn.setAttribute?.('aria-busy', 'false');
}
function finishPlanWait(btnId, origLabel, req) {
  restorePlanBtn(btnId, origLabel);
  if (activePlanReq !== req) return;
  clearPlanElapsedTimer();
  setPlanStatsLive('polite');
  planBusyKind = '';
  activePlanReq = null;
}
function makePlanAbortCtrl() {
  const ctrl = typeof AbortController === 'function' ? new AbortController() : null;
  const req = { ctrl, timedOut: false, timerId: null };
  if (ctrl) req.timerId = setTimeout(() => { req.timedOut = true; ctrl.abort(); }, 90000);
  activePlanReq = req;
  return req;
}
function isPlanReqOwnedOrIdle(req) {
  return !planBusyKind || activePlanReq === req;
}
function clearStalePlanFoot(req, myEp) {
  if (myEp === pollEpoch && isPlanReqOwnedOrIdle(req) && isFootShowingStartMsg(req)) setFoot('Path planning cancelled.');
}
function clearSuppressedTimeoutUi(req, mySeq, myEp) {
  if (mySeq === planOverlaySeq && isPlanReqOwnedOrIdle(req) && !activeMissionStatsShown) clearPreviewStats();
  clearStalePlanFoot(req, myEp);
}
function planTimeoutSuppressed(mySeq) {
  return mySeq !== planOverlaySeq || isRobotBusyForPlan() || activeMissionStatsShown;
}
function showPlanTimeout(req, mySeq, myEp) {
  if (myEp !== pollEpoch) return;
  if (planTimeoutSuppressed(mySeq)) { clearSuppressedTimeoutUi(req, mySeq, myEp); return; }
  const msg = 'Path planning timed out after 90s.';
  setPlanStatsMsg(msg, 'polite');
  setFoot(msg);
  showToast(msg);
}
function isFootShowingStartMsg(req) {
  const el = document.getElementById('foot');
  return Boolean(el && req?.startMsg && el.innerText === req.startMsg);
}
function canShowPlanCancel(req, myEp) {
  return myEp === pollEpoch && isPlanReqOwnedOrIdle(req) && !isRobotBusyForPlan() && !activeMissionStatsShown;
}
function applyPlanCancel(req, isCurSeq) {
  if (isCurSeq) clearPreviewStats();
  if (isCurSeq || isFootShowingStartMsg(req)) setFoot('Path planning cancelled.');
}
function handlePlanAbort(req, mySeq, myEp) {
  if (myEp === pollEpoch && isPlanReqOwnedOrIdle(req)) setPlanStatsLive('polite');
  if (req?.timedOut) { showPlanTimeout(req, mySeq, myEp); return; }
  if (!canShowPlanCancel(req, myEp)) { clearStalePlanFoot(req, myEp); return; }
  applyPlanCancel(req, mySeq === planOverlaySeq);
}
function surfacePlanApiFeedback(url, res) {
  if (!res || res.stale === true) return false;
  if (res.success === false) {
    const m = formatFailMsg(url, res);
    clearPreviewStats(); setPlanStatsLive('polite'); setFoot(m); showToast(m);
    return true;
  }
  if (res.message) setFoot(res.message);
  return false;
}
async function execPlanRequest(url, req, applyFn) {
  const mySeq = ++planOverlaySeq, myEp = pollEpoch;
  const reqOpts = req.ctrl ? { signal: req.ctrl.signal, silentToast: true } : { silentToast: true };
  const res = await callApi(url, { zone_ids: Array.from(selectedRooms) }, 'POST', reqOpts);
  if (res?.aborted) { handlePlanAbort(req, mySeq, myEp); return; }
  if (activePlanReq !== req || isPlanOverlayStale(mySeq, myEp)) return;
  if (!surfacePlanApiFeedback(url, res)) applyFn(res);
}
async function runPlanAction(btnId, kind, waitLabel, startMsg, url, applyFn) {
  if (busyIds.has(btnId) || planBusyKind) return;
  planBusyKind = kind;
  const req = makePlanAbortCtrl();
  const orig = startPlanWait(btnId, waitLabel, startMsg, req);
  await withBusy(btnId, async () => {
    try {
      await execPlanRequest(url, req, applyFn);
    } finally {
      if (req.timerId) clearTimeout(req.timerId);
      finishPlanWait(btnId, orig, req);
    }
  });
}
async function previewClean() {
  await runPlanAction('btn_preview', 'preview', 'Previewing...', 'Computing route preview...', 'api/preview_coverage', applyPreviewResponse);
}
function formatSimSummary(sm) {
  const dur = Math.round(Number(sm.dur_s || 0));
  const mins = Math.floor(dur / 60), secs = dur % 60;
  return `Est. ${mins}m ${secs}s · ${sm.dist_m || 0} m · ${sm.collisions || 0} collisions · ${sm.sim_mean_cm || 0} cm avg error`;
}
function hasNonEmptyArray(val) {
  return Array.isArray(val) && val.length > 0;
}
function commitSimResult(res) {
  recordOverlayVersions(res);
  if (res.preview) { preview = res.preview; manualPreview = true; }
  simPath = res.sim_path;
  setPlanStatsMsg(formatSimSummary(res.summary || {}), 'polite');
  setFoot('Simulation overlay rendered on map.');
  draw();
}
function applySimResponse(res) {
  if (res?.stale === true) { handleStalePlanRes('Zones or settings changed; simulation discarded.'); return; }
  if (!res || res.success === false) {
    clearPreviewStats(); setPlanStatsLive('polite');
    setFoot(res?.message || 'Simulation failed.');
    return;
  }
  if (!hasNonEmptyArray(res.sim_path)) {
    preview = null; simPath = null; clearPreviewStats();
    setFoot('No reachable cleaning path found to simulate.'); draw();
    return;
  }
  commitSimResult(res);
}
async function simClean() {
  await runPlanAction('btn_sim', 'sim', 'Simulating...', 'Running kinematic simulation...', 'api/simulate_plan', applySimResponse);
}
function applyCleanDispatchSuccess(res) {
  abortActivePlanReq();
  planOverlaySeq++;
  preview = null; manualPreview = false; simPath = null;
  if (res.stats?.waypoint_count != null) {
    cleanDispatchEpoch++;
    activeMissionStatsShown = true;
    setPlanStatsMsg(`Cleaning ${res.stats.waypoint_count} waypoints`, 'polite');
    return;
  }
  clearPreviewStats();
}
async function dispatchCleanRequest(all) {
  const quiet = !!document.getElementById('quiet_test_cb')?.checked;
  const res = await callApi('api/clean_zones', { zone_ids: all ? null : Array.from(selectedRooms), vacuum: !quiet, brush: !quiet, dock_after: true });
  const ok = Boolean(res && res.success !== false && (res.success === true || res.stats != null));
  if (ok) applyCleanDispatchSuccess(res);
}
async function startClean(all) {
  if (!all && selectedRooms.size === 0) {
    setFoot('Select at least one room before starting Clean Selected.');
    return;
  }
  await withBusy(all ? 'btn_clean_all' : 'btn_clean_sel', () => dispatchCleanRequest(all));
}

function syncSelectAllBox() {
  const sa = document.getElementById('rooms_select_all');
  if (!sa) return;
  const total = cleanZoneItems(zones.cleaning_zones).length, sel = selectedRooms.size;
  sa.checked = total > 0 && sel === total;
  sa.indeterminate = sel > 0 && sel < total;
  sa.parentElement?.classList?.toggle('disabled', total === 0);
}
function toggleAllRooms(checked) {
  highlightedItem = null;
  clearStalePlanOnRoomChange();
  selectedRooms.clear();
  if (checked) cleanZoneItems(zones.cleaning_zones).forEach(z => selectedRooms.add(z.id));
  renderLists(); syncButtonStates(); draw();
}
function explicitRoomColor(z, used) {
  const raw = normalizeHexColor(z && z.color, '');
  return (raw && (z.color_custom || !used.has(raw))) ? raw : '';
}
function distinctRoomColor(z, idx, used) {
  const explicit = explicitRoomColor(z, used);
  if (explicit) { used.add(explicit); return explicit; }
  const pick = ROOM_PALETTE.find(c => !used.has(c)) || ROOM_PALETTE[idx % ROOM_PALETTE.length];
  used.add(pick);
  return pick;
}
function roomHasAnchor(z) {
  return isFinitePair(z?.label_xy) || finitePts(z?.polygon).length > 0;
}
function roomDistIfAnchored(z, pt) {
  if (!roomHasAnchor(z)) return Infinity;
  const c = roomLabelXY(z);
  return Math.hypot(c[0] - pt[0], c[1] - pt[1]);
}
function nearestRoomToPoint(pt) {
  const list = cleanZoneItems(zones.cleaning_zones);
  const inside = list.find(z => { const pts = finitePts(z.polygon); return pts.length >= 3 && pointInPoly(pt[0], pt[1], pts); });
  if (inside) return inside;
  let best = null, bestD = Infinity;
  for (const z of list) {
    const d = roomDistIfAnchored(z, pt);
    if (d < bestD) { bestD = d; best = z; }
  }
  return best;
}
function segLen(a, b) {
  return Math.hypot(b[0] - a[0], b[1] - a[1]);
}
function longestSegment(pts) {
  if (!Array.isArray(pts) || pts.length < 2) {
    const pt = pts?.[0] || [0, 0];
    return [pt, pt];
  }
  let best = [pts[0], pts[1]];
  for (let i = 2; i < pts.length; i++) {
    if (segLen(pts[i - 1], pts[i]) > segLen(best[0], best[1])) best = [pts[i - 1], pts[i]];
  }
  return best;
}
function dividerPairAtDist(mx, my, nx, ny, dist) {
  const a = nearestRoomToPoint([mx + nx * dist, my + ny * dist]);
  const b = nearestRoomToPoint([mx - nx * dist, my - ny * dist]);
  if (!a || !b || a.id === b.id) return null;
  const pair = [trimOrFallbackFloor(a.name, a.id), trimOrFallbackFloor(b.name, b.id)].sort((x, y) => String(x).localeCompare(String(y)));
  return `${pair[0]} \u2194 ${pair[1]}`;
}
function dividerLabel(dv, idx) {
  const pts = finitePts(dv?.points);
  const [p0, p1] = longestSegment(pts.length ? pts : [[0, 0]]);
  const mx = 0.5 * (p0[0] + p1[0]), my = 0.5 * (p0[1] + p1[1]);
  const dx = p1[0] - p0[0], dy = p1[1] - p0[1], len = Math.hypot(dx, dy) || 1;
  const nx = -dy / len, ny = dx / len;
  return dividerPairAtDist(mx, my, nx, ny, 0.25) || dividerPairAtDist(mx, my, nx, ny, 0.6) || `Divider ${idx + 1}`;
}

function isButtonClickTarget(target) {
  if (!target) return false;
  if (String(target.tagName || '').toUpperCase() === 'BUTTON') return true;
  return typeof target.closest === 'function' && !!target.closest('button');
}
function onSelectableKeydown(ev, kind, id) {
  if (isButtonClickTarget(ev?.target)) return;
  if (ev.key === 'Enter' || ev.key === ' ') {
    ev.preventDefault?.();
    toggleHighlight(kind, id);
  }
}
function bindSelectableLabel(lbl, kind, id, text) {
  const hl = isHighlighted(kind, id);
  lbl.className = 'row-lbl';
  lbl.textContent = text;
  lbl.setAttribute('role', 'button');
  lbl.setAttribute('tabindex', '0');
  lbl.setAttribute('aria-pressed', String(hl));
  lbl.setAttribute('data-focus-key', `${kind}:${id}`);
  lbl.onclick = (ev) => { ev?.stopPropagation?.(); toggleHighlight(kind, id); };
  lbl.onkeydown = (ev) => onSelectableKeydown(ev, kind, id);
}
function bindSelectableRow(d, kind, id) {
  d.className = isHighlighted(kind, id) ? 'item selectable highlighted' : 'item selectable';
  d.onclick = (ev) => { if (!isButtonClickTarget(ev?.target)) toggleHighlight(kind, id); };
}
function makeRoomRow(z, color) {
  const label = trimOrFallbackFloor(z.name, z.id);
  const d = document.createElement('div'); d.className = selectedRooms.has(z.id) ? 'item selected' : 'item';
  const lbl = document.createElement('label');
  const cb = document.createElement('input'); cb.type = 'checkbox'; cb.checked = selectedRooms.has(z.id);
  cb.setAttribute('data-focus-key', `room:${z.id}`);
  cb.onchange = () => toggleRoomSelection(z.id);
  const dot = document.createElement('span'); dot.className = 'dot'; dot.style.background = color;
  lbl.appendChild(cb); lbl.appendChild(dot);
  lbl.appendChild(document.createTextNode(z.area_m2 ? `${label} (${z.area_m2}m\u00b2)` : label));
  const btn = document.createElement('button'); btn.className = 'sm'; btn.textContent = 'Rename';
  btn.setAttribute('aria-label', `Rename ${label}`);
  btn.title = 'Rename room and choose color';
  btn.setAttribute('data-focus-key', `room:${z.id}:rename`);
  btn.onclick = () => renameRoom(z.id, label, color);
  d.appendChild(lbl); d.appendChild(btn);
  return d;
}
function makeSvgEl(tag) {
  return typeof document.createElementNS === 'function'
    ? document.createElementNS('http://www.w3.org/2000/svg', tag)
    : document.createElement(tag);
}
function makeTrashIcon() {
  const svg = makeSvgEl('svg');
  svg.setAttribute('class', 'icon-svg');
  svg.setAttribute('viewBox', '0 0 24 24');
  svg.setAttribute('width', '16');
  svg.setAttribute('height', '16');
  svg.setAttribute('fill', 'none');
  svg.setAttribute('stroke', 'currentColor');
  svg.setAttribute('stroke-width', '2');
  svg.setAttribute('stroke-linecap', 'round');
  svg.setAttribute('stroke-linejoin', 'round');
  svg.setAttribute('aria-hidden', 'true');
  const path = makeSvgEl('path');
  path.setAttribute('d', 'M3 6h18M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2m3 0-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6m5 5v6m4-6v6');
  svg.appendChild(path);
  return svg;
}
function makeDividerRow(dv, idx) {
  const d = document.createElement('div');
  bindSelectableRow(d, 'divider', dv.id);
  const sp = document.createElement('span');
  bindSelectableLabel(sp, 'divider', dv.id, dividerLabel(dv, idx));
  const ebtn = document.createElement('button');
  ebtn.className = (mode === 'edit_divider' && editDividerId === dv.id) ? 'active sm' : 'sm';
  ebtn.textContent = 'Edit';
  ebtn.title = 'Edit divider points';
  ebtn.setAttribute('aria-label', `Edit divider ${sp.textContent}`);
  ebtn.setAttribute('data-focus-key', `divider:${dv.id}:edit`);
  ebtn.onclick = () => startEditDivider(dv.id);
  const btn = document.createElement('button'); btn.className = 'danger sm icon-btn';
  btn.title = 'Delete divider';
  btn.setAttribute('aria-label', `Delete divider ${sp.textContent}`);
  btn.setAttribute('data-focus-key', `divider:${dv.id}:del`);
  btn.appendChild(makeTrashIcon());
  btn.onclick = () => delDivider(dv.id);
  d.appendChild(sp); d.appendChild(ebtn); d.appendChild(btn);
  return d;
}
const ASCII_WS_SET = new Set([' ', '\t', '\r', '\n', '\f', '\v']);
function trimAsciiWs(val) {
  let lo = 0, hi = val.length;
  while (lo < hi && ASCII_WS_SET.has(val[lo])) lo++;
  while (hi > lo && ASCII_WS_SET.has(val[hi - 1])) hi--;
  return val.slice(lo, hi);
}
const FALSE_ENABLED_STRS = new Set(['', '0', 'false', 'no', 'off']);
const NON_FINITE_STR_RE = /^[+-]?(?:inf(?:inity)?|nan)$/;
const RADIX_BASES = { '0x': 16, '0b': 2, '0o': 8 };
const RADIX_DIGITS = {
  16: /^[0-9a-f]+(?:_[0-9a-f]+)*$/,
  2: /^[01]+(?:_[01]+)*$/,
  8: /^[0-7]+(?:_[0-7]+)*$/,
};
const DEC_NUM_RE = /^[+-]?(?:[0-9]+(?:_[0-9]+)*(?:\.(?:[0-9]+(?:_[0-9]+)*)?)?|\.[0-9]+(?:_[0-9]+)*)(?:e[+-]?[0-9]+(?:_[0-9]+)*)?$/;
function parseRadixEnabled(norm) {
  const stripped = norm.replace(/^[+-]/, '');
  const base = RADIX_BASES[stripped.slice(0, 2)];
  if (!base) return null;
  const rawBody = stripped.slice(2);
  if (!RADIX_DIGITS[base].test(rawBody)) return true;
  return Number.parseInt(rawBody.replace(/_/g, ''), base) !== 0;
}
function isStrEnabled(val) {
  const norm = trimAsciiWs(val).toLowerCase();
  if (FALSE_ENABLED_STRS.has(norm) || NON_FINITE_STR_RE.test(norm)) return false;
  const rad = parseRadixEnabled(norm);
  if (rad !== null) return rad;
  if (!DEC_NUM_RE.test(norm)) return true;
  const n = Number(norm.replace(/_/g, ''));
  return Number.isFinite(n) && n !== 0;
}
function isObjEnabled(val) {
  return Array.isArray(val) ? val.length > 0 : (typeof val === 'object' ? Object.keys(val).length > 0 : Boolean(val));
}
function isValEnabled(val) {
  if (val == null || typeof val === 'boolean') return Boolean(val);
  if (typeof val === 'number') return Number.isFinite(val) && val !== 0;
  return typeof val === 'string' ? isStrEnabled(val) : isObjEnabled(val);
}
function isZoneEnabled(z) {
  if (!z || typeof z !== 'object' || Array.isArray(z)) return false;
  return Object.prototype.hasOwnProperty.call(z, 'enabled') ? isValEnabled(z.enabled) : true;
}
function toggleZoneListKey(kind) {
  return kind === 'brush_off' ? 'brush_off_zones' : 'keepout_zones';
}
async function submitToggleZoneRename(kind, id, name, myEp = pollEpoch) {
  const cur = cleanZoneItems(zones[toggleZoneListKey(kind)]).find(z => z.id === id);
  if (!cur) { setFoot('Zone no longer exists.'); return; }
  const url = kind === 'brush_off' ? 'api/zones/brush_off' : 'api/zones/keepout';
  const r = await callApi(url, { id: cur.id, name, update_only: true }, 'POST', { epoch: myEp });
  if (r && r.success !== false) await refreshZonesIfSameFloor(myEp, keepoutSyncWarnMsg(r));
}
async function renameToggleZone(kind, item, fallbackName) {
  const myEp = pollEpoch;
  const nm = await uiPrompt(`${fallbackName} name:`, item.name || fallbackName);
  if (!nm || !nm.trim() || floorChangedAbort(myEp)) return;
  await withZoneOp(`zone:${kind}:${item.id}`, () => submitToggleZoneRename(kind, item.id, nm.trim(), myEp));
}
function makeToggleZoneRow(item, fallbackName, kind, onToggle, onDel) {
  const d = document.createElement('div');
  bindSelectableRow(d, kind, item.id);
  const on = isZoneEnabled(item), label = trimOrFallbackFloor(item.name, fallbackName);
  const nm = document.createElement('span');
  bindSelectableLabel(nm, kind, item.id, label);
  const rbtn = document.createElement('button'); rbtn.className = 'sm'; rbtn.textContent = 'Rename';
  rbtn.setAttribute('aria-label', `Rename ${label}`);
  rbtn.setAttribute('data-focus-key', `${kind}:${item.id}:rename`);
  rbtn.onclick = () => renameToggleZone(kind, item, fallbackName);
  const tbtn = document.createElement('button'); tbtn.className = on ? 'ok sm' : 'sm'; tbtn.textContent = on ? 'ON' : 'OFF';
  tbtn.setAttribute('aria-label', `${on ? 'Disable' : 'Enable'} ${label} (${on ? 'ON' : 'OFF'})`);
  tbtn.setAttribute('data-focus-key', `${kind}:${item.id}:toggle`);
  tbtn.onclick = () => onToggle(item.id);
  const dbtn = document.createElement('button'); dbtn.className = 'danger sm icon-btn';
  dbtn.title = `Delete ${label}`;
  dbtn.setAttribute('aria-label', `Delete ${label}`);
  dbtn.setAttribute('data-focus-key', `${kind}:${item.id}:del`);
  dbtn.appendChild(makeTrashIcon());
  dbtn.onclick = () => onDel(item.id);
  d.appendChild(nm); d.appendChild(rbtn); d.appendChild(tbtn); d.appendChild(dbtn);
  return d;
}
function makeEmptyHint(text) {
  const el = document.createElement('div');
  el.className = 'list-empty';
  el.textContent = text;
  return el;
}
function renderToggleZoneList(listId, items, fallbackName, kind, onToggle, onDel) {
  const el = document.getElementById(listId);
  const rows = items.length ? items.map(item => makeToggleZoneRow(item, fallbackName, kind, onToggle, onDel)) : [makeEmptyHint(`No ${fallbackName.toLowerCase()} zones`)];
  appendChildren(el, rows);
}
function findByFocusKey(key) {
  if (typeof document.querySelectorAll === 'function') {
    return Array.from(document.querySelectorAll('[data-focus-key]')).find(e => e.getAttribute?.('data-focus-key') === key) || null;
  }
  const safe = (typeof CSS !== 'undefined' && typeof CSS.escape === 'function') ? CSS.escape(key) : key.replace(/["\\]/g, '\\$&');
  return typeof document.querySelector === 'function' ? document.querySelector(`[data-focus-key="${safe}"]`) : null;
}
const FOCUS_KEY_LISTS = { room: 'rooms_list', divider: 'div_list', keepout: 'ko_list', brush_off: 'bo_list' };
function fallbackFocusForKey(key) {
  const prefix = String(key || '').split(':')[0];
  const listEl = FOCUS_KEY_LISTS[prefix] ? document.getElementById(FOCUS_KEY_LISTS[prefix]) : null;
  if (!listEl) return null;
  const firstItem = listEl.querySelector?.('[data-focus-key]');
  return firstItem || listEl.closest?.('details.sec')?.querySelector?.('summary') || null;
}
function restoreFocusedKey(key) {
  if (!key) return;
  (findByFocusKey(key) || fallbackFocusForKey(key))?.focus?.();
}
function updateListCounts(roomList, divList, koList, boList) {
  document.getElementById('rooms_cnt').innerText = roomList.length;
  document.getElementById('div_cnt').innerText = divList.length;
  document.getElementById('ko_cnt').innerText = koList.length;
  document.getElementById('bo_cnt').innerText = boList.length;
}
function renderRoomListRows(roomList, usedCols) {
  const rows = roomList.length
    ? roomList.map((z, idx) => makeRoomRow(z, distinctRoomColor(z, idx, usedCols)))
    : [makeEmptyHint('No rooms mapped yet')];
  appendChildren(document.getElementById('rooms_list'), rows);
}
function renderDividerListRows(divList) {
  const rows = divList.length
    ? divList.map((dv, idx) => makeDividerRow(dv, idx))
    : [makeEmptyHint('No room dividers')];
  appendChildren(document.getElementById('div_list'), rows);
}
function renderLists() {
  const prevKey = document.activeElement?.getAttribute?.('data-focus-key') || '';
  const roomList = cleanZoneItems(zones.cleaning_zones), divList = cleanZoneItems(zones.room_dividers);
  const koList = cleanZoneItems(zones.keepout_zones), boList = cleanZoneItems(zones.brush_off_zones);
  updateListCounts(roomList, divList, koList, boList);
  renderRoomListRows(roomList, new Set());
  syncSelectAllBox();
  renderDividerListRows(divList);
  renderToggleZoneList('ko_list', koList, 'Keep-Out', 'keepout', toggleKeepout, delKeepout);
  renderToggleZoneList('bo_list', boList, 'Brush-Off', 'brush_off', toggleBrushOff, delBrushOff);
  restoreFocusedKey(prevKey);
}

function renderOnboarding() {
  const card = document.getElementById('onboarding_card');
  if (!card) return;
  const unmapped = !!meta && (meta.has_real_map === false || (meta.has_real_map === undefined && meta.width <= 160 && meta.height <= 160 && cleanZoneItems(zones.cleaning_zones).length === 0));
  card.hidden = !unmapped;
}
function formatNavLabel(err) {
  if (err) return 'ERROR';
  return (st.nav_state === 'standby' || !st.nav_state) ? 'Standby' : st.nav_state;
}
const MISSION_STATUS_BADGES = {
  fault: ['Fault', 'warn'],
  error: ['Fault', 'warn'],
  recharging: ['Recharging', 'ok'],
  stopping: ['Stopping', 'warn'],
  running: ['Cleaning', 'ok'],
  paused: ['Paused', 'warn'],
};
function isFaultBadge(ms, err) {
  return Boolean(err || ms === 'fault' || ms === 'error');
}
function modeHeaderBadge() {
  if (activeCalibFlag || st.calib_active || isAutoCalBusy()) return ['Calibrating', 'warn'];
  if (isMappingStackMode(st.stack_mode)) return ['Mapping', 'ok'];
  return st.docking_active ? ['Docking', 'ok'] : null;
}
function isLiveStatus(s) {
  return !!(s?.engaged || s?.passive_mapping);
}
function isRobotDocked(s) {
  if (isLiveStatus(s)) return Boolean(s?.ext_pwr || isRobotCharging(s));
  return st.last_known_ext_pwr === 1 || isRobotCharging(s);
}
function formatHeaderStatus(s, err) {
  const ms = st.mission?.state;
  if (isFaultBadge(ms, err)) return ['Fault', 'warn'];
  const mb = modeHeaderBadge();
  if (mb) return mb;
  if (MISSION_STATUS_BADGES[ms]) return MISSION_STATUS_BADGES[ms];
  if (st.nav_state === 'navigating') return ['Navigating', 'ok'];
  if (isRobotDocked(s)) return ['Docked', 'ok'];
  return s.engaged ? ['Ready', 'ok'] : ['Standby', ''];
}
function isExtPwrZero(v) {
  return v === 0 || v === false;
}
function isRobotCharging(s) {
  if (isLiveStatus(s)) return Boolean(s.charging_active && !isExtPwrZero(s.ext_pwr));
  return st.last_known_charging === 1 && !isExtPwrZero(st.last_known_ext_pwr);
}
function batteryStatusSuffix(s, hideDocked = false) {
  if (isRobotCharging(s)) return ' (Charging)';
  return (!hideDocked && isRobotDocked(s)) ? ' (Docked)' : '';
}
function formatCachedFuelBadge(s, suffix) {
  if (!isFiniteNum(st.last_known_fuel_pct)) return `Battery: --${suffix}`;
  const pfx = (!s.engaged && st.standby_fuel_live) ? '' : 'Last ';
  return `Battery: ${pfx}${Math.round(st.last_known_fuel_pct)}%${suffix}`;
}
function formatBatteryBadge(s, hideDocked = false) {
  const suffix = batteryStatusSuffix(s, hideDocked);
  if (!s.fuel_valid || !isFiniteNum(s.fuel_pct)) return formatCachedFuelBadge(s, suffix);
  return `Battery: ${Math.round(s.fuel_pct)}%${suffix}`;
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
function resolveRawFuelPct(s) {
  if (s.fuel_valid && isFiniteNum(s.raw_fuel_pct)) return s.raw_fuel_pct;
  return isFiniteNum(st.last_known_raw_fuel_pct) ? st.last_known_raw_fuel_pct : null;
}
function focusDiagSummary() {
  const secSum = document.getElementById('sec_diag')?.querySelector?.('summary');
  const menuSum = document.getElementById('menu_settings')?.querySelector?.('summary');
  (secSum || menuSum)?.focus?.();
}
function focusSwitchRetryTarget() {
  const disBtn = document.getElementById('btn_disengage');
  if (disBtn && !disBtn.disabled) { disBtn.focus?.(); return; }
  focusDiagSummary();
}
function openDiagMenu(ev) {
  ev?.stopPropagation?.();
  closeMenus('menu_settings');
  const menu = document.getElementById('menu_settings');
  const sec = document.getElementById('sec_diag');
  if (menu) { menu.open = true; alignMenuBody(menu); }
  if (sec) sec.open = true;
}
function openSwitchRetryPanel(ev) {
  openDiagMenu(ev);
  focusSwitchRetryTarget();
}
function openDiagSummaryPanel(ev) {
  openDiagMenu(ev);
  focusDiagSummary();
}
function makeSwitchWarnBtn() {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'badge warn badge-btn';
  btn.textContent = 'Switch Still On';
  btn.title = 'Nav2 is in standby, but the bridge switch could not be turned off — click to open Diagnostics';
  btn.setAttribute?.('aria-label', 'Switch Still On — open Diagnostics to retry turning off the bridge switch');
  btn.onclick = openSwitchRetryPanel;
  return btn;
}
function headerBadgeKey(statusTxt, statusCls, battTxt, koBad, koMsg, swDirty) {
  return `${statusTxt}|${statusCls}|${battTxt}|${koBad ? koMsg : ''}|${swDirty ? '1' : '0'}`;
}
function ensureStaticBadges(host) {
  if (host._statusBadge && host._battBadge) return;
  host._statusBadge = host._statusBadge || makeBadgeSpan('', '');
  host._battBadge = host._battBadge || makeBadgeSpan('', '');
  appendChildren(host, [host._statusBadge, host._battBadge]);
}
function updateBadgeSpan(el, text, cls) {
  el.textContent = text;
  el.className = cls ? `badge ${cls}` : 'badge';
}
function removeWarnBadge(host, prop) {
  const el = host[prop];
  if (!el) return;
  const hadFocus = document.activeElement === el;
  host.removeChild(el);
  host[prop] = null;
  if (hadFocus) fallbackFocusEl()?.focus?.();
}
function appendKoBadge(host) {
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'badge warn badge-btn';
  btn.textContent = 'Keepout Unsynced';
  btn.onclick = openDiagSummaryPanel;
  if (host._swBtn && typeof host.insertBefore === 'function') host.insertBefore(btn, host._swBtn);
  else host.appendChild(btn);
  return btn;
}
function syncKoBadge(host, b) {
  if (!b.koBad) { removeWarnBadge(host, '_koBadge'); return; }
  host._koBadge = host._koBadge || appendKoBadge(host);
  host._koBadge.title = `${b.koMsg} — click to open Diagnostics`;
  host._koBadge.setAttribute?.('aria-label', `Keepout Unsynced: ${b.koMsg} — open Diagnostics`);
}
function syncSwitchBadge(host, swDirty) {
  if (!swDirty) { removeWarnBadge(host, '_swBtn'); return; }
  if (!host._swBtn) { host._swBtn = makeSwitchWarnBtn(); host.appendChild(host._swBtn); }
}
function headerBadgeState(s, err) {
  const [statusTxt, statusCls] = formatHeaderStatus(s, err);
  const battTxt = formatBatteryBadge(s, statusTxt === 'Docked');
  const koBad = !!(st.keepout_sync && st.keepout_sync.ok === false);
  const koMsg = koBad ? (st.keepout_sync.message || 'Keepout sync failed') : '';
  const swDirty = isBridgeSwitchDirtyStandby();
  const key = headerBadgeKey(statusTxt, statusCls, battTxt, koBad, koMsg, swDirty);
  return { statusTxt, statusCls, battTxt, koBad, koMsg, swDirty, key };
}
function renderHeaderBadges(s, err) {
  const host = document.getElementById('badges');
  if (!host) return;
  const b = headerBadgeState(s, err);
  if (host._badgeKey === b.key && host._statusBadge) return;
  ensureStaticBadges(host);
  updateBadgeSpan(host._statusBadge, b.statusTxt, b.statusCls);
  updateBadgeSpan(host._battBadge, b.battTxt, '');
  syncKoBadge(host, b);
  syncSwitchBadge(host, b.swDirty);
  host._badgeKey = b.key;
}
function rawFuelBadgeText(s, rawPct) {
  const liveRaw = s.fuel_valid && isFiniteNum(s.raw_fuel_pct);
  const pfx = (!liveRaw && !(!s.engaged && st.standby_fuel_live)) ? 'Last Raw Fuel' : 'Raw Fuel';
  return `${pfx}: ${Math.round(rawPct)}%`;
}
function appendKeepoutSyncBadge(nodes) {
  if (st.keepout_sync && st.keepout_sync.ok === false) {
    nodes.push(makeBadgeSpan(st.keepout_sync.message || 'Keepout sync failed', 'warn'));
  }
}
function bridgeStatusLabel(s) {
  if (isBridgeSwitchDirtyStandby()) return 'Switch Still On';
  return s.engaged ? 'Connected' : 'Standby';
}
function bridgeDiagBadge(s) {
  const lbl = bridgeStatusLabel(s);
  const cls = lbl === 'Switch Still On' ? 'warn' : (s.engaged ? 'ok' : '');
  return makeBadgeSpan(`Bridge: ${lbl}`, cls);
}
function renderDiagnosticBadges(s, err) {
  const diagVer = document.getElementById('diag_ver');
  if (diagVer) diagVer.textContent = `v${st.version || '?'}`;
  const diagHost = document.getElementById('diag_badges');
  if (!diagHost) return;
  const nodes = [
    bridgeDiagBadge(s),
    makeBadgeSpan(`Nav: ${formatNavLabel(err)}`, err ? 'warn' : ''),
  ];
  const rawPct = resolveRawFuelPct(s);
  if (rawPct != null) nodes.push(makeBadgeSpan(rawFuelBadgeText(s, rawPct)));
  nodes.push(makeBadgeSpan(`Vac/Brush: ${s.vac_rpm || 0}/${s.brush_rpm || 0} RPM`));
  nodes.push(makeBadgeSpan(formatLdsBadge(s)));
  appendKeepoutSyncBadge(nodes);
  appendChildren(diagHost, nodes);
}
function keepoutSrText() {
  return (st.keepout_sync && st.keepout_sync.ok === false) ? (st.keepout_sync.message || 'Keepout sync failed') : '';
}
function updateSrStatus(s, err) {
  const srEl = document.getElementById('sr_status');
  const navLbl = formatNavLabel(err);
  const brLbl = bridgeStatusLabel(s);
  const koTxt = keepoutSrText();
  const srKey = `${brLbl}|${navLbl}|${err?.code || ''}|${koTxt}`;
  if (!srEl || srKey === lastSrKey) return;
  lastSrKey = srKey;
  const faultTxt = err ? `. Fault: ${err.message || err.code}` : '';
  const koPart = koTxt ? `. Keepout: ${koTxt}` : '';
  srEl.textContent = `Bridge: ${brLbl}. Nav: ${navLbl}${faultTxt}${koPart}.`;
}
function renderBadges(s, err) {
  renderHeaderBadges(s, err);
  renderDiagnosticBadges(s, err);
  updateSrStatus(s, err);
}
function formatMotionText(lm) {
  if (!lm) return '';
  return `Motion: ${lm.smoothness_grade} | dist=${lm.distance_m}m | stops=${lm.stop_count} (${lm.stops_per_min}/min) | stopped=${lm.stopped_pct}%`;
}
function finiteOrZero(v) {
  const n = Number(v);
  return Number.isFinite(n) ? n : 0;
}
function formatErrDetails(err) {
  const q = err.clearances || {}, p = Array.isArray(err.pose) ? err.pose : [];
  return `[${err.code}] ${err.message} | pose=[${finiteOrZero(p[0]).toFixed(2)}, ${finiteOrZero(p[1]).toFixed(2)}] ` +
    `| clr(f/l/r/b)=${q.fwd ?? '-'}/${q.left ?? '-'}/${q.right ?? '-'}/${q.rear ?? '-'}m`;
}
function faultRecoveryHint(err, m) {
  const hay = `${err?.code || ''} ${err?.message || ''} ${m?.message || ''}`.toUpperCase();
  const hit = FAULT_HINTS.find(([key]) => hay.includes(key));
  return hit ? hit[1] : 'Inspect the robot, clear any obstruction, then press Clear Error.';
}
function isMissionFaultState(m) {
  return m.state === 'fault' || m.state === 'error';
}
function setTextIfChanged(id, val) {
  const el = document.getElementById(id);
  if (el && el.innerText !== val) el.innerText = val;
}
function renderErrorBanner(err, m) {
  const eb = document.getElementById('err_banner');
  if (!err && !isMissionFaultState(m)) {
    if (eb.contains?.(document.activeElement)) fallbackFocusEl()?.focus?.();
    eb.style.display = 'none';
    return;
  }
  eb.style.display = 'flex';
  setTextIfChanged('err_txt', err ? formatErrDetails(err) : (m.message || 'Mission fault'));
  setTextIfChanged('err_hint', faultRecoveryHint(err, m));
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
  setTextIfChanged('mission_txt', formatMissionText(m));
  setTextIfChanged('motion_txt', formatMotionText(st.last_motion || null));
  renderErrorBanner(err, m);
}

function finitePts(pts) {
  return Array.isArray(pts) ? pts.filter(isFinitePair) : [];
}
function drawPoly(poly, fill, stroke, dash = [], lineWidth = 2) {
  const pts = finitePts(poly);
  if (pts.length < 2) return;
  ctx.save();
  tracePathPts(pts, p => worldToCanvas(p[0], p[1]), pts.length >= 3);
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
function hasActualPath(m) {
  return Array.isArray(m?.actual_path) && m.actual_path.length > 0;
}
function isCompletedZone(zid, m) {
  return !!zid && Array.isArray(m.completed_zones) && m.completed_zones.includes(zid);
}
function isSegCompleted(seg, m) {
  if (manualPreview || !hasActualPath(m)) return false;
  if (m.state === 'done') return true;
  const [, , ph = '', zid = '', rawSeq = -1] = seg;
  if (isCompletedZone(zid, m)) return true;
  return Boolean(zid && zid === m.active_zone_id && isActiveZoneSegDone(ph, Number(rawSeq), m));
}
function drawCrispImage(img) {
  ctx.save();
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(img, 0, 0, meta.width * S, meta.height * S);
  ctx.restore();
}
function drawBackgroundLayers(m) {
  if (mapImg.complete && mapImg.naturalWidth > 0) drawCrispImage(mapImg);
  if (cleanedImg.complete && cleanedImg.naturalWidth > 0 && Number(m.cleaned_version || 0) > 0) drawCrispImage(cleanedImg);
}
function roomLabelXY(z) {
  if (isFinitePair(z?.label_xy)) return z.label_xy;
  const pts = finitePts(z?.polygon);
  if (!pts.length) return [0, 0];
  return [pts.reduce((a, p) => a + p[0], 0) / pts.length, pts.reduce((a, p) => a + p[1], 0) / pts.length];
}
function colorWithAlpha(col, hexAlpha, fallback) {
  return isHexColor(col) ? (col + hexAlpha) : fallback;
}
function drawOneRoomZone(z, col) {
  const pts = finitePts(z?.polygon);
  if (pts.length < 3) return;
  const sel = selectedRooms.has(z.id);
  const label = trimOrFallbackFloor(z.name, z.id || '');
  if (sel) drawPoly(pts, colorWithAlpha(col, '55', 'rgba(96,165,250,0.33)'), 'rgba(15,23,42,0.85)', [], 4.5);
  drawPoly(pts, sel ? null : colorWithAlpha(col, '22', 'rgba(96,165,250,0.13)'), sel ? '#ffffff' : col, sel ? [] : [4, 4]);
  const [lx, ly] = roomLabelXY({ ...z, polygon: pts });
  const [tx, ty] = worldToCanvas(lx, ly);
  drawUprightText(tx, ty, () => {
    const px = canvasLabelPx(12, 12, 26);
    ctx.font = `bold ${px}px Inter,sans-serif`; ctx.textAlign = 'center';
    ctx.strokeStyle = 'rgba(7,13,24,0.85)'; ctx.lineWidth = Math.max(3, Math.round(px * 0.22)); ctx.strokeText(label, 0, 0);
    ctx.fillStyle = '#e2e8f0'; ctx.fillText(label, 0, 0);
  });
}
function drawDotAtWorld(pt, r) {
  const [x, y] = worldToCanvas(pt[0], pt[1]);
  ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill();
}
function shouldSkipDividerDraw(dv) {
  return !dv || typeof dv !== 'object' || (mode === 'edit_divider' && dv.id === editDividerId);
}
function drawOneDivider(dv) {
  if (shouldSkipDividerDraw(dv)) return;
  const pts = finitePts(dv.points);
  if (pts.length < 2) return;
  const hl = isHighlighted('divider', dv.id);
  ctx.save();
  if (hl) {
    tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
    ctx.setLineDash([]); ctx.strokeStyle = 'rgba(250,204,21,0.55)'; ctx.lineWidth = 9; ctx.stroke();
    tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
    ctx.setLineDash([]); ctx.strokeStyle = 'rgba(15,23,42,0.85)'; ctx.lineWidth = 5; ctx.stroke();
    tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
    ctx.setLineDash([6, 4]); ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 3; ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = '#fde047';
    pts.forEach(pt => drawDotAtWorld(pt, 5.5));
  } else {
    tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
    ctx.setLineDash([]); ctx.strokeStyle = 'rgba(15,23,42,0.65)'; ctx.lineWidth = 4; ctx.stroke();
    tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
    ctx.setLineDash([6, 4]); ctx.strokeStyle = '#facc15'; ctx.lineWidth = 2.5; ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = '#facc15';
    pts.forEach(pt => drawDotAtWorld(pt, 3.5));
  }
  ctx.restore();
}
function drawPolyLabel(poly, label, color) {
  const pts = finitePts(poly);
  if (!label || pts.length < 3) return;
  const cx = pts.reduce((a, p) => a + p[0], 0) / pts.length;
  const cy = pts.reduce((a, p) => a + p[1], 0) / pts.length;
  const [tx, ty] = worldToCanvas(cx, cy);
  drawUprightText(tx, ty, () => {
    const px = canvasLabelPx(10, 10, 20);
    ctx.font = `bold ${px}px Inter,sans-serif`; ctx.textAlign = 'center';
    ctx.strokeStyle = 'rgba(7,13,24,0.85)'; ctx.lineWidth = Math.max(2.5, Math.round(px * 0.22)); ctx.strokeText(label, 0, 0);
    ctx.fillStyle = color; ctx.fillText(label, 0, 0);
  });
}
const TOGGLE_ZONE_STYLES = {
  off: { fill: 'rgba(148,163,184,0.12)', hlFill: 'rgba(148,163,184,0.30)', stroke: '#64748b', dash: [5, 5], lbl: '#94a3b8' },
  keepout: { fill: 'rgba(239,68,68,0.38)', hlFill: 'rgba(239,68,68,0.58)', stroke: '#ef4444', dash: [], lbl: '#fecaca' },
  brush_off: { fill: 'rgba(245,158,11,0.30)', hlFill: 'rgba(245,158,11,0.52)', stroke: '#f59e0b', dash: [6, 4], lbl: '#fde68a' },
};
function toggleZoneVisualStyle(on, isBo, hl) {
  const key = on ? (isBo ? 'brush_off' : 'keepout') : 'off';
  const base = TOGGLE_ZONE_STYLES[key];
  return {
    fill: hl ? base.hlFill : base.fill,
    stroke: hl ? '#ffffff' : base.stroke,
    dash: base.dash,
    lbl: hl ? '#ffffff' : base.lbl,
  };
}
function renderToggleZonePoly(pts, z, kind) {
  const on = isZoneEnabled(z), hl = isHighlighted(kind, z.id);
  const style = toggleZoneVisualStyle(on, kind === 'brush_off', hl);
  if (hl) drawPoly(pts, style.fill, 'rgba(15,23,42,0.85)', [], 5.5);
  drawPoly(pts, hl ? null : style.fill, style.stroke, style.dash, hl ? 3.5 : 2);
  drawPolyLabel(pts, z.name || '', style.lbl);
}
function drawToggleZoneItem(z, kind) {
  const pts = (z && typeof z === 'object') ? finitePts(z.polygon) : [];
  if (pts.length >= 3) renderToggleZonePoly(pts, z, kind);
}
function drawZoneOverlays() {
  const usedCols = new Set();
  cleanZoneItems(zones.cleaning_zones).forEach((z, idx) => drawOneRoomZone(z, distinctRoomColor(z, idx, usedCols)));
  cleanZoneItems(zones.room_dividers).forEach(drawOneDivider);
  cleanZoneItems(zones.keepout_zones).forEach(k => drawToggleZoneItem(k, 'keepout'));
  cleanZoneItems(zones.brush_off_zones).forEach(b => drawToggleZoneItem(b, 'brush_off'));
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
function isValidPreviewSeg(seg) {
  return Array.isArray(seg) && isFinitePair(seg[0]) && isFinitePair(seg[1]);
}
function drawOnePreviewSeg(seg, m, hasActiveNav) {
  if (!isValidPreviewSeg(seg) || isSegCompleted(seg, m) || isSegSupersededByNav(seg, m, hasActiveNav)) return;
  const [x1, y1] = worldToCanvas(seg[0][0], seg[0][1]), [x2, y2] = worldToCanvas(seg[1][0], seg[1][1]);
  const ph = typeof seg[2] === 'string' ? seg[2] : '';
  ctx.setLineDash((ph.startsWith('transit') || ph.endsWith('_rev')) ? [3, 3] : []);
  ctx.strokeStyle = segStrokeColor(ph);
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
}
function drawStrokePath(pts, dash, lw, color) {
  const valid = finitePts(pts);
  if (valid.length < 2) return;
  ctx.save();
  ctx.setLineDash(dash); ctx.lineWidth = lw; ctx.strokeStyle = color;
  tracePathPts(valid, p => worldToCanvas(p[0], p[1]), false);
  ctx.stroke();
  ctx.restore();
}
function drawActualSeg(a, b) {
  if (!isFinitePair(a) || !isFinitePair(b)) return;
  const [x1, y1] = worldToCanvas(a[0], a[1]), [x2, y2] = worldToCanvas(b[0], b[1]);
  const isClean = b[2] === 1 || a[2] === 1;
  ctx.setLineDash(isClean ? [] : [3, 3]);
  ctx.lineWidth = isClean ? 2.2 : 1.3;
  ctx.strokeStyle = isClean ? '#22c55e' : '#64748b';
  ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
}
function hasActiveNavPath(s) {
  return st.nav_state === 'navigating' && Array.isArray(s.active_nav_path) && s.active_nav_path.length >= 2;
}
function drawPreviewSegments(m, hasActiveNav) {
  if (!Array.isArray(preview?.segments)) return;
  ctx.save(); ctx.lineWidth = 1.6;
  preview.segments.forEach(seg => drawOnePreviewSeg(seg, m, hasActiveNav));
  ctx.restore();
}
function drawRouteLayers(s, m) {
  const activeNav = hasActiveNavPath(s);
  drawPreviewSegments(m, activeNav);
  if (activeNav) drawStrokePath(s.active_nav_path, [5, 3], 2.0, '#a855f7');
  drawStrokePath(simPath, [4, 2], 1.8, '#a855f7');
  if (!m.actual_path || m.actual_path.length < 2) return;
  ctx.save();
  for (let i = 1; i < m.actual_path.length; i++) drawActualSeg(m.actual_path[i - 1], m.actual_path[i]);
  ctx.restore();
}
function strokeCasedPath(pts, dash, lw, color) {
  tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
  ctx.setLineDash([]); ctx.strokeStyle = 'rgba(15,23,42,0.75)'; ctx.lineWidth = lw + 2; ctx.stroke();
  tracePathPts(pts, p => worldToCanvas(p[0], p[1]), false);
  ctx.setLineDash(dash); ctx.strokeStyle = color; ctx.lineWidth = lw; ctx.stroke();
}
function drawDividerDraft() {
  ctx.save();
  if (polyPts.length >= 2) strokeCasedPath(polyPts, [6, 4], 2.5, '#facc15');
  if (hoverWorld) strokeCasedPath([polyPts[polyPts.length - 1], hoverWorld], [5, 4], 2.5, '#facc15');
  ctx.setLineDash([]); ctx.fillStyle = '#facc15';
  polyPts.forEach(pt => drawDotAtWorld(pt, 5));
  ctx.restore();
}
function drawPolyHover(strokeCol, dash) {
  if (!hoverWorld || (mode !== 'draw_ko' && mode !== 'draw_bo')) return;
  strokeCasedPath([polyPts[polyPts.length - 1], hoverWorld], dash, 1.8, strokeCol);
  if (polyPts.length < 2) return;
  ctx.globalAlpha = 0.55;
  strokeCasedPath([hoverWorld, polyPts[0]], dash, 1.8, strokeCol);
}
function drawPolyDraft() {
  const isBo = mode === 'draw_bo';
  const strokeCol = isBo ? '#f59e0b' : '#38bdf8';
  const fillCol = isBo ? 'rgba(245,158,11,0.22)' : 'rgba(56,189,248,0.2)';
  const dash = isBo ? [4, 3] : [3, 3];
  drawPoly(polyPts, fillCol, 'rgba(15,23,42,0.75)', [], 4);
  drawPoly(polyPts, null, strokeCol, dash, 2);
  ctx.save(); ctx.fillStyle = strokeCol;
  polyPts.forEach(pt => drawDotAtWorld(pt, 5));
  drawPolyHover(strokeCol, dash);
  ctx.restore();
}
function drawMidpointHandle(a, b) {
  const [ax, ay] = worldToCanvas(a[0], a[1]), [bx, by] = worldToCanvas(b[0], b[1]);
  if (Math.hypot(bx - ax, by - ay) < 18) return;
  const mx = 0.5 * (ax + bx), my = 0.5 * (ay + by);
  ctx.beginPath(); ctx.arc(mx, my, 5.5, 0, Math.PI * 2);
  ctx.fillStyle = '#0f172a'; ctx.fill();
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 1.5; ctx.stroke();
  ctx.beginPath(); ctx.moveTo(mx - 2.8, my); ctx.lineTo(mx + 2.8, my);
  ctx.moveTo(mx, my - 2.8); ctx.lineTo(mx, my + 2.8);
  ctx.strokeStyle = '#e0f2fe'; ctx.lineWidth = 1.4; ctx.stroke();
}
function drawEditVertex(pt, selected) {
  const [x, y] = worldToCanvas(pt[0], pt[1]);
  if (selected) {
    ctx.beginPath(); ctx.arc(x, y, 10, 0, Math.PI * 2);
    ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2.5; ctx.stroke();
  }
  ctx.beginPath(); ctx.arc(x, y, selected ? 7 : 5.5, 0, Math.PI * 2);
  ctx.fillStyle = '#facc15'; ctx.fill();
  ctx.strokeStyle = selected ? '#ffffff' : '#0f172a'; ctx.lineWidth = 2; ctx.stroke();
}
function drawDividerEditDraft() {
  ctx.save();
  strokeCasedPath(polyPts, [6, 4], 3, '#fde047');
  ctx.setLineDash([]);
  for (let i = 0; i < polyPts.length - 1; i++) drawMidpointHandle(polyPts[i], polyPts[i + 1]);
  polyPts.forEach((pt, i) => drawEditVertex(pt, i === selectedVertexIdx));
  ctx.restore();
}
function drawActiveDrawing() {
  if (mode === 'edit_divider' && polyPts.length >= 2) drawDividerEditDraft();
  else if (mode === 'draw_divider' && polyPts.length >= 1) drawDividerDraft();
  else if (polyPts.length) drawPolyDraft();
}
function parseLiveScanAge(s) {
  if (s.scan_age_s === undefined || s.scan_age_s === null) return 0;
  if (typeof s.scan_age_s !== 'number' || !Number.isFinite(s.scan_age_s) || s.scan_age_s < 0) return Infinity;
  return s.scan_age_s;
}
function isLiveScanEnabled() {
  const el = document.getElementById('layer_live_scan_cb');
  return el ? el.checked : showLiveScan;
}
function drawLiveScan(s) {
  if (!isLiveScanEnabled()) return;
  const scanAge = parseLiveScanAge(s);
  if (scanAge > 3.0) return;
  ctx.save();
  ctx.globalAlpha = scanAge > 1.5 ? 0.4 : 1.0;
  ctx.fillStyle = '#38bdf8';
  finitePts(st.scan).forEach(pt => {
    const [sx, sy] = worldToCanvas(pt[0], pt[1]);
    ctx.fillRect(sx - 1.5, sy - 1.5, 3, 3);
  });
  ctx.restore();
}
function normChassisShape(raw) {
  const s = String(raw || meta?.chassis_shape || 'd_shape').toLowerCase();
  if (s === 'round') return 'round';
  return (s === 'rect' || s === 'square' || s === 'rectangle') ? 'rect' : 'd_shape';
}
function traceRectOutline(botPt) {
  const fx = isFiniteNum(meta?.d_front_x) ? meta.d_front_x : 0.165;
  const rr = isFiniteNum(meta?.d_rear_r) ? meta.d_rear_r : 0.165;
  const hw = isFiniteNum(meta?.d_half_w) ? meta.d_half_w : 0.165;
  tracePathPts([[fx, hw], [fx, -hw], [-rr, -hw], [-rr, hw]], botPt, true);
}
function traceRobotOutline(p, botPt, shape) {
  const norm = typeof shape === 'boolean' ? (shape ? 'round' : 'd_shape') : normChassisShape(shape);
  if (norm === 'rect') { traceRectOutline(botPt); return; }
  if (norm !== 'round') { tracePathPts(BOT_HULL_PTS, botPt, true); return; }
  const rawR = meta?.chassis_radius_m;
  const rM = (isFiniteNum(rawR) && rawR > 0) ? rawR : 0.168;
  const [cx, cy] = worldToCanvas(p[0], p[1]);
  const [ex, ey] = botPt([rM, 0]);
  ctx.beginPath(); ctx.arc(cx, cy, Math.max(4, Math.hypot(ex - cx, ey - cy)), 0, Math.PI * 2);
}
function drawRobotHeading(p, botPt) {
  const [rx, ry] = worldToCanvas(p[0], p[1]), [ax, ay] = botPt([0.24, 0.0]);
  ctx.fillStyle = '#ffffff'; ctx.beginPath(); ctx.arc(rx, ry, 2.2, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(ax, ay); ctx.stroke();
}
function makeBotPt(p) {
  const th = p[2] || 0, cth = Math.cos(th), sth = Math.sin(th);
  return (pt) => worldToCanvas(p[0] + pt[0] * cth - pt[1] * sth, p[1] + pt[0] * sth + pt[1] * cth);
}
function drawRobotHull(s) {
  const p = animPose || pickDisplayPose(s), botPt = makeBotPt(p);
  const shape = normChassisShape(meta?.chassis_shape);
  ctx.save();
  traceRobotOutline(p, botPt, shape);
  ctx.fillStyle = '#f43f5e'; ctx.fill();
  ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.5; ctx.stroke();
  if (shape === 'd_shape') {
    tracePathPts(BOT_BRUSH_PTS, botPt, true);
    ctx.fillStyle = '#38bdf8'; ctx.fill();
  }
  drawRobotHeading(p, botPt);
  ctx.restore();
}
function drawPoseDraft() {
  if (!poseDraft) return;
  const p = [poseDraft.x, poseDraft.y, poseDraft.yaw], botPt = makeBotPt(p);
  const [rx, ry] = worldToCanvas(p[0], p[1]), [ax, ay] = botPt([0.32, 0.0]);
  ctx.save();
  traceRobotOutline(p, botPt, normChassisShape(meta?.chassis_shape));
  ctx.fillStyle = 'rgba(56,189,248,0.42)'; ctx.fill();
  ctx.strokeStyle = '#38bdf8'; ctx.lineWidth = 2; ctx.stroke();
  ctx.strokeStyle = '#f8fafc'; ctx.lineWidth = 2.5;
  ctx.beginPath(); ctx.moveTo(rx, ry); ctx.lineTo(ax, ay); ctx.stroke();
  drawUprightText(rx, ry, () => {
    const deg = Math.round((poseDraft.yaw * 180) / Math.PI);
    ctx.fillStyle = '#38bdf8'; ctx.strokeStyle = '#0f172a'; ctx.lineWidth = 2.5;
    ctx.font = 'bold 11px sans-serif'; ctx.textAlign = 'center';
    ctx.strokeText(`${deg}°`, 0, -14); ctx.fillText(`${deg}°`, 0, -14);
  });
  ctx.restore();
}
function drawOutlinesIfEnabled() {
  const outEl = document.getElementById('layer_outlines_cb');
  const outlinesOn = outEl ? outEl.checked : showOutlines;
  if (outlinesOn && Array.isArray(meta.furniture_outlines)) drawFurnitureOutlines(meta.furniture_outlines);
}
function draw() {
  if (!meta) return;
  const s = st.status || {}, m = st.mission || {};
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (viewRotated) { ctx.save(); ctx.translate(cv.width, 0); ctx.rotate(Math.PI / 2); }
  drawBackgroundLayers(m);
  drawOutlinesIfEnabled();
  drawZoneOverlays();
  drawRouteLayers(s, m);
  drawActiveDrawing();
  drawLiveScan(s);
  if (meta.dock) drawDockMarker(meta.dock);
  drawRobotHull(s);
  drawPoseDraft();
  if (viewRotated) ctx.restore();
}

function resetPoseDraftOnPinch() {
  if (!poseDraft) return;
  poseDraft = null;
  if (mode === 'set_pose') setFoot(SET_POSE_HINT);
  draw();
}
function beginPinch(ax, ay, bx, by) {
  const midX = (ax + bx) / 2, midY = (ay + by) / 2;
  pinchStartDist = Math.hypot(bx - ax, by - ay) || 1;
  pinchStartZoom = zoomFactor;
  pinchAnchor = captureZoomAnchor(midX, midY);
  resetPoseDraftOnPinch();
  clearDragPanState();
  suppressClickUntil = Date.now() + 400;
}
function movePinch(ax, ay, bx, by) {
  const midX = (ax + bx) / 2, midY = (ay + by) / 2;
  zoomFactor = clampZoom(pinchStartZoom * (Math.hypot(bx - ax, by - ay) / pinchStartDist), true);
  applyZoomLayout();
  const wr = mapWrap.getBoundingClientRect ? mapWrap.getBoundingClientRect() : null;
  if (pinchAnchor && wr) restoreZoomAnchor({ ...pinchAnchor, viewX: midX - wr.left, viewY: midY - wr.top });
  suppressClickOnce = true;
  suppressClickUntil = Date.now() + 400;
}
function endPinch() {
  const wasPinch = touchPinching || pinchStartDist > 0;
  pinchStartDist = 0; pinchAnchor = null; touchPinching = false;
  if (!wasPinch) return;
  suppressClickOnce = false;
  suppressClickUntil = Date.now() + 400;
}
function resetPointerState() {
  activePointers.clear();
  endPinch();
  pinchResidualTouch = false;
  const hadDraft = !!poseDraft;
  poseDraft = null;
  clearDragPanState();
  suppressClickOnce = false;
  suppressClickUntil = 0;
  if (hadDraft) {
    if (mode === 'set_pose') setFoot(SET_POSE_HINT);
    draw();
  }
}
function isMousePointer(ev) {
  return !ev.pointerType || ev.pointerType === 'mouse';
}
function isSecondaryMouseClick(ev) {
  return isMousePointer(ev) && typeof ev.button === 'number' && ev.button !== 0;
}
function tryStartMidpointDrag(ev, pt, thresh) {
  if (mode !== 'edit_divider') return false;
  const midIdx = findDraftMidpointAt(pt[0], pt[1], thresh);
  if (midIdx < 0) return false;
  const a = polyPts[midIdx], b = polyPts[midIdx + 1];
  insertEditPointAt(midIdx + 1, 0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]));
  dragVertexIdx = midIdx + 1; dragPointerId = ev.pointerId; suppressClickOnce = true;
  cv.setPointerCapture?.(ev.pointerId);
  return true;
}
function tryStartVertexDrag(ev, pt) {
  const thresh = ev.pointerType === 'touch' ? 20 : 12;
  const vIdx = findDraftVertexAt(pt[0], pt[1], thresh);
  if (vIdx < 0) return tryStartMidpointDrag(ev, pt, thresh);
  dragVertexIdx = vIdx; dragPointerId = ev.pointerId; suppressClickOnce = true;
  if (mode === 'edit_divider') { selectedVertexIdx = vIdx; syncDrawButtons(); draw(); }
  cv.setPointerCapture?.(ev.pointerId);
  return true;
}
function startPosePointer(ev, pt) {
  cv.setPointerCapture?.(ev.pointerId);
  suppressClickOnce = true;
  if (poseDraft && poseDraft.phase === 'aim') {
    poseDraft.phase = 'aim_drag';
    poseDraft.pointerId = ev.pointerId;
    aimPoseDraft(pt);
    return;
  }
  const curYaw = Number((animPose || pickDisplayPose(st.status || {}))[2] || 0);
  poseDraft = { x: pt[0], y: pt[1], yaw: curYaw, pointerId: ev.pointerId, phase: 'drag', dragged: false };
  setFoot('Drag (or release and move pointer) to set orientation.');
  draw();
}
function aimPoseDraft(pt) {
  if (!poseDraft || !pt) return;
  const dx = pt[0] - poseDraft.x, dy = pt[1] - poseDraft.y;
  if (Math.hypot(dx, dy) < 0.05) return;
  poseDraft.yaw = Math.atan2(dy, dx);
  if (poseDraft.phase === 'drag') poseDraft.dragged = true;
  draw();
}
function cancelPoseAnimAt(x, y, yaw) {
  if (animRafId) { cancelAnimationFrame(animRafId); animRafId = 0; }
  animFrom = [x, y, yaw]; animPose = [x, y, yaw]; targetPose = [x, y, yaw];
}
function poseCommitBlocked() {
  return !meta || floorSwitchInFlight || deleteOpInFlight || floorReloadDirty || isCalibOn() || isRobotBusyForPlan();
}
function applyPoseDraftResult(x, y, yaw, res, myDrawEp) {
  if (!res || res.success === false) { draw(); return; }
  cancelPoseAnimAt(x, y, yaw);
  if (mode === 'set_pose' && drawEpoch === myDrawEp) setMode('select');
  else draw();
  setFoot(`Pose updated to (${x.toFixed(2)}, ${y.toFixed(2)}, ${Math.round((yaw * 180) / Math.PI)}°).`);
}
async function commitPoseDraft() {
  const draft = poseDraft;
  poseDraft = null;
  if (!draft) return;
  if (poseCommitBlocked()) { setFoot('Cannot set pose while robot or floor is busy.'); draw(); return; }
  const mySeq = ++poseCommitSeq, myEp = pollEpoch, myDrawEp = drawEpoch;
  const x = Number(draft.x.toFixed(3)), y = Number(draft.y.toFixed(3)), yaw = Number(draft.yaw.toFixed(4));
  const res = await callApi('api/initialpose', { x, y, yaw, has_yaw: true });
  if (mySeq === poseCommitSeq && myEp === pollEpoch) applyPoseDraftResult(x, y, yaw, res, myDrawEp);
}
function finishPosePointer(ev) {
  if (!poseDraft || poseDraft.pointerId !== ev.pointerId) return false;
  if (poseDraft.phase === 'drag' && !poseDraft.dragged) {
    poseDraft.phase = 'aim';
    poseDraft.pointerId = null;
    setFoot('Move pointer (or tap & drag) to rotate robot, then click/release to confirm.');
    draw();
    return true;
  }
  void commitPoseDraft();
  return true;
}
function tryStartPan(ev) {
  if (zoomFactor <= 1.01 || !isMousePointer(ev)) return;
  panState = { x: ev.clientX, y: ev.clientY, sl: mapWrap.scrollLeft || 0, st: mapWrap.scrollTop || 0, moved: false };
  panPointerId = ev.pointerId;
  cv.setPointerCapture?.(ev.pointerId);
}
function startSinglePointerAction(ev) {
  const pt = eventWorldXY(ev);
  if (!pt) return;
  if (mode === 'set_pose') { startPosePointer(ev, pt); return; }
  if (!tryStartVertexDrag(ev, pt)) tryStartPan(ev);
}
function maybeStartPointerPinch() {
  if (!touchPinching && activePointers.size >= 2) {
    const [a, b] = Array.from(activePointers.values());
    beginPinch(a.x, a.y, b.x, b.y);
  }
}
function maybeMovePointerPinch() {
  if (touchPinching || activePointers.size < 2) return;
  if (pinchStartDist <= 0) { maybeStartPointerPinch(); return; }
  const [a, b] = Array.from(activePointers.values());
  movePinch(a.x, a.y, b.x, b.y);
}
function handlePointerDown(ev) {
  if (!meta || isSecondaryMouseClick(ev)) return;
  lastPointerType = ev.pointerType || 'mouse';
  activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (touchPinching || activePointers.size >= 2) {
    maybeStartPointerPinch();
    return;
  }
  startSinglePointerAction(ev);
}
function applyPanMove(ev) {
  if (!panState || ev.pointerId !== panPointerId) return;
  const dx = ev.clientX - panState.x, dy = ev.clientY - panState.y;
  if (Math.hypot(dx, dy) <= 6) return;
  panState.moved = true; suppressClickOnce = true;
  mapWrap.scrollLeft = Math.max(0, panState.sl - dx);
  mapWrap.scrollTop = Math.max(0, panState.st - dy);
}
function moveDraggedVertex(ev) {
  const pt = eventWorldXY(ev);
  if (!pt) return;
  polyPts[dragVertexIdx] = [Number(pt[0].toFixed(3)), Number(pt[1].toFixed(3))];
  drawEpoch++;
  suppressClickOnce = true;
  draw();
}
function shouldAimPoseOnMove(ev) {
  return Boolean(poseDraft && (poseDraft.phase === 'aim' || ev.pointerId === poseDraft.pointerId));
}
function handlePointerMove(ev) {
  if (activePointers.has(ev.pointerId)) activePointers.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
  if (touchPinching || activePointers.size >= 2) {
    maybeMovePointerPinch();
    return;
  }
  if (shouldAimPoseOnMove(ev)) { aimPoseDraft(eventWorldXY(ev)); return; }
  if (dragVertexIdx >= 0 && ev.pointerId === dragPointerId && dragVertexIdx < polyPts.length && meta) {
    moveDraggedVertex(ev);
    return;
  }
  applyPanMove(ev);
}
function clearPointerDragPan(pid) {
  if (pid === dragPointerId) { dragVertexIdx = -1; dragPointerId = null; }
  if (pid === panPointerId) { panState = null; panPointerId = null; }
}
function releaseSuppressClick() {
  if (!suppressClickOnce || activePointers.size !== 0) return;
  suppressClickUntil = Date.now() + 400;
  suppressClickOnce = false;
}
function handlePointerUp(ev) {
  if (!activePointers.delete(ev.pointerId)) return;
  if (activePointers.size === 0 || (activePointers.size < 2 && !touchPinching)) endPinch();
  if (finishPosePointer(ev)) { releaseSuppressClick(); return; }
  clearPointerDragPan(ev.pointerId);
  releaseSuppressClick();
}
function maybeCancelPoseDraft(pid) {
  if (!poseDraft || (poseDraft.pointerId !== null && poseDraft.pointerId !== pid)) return false;
  poseDraft = null;
  if (mode === 'set_pose') setFoot(SET_POSE_HINT);
  return true;
}
function handlePointerCancel(ev) {
  if (!activePointers.delete(ev.pointerId)) return;
  if (activePointers.size === 0 || (activePointers.size < 2 && !touchPinching)) endPinch();
  const hadDraft = maybeCancelPoseDraft(ev.pointerId);
  clearPointerDragPan(ev.pointerId);
  releaseSuppressClick();
  if (hadDraft) draw();
}

function resetCalibDisplay() {
  clearCalibTimer();
  hasCalibDraft = false;
  activeCalibFlag = false;
  autoCalActive = false;
  calibManualDirty = false;
  calibModelDirty = false;
  calibLoading = true;
  setCalibStepTexts({});
  ['calib_user_summary', 'calib_summary', 'calib_cpp', 'cal_auto_msg'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.innerText = '';
  });
  const cppEl = document.getElementById('calib_cpp');
  if (cppEl) cppEl.style.display = 'none';
  syncCppTabindex();
  document.getElementById('btn_calib_cpp')?.setAttribute('aria-expanded', 'false');
  const stEl = document.getElementById('calib_status');
  if (stEl) { stEl.innerText = 'Loading calibration...'; stEl.style.color = 'var(--muted)'; }
  setBtnDisabled('btn_calib_apply', true);
}
function clearCalibFlags() {
  calibCancelPending = false;
  calibPreserveErr = false;
  calibPollErrShown = false;
  calibBlockedHintShown = false;
  calibPreserveStatus = false;
  calibPreserveWasBlocked = false;
}
function captureCalibOpener() {
  const act = document.activeElement;
  return (act && act !== document.body && !act.closest?.('#menu_robot') && !act.closest?.('#calib_modal')) ? act : null;
}
function setElInert(el, active) {
  el.inert = active;
  if (active) { el.setAttribute?.('inert', ''); el.setAttribute?.('aria-hidden', 'true'); }
  else { el.removeAttribute?.('inert'); el.removeAttribute?.('aria-hidden'); }
}
function setFallbackModalInert(active) {
  document.body?.classList?.toggle?.('fallback-modal-open', active);
  for (const el of (document.querySelectorAll?.('header, main, #api_banner, #err_banner') || [])) setElInert(el, active);
}
const FALLBACK_MODAL_IDS = ['ui_dialog', 'tuning_modal', 'robot_modal', 'calib_modal'];
function isFallbackDlgOpen(el) {
  return el?.getAttribute?.('data-fallback-open') === '1';
}
function topFallbackModalEl() {
  for (const id of FALLBACK_MODAL_IDS) {
    const el = document.getElementById(id);
    if (isFallbackDlgOpen(el)) return el;
  }
  return null;
}
function isFallbackCalibOpen() {
  return isFallbackDlgOpen(document.getElementById('calib_modal'));
}
function visibleBodyToastBox() {
  const box = document.getElementById('toast_box');
  return (box && !box.hidden && box.parentElement === document.body) ? box : null;
}
function fallbackToastCloseBtn() {
  if (!visibleBodyToastBox()) return null;
  const btn = document.getElementById('btn_toast_close');
  return isFocusableEl(btn) ? btn : null;
}
function isFallbackFocusable(el) {
  if (!isFocusableEl(el)) return false;
  if (String(el?.tagName || '').toUpperCase() !== 'PRE') return true;
  return Number(el.scrollWidth || 0) > Number(el.clientWidth || 0);
}
function fallbackFocusableEls(dlg) {
  if (dlg?.id === 'calib_modal') syncCppTabindex();
  const els = Array.from(dlg?.querySelectorAll?.('button,input,select,textarea,a[href],summary,[tabindex]:not([tabindex="-1"]),pre.mono-box') || []);
  const out = els.filter(isFallbackFocusable);
  const tbtn = fallbackToastCloseBtn();
  if (tbtn && !out.includes(tbtn)) out.push(tbtn);
  return out;
}
function fallbackShiftTabTarget(els, act, inside, tbtn) {
  const first = els[0], last = els[els.length - 1];
  if (!inside || act === first) return last;
  return (tbtn && act === tbtn && els.length > 1) ? els[els.length - 2] : null;
}
function fallbackFwdTabTarget(els, act, inside, tbtn) {
  const first = els[0], last = els[els.length - 1];
  if (!inside || act === last) return first;
  return (tbtn && els.length > 1 && act === els[els.length - 2]) ? tbtn : null;
}
function fallbackTabTarget(ev, els, inside, tbtn = null) {
  const act = document.activeElement;
  return ev.shiftKey ? fallbackShiftTabTarget(els, act, inside, tbtn) : fallbackFwdTabTarget(els, act, inside, tbtn);
}
function trapFallbackModalTab(ev, dlg) {
  const els = fallbackFocusableEls(dlg);
  if (!els.length) { ev.preventDefault?.(); return; }
  const act = document.activeElement;
  const target = fallbackTabTarget(ev, els, els.includes(act), fallbackToastCloseBtn());
  if (target) { ev.preventDefault?.(); target.focus?.(); }
}
function isInsideVisibleToast(target) {
  const box = visibleBodyToastBox();
  if (!box) return false;
  return target === box || !!box.contains?.(target);
}
function isInsideFallbackModal(target, dlg) {
  if (!target || !dlg) return false;
  return target === dlg || !!dlg.contains?.(target) || isInsideVisibleToast(target);
}
function onFallbackModalFocusIn(ev) {
  const dlg = topFallbackModalEl();
  if (!dlg || isInsideFallbackModal(ev?.target, dlg)) return;
  (fallbackFocusableEls(dlg)[0] || dlg)?.focus?.();
}
function syncCppTabindex() {
  const el = document.getElementById('calib_cpp');
  if (!el) return;
  const canScroll = !isElHidden(el) && Number(el.scrollWidth || 0) > Number(el.clientWidth || 0);
  if (canScroll) el.setAttribute?.('tabindex', '0');
  else el.removeAttribute?.('tabindex');
}
function syncFallbackModalStackInert() {
  const top = topFallbackModalEl();
  for (const id of FALLBACK_MODAL_IDS) {
    const el = document.getElementById(id);
    if (el && isFallbackDlgOpen(el)) setElInert(el, Boolean(top && el !== top));
    else if (el) setElInert(el, false);
  }
}
function openFallbackDialog(dlg, focusEl = null, setOpenProp = false) {
  if (setOpenProp) dlg.open = true;
  dlg.style.display = 'block';
  dlg.setAttribute?.('data-fallback-open', '1');
  dlg.setAttribute?.('role', 'dialog');
  dlg.setAttribute?.('aria-modal', 'true');
  if (dlg.id === 'calib_modal') syncCppTabindex();
  setFallbackModalInert(true);
  syncFallbackModalStackInert();
  document.addEventListener?.('focusin', onFallbackModalFocusIn, true);
  (focusEl || fallbackFocusableEls(dlg)[0] || dlg)?.focus?.();
}
function closeFallbackDialog(dlg, clearOpenProp = false) {
  if (clearOpenProp) dlg.open = false;
  dlg.style.display = 'none';
  dlg.removeAttribute?.('data-fallback-open');
  dlg.removeAttribute?.('role');
  dlg.removeAttribute?.('aria-modal');
  syncFallbackModalStackInert();
  if (!topFallbackModalEl()) {
    setFallbackModalInert(false);
    document.removeEventListener?.('focusin', onFallbackModalFocusIn, true);
  }
  restoreToastHost();
}
function showCalibDialog(dlg) {
  if (!dlg) return;
  if (typeof dlg.showModal === 'function') { if (!dlg.open) dlg.showModal(); return; }
  openFallbackDialog(dlg, document.getElementById('btn_calib_close'), false);
}
function hideCalibDialog(dlg) {
  if (!dlg) return;
  if (typeof dlg.close === 'function' && !isFallbackDlgOpen(dlg)) { dlg.close(); return; }
  closeFallbackDialog(dlg, false);
}
function openCalib() {
  if (!calibModalVisible()) calibReturnFocusEl = captureCalibOpener();
  closeMenus();
  calibModalEpoch++;
  clearCalibFlags();
  calibPreReopenInFlight = calibActionsInFlight;
  resetCalibDisplay();
  showCalibDialog(document.getElementById('calib_modal'));
  restoreToastHost();
  syncButtonStates();
  void refreshCalib();
}
function canRestorePreferredFocus(preferred, topModal) {
  if (!isFocusableEl(preferred)) return false;
  if (!topModal || topModal.contains?.(preferred)) return true;
  return isFallbackDlgOpen(topModal) && isInsideVisibleToast(preferred);
}
function menuModalFocusTarget(preferred) {
  if (canRestorePreferredFocus(preferred, activeModalEl())) return preferred;
  const openModal = activeModalFallbackBtn();
  if (isFocusableEl(openModal)) return openModal;
  return document.querySelector?.('#menu_robot > summary') || document.getElementById('m_select');
}
function restoreMenuModalFocus(preferred = null) {
  const act = document.activeElement;
  if (act && act !== document.body && !isElHidden(act)) return;
  menuModalFocusTarget(preferred)?.focus?.();
}
function closeCalib() {
  const retFocus = calibReturnFocusEl;
  calibReturnFocusEl = null;
  calibModalEpoch++;
  calibLoadSeq++;
  clearCalibFlags();
  calibPreReopenInFlight = 0;
  calibLoading = false;
  hideCalibDialog(document.getElementById('calib_modal'));
  clearCalibTimer();
  syncButtonStates();
  renderStatus();
  restoreMenuModalFocus(retFocus);
}
function toggleCpp() {
  const el = document.getElementById('calib_cpp');
  const open = el.style.display === 'none';
  el.style.display = open ? 'block' : 'none';
  syncCppTabindex();
  document.getElementById('btn_calib_cpp')?.setAttribute('aria-expanded', String(open));
}
function formatCalibProgress(c) {
  const ok = Number.isInteger(c.progress) && Number.isInteger(c.total_steps) && c.total_steps > 0 && c.progress >= 0 && c.progress <= c.total_steps;
  return ok ? ` (${c.progress}/${c.total_steps})` : '';
}
function formatCalibIdle(c) {
  if (calibPreReopenInFlight > 0) return ['Waiting for previous request...', 'var(--calib-warn)'];
  const hint = calibBlockedHint(!!st.status?.engaged);
  if (hint) return [hint, 'var(--calib-warn)'];
  return [c.message || 'Ready', 'var(--calib-ok)'];
}
function formatCalibIdleOrActive(c) {
  if (!c.active) return formatCalibIdle(c);
  return [`${c.message || 'Running...'}${formatCalibProgress(c)}`, 'var(--calib-warn)'];
}
function formatCalibStatus(c) {
  if (c.error) return [`ERROR: ${c.error}`, 'var(--calib-err)'];
  return formatCalibIdleOrActive(c);
}
function calibStatusIsBlockedHint(c) {
  return !c.error && !c.active && calibPreReopenInFlight <= 0 && !!calibBlockedHint(!!st.status?.engaged);
}
function shapeLabel(raw) {
  const s = normChassisShape(raw);
  if (s === 'round') return 'Round';
  return s === 'rect' ? 'Square / Rect' : 'D-shape';
}
function formatCalibUserSummary(k) {
  if (!k || !isFiniteNum(k.wheel_base_m)) return '';
  const widthTxt = isFiniteNum(k.d_half_w) ? ` · Width ${(k.d_half_w * 2).toFixed(3)} m` : '';
  return `Saved: ${shapeLabel(k.chassis_shape)} · Wheelbase ${k.wheel_base_m.toFixed(3)} m${widthTxt}`;
}
const CALIB_WALL_COPY = {
  left: ['1. Left Side Flush', "Place the robot's left side flat against a wall.", 'Measure Left'],
  none: ['1. Side Wall (Optional)', 'No side IR wall sensor configured; skip if unused.', 'Measure Side'],
  right: ['1. Right Side Flush', "Place the robot's right side flat against a wall.", 'Measure Right'],
};
function updateCalibWallCopy(k) {
  const ws = String(k?.wall_sensor || meta?.wall_sensor || 'right').toLowerCase();
  calibWallSensor = ws;
  const [title, desc, btnLabel] = CALIB_WALL_COPY[ws] || CALIB_WALL_COPY.right;
  const t = document.getElementById('cal_rw_title');
  const d = document.getElementById('cal_rw_desc');
  const b = document.getElementById('btn_cal_rw');
  if (t) t.innerText = title;
  if (d) d.innerText = desc;
  if (b) b.innerText = btnLabel;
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
  if (dlg.getAttribute?.('data-fallback-open') === '1') return true;
  return typeof dlg.open === 'boolean' ? dlg.open : dlg.style?.display === 'block';
}
function isCalibResActive(c) {
  return Boolean(c && (c.active || c.auto_cal_active === true));
}
function setCalibStepTexts(d) {
  document.getElementById('cal_rw').innerText = d.right_wall ? `${d.right_wall.wall_sensor_zero_mm} mm` : '--';
  document.getElementById('cal_fw').innerText = d.front_wall ? `${d.front_wall.turret_to_front_mm} mm` : '--';
  document.getElementById('cal_bw').innerText = d.rear_wall ? `${d.rear_wall.turret_to_rear_mm} mm` : '--';
  document.getElementById('cal_sp').innerText = d.spin ? `RMS ${d.spin.rms_residual_mm} mm` : '--';
}
function scheduleCalibPoll(active) {
  if (calibTimer) { clearTimeout(calibTimer); calibTimer = null; }
  if (active && calibModalVisible() && !document.hidden) calibTimer = setTimeout(refreshCalib, 800);
}
function shouldKeepCalibStatus(c, opts) {
  if (c.error) return false;
  if (opts.preserveStatus) return true;
  if (calibPollErrShown) return false;
  return Boolean((opts.preserveWhileActive || calibCancelPending || calibPreserveErr) && isCalibResActive(c));
}
function syncCalibStatusIfKept(c, opts) {
  const wasPollErr = calibPollErrShown;
  const keep = shouldKeepCalibStatus(c, opts);
  calibPollErrShown = false;
  if (keep) return true;
  const recoverCancel = wasPollErr && calibCancelPending && isCalibResActive(c) && !c.error;
  calibPreserveErr = !!c.error;
  if (recoverCancel) { setCalibStatusText('Cancelling calibration...', false); return false; }
  const stEl = document.getElementById('calib_status');
  const [txt, col] = formatCalibStatus(c);
  calibBlockedHintShown = calibStatusIsBlockedHint(c);
  stEl.innerText = txt; stEl.style.color = col;
  return false;
}
function syncCalibShapeVisibility(shape) {
  const isRound = normChassisShape(shape) === 'round';
  const rWrap = document.getElementById('cm_wrap_radius');
  if (rWrap) rWrap.hidden = !isRound;
  ['cm_wrap_front', 'cm_wrap_halfw', 'cm_wrap_rear', 'cm_wrap_corner'].forEach((id) => {
    const el = document.getElementById(id);
    if (el) el.hidden = isRound;
  });
}
function setElValue(id, val) {
  const el = document.getElementById(id);
  if (el) el.value = val;
}
function syncManualCalibInputs(k) {
  const shape = normChassisShape(k?.chassis_shape);
  setElValue('cal_shape_select', shape);
  setElValue('cal_wall_select', String(k?.wall_sensor || 'right').toLowerCase());
  MANUAL_KIN_KEYS.forEach((key) => {
    if (isFiniteNum(k?.[key])) setElValue(`cm_${key}`, String(k[key]));
  });
  const cwEl = document.getElementById('cm_lds_is_cw');
  if (cwEl) cwEl.checked = !!k?.lds_is_cw;
  syncCalibShapeVisibility(shape);
}
function fillSelectOpts(sel, items, selectedVal, labelFn) {
  if (!sel) return;
  const opts = items.map((item) => {
    const o = document.createElement('option');
    o.value = item.id;
    o.textContent = labelFn ? labelFn(item) : (item.label || item.name || item.id);
    o.selected = item.id === selectedVal;
    return o;
  });
  appendChildren(sel, opts);
}
function populateCalibModelSelect() {
  const curRobot = currentRobotObj();
  const models = Array.isArray(robotsData.models) ? robotsData.models : [];
  fillSelectOpts(document.getElementById('cal_model_select'), models, curRobot?.model || 'neato_d3_d7');
}
function setModalStatus(id, msg, isErr = false) {
  const el = document.getElementById(id);
  if (!el) return;
  el.innerText = msg;
  el.style.color = isErr ? 'var(--calib-err)' : 'var(--muted)';
  if (isErr) el.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
}
function readBoundAttr(el, name) {
  const raw = el.getAttribute ? el.getAttribute(name) : el[name];
  return (raw === '' || raw == null) ? null : Number(raw);
}
function checkNumBounds(el, val, label) {
  const lo = readBoundAttr(el, 'min');
  if (lo !== null && val < lo) return `${label} must be >= ${lo}.`;
  const hi = readBoundAttr(el, 'max');
  if (hi !== null && val > hi) return `${label} must be <= ${hi}.`;
  return '';
}
function validateNumInput(el, label) {
  const raw = String(el?.value ?? '').trim();
  if (!raw) return { ok: false, msg: `${label} is required.` };
  const val = Number(raw);
  if (!Number.isFinite(val)) return { ok: false, msg: `${label} must be a valid number.` };
  const boundErr = checkNumBounds(el, val, label);
  return boundErr ? { ok: false, msg: boundErr } : { ok: true, val };
}
function readManualFieldIfVisible(key, out) {
  const el = document.getElementById(`cm_${key}`);
  if (!el || el.closest?.('.menu-field')?.hidden) return '';
  const chk = validateNumInput(el, MANUAL_KIN_LABELS[key] || key);
  if (!chk.ok) return chk.msg;
  out[key] = chk.val;
  return '';
}
function readManualCalibPayload() {
  const out = {
    chassis_shape: normChassisShape(document.getElementById('cal_shape_select')?.value),
    wall_sensor: String(document.getElementById('cal_wall_select')?.value || 'right'),
    lds_is_cw: !!document.getElementById('cm_lds_is_cw')?.checked,
  };
  for (const key of MANUAL_KIN_KEYS) {
    const err = readManualFieldIfVisible(key, out);
    if (err) return { error: err };
  }
  return { payload: out };
}
function isCalibModalFresh(ep, seq) {
  return ep === calibModalEpoch && seq === calibLoadSeq && calibModalVisible();
}
function finishCalibModalOp(startEpoch, btn, hadFocus) {
  const wasPre = decPreReopen(startEpoch);
  syncButtonStates();
  restoreBusyBtnFocus(btn, hadFocus);
  if (wasPre && !calibActionsInFlight && calibModalVisible()) {
    void refreshCalib(calibPreserveErr ? { preserveStatus: true } : {});
  }
}
async function runCalibModalOp(btnId, fn) {
  if (calibActionBlocked(btnId, false)) return;
  const btn = document.getElementById(btnId);
  const hadFocus = !!btn && document.activeElement === btn;
  const startEpoch = calibModalEpoch;
  calibPreserveStatus = false;
  calibPreserveWasBlocked = false;
  calibActionsInFlight++;
  syncButtonStates();
  try {
    await withBusy(btnId, fn, { skipFocusRestore: true });
  } finally {
    finishCalibModalOp(startEpoch, btn, hadFocus);
  }
}
function applyCalibSaveDraftState(res, resetModel, editSnap) {
  const keepManual = !!editSnap && editSnap.manSeq !== calibManualEditSeq;
  const keepModel = !resetModel || (!!editSnap && editSnap.modSeq !== calibModelEditSeq);
  if (!keepManual) calibManualDirty = false;
  if (!keepModel) calibModelDirty = false;
  if (res.status) renderCalibData(res.status, { forceSync: !keepManual, keepModelSelect: keepModel });
}
function renderFreshCalibSave(res, okMsg, resetModel = true, editSnap = null) {
  applyCalibSaveDraftState(res, resetModel, editSnap);
  calibPreserveErr = false;
  calibPreserveStatus = true;
  calibPreserveWasBlocked = isCalibHardBlocked(!!st.status?.engaged);
  calibBlockedHintShown = false;
  setCalibStatusText(okMsg);
}
function refreshMetaWithNotice(myEp = pollEpoch) {
  if (myEp !== pollEpoch) return;
  loadMeta().catch(() => {
    if (myEp === pollEpoch) showToast('Saved, but failed to refresh map metadata.');
  });
}
function finalizeCalibSaveView(res, okMsg, reloadRobots, robotsOk, editSnap) {
  if (reloadRobots && !robotsOk) {
    applyCalibSaveDraftState(res, false, editSnap);
    calibPreserveErr = true;
    setCalibStatusText(`${okMsg} Failed to refresh robot list.`, true);
    return;
  }
  renderFreshCalibSave(res, okMsg, reloadRobots, editSnap);
}
function syncActiveRobotBackendNow() {
  const active = currentRobotObj();
  if (!active) return;
  const prevBk = st.robot_backend;
  const nextBk = defaultRobotBackend(active.robot_backend, active.model);
  if (prevBk === nextBk) return;
  st.robot_backend = nextBk;
  st.ros2_dock_service = false;
  st.ros2_undock_service = false;
  renderStatus();
  syncButtonStates();
  if (prevBk) void poll();
}
function calibSaveToastMsg(okMsg, reloadRobots, robotsOk) {
  return (reloadRobots && !robotsOk) ? `${okMsg} Failed to refresh robot list.` : okMsg;
}
function clearCalibRobotTuningIfReload(reloadRobots, myRobotId, myPollEp = pollEpoch) {
  if (!reloadRobots) return;
  if (myRobotId) clearTuningCommitForRobot(myRobotId);
  else if (myPollEp === pollEpoch) clearTuningCommitForRobot('');
}
function isSameCalibRobot(myRobotId) {
  return !myRobotId || myRobotId === (robotsData.active_robot || '');
}
function notifyCalibSaveResult(res, okMsg, myEp, mySeq, reloadRobots, ok, editSnap, myPollEp, sameBot = true) {
  if (!sameBot) return;
  if (isCalibModalFresh(myEp, mySeq)) { finalizeCalibSaveView(res, okMsg, reloadRobots, ok, editSnap); return; }
  if (myPollEp === pollEpoch) showToast(calibSaveToastMsg(okMsg, reloadRobots, ok));
}
function shouldReloadRobotsAfterCalib(reloadRobots, myRobotId, myPollEp) {
  if (!reloadRobots) return false;
  return myRobotId ? myRobotId === robotsData.active_robot : myPollEp === pollEpoch;
}
async function applyCalibSaveOk(res, okMsg, myEp, mySeq, reloadRobots, editSnap = null, myPollEp = pollEpoch, myRobotId = '') {
  clearCalibRobotTuningIfReload(reloadRobots, myRobotId, myPollEp);
  const doReload = shouldReloadRobotsAfterCalib(reloadRobots, myRobotId, myPollEp);
  const ok = doReload ? await loadRobots() : true;
  const sameBot = isSameCalibRobot(myRobotId);
  if (doReload && ok && sameBot) syncActiveRobotBackendNow();
  notifyCalibSaveResult(res, okMsg, myEp, mySeq, doReload, ok, editSnap, myPollEp, sameBot);
  if (sameBot) refreshMetaWithNotice(myPollEp);
}
function reportCalibSaveFail(res, failMsg, myEp, mySeq, myPollEp = pollEpoch, myRobotId = '') {
  if (!isSameCalibRobot(myRobotId)) return;
  const errMsg = res?.message || res?.error || failMsg;
  if (isCalibModalFresh(myEp, mySeq)) { calibPreserveErr = true; setCalibStatusText(errMsg, true); }
  else if (myPollEp === pollEpoch) showToast(errMsg);
}
async function finishCalibSaveRes(res, okMsg, failMsg, myEp, mySeq, reloadRobots, editSnap = null, myPollEp = pollEpoch, myRobotId = '') {
  if (!res || res.success === false) { reportCalibSaveFail(res, failMsg, myEp, mySeq, myPollEp, myRobotId); return; }
  if (myPollEp === pollEpoch && isSameCalibRobot(myRobotId)) clearPlanOverlays();
  await applyCalibSaveOk(res, okMsg, myEp, mySeq, reloadRobots, editSnap, myPollEp, myRobotId);
}
async function saveManualCalib() {
  if (calibActionBlocked('btn_cal_save_manual', false)) return;
  const parsed = readManualCalibPayload();
  if (parsed.error) { calibPreserveErr = true; setCalibStatusText(parsed.error, true); return; }
  const myEp = calibModalEpoch, mySeq = ++calibLoadSeq, myPollEp = pollEpoch, myRobotId = currentRobotObj()?.id || '';
  const editSnap = { manSeq: calibManualEditSeq, modSeq: calibModelEditSeq };
  await runCalibModalOp('btn_cal_save_manual', async () => {
    const res = await callApi('api/calibration/manual', parsed.payload, 'POST', { silentToast: true });
    await finishCalibSaveRes(res, 'Manual calibration saved.', 'Failed to save manual calibration.', myEp, mySeq, false, editSnap, myPollEp, myRobotId);
  });
}
function presetBackendFor(existing, model) {
  if (model === 'neato_d8_d10') return 'ros2_cmd_vel';
  if (model === 'custom') return defaultRobotBackend(existing?.robot_backend, existing?.model);
  return existing?.model && existing.model !== 'neato_d8_d10' ? defaultRobotBackend(existing.robot_backend, existing.model) : 'esp32_bridge';
}
async function confirmLoadCalibPreset(model) {
  const cur = currentRobotObj();
  const curBk = defaultRobotBackend(cur?.robot_backend, cur?.model);
  const nextBk = presetBackendFor(cur, model);
  const bkNote = cur && curBk !== nextBk ? ` It will also switch the transport backend from ${robotBackendLabel(curBk)} to ${robotBackendLabel(nextBk)}.` : '';
  return showUiDialog('Load Model Defaults', `Load defaults for "${model}"? This will overwrite calibrated kinematics and reset per-robot tuning.${bkNote}`, { mode: 'confirm' });
}
function canProceedAfterCalibConfirm(myEp) {
  return myEp === calibModalEpoch && calibModalVisible() && !isCalibBlocked(!!st.status?.engaged) && !calibActionBlocked('btn_cal_load_preset', false);
}
async function loadCalibModelPreset() {
  if (calibActionBlocked('btn_cal_load_preset', false)) return;
  const model = document.getElementById('cal_model_select')?.value || 'neato_d3_d7';
  const myEp = calibModalEpoch;
  if (!(await confirmLoadCalibPreset(model)) || !canProceedAfterCalibConfirm(myEp)) return;
  const mySeq = ++calibLoadSeq, myPollEp = pollEpoch, myRobotId = currentRobotObj()?.id || '';
  const editSnap = { manSeq: calibManualEditSeq, modSeq: calibModelEditSeq };
  await runCalibModalOp('btn_cal_load_preset', async () => {
    const res = await callApi('api/calibration/preset', { model }, 'POST', { silentToast: true });
    await finishCalibSaveRes(res, `Loaded ${model} defaults.`, 'Failed to load model defaults.', myEp, mySeq, true, editSnap, myPollEp, myRobotId);
  });
}
function autoCalResMsg(res, isErr) {
  return res?.error || res?.status?.error || res?.message || res?.status?.message || (isErr ? 'Auto-calibration failed.' : 'Auto-calibration started.');
}
function isAutoCalResErr(res, alreadyActive) {
  if (res?.error || res?.status?.error) return true;
  return !alreadyActive && (!res || res.success === false);
}
function applyAutoCalRes(res) {
  const alreadyActive = res?.status?.active === true;
  const isErr = isAutoCalResErr(res, alreadyActive);
  const msg = autoCalResMsg(res, isErr);
  const el = document.getElementById('cal_auto_msg');
  if (el) el.innerText = msg;
  calibPreserveErr = isErr;
  setCalibStatusText(msg, isErr);
  if (isErr && !alreadyActive) return;
  autoCalActive = true;
  activeCalibFlag = true;
  syncButtonStates();
  scheduleCalibPoll(true);
}
async function startAutoCalAll() {
  if (calibActionBlocked('btn_cal_auto_all', false)) return;
  const myEp = calibModalEpoch, myActSeq = ++calibActionSeq;
  ++calibLoadSeq;
  await runCalibModalOp('btn_cal_auto_all', async () => {
    const res = await callApi('api/calibration/auto_start', {}, 'POST', { silentToast: true });
    if (myEp === calibModalEpoch && myActSeq === calibActionSeq) { ++calibLoadSeq; applyAutoCalRes(res); return; }
    if (isAutoCalResErr(res, res?.status?.active === true)) showToast(autoCalResMsg(res, true));
  });
}
function currentRobotObj() {
  const list = Array.isArray(robotsData.robots) ? robotsData.robots : [];
  return list.find((r) => r.id === robotsData.active_robot) || list[0] || null;
}
function canSyncCalibModelSelect() {
  return !calibModalVisible() || (!calibManualDirty && !calibModelDirty);
}
function syncRobotTitle(active) {
  if (!active?.name) return;
  document.title = active.name;
  const h1 = document.getElementById('app_title');
  if (h1) h1.textContent = `${active.name} Control`;
}
function resetRobotTelemetryState(robotObj = null) {
  if (!st || typeof st !== 'object') st = {};
  Object.assign(st, {
    error_state: null, last_motion: null, last_known_fuel_pct: null, last_known_raw_fuel_pct: null,
    last_known_ext_pwr: null, last_known_charging: null, standby_fuel_live: false,
    nav_state: 'standby', stack_mode: 'standby', docking_active: false, calib_active: false,
    keepout_sync: { ok: true, message: '' }, nav_starting: false, undock_active: false, bridge_switch_dirty: false,
    robot_backend: robotObj ? defaultRobotBackend(robotObj.robot_backend, robotObj.model) : 'esp32_bridge',
    ros2_dock_service: false, ros2_undock_service: false,
    status: {}, mission: { state: 'idle', message: '', actual_path: [] },
  });
  activeCalibFlag = false;
  autoCalActive = false;
  renderStatus();
  syncButtonStates();
}
function renderRobotControls() {
  const list = Array.isArray(robotsData.robots) ? robotsData.robots : [];
  const active = currentRobotObj();
  fillSelectOpts(document.getElementById('robot_select'), list, active?.id || '', (r) => r.name || r.id);
  fillSelectOpts(document.getElementById('robot_default_floor'), knownFloors, active?.default_floor || activeFloorId, (f) => trimOrFallbackFloor(f.name, f.id));
  syncRobotActionButtons();
  syncRobotTitle(active);
  if (canSyncCalibModelSelect()) populateCalibModelSelect();
}
function clearRobotsLoadErr() {
  robotsLoadErr = '';
  robotsRetryAfter = 0;
  syncApiBanner();
}
function recordRobotsLoadErr(msg) {
  robotsLoadErr = msg;
  robotsRetryAfter = Date.now() + 15000;
  syncApiBanner();
}
function isStaleTuningModalFor(nextActive) {
  return tuningModalOpen() && Boolean(tuningRobotId) && tuningRobotId !== nextActive;
}
function staleModalCloseLabel(closedCalib, closedTuning) {
  if (closedCalib && closedTuning) return 'calibration/tuning';
  return closedCalib ? 'calibration' : 'tuning';
}
function notifyStaleRobotModalsClosed(closedCalib, closedTuning) {
  if (closedCalib || closedTuning) showToast(`Active robot changed; reopen ${staleModalCloseLabel(closedCalib, closedTuning)} for the current robot.`);
}
function closeCrossTabStaleRobotModals(prevActive, nextActive) {
  if (!prevActive || !nextActive || prevActive === nextActive) return;
  const closedCalib = calibModalVisible(), closedTuning = isStaleTuningModalFor(nextActive);
  if (closedCalib) closeCalib();
  if (closedTuning) closeTuningModal();
  notifyStaleRobotModalsClosed(closedCalib, closedTuning);
}
function applyRobotsPayload(data, mySeq = robotsLoadSeq) {
  if (!data || !Array.isArray(data.robots)) { recordRobotsLoadErr('Robot list error: invalid response'); return false; }
  if (data.robots.length > 0) lastTuningOpenFailEp = -1;
  const prevActive = robotsData.active_robot || '';
  robotsCommittedSeq = Math.max(robotsCommittedSeq, mySeq);
  robotsLoaded = true; robotsData = data; clearRobotsLoadErr();
  closeCrossTabStaleRobotModals(prevActive, data.active_robot || '');
  renderRobotControls(); syncActiveRobotBackendNow();
  return true;
}
function handleRobotsLoadErr(e) {
  if (e?.status === 404) { robotsLoaded = true; clearRobotsLoadErr(); return true; }
  recordRobotsLoadErr(`Robot list error: ${e.message || e}`);
  return false;
}
async function runRobotsLoad(mySeq) {
  activeRobotsLoadSeq = mySeq;
  try {
    const data = await apiRequest('api/robots', null, 'GET');
    return mySeq === robotsLoadSeq ? applyRobotsPayload(data, mySeq) : false;
  } catch (e) {
    return mySeq === robotsLoadSeq ? handleRobotsLoadErr(e) : false;
  } finally {
    if (activeRobotsLoadSeq === mySeq) activeRobotsLoadSeq = 0;
  }
}
function loadRobots() {
  const p = runRobotsLoad(++robotsLoadSeq);
  robotsLoadPromise = p;
  return p;
}
function closeOpenRobotModals() {
  if (calibModalVisible()) closeCalib();
  if (tuningModalOpen()) closeTuningModal();
  if (isModalIdOpen('robot_modal')) closeRobotModal();
}
function resetRobotSwitchFloorState() {
  knownFloors = [];
  activeFloorId = '';
  lastActiveFloor = '';
  floorsLoaded = false;
  clearChildren(document.getElementById('floor_select'));
}
async function trySwitchLoader(fn, prefix, myEp) {
  try { return { ok: await fn(), err: '', raw: '' }; }
  catch (e) {
    const raw = e.message || e;
    const err = `${prefix}: ${raw}`;
    reportRefreshErr(err, myEp, { silentToast: true });
    return { ok: false, err, raw };
  }
}
function switchAssetFailMsg(res, fallback) {
  return res.ok ? '' : (res.err || fallback);
}
function switchPollErr(fl, m, z) {
  if (fl.err) return fl.err;
  if (m.raw || z.raw) return `Floor asset reload failed: ${m.raw || z.raw}`;
  return '';
}
async function reloadRobotSwitchAssets() {
  const myEp = pollEpoch;
  const fl = await trySwitchLoader(() => loadFloors({ rethrow: true }), 'Floor list refresh failed', myEp);
  renderRobotControls();
  const m = await trySwitchLoader(loadMeta, 'Map metadata refresh failed', myEp);
  const z = m.ok ? await trySwitchLoader(refreshZones, 'Zone refresh failed', myEp) : { ok: false, err: '', raw: '' };
  const toastMsg = joinToastParts([
    switchAssetFailMsg(fl, 'Floor list refresh failed.'),
    switchAssetFailMsg(m, SWITCH_ASSETS_FALLBACK_ERR),
    m.ok ? switchAssetFailMsg(z, SWITCH_ASSETS_FALLBACK_ERR) : '',
  ]);
  return { ok: fl.ok && m.ok && z.ok, toastMsg, primaryErr: switchPollErr(fl, m, z) };
}
function handleSwitchAssetsFail(assets) {
  floorReloadDirty = true;
  const msg = assets.toastMsg || SWITCH_ASSETS_FALLBACK_ERR;
  const pollMsg = assets.primaryErr || msg;
  pollLoadError = pollMsg;
  setFoot(pollMsg);
  syncApiBanner();
  syncButtonStates();
  showToast(msg);
}
async function finishSwitchRobotOk(res, robotId) {
  const hasRobots = Array.isArray(res?.robots);
  if (hasRobots) { robotsData = res; robotsLoaded = true; }
  robotsLoadSeq++;
  robotsCommittedSeq = robotsLoadSeq;
  robotsLoadPromise = hasRobots ? Promise.resolve(true) : null;
  activeRobotsLoadSeq = 0;
  lastTuningOpenFailEp = -1;
  clearRobotsLoadErr();
  defaultFloorReqSeq++;
  defaultFloorInFlight = false;
  tuningRobotId = '';
  closeOpenRobotModals();
  clearTuningCommitForRobot('');
  tuningModalEpoch++; calibModalEpoch++; robotModalEpoch++;
  pollEpoch++;
  resetFloorUiState();
  resetRobotSwitchFloorState();
  resetRobotTelemetryState(res?.robot);
  if (!hasRobots) await loadRobots();
  const assets = await reloadRobotSwitchAssets();
  if (!assets.ok) { handleSwitchAssetsFail(assets); return; }
  lastActiveFloor = activeFloorId;
  floorReloadDirty = false;
  clearFloorPollLoadErr();
  restoreFootAfterRecovery((t) => isFloorAssetErrTxt(t) || isFloorListErrTxt(t));
  syncFloorSelectVal();
  refreshMapImgAt(buildMapUrl(`t=${Date.now()}`));
  showToast(`Active robot: ${res.robot?.name || robotId}`);
}
function handleSwitchRobotErr(e, activated, prevFloorDirty) {
  if (activated) {
    floorReloadDirty = true;
    showToast(`Robot switched, but failed to reload map/zones: ${e.message || e}`);
    return;
  }
  floorReloadDirty = prevFloorDirty;
  renderRobotControls();
  showToast(`Failed to switch robot: ${e.message || e}`);
}
async function switchRobot(robotId) {
  if (!robotId || robotId === robotsData.active_robot || floorSwitchInFlight) return;
  closeMenus();
  const prevFloorDirty = floorReloadDirty;
  floorSwitchInFlight = true;
  floorReloadDirty = true;
  let activated = false;
  syncButtonStates();
  try {
    const res = await apiRequest(`api/robots/${encodeURIComponent(robotId)}/activate`, { switch_floor: true }, 'POST');
    if (!res || res.success === false) throw new Error(res?.message || 'Failed to switch robot.');
    activated = true;
    await finishSwitchRobotOk(res, robotId);
  } catch (e) {
    handleSwitchRobotErr(e, activated, prevFloorDirty);
  } finally {
    floorSwitchInFlight = false;
    syncButtonStates();
    void poll();
  }
}
function hasNewerRobotsLoad(startSeq) {
  if (startSeq < 0) return activeRobotsLoadSeq > 0;
  return activeRobotsLoadSeq > startSeq || robotsCommittedSeq > startSeq;
}
function deferCommitToNewerLoad(startSeq) {
  if (!hasNewerRobotsLoad(startSeq)) return false;
  if (startSeq >= 0) void loadRobots();
  return true;
}
function commitRobotsData(res, checkActive, startSeq = -1) {
  if (!Array.isArray(res?.robots)) { void loadRobots(); return false; }
  if (checkActive && res?.active_robot && res.active_robot !== robotsData.active_robot) {
    void loadRobots();
    return false;
  }
  if (deferCommitToNewerLoad(startSeq)) return false;
  robotsLoadSeq++;
  robotsCommittedSeq = robotsLoadSeq;
  activeRobotsLoadSeq = 0;
  robotsLoadPromise = Promise.resolve(true);
  robotsData = res;
  robotsLoaded = true;
  clearRobotsLoadErr();
  renderRobotControls();
  return true;
}
function applyDefaultFloorRes(res, startSeq = -1) {
  if (!res || res.success === false) { renderRobotControls(); return; }
  showToast(commitRobotsData(res, true, startSeq) ? 'Updated default map.' : 'Default map saved; refreshing robot list...');
}
function finishDefaultFloorUpdate(mySeq, sel, hadFocus) {
  if (mySeq !== defaultFloorReqSeq) return;
  defaultFloorInFlight = false;
  syncRobotActionButtons();
  restoreBusyBtnFocus(sel, hadFocus);
}
async function updateRobotDefaultFloor(floorId) {
  const active = currentRobotObj();
  if (!active || !floorId) { renderRobotControls(); return; }
  const sel = document.getElementById('robot_default_floor');
  const hadFocus = !!sel && document.activeElement === sel;
  const mySeq = ++defaultFloorReqSeq, startSeq = robotsLoadSeq;
  defaultFloorInFlight = true;
  syncRobotActionButtons();
  try {
    const res = await callApi(`api/robots/${encodeURIComponent(active.id)}`, { default_floor: floorId }, 'PATCH');
    if (mySeq === defaultFloorReqSeq) applyDefaultFloorRes(res, startSeq);
  } finally {
    finishDefaultFloorUpdate(mySeq, sel, hadFocus);
  }
}
function fillRobotInputVals(active) {
  setElValue('rd_name', active ? active.name : '');
  setElValue('rd_host', active ? active.host : 'neato-vacuum.local');
  setElValue('rd_port', String(active ? active.port : 9100));
  setElValue('rd_switch', active ? (active.bridge_switch_entity || '') : '');
}
function defaultRobotBackend(raw, model = '') {
  const low = String(raw || '').trim().toLowerCase();
  if (low === 'fang_esp32' || low === 'esp32_bridge' || low === 'vacra_bridge' || low === 'cordysweeps_bridge' || low === 'tcp_bridge' || low === 'rooted_bridge') return 'esp32_bridge';
  if (low === 'ros2_cmd_vel') return 'ros2_cmd_vel';
  return String(model || '').trim().toLowerCase() === 'neato_d8_d10' ? 'ros2_cmd_vel' : 'esp32_bridge';
}
function backendAfterLeavingD8(existing, nextModel) {
  if (existing && existing.model !== 'neato_d8_d10') return defaultRobotBackend(existing.robot_backend, existing.model);
  return defaultRobotBackend('', nextModel);
}
function onRobotModelSelectChange() {
  const modelEl = document.getElementById('rd_model'), bkEl = document.getElementById('rd_backend');
  if (!modelEl || !bkEl) return;
  const nextModel = modelEl.value;
  if (nextModel === 'custom') return;
  if (nextModel === 'neato_d8_d10') { bkEl.value = 'ros2_cmd_vel'; robotModalWasD8 = true; syncRobotBackendFields(); return; }
  if (robotModalWasD8) { bkEl.value = backendAfterLeavingD8(findRobotById(robotEditId), nextModel); robotModalWasD8 = false; syncRobotBackendFields(); }
}
function setIdsProp(ids, prop, val) {
  ids.forEach((id) => { const el = document.getElementById(id); if (el) el[prop] = val; });
}
function syncRobotBackendFields() {
  const isR2 = defaultRobotBackend(elVal('rd_backend')) === 'ros2_cmd_vel';
  setIdsProp(['rd_host_wrap', 'rd_port_wrap', 'rd_switch_wrap'], 'hidden', isR2);
  setIdsProp(['rd_host', 'rd_port', 'rd_switch'], 'disabled', isR2);
  setIdsProp(['rd_host', 'rd_port'], 'required', !isR2);
  const hint = document.getElementById('rd_backend_hint');
  if (hint) hint.innerText = isR2
    ? 'Uses ROS 2 /cmd_vel, /odom, /scan, and optional motor/sensor/dock topics; TCP Host/Port are not used.'
    : 'Works with ESP32 UART bridges and rooted Linux vacuums (leave Bridge Switch blank for standalone bridges).';
}
function wireBackendHintListener(bkEl) {
  if (bkEl && !bkEl._backendHintWired) {
    bkEl._backendHintWired = true;
    bkEl.addEventListener('change', syncRobotBackendFields);
  }
}
function fillRobotModalFields(active) {
  const titleEl = document.getElementById('robot_dlg_title');
  if (titleEl) titleEl.innerText = active ? `Edit Robot: ${active.name}` : 'Add Robot';
  const modelId = active ? active.model : 'neato_d3_d7';
  const floorId = active ? active.default_floor : activeFloorId;
  robotModalWasD8 = modelId === 'neato_d8_d10';
  fillSelectOpts(document.getElementById('rd_model'), robotsData.models || [], modelId);
  const bkVal = defaultRobotBackend(active?.robot_backend, modelId);
  const bkEl = document.getElementById('rd_backend');
  fillSelectOpts(bkEl, ROBOT_BACKEND_OPTS, bkVal);
  setElValue('rd_backend', bkVal);
  wireBackendHintListener(bkEl);
  fillSelectOpts(document.getElementById('rd_floor'), knownFloors, floorId, (f) => trimOrFallbackFloor(f.name, f.id));
  fillRobotInputVals(active);
  syncRobotBackendFields();
}
function openRobotModal(editMode) {
  closeMenus();
  const dlg = document.getElementById('robot_modal');
  if (!dlg || dlg.open || isFallbackDlgOpen(dlg)) return;
  robotModalEpoch++;
  const active = editMode ? currentRobotObj() : null;
  robotEditId = active ? active.id : '';
  fillRobotModalFields(active);
  setModalStatus('robot_dlg_status', '');
  if (typeof dlg.showModal === 'function') dlg.showModal();
  else openFallbackDialog(dlg, document.getElementById('rd_name'), true);
  restoreToastHost();
}
function closeRobotModal() {
  robotModalEpoch++;
  const dlg = document.getElementById('robot_modal');
  if (dlg?.close && !isFallbackDlgOpen(dlg)) dlg.close();
  else if (dlg) closeFallbackDialog(dlg, true);
  restoreMenuModalFocus();
}
function elVal(id, fb = '') {
  return document.getElementById(id)?.value || fb;
}
function ros2ModalConnFields() {
  const existing = robotEditId ? findRobotById(robotEditId) : null;
  if (existing) return { host: existing.host || 'ros2.local', port: Number(existing.port) || 9100, bridge_switch_entity: existing.bridge_switch_entity || '' };
  return { host: 'ros2.local', port: 9100, bridge_switch_entity: '' };
}
function readRobotModalPayload() {
  const bk = elVal('rd_backend');
  const isR2 = defaultRobotBackend(bk) === 'ros2_cmd_vel';
  const conn = isR2 ? ros2ModalConnFields() : { host: elVal('rd_host'), port: Number(elVal('rd_port', '9100')) || 9100, bridge_switch_entity: elVal('rd_switch') };
  const out = { name: elVal('rd_name'), model: elVal('rd_model', 'neato_d3_d7'), ...conn, default_floor: elVal('rd_floor', activeFloorId) };
  if (bk) out.robot_backend = bk;
  return out;
}
function normRobotField(k, v, ref = null) {
  if (k === 'port') return Number(v);
  return k === 'robot_backend' ? defaultRobotBackend(v, ref?.model || '') : String(v ?? '');
}
function maybeRefreshActiveMeta(res, editId, clearOverlays = true, myPollEp = pollEpoch) {
  if (editId && editId === res.active_robot) {
    if (clearOverlays && myPollEp === pollEpoch) clearPlanOverlays();
    refreshMetaWithNotice(myPollEp);
  }
}
function needsExplicitBackendOnModelSwap(existing, out, payload) {
  return Boolean('model' in out && out.model !== 'custom' && 'robot_backend' in payload && (out.model === 'neato_d8_d10' || existing.model === 'neato_d8_d10'));
}
function diffRobotPayload(existing, payload) {
  if (!existing) return payload;
  const out = {};
  for (const k of Object.keys(payload)) {
    if (normRobotField(k, existing[k], existing) !== normRobotField(k, payload[k], payload)) out[k] = payload[k];
  }
  if (needsExplicitBackendOnModelSwap(existing, out, payload)) out.robot_backend = payload.robot_backend;
  return out;
}
function handleRobotSaveErr(res, myEp) {
  const errMsg = res?.message || res?.error || 'Failed to save robot.';
  if (myEp === robotModalEpoch && isModalIdOpen('robot_modal')) setModalStatus('robot_dlg_status', errMsg, true);
  else showToast(errMsg);
}
function clearEditTuningIfModelChanged(editId, clearOverlays) {
  if (editId && clearOverlays) clearTuningCommitForRobot(editId);
}
function sameActiveRobotRes(res) {
  return !res.active_robot || res.active_robot === robotsData.active_robot;
}
function maybeSyncEditedActiveBackend(res, editId, committed) {
  if (committed && (!editId || editId === res.active_robot)) syncActiveRobotBackendNow();
}
function finishRobotSaveMetaAndToast(res, editId, committed, clearOverlays, myPollEp = pollEpoch) {
  maybeSyncEditedActiveBackend(res, editId, committed);
  if (committed || sameActiveRobotRes(res)) maybeRefreshActiveMeta(res, editId, clearOverlays, myPollEp);
  const base = editId ? 'Robot updated.' : 'Robot added.';
  showToast(committed ? base : `${base} Refreshing robot list...`);
}
function applyRobotSaveRes(res, editId, myEp, clearOverlays = true, startSeq = -1, myPollEp = pollEpoch) {
  if (!res || res.success === false) { handleRobotSaveErr(res, myEp); return; }
  clearEditTuningIfModelChanged(editId, clearOverlays);
  const committed = commitRobotsData(res, true, startSeq);
  if (myEp === robotModalEpoch) closeRobotModal();
  finishRobotSaveMetaAndToast(res, editId, committed, clearOverlays, myPollEp);
}
function effectiveNextBackend(existing, payload) {
  if (payload.robot_backend) return defaultRobotBackend(payload.robot_backend, payload.model || existing.model);
  if (payload.model && payload.model !== existing.model) return presetBackendFor(existing, payload.model);
  return defaultRobotBackend(existing.robot_backend, existing.model);
}
function modelPresetResetMsg(existing, payload) {
  const base = "Changing the model preset will reset this robot's calibrated kinematics and tuning to the new preset defaults and stop any active stack.";
  const swapsBackend = defaultRobotBackend(existing.robot_backend, existing.model) !== effectiveNextBackend(existing, payload);
  return `${base}${swapsBackend ? ' It will also switch the transport backend.' : ''} Continue?`;
}
async function confirmRobotPresetReset(editId, payload) {
  if (!editId) return true;
  const existing = (Array.isArray(robotsData.robots) ? robotsData.robots : []).find((r) => r.id === editId);
  if (!existing || !payload.model || payload.model === existing.model || payload.model === 'custom') return true;
  return uiConfirm(modelPresetResetMsg(existing, payload));
}
function findRobotById(rid) {
  return rid ? (Array.isArray(robotsData.robots) ? robotsData.robots : []).find((r) => r.id === rid) : null;
}
function robotSaveBody(editId, payload) {
  return editId ? diffRobotPayload(findRobotById(editId), payload) : payload;
}
async function submitRobotSave(editId, body, myEp) {
  const url = editId ? `api/robots/${encodeURIComponent(editId)}` : 'api/robots';
  await withBusy('rd_save', async () => {
    const clearOv = !editId || 'model' in body;
    const startSeq = robotsLoadSeq, myPollEp = pollEpoch;
    applyRobotSaveRes(await callApi(url, body, editId ? 'PATCH' : 'POST', { silentToast: true }), editId, myEp, clearOv, startSeq, myPollEp);
  });
}
async function saveRobotModal(ev) {
  ev?.preventDefault?.();
  const editId = robotEditId, myEp = robotModalEpoch, body = robotSaveBody(editId, readRobotModalPayload());
  if (editId && !Object.keys(body).length) { closeRobotModal(); return; }
  if (!(await confirmRobotPresetReset(editId, body)) || myEp !== robotModalEpoch) return;
  await submitRobotSave(editId, body, myEp);
}
async function pickOtherRobotId(others) {
  if (others.length === 1) return others[0].id;
  return showUiDialog('Delete Robot', 'Choose an inactive robot to delete:', { mode: 'select', options: others });
}
function robotLabelById(others, target) {
  return others.find((r) => r.id === target)?.name || target;
}
function applyDeleteRobotRes(res, startSeq) {
  if (!res || res.success === false) return;
  const committed = commitRobotsData(res, false, startSeq);
  showToast(committed ? 'Robot deleted.' : 'Robot deleted; refreshing robot list...');
}
async function confirmDeleteRobot(target, label) {
  if (!(await uiConfirm(`Delete robot "${label}"?`)) || deleteActionBlocked()) return;
  await runLockedDelete(async () => {
    const startSeq = robotsLoadSeq;
    applyDeleteRobotRes(await callApi(`api/robots/${encodeURIComponent(target)}`, null, 'DELETE'), startSeq);
  });
}
async function deleteOtherRobot() {
  closeMenus();
  if (deleteActionBlocked()) return;
  const others = (Array.isArray(robotsData.robots) ? robotsData.robots : []).filter((r) => r.id !== robotsData.active_robot);
  if (!others.length) { showToast('Add another robot before deleting.'); return; }
  const target = await pickOtherRobotId(others);
  if (!target || deleteActionBlocked()) return;
  await confirmDeleteRobot(target, robotLabelById(others, target));
}
function makeTuningInput(spec, curVal) {
  if (spec.type === 'bool') {
    const inp = document.createElement('input');
    inp.type = 'checkbox'; inp.id = `tn_${spec.key}`; inp.checked = !!curVal;
    return inp;
  }
  if (spec.type === 'select') {
    const sel = document.createElement('select');
    sel.id = `tn_${spec.key}`;
    appendChildren(sel, spec.options.map((opt) => {
      const o = document.createElement('option');
      o.value = opt; o.textContent = opt; o.selected = opt === curVal;
      return o;
    }));
    return sel;
  }
  const inp = document.createElement('input');
  inp.type = 'number'; inp.id = `tn_${spec.key}`;
  inp.min = String(spec.min); inp.max = String(spec.max); inp.step = String(spec.step);
  inp.value = String(curVal ?? spec.default);
  return inp;
}
function tuningDefLabel(spec, modelDefaults) {
  if (modelDefaults && spec.key in modelDefaults) return `def: ${modelDefaults[spec.key]}`;
  return tuningLoaded ? `def: ${spec.default}` : 'def: —';
}
function makeTuningRow(spec, tuning, modelDefaults = tuningModelDefaults) {
  const row = document.createElement('div');
  row.className = 'tuning-row';
  const lbl = document.createElement('label');
  lbl.setAttribute?.('for', `tn_${spec.key}`);
  lbl.textContent = spec.unit ? `${spec.label} (${spec.unit})` : spec.label;
  const inp = makeTuningInput(spec, tuning?.[spec.key]);
  const def = document.createElement('span');
  def.className = 'tuning-def';
  def.id = `tn_def_${spec.key}`;
  inp.setAttribute?.('aria-describedby', def.id);
  def.textContent = tuningDefLabel(spec, modelDefaults);
  const rst = document.createElement('button');
  rst.type = 'button'; rst.id = `tn_rst_${spec.key}`; rst.className = 'sm'; rst.textContent = '↺';
  rst.setAttribute?.('aria-label', `Restore default for ${spec.label}`);
  rst.onclick = () => void resetOneTuning(spec.key);
  appendChildren(row, [lbl, inp, def, rst]);
  return row;
}
const TUNING_GROUPS = [['planning', 'Planning'], ['driving', 'Driving'], ['sensors', 'Sensors & Safety']];
function renderTuningModal(tuning, modelDefaults = tuningModelDefaults) {
  const body = document.getElementById('tuning_body');
  if (!body) return;
  const schema = Array.isArray(robotsData.tuning_schema) ? robotsData.tuning_schema : [];
  const groups = TUNING_GROUPS.map(([gid, title]) => {
    const items = schema.filter((s) => s.group === gid);
    if (!items.length) return null;
    const wrap = document.createElement('div');
    wrap.className = 'tuning-group';
    const h = document.createElement('div');
    h.className = 'tuning-group-title';
    h.textContent = title;
    appendChildren(wrap, [h, ...items.map((spec) => makeTuningRow(spec, tuning, modelDefaults))]);
    return wrap;
  }).filter(Boolean);
  appendChildren(body, groups);
}
function showDialogOnce(id) {
  const dlg = document.getElementById(id);
  if (!dlg || dlg.open || isFallbackDlgOpen(dlg)) return;
  if (typeof dlg.showModal === 'function') dlg.showModal();
  else openFallbackDialog(dlg, document.getElementById('btn_tuning_close'), true);
}
function tuningModalOpen() {
  return isModalIdOpen('tuning_modal');
}
function isTuningFresh(ep) {
  return ep === tuningModalEpoch && tuningModalOpen();
}
function isPlainObj(v) {
  return Boolean(v && typeof v === 'object' && !Array.isArray(v));
}
function isValidTuningResp(data) {
  return Boolean(isPlainObj(data) && data.success !== false && isPlainObj(data.tuning) && isPlainObj(data.model_defaults));
}
function applyTuningSchemaIfValid(d) {
  if (Array.isArray(d?.tuning_schema) && d.tuning_schema.length) robotsData.tuning_schema = d.tuning_schema;
}
function setTuningModalTitle(active) {
  const el = document.getElementById('tuning_title');
  if (el) el.textContent = active ? `Tuning: ${active.name || active.id}` : 'Robot Tuning & Defaults';
}
function isTuningLoadingModal() {
  return tuningModalOpen() && !tuningRobotId;
}
function tuningErrDetail(data) {
  if (data?._err) return data._err;
  return data?.success === false ? (data.message || data.error || '') : '';
}
function applyOpenedTuning(data, active) {
  const d = isValidTuningResp(data) ? data : null;
  applyTuningSchemaIfValid(d);
  tuningModelDefaults = d ? d.model_defaults : {};
  tuningLoaded = Boolean(d && Array.isArray(robotsData.tuning_schema) && robotsData.tuning_schema.length);
  setTuningModalTitle(active);
  renderTuningModal(d?.tuning || active.tuning || {}, tuningModelDefaults);
  if (!tuningLoaded) ensureFailedTuningBody();
  setModalStatus('tuning_status', tuningStatusText(tuningLoaded, tuningErrDetail(data)), !tuningLoaded);
  syncTuningButtons(tuningBusy);
  showDialogOnce('tuning_modal');
}
function tuningStatusText(loaded, errDetail = '') {
  if (loaded) return 'Per-robot planning, driving, and sensor parameters.';
  return errDetail ? `Failed to load tuning defaults: ${errDetail}` : 'Failed to load tuning defaults; editing disabled.';
}
function syncTuningButtons(disabled) {
  const flag = !!disabled || !tuningLoaded;
  setBtnDisabled('btn_tuning_save', flag);
  setBtnDisabled('btn_tuning_reset_all', flag);
  const schema = Array.isArray(robotsData.tuning_schema) ? robotsData.tuning_schema : [];
  schema.forEach((s) => {
    setBtnDisabled(`tn_rst_${s.key}`, flag);
    setBtnDisabled(`tn_${s.key}`, flag);
  });
}
function recordTuningCommit(rid, tuning, msg) {
  tuningWriteSeq++;
  lastTuningCommit = { rid, tuning, msg, writeSeq: tuningWriteSeq };
  const list = Array.isArray(robotsData.robots) ? robotsData.robots : [];
  const hit = list.find((r) => r.id === rid);
  if (hit) hit.tuning = tuning;
}
function clearPlanOverlaysForRobot(rid) {
  if (!rid || rid === robotsData.active_robot) clearPlanOverlays();
}
function isTuningCommitInvalidated(rid, startCommitEpoch) {
  return startCommitEpoch < Math.max(tuningGlobalResetEpoch, tuningResetEpoch[rid] || 0);
}
function clearTuningCommitForRobot(rid) {
  tuningCommitEpoch++;
  if (!rid) { tuningGlobalResetEpoch = tuningCommitEpoch; lastTuningCommit = null; return; }
  tuningResetEpoch[rid] = tuningCommitEpoch;
  if (lastTuningCommit?.rid === rid) lastTuningCommit = null;
}
function hasNewerTuningCommit(active, openWriteSeq) {
  return openWriteSeq !== tuningWriteSeq && lastTuningCommit?.rid === active.id && lastTuningCommit.writeSeq === tuningWriteSeq;
}
function applyFreshOpenedTuning(data, active, openWriteSeq) {
  if (!hasNewerTuningCommit(active, openWriteSeq)) { applyOpenedTuning(data, active); return; }
  const merged = isValidTuningResp(data) ? { ...data, tuning: lastTuningCommit.tuning } : data;
  applyOpenedTuning(merged, active);
  if (tuningLoaded) setModalStatus('tuning_status', lastTuningCommit.msg, false);
}
async function waitLatestRobotsLoad() {
  let p = robotsLoadPromise;
  while (p) {
    const ok = await p;
    if (p === robotsLoadPromise) return ok;
    p = robotsLoadPromise;
  }
  return false;
}
async function refreshRobotsForTuning() {
  const p = loadRobots();
  const ok = await p;
  if (ok || p === robotsLoadPromise) return ok;
  return waitLatestRobotsLoad();
}
function isStaleTuningResync(myEp, myFetch, rid) {
  return myEp !== tuningModalEpoch || myFetch !== tuningFetchSeq || tuningRobotId !== rid;
}
function robotNameForId(rid) {
  return findRobotById(rid)?.name || rid || '';
}
function isDifferentRobotToast(rid) {
  const curId = currentRobotObj()?.id || '';
  return Boolean((tuningRobotId && tuningRobotId !== rid) || (curId && curId !== rid));
}
function showClosedResyncToast(rid, closedToast, ok) {
  if (!closedToast) return;
  const base = isDifferentRobotToast(rid) ? `${robotNameForId(rid)}: ${closedToast}` : closedToast;
  showToast(ok ? base : `${base} Could not refresh robot list.`);
}
function tuningOpenJustFailed(ok) {
  return lastTuningOpenFailEp === tuningModalEpoch || (isTuningLoadingModal() && (!ok || !currentRobotObj()));
}
async function syncClosedTuningToast(rid, okMsg) {
  if (!isTuningLoadingModal()) { showClosedResyncToast(rid, okMsg, true); await loadRobots(); return; }
  const ok = await loadRobots();
  if (!tuningOpenJustFailed(ok)) showClosedResyncToast(rid, okMsg, ok);
}
function showOutsideResyncResult(rid, closedToast, ok) {
  if (!closedToast || tuningOpenJustFailed(ok)) return;
  if (!tuningModalOpen() || (tuningRobotId || currentRobotObj()?.id) === rid) showClosedResyncToast(rid, closedToast, ok);
}
async function resyncOutsideActiveTuning(rid, closedToast) {
  const loadingModal = isTuningLoadingModal();
  const ok = loadingModal && robotsLoadPromise ? await waitLatestRobotsLoad() : await refreshRobotsForTuning();
  if (loadingModal) { showOutsideResyncResult(rid, closedToast, ok); return; }
  if (!tuningOpenJustFailed(ok)) showClosedResyncToast(rid, closedToast, ok);
}
function ensureFailedTuningTitle(rid) {
  const known = findRobotById(rid)?.name;
  const el = document.getElementById('tuning_title');
  if (known || !String(el?.textContent || '').startsWith('Tuning: ')) setTuningModalTitle({ id: rid, name: robotNameForId(rid) });
}
function ensureFailedTuningBody() {
  const body = document.getElementById('tuning_body');
  if (!body || body.children?.length || body.childNodes?.length) return;
  const msg = document.createElement('p');
  msg.className = 'sub';
  msg.textContent = 'Unable to load tuning parameters. Close and reopen to retry.';
  appendChildren(body, [msg]);
}
function disableFailedTuningResync(rid) {
  tuningLoaded = false;
  ensureFailedTuningTitle(rid);
  ensureFailedTuningBody();
  setModalStatus('tuning_status', tuningStatusText(false), true);
  syncTuningButtons(tuningBusy);
  showDialogOnce('tuning_modal');
}
function finishResyncTarget(ok, rid, myEp, closedToast = '') {
  if (!ok) {
    disableFailedTuningResync(rid);
    if (closedToast) showClosedResyncToast(rid, closedToast, false);
    return null;
  }
  const active = currentRobotObj();
  if (active?.id === rid) return fetchAndApplyTuning(active, myEp, false);
  closeTuningModal();
  showToast(closedToast ? `${robotNameForId(rid)}: ${closedToast} Active robot changed.` : 'Active robot changed; reopen tuning for the current robot.');
  return null;
}
async function retryInvalidatedTuningOpen(active, myEp, myFetch, allowRetry) {
  if (!allowRetry) { applyOpenedTuning(null, active); return; }
  const ok = await refreshRobotsForTuning();
  if (myEp !== tuningModalEpoch || myFetch !== tuningFetchSeq) return;
  if (!ok) { applyOpenedTuning(null, active); return; }
  const cur = currentRobotObj();
  if (cur?.id === active.id) { await fetchAndApplyTuning(cur, myEp, false); return; }
  closeTuningModal();
  showToast('Active robot changed; reopen tuning for the current robot.');
}
function isActiveRobotMismatch(rid) {
  return Boolean(robotsData.active_robot && rid !== robotsData.active_robot);
}
async function fetchAndApplyTuning(active, myEp, allowRetry = true) {
  const myFetch = ++tuningFetchSeq, openWriteSeq = tuningWriteSeq, openCommitEpoch = tuningCommitEpoch;
  const data = await apiRequest(`api/robots/${encodeURIComponent(active.id)}/tuning`, null, 'GET').catch((e) => ({ _err: e?.message || '' }));
  if (myEp !== tuningModalEpoch || myFetch !== tuningFetchSeq) return;
  if (isActiveRobotMismatch(active.id)) {
    closeTuningModal();
    showToast('Active robot changed; reopen tuning for the current robot.');
    return;
  }
  if (isTuningCommitInvalidated(active.id, openCommitEpoch)) {
    await retryInvalidatedTuningOpen(active, myEp, myFetch, allowRetry);
    return;
  }
  applyFreshOpenedTuning(data, active, openWriteSeq);
}
function crossTabResyncClosed(rid, prevActive, ok) {
  return ok && prevActive === rid && Boolean(robotsData.active_robot) && robotsData.active_robot !== rid;
}
function notifyClosedResync(rid, prevActive, hadCalib, closedToast, ok) {
  if (crossTabResyncClosed(rid, prevActive, ok)) {
    if (closedToast) showToast(`${robotNameForId(rid)}: ${closedToast} Active robot changed; reopen ${staleModalCloseLabel(hadCalib, true)} for the current robot.`);
    return;
  }
  if (!tuningOpenJustFailed(ok)) showClosedResyncToast(rid, closedToast, ok);
}
async function resyncInvalidatedTuning(rid, closedToast = '') {
  clearPlanOverlaysForRobot(rid);
  if (!tuningModalOpen() || tuningRobotId !== rid) {
    await resyncOutsideActiveTuning(rid, closedToast);
    return;
  }
  const curEp = tuningModalEpoch, myFetch = ++tuningFetchSeq;
  const prevActive = robotsData.active_robot || '', hadCalib = calibModalVisible();
  const ok = await refreshRobotsForTuning();
  if (!tuningModalOpen() || isStaleTuningResync(curEp, myFetch, rid)) {
    notifyClosedResync(rid, prevActive, hadCalib, closedToast, ok);
    return;
  }
  await finishResyncTarget(ok, rid, curEp, closedToast);
}
async function openTuningModal() {
  closeMenus();
  const myEp = ++tuningModalEpoch;
  lastTuningOpenFailEp = -1;
  tuningRobotId = '';
  setTuningModalTitle(null);
  tuningBusy = tuningOpsInFlight > 0;
  tuningLoaded = false;
  const body = document.getElementById('tuning_body');
  if (body) appendChildren(body, []);
  setModalStatus('tuning_status', 'Loading tuning...', false);
  syncTuningButtons(true);
  showDialogOnce('tuning_modal');
  restoreToastHost();
  const ok = await refreshRobotsForTuning();
  if (myEp !== tuningModalEpoch) return;
  const active = currentRobotObj();
  if (!ok || !active) { closeTuningModal(); lastTuningOpenFailEp = tuningModalEpoch; showToast('Unable to load robot profiles.'); return; }
  tuningRobotId = active.id;
  setTuningModalTitle(active);
  await fetchAndApplyTuning(active, myEp, true);
}
function closeTuningModal() {
  tuningModalEpoch++;
  tuningFetchSeq++;
  tuningRobotId = '';
  setTuningModalTitle(null);
  tuningBusy = tuningOpsInFlight > 0;
  syncTuningButtons(tuningBusy);
  const dlg = document.getElementById('tuning_modal');
  if (dlg?.close && !isFallbackDlgOpen(dlg)) dlg.close();
  else if (dlg) closeFallbackDialog(dlg, true);
  restoreMenuModalFocus();
}
function readTuningField(spec, payload) {
  const el = document.getElementById(`tn_${spec.key}`);
  if (!el) { payload[spec.key] = spec.default; return ''; }
  if (spec.type === 'bool') { payload[spec.key] = !!el.checked; return ''; }
  if (spec.type === 'select') { payload[spec.key] = el.value; return ''; }
  const chk = validateNumInput(el, spec.label);
  if (!chk.ok) return chk.msg;
  if (spec.type === 'int' && !Number.isInteger(chk.val)) return `${spec.label} must be a whole number.`;
  payload[spec.key] = chk.val;
  return '';
}
function updateSingleTuningInput(spec, val) {
  const el = document.getElementById(`tn_${spec.key}`);
  if (!el) return;
  if (spec.type === 'bool') el.checked = !!val;
  else el.value = String(val ?? spec.default);
}
function collectTuningPayload() {
  const payload = {};
  for (const s of (robotsData.tuning_schema || [])) {
    const err = readTuningField(s, payload);
    if (err) return { error: err };
  }
  return { payload };
}
function canRefreshReopenedTuning(myEp) {
  return myEp !== tuningModalEpoch && tuningModalOpen() && !tuningBusy && tuningLoaded;
}
function refreshReopenedTuningIfNeeded(myEp, startWriteSeq) {
  if (!canRefreshReopenedTuning(myEp)) return;
  if (lastTuningCommit?.rid === tuningRobotId && lastTuningCommit.writeSeq > startWriteSeq) {
    renderTuningModal(lastTuningCommit.tuning, tuningModelDefaults);
    setModalStatus('tuning_status', lastTuningCommit.msg, false);
  }
}
function finishTuningOp(myEp, btn, hadFocus, startWriteSeq) {
  tuningOpsInFlight = Math.max(0, tuningOpsInFlight - 1);
  tuningBusy = tuningOpsInFlight > 0;
  refreshReopenedTuningIfNeeded(myEp, startWriteSeq);
  if (tuningModalOpen()) syncTuningButtons(tuningBusy);
  const focusEl = (btn?.id && document.getElementById(btn.id)) || btn;
  restoreBusyBtnFocus(focusEl, hadFocus);
}
async function runTuningOp(btnId, fn) {
  if (tuningOpsInFlight > 0 || tuningBusy) return;
  const btn = document.getElementById(btnId);
  const hadFocus = !!btn && document.activeElement === btn;
  const myEp = tuningModalEpoch, startWriteSeq = tuningWriteSeq;
  tuningOpsInFlight++;
  tuningBusy = true;
  tuningBusyEpoch = myEp;
  syncTuningButtons(true);
  try {
    await withBusy(btnId, fn, { skipFocusRestore: true });
  } finally {
    finishTuningOp(myEp, btn, hadFocus, startWriteSeq);
  }
}
function reportTuningFail(res, fresh, failMsg) {
  const errMsg = res?.message || res?.error || failMsg;
  if (fresh) setModalStatus('tuning_status', errMsg, true);
  else showToast(errMsg);
}
function needsTuningResync(rid, startCommitEpoch, res) {
  return isTuningCommitInvalidated(rid, startCommitEpoch) || !isPlainObj(res.tuning);
}
async function finishTuningFullRes(res, myEp, okMsg, failMsg, rid, startCommitEpoch = tuningCommitEpoch) {
  const fresh = isTuningFresh(myEp);
  if (!res || res.success === false) { reportTuningFail(res, fresh, failMsg); return; }
  if (needsTuningResync(rid, startCommitEpoch, res)) { await resyncInvalidatedTuning(rid, okMsg); return; }
  recordTuningCommit(rid, res.tuning, okMsg);
  clearPlanOverlaysForRobot(rid);
  if (fresh) {
    renderTuningModal(res.tuning, tuningModelDefaults);
    syncTuningButtons(tuningBusy);
    setModalStatus('tuning_status', okMsg);
    await loadRobots();
    return;
  }
  await syncClosedTuningToast(rid, okMsg);
}
async function saveTuningModal() {
  const rid = tuningRobotId || currentRobotObj()?.id;
  if (!rid) return;
  const parsed = collectTuningPayload();
  if (parsed.error) { setModalStatus('tuning_status', parsed.error, true); return; }
  const myEp = tuningModalEpoch, startCommitEpoch = tuningCommitEpoch;
  await runTuningOp('btn_tuning_save', async () => {
    const res = await callApi(`api/robots/${encodeURIComponent(rid)}/tuning`, parsed.payload, 'PATCH', { silentToast: true });
    await finishTuningFullRes(res, myEp, 'Tuning saved.', 'Failed to save tuning.', rid, startCommitEpoch);
  });
}
function applySingleTuningReset(key, tuning) {
  const spec = (robotsData.tuning_schema || []).find((s) => s.key === key);
  if (spec) updateSingleTuningInput(spec, tuning?.[key]);
  else { renderTuningModal(tuning, tuningModelDefaults); syncTuningButtons(tuningBusy); }
  setModalStatus('tuning_status', `Restored default for ${spec?.label || key}.`);
}
async function finishSingleTuningRes(res, myEp, key, rid, startCommitEpoch = tuningCommitEpoch) {
  const fresh = isTuningFresh(myEp);
  if (!res || res.success === false) { reportTuningFail(res, fresh, 'Failed to reset value.'); return; }
  const spec = (robotsData.tuning_schema || []).find((s) => s.key === key);
  const okMsg = `Restored default for ${spec?.label || key}.`;
  if (needsTuningResync(rid, startCommitEpoch, res)) { await resyncInvalidatedTuning(rid, okMsg); return; }
  recordTuningCommit(rid, res.tuning, okMsg);
  clearPlanOverlaysForRobot(rid);
  if (fresh) { applySingleTuningReset(key, res.tuning); await loadRobots(); return; }
  await syncClosedTuningToast(rid, okMsg);
}
async function resetOneTuning(key) {
  const rid = tuningRobotId || currentRobotObj()?.id;
  if (!rid) return;
  const myEp = tuningModalEpoch, startCommitEpoch = tuningCommitEpoch;
  await runTuningOp(`tn_rst_${key}`, async () => {
    const res = await callApi(`api/robots/${encodeURIComponent(rid)}/tuning/reset`, { key }, 'POST', { silentToast: true });
    await finishSingleTuningRes(res, myEp, key, rid, startCommitEpoch);
  });
}
async function resetAllTuning() {
  const myEp = tuningModalEpoch, rid = tuningRobotId || currentRobotObj()?.id;
  if (!rid || !(await uiConfirm('Restore all tuning values to model defaults?'))) return;
  if (!isTuningFresh(myEp)) return;
  const startCommitEpoch = tuningCommitEpoch;
  await runTuningOp('btn_tuning_reset_all', async () => {
    const res = await callApi(`api/robots/${encodeURIComponent(rid)}/tuning/reset`, {}, 'POST', { silentToast: true });
    await finishTuningFullRes(res, myEp, 'Restored all default tuning values.', 'Failed to restore defaults.', rid, startCommitEpoch);
  });
}
function shouldSyncCalibModel(syncModel) {
  return syncModel || (!calibManualDirty && !calibModelDirty);
}
function syncCalibManualSection(eff, forceSync, keepModelSelect = false) {
  const syncModel = forceSync && !keepModelSelect;
  if (syncModel) calibModelDirty = false;
  if (shouldSyncCalibModel(syncModel)) populateCalibModelSelect();
  if (forceSync || !calibManualDirty) syncManualCalibInputs(eff);
}
function syncAutoCalFromCalibRes(c, keepStatus = false) {
  if (c.auto_cal_active !== true) {
    autoCalActive = false;
    syncButtonStates();
    scheduleCalibPoll(c.active);
    return;
  }
  autoCalActive = true;
  activeCalibFlag = true;
  if (!keepStatus) { calibPreserveStatus = false; calibPreserveWasBlocked = false; }
  renderAutoCalStatus(c.auto_cal ? { active: true, ...c.auto_cal } : { active: true }, keepStatus);
}
function syncCalibPreserveStatus(c, opts) {
  calibPreserveStatus = !(c.error || calibPreserveErr) && !!opts.preserveStatus;
  if (!calibPreserveStatus) calibPreserveWasBlocked = false;
}
function renderCalibData(c, opts = {}) {
  const d = c.draft || {};
  calibLoading = false;
  hasCalibDraft = Object.keys(d).length > 0;
  activeCalibFlag = !!c.active;
  if (!isCalibResActive(c)) calibCancelPending = false;
  syncCalibPreserveStatus(c, opts);
  setCalibStepTexts(d);
  const keptStatus = syncCalibStatusIfKept(c, opts);
  const eff = c.preview || c.saved || {};
  const us = document.getElementById('calib_user_summary');
  if (us) us.innerText = formatCalibUserSummary(eff);
  updateCalibWallCopy(eff);
  syncCalibManualSection(eff, !!opts.forceSync, !!opts.keepModelSelect);
  document.getElementById('calib_summary').innerText = formatCalibSummary(eff, c);
  document.getElementById('calib_cpp').innerText = c.cpp_snippet || '';
  syncCppTabindex();
  syncAutoCalFromCalibRes(c, keptStatus);
}
function isAutoCalCancelling(data) {
  return calibCancelPending && data?.active === true;
}
function writeAutoCalStatus(msg, hasErr) {
  if (!hasErr) { calibPreserveStatus = false; calibPreserveWasBlocked = false; }
  setCalibStatusText(msg, hasErr);
}
function applyAutoCalStatusText(data, msg, wasPollErr, keepStatus = false) {
  const hasErr = !!data?.error;
  if ((calibPreserveErr || keepStatus) && !hasErr) return;
  if (hasErr || !isAutoCalCancelling(data)) { writeAutoCalStatus(msg, hasErr); return; }
  if (wasPollErr) setCalibStatusText('Cancelling calibration...', false);
}
function renderAutoCalStatus(data, keepStatus = false) {
  const msg = data?.error || data?.message || data?.state || (data?.active ? 'Auto-calibration running...' : 'Auto-calibration finished.');
  const el = document.getElementById('cal_auto_msg');
  if (el) el.innerText = msg;
  const wasPollErr = calibPollErrShown;
  calibPollErrShown = false;
  applyAutoCalStatusText(data, msg, wasPollErr, keepStatus);
  activeCalibFlag = !!data?.active;
  syncButtonStates();
  scheduleCalibPoll(activeCalibFlag);
}
function handleAutoCalStatusErr(data) {
  const errMsg = data?.error || data?.message || 'Auto-calibration status error.';
  autoCalActive = false;
  activeCalibFlag = false;
  calibCancelPending = false;
  calibPreserveErr = true;
  const el = document.getElementById('cal_auto_msg');
  if (el) el.innerText = errMsg;
  setCalibStatusText(errMsg, true);
  syncButtonStates();
  scheduleCalibPoll(false);
  return { done: false, preserveStatus: true };
}
function finishAutoCalStatus(data, myPollEp = pollEpoch) {
  autoCalActive = false;
  activeCalibFlag = false;
  calibCancelPending = false;
  const msg = data?.error || data?.message || '';
  const el = document.getElementById('cal_auto_msg');
  if (el) el.innerText = msg;
  if (msg) {
    const isErr = !!data?.error || data?.phase === 'error';
    calibPreserveErr = isErr;
    calibPreserveStatus = !isErr;
    calibPreserveWasBlocked = !isErr && isCalibHardBlocked(!!st.status?.engaged);
    setCalibStatusText(msg, isErr);
  }
  refreshMetaWithNotice(myPollEp);
  void poll();
  return { done: true, preserveStatus: !!msg };
}
async function pollAutoCalStatus(mySeq) {
  const myPollEp = pollEpoch;
  const data = await apiRequest('api/calibration/auto_status', null, 'GET');
  if (mySeq !== calibLoadSeq) return { done: false, preserveStatus: false };
  if (!data || data.success === false) return handleAutoCalStatusErr(data);
  if (data.active === false) return finishAutoCalStatus(data, myPollEp);
  renderAutoCalStatus(data);
  return { done: false, preserveStatus: false };
}
function handleRefreshCalibErr(e, mySeq) {
  if (mySeq !== calibLoadSeq) return;
  calibLoading = false;
  calibPollErrShown = true;
  syncButtonStates();
  setCalibStatusText(`ERROR: ${e.message || e}`, true);
  scheduleCalibPoll(isCalibOn());
}
function finishAutoCalNextOpts(r, opts) {
  if (!r.done) return null;
  return r.preserveStatus ? { ...opts, preserveStatus: true } : opts;
}
async function refreshCalib(opts = {}) {
  const mySeq = ++calibLoadSeq;
  try {
    const nextOpts = autoCalActive ? finishAutoCalNextOpts(await pollAutoCalStatus(mySeq), opts) : opts;
    if (nextOpts === null) return;
    const data = await apiRequest('api/calibration', null, 'GET');
    if (mySeq === calibLoadSeq) renderCalibData(data, nextOpts);
  } catch (e) {
    handleRefreshCalibErr(e, mySeq);
  }
}
const CALIB_BTN_IDS = { right_wall: 'btn_cal_rw', front_wall: 'btn_cal_fw', rear_wall: 'btn_cal_bw', spin: 'btn_cal_sp' };
function setCalibStatusText(msg, isErr = false) {
  const stEl = document.getElementById('calib_status');
  if (!stEl) return;
  calibBlockedHintShown = false;
  stEl.innerText = msg;
  stEl.style.color = isErr ? 'var(--calib-err)' : 'var(--calib-ok)';
  if (isErr) stEl.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
}
function handleCalibActionError(e) {
  calibLoadSeq++;
  scheduleCalibPoll(isCalibOn());
  calibCancelPending = false;
  calibPollErrShown = false;
  calibPreserveErr = true;
  setCalibStatusText(`ERROR: ${e.message || e}`, true);
  if (e?.status === 409) { void poll(); void refreshCalib({ preserveStatus: true }); }
}
function applyImmediateCalibRes(res, okMsg, onlyWhileActive = false) {
  if (res?.status && typeof res.status === 'object') {
    renderCalibData(res.status, calibRefreshOpts(okMsg, onlyWhileActive));
  } else if (res?.started) {
    activeCalibFlag = true; syncButtonStates(); scheduleCalibPoll(true);
  }
}
function calibActionStale(actionEpoch) {
  return !calibModalVisible() || actionEpoch !== calibModalEpoch;
}
function calibRefreshOpts(okMsg, onlyWhileActive) {
  if (!okMsg) return {};
  return onlyWhileActive ? { preserveWhileActive: true } : { preserveStatus: true };
}
function syncCancelPendingFlag(res, onlyWhileActive) {
  if (res && res.active === false) { activeCalibFlag = false; autoCalActive = false; calibCancelPending = false; return; }
  if (onlyWhileActive) calibCancelPending = true;
}
function calibResError(res) {
  return res?.status?.error || res?.error || '';
}
function applyCalibOkMsg(okMsg, onlyWhileActive, errTxt) {
  if (errTxt) {
    calibPreserveErr = true;
    setCalibStatusText(`ERROR: ${errTxt}`, true);
    return;
  }
  if (okMsg && (!onlyWhileActive || isCalibOn())) setCalibStatusText(okMsg);
}
function maybeRefreshStaleActiveCalib(res, actionEpoch) {
  if (!calibActionStale(actionEpoch) && (res?.started === true || res?.status?.active === true)) {
    void refreshCalib(calibPreserveErr ? { preserveStatus: true } : {});
  }
}
function maybeClearCalibModelDirty(modSeqSnap, clearModelDirty) {
  if (!clearModelDirty || (modSeqSnap !== null && modSeqSnap !== calibModelEditSeq)) return;
  calibModelDirty = false;
  populateCalibModelSelect();
}
function clearCalibDirtyOnSave(res, okMsg, manSeqSnap = null, errTxt = '', modSeqSnap = null, clearModelDirty = false, myPollEp = pollEpoch) {
  if (!(res?.saved || okMsg.includes('Calibration saved'))) return;
  if (!errTxt && (manSeqSnap === null || manSeqSnap === calibManualEditSeq)) calibManualDirty = false;
  if (!errTxt) maybeClearCalibModelDirty(modSeqSnap, clearModelDirty);
  refreshMetaWithNotice(myPollEp);
}
function handleStaleCalibActionRes(res, myPollEp = pollEpoch) {
  if (res?.saved && myPollEp === pollEpoch) refreshMetaWithNotice(myPollEp);
  const errTxt = res?.success === false ? (res.error || res.message || 'Calibration failed') : calibResError(res);
  if (errTxt) showToast(errTxt);
}
async function handleCalibActionRes(res, okMsg, actionEpoch = calibModalEpoch, onlyWhileActive = false, myActSeq = calibActionSeq, manSeqSnap = null, modSeqSnap = null, clearModelDirty = false, myPollEp = pollEpoch) {
  if (myActSeq !== calibActionSeq) { maybeRefreshStaleActiveCalib(res, actionEpoch); return; }
  if (calibActionStale(actionEpoch)) { handleStaleCalibActionRes(res, myPollEp); return; }
  if (res?.success === false) {
    calibLoadSeq++; scheduleCalibPoll(isCalibOn()); calibCancelPending = false; calibPollErrShown = false; calibPreserveErr = true;
    setCalibStatusText(`ERROR: ${res.error || res.message || 'Calibration failed'}`, true);
    return;
  }
  const errTxt = calibResError(res);
  clearCalibDirtyOnSave(res, okMsg, manSeqSnap, errTxt, modSeqSnap, clearModelDirty, myPollEp);
  syncCancelPendingFlag(res, onlyWhileActive);
  applyImmediateCalibRes(res, okMsg, onlyWhileActive);
  applyCalibOkMsg(okMsg, onlyWhileActive, errTxt);
  syncButtonStates();
  if (onlyWhileActive) void poll();
  await refreshCalib(errTxt ? { preserveStatus: true } : calibRefreshOpts(okMsg, onlyWhileActive));
}
async function execCalibActionReq(url, body, okMsg, onlyWhileActive = false, myActSeq = calibActionSeq, clearModelDirty = false) {
  const actionEpoch = calibModalEpoch, myPollEp = pollEpoch, manSeqSnap = calibManualEditSeq, modSeqSnap = calibModelEditSeq;
  try {
    await handleCalibActionRes(await apiRequest(url, body), okMsg, actionEpoch, onlyWhileActive, myActSeq, manSeqSnap, modSeqSnap, clearModelDirty, myPollEp);
  } catch (e) {
    if (!calibActionStale(actionEpoch) && myActSeq === calibActionSeq) handleCalibActionError(e);
    else if (!isAbortError(e)) showToast(e?.message || 'Calibration request failed');
  }
}
function calibActionBlocked(btnId, onlyWhileActive) {
  if (busyIds.has(btnId)) return true;
  return isCalibActionInFlight() && !onlyWhileActive;
}
function decPreReopen(startEpoch) {
  const wasPre = startEpoch < calibModalEpoch && calibPreReopenInFlight > 0;
  if (wasPre) calibPreReopenInFlight--;
  calibActionsInFlight = Math.max(0, calibActionsInFlight - 1);
  if (!calibActionsInFlight) calibPreReopenInFlight = 0;
  return wasPre;
}
function finishCalibAction(btn, hadFocus, startEpoch) {
  const wasPre = decPreReopen(startEpoch);
  syncButtonStates();
  restoreBusyBtnFocus(btn, hadFocus);
  if (wasPre && !calibActionsInFlight && calibModalVisible()) {
    void refreshCalib(calibPreserveErr ? { preserveStatus: true } : {});
  }
}
async function runCalibAction(btnId, url, body = {}, okMsg = '', onlyWhileActive = false, clearModelDirty = false) {
  if (calibActionBlocked(btnId, onlyWhileActive)) return;
  const btn = document.getElementById(btnId);
  const hadFocus = !!btn && document.activeElement === btn;
  const startEpoch = calibModalEpoch, myActSeq = ++calibActionSeq;
  calibActionsInFlight++;
  calibPreserveStatus = false;
  clearCalibFlags();
  syncButtonStates();
  try {
    await withBusy(btnId, () => execCalibActionReq(url, body, okMsg, onlyWhileActive, myActSeq, clearModelDirty), { skipFocusRestore: true });
  } finally {
    finishCalibAction(btn, hadFocus, startEpoch);
  }
}
async function runCalibStep(step) {
  await runCalibAction(CALIB_BTN_IDS[step] || `btn_cal_${step}`, 'api/calibration/step', { step });
}
async function cancelCalib() {
  const url = (autoCalActive || isAutoCalBusy()) ? 'api/calibration/auto_stop' : 'api/calibration/cancel';
  await runCalibAction('btn_calib_cancel', url, {}, 'Cancelling calibration...', true);
}
async function applyCalib() {
  await runCalibAction('btn_calib_apply', 'api/calibration/apply', {}, 'Calibration saved. It will apply on next bridge connect.');
}
async function resetCalib() {
  const myEp = calibModalEpoch;
  if (!(await uiConfirm('Reset calibration geometry back to factory defaults?')) || !canProceedAfterCalibConfirm(myEp)) return;
  await runCalibAction('btn_calib_reset', 'api/calibration/reset', {}, '', false, true);
}

function bindClick(id, fn) {
  const el = document.getElementById(id);
  if (el) el.addEventListener('click', fn);
}
function dismissMenuOutside(id, target) {
  const el = document.getElementById(id);
  if (el?.open && typeof el.contains === 'function' && !el.contains(target)) el.open = false;
}
function clampMenuOffset(rect, menuW, winW) {
  if (!winW) return rect.right < menuW + 8 ? 0 : null;
  const maxLeft = Math.max(8, winW - menuW - 8);
  const absLeft = Math.max(8, Math.min(maxLeft, rect.right - menuW));
  return Math.round(absLeft - rect.left);
}
function applyMenuMaxHeight(body, rect) {
  const winH = typeof window !== 'undefined' ? Number(window.innerHeight || 0) : 0;
  if (winH > 0 && Number.isFinite(rect?.bottom)) {
    body.style.maxHeight = `${Math.max(120, Math.floor(winH - rect.bottom - 12))}px`;
  }
}
function applyMenuOffset(body, rect) {
  applyMenuMaxHeight(body, rect);
  const menuW = Math.max(168, body.getBoundingClientRect?.().width || 0);
  const winW = typeof window !== 'undefined' ? Number(window.innerWidth || 0) : 0;
  if (rect.right - menuW >= 8) {
    body.style.left = '';
    body.style.right = '';
    return;
  }
  const dx = clampMenuOffset(rect, menuW, winW);
  body.style.left = dx !== null ? `${dx}px` : '';
  body.style.right = dx !== null ? 'auto' : '';
}
function alignMenuBody(el) {
  const body = el.querySelector?.('.menu-body');
  const rect = body?.style && el.getBoundingClientRect ? el.getBoundingClientRect() : null;
  if (rect) applyMenuOffset(body, rect);
}
function realignOpenMenus() {
  MENU_IDS.forEach((id) => {
    const el = document.getElementById(id);
    if (el?.open) alignMenuBody(el);
  });
}
function bindMenuDismiss() {
  MENU_IDS.forEach((id) => {
    const el = document.getElementById(id);
    el?.addEventListener('toggle', () => {
      if (!el.open) return;
      closeMenus(id);
      alignMenuBody(el);
    });
  });
  document.addEventListener?.('click', (ev) => {
    MENU_IDS.forEach((id) => dismissMenuOutside(id, ev.target));
  });
}
function onCalibModalClose() {
  if (calibModalVisible()) return;
  const retFocus = calibReturnFocusEl;
  calibReturnFocusEl = null;
  calibModalEpoch++;
  calibLoadSeq++; clearCalibFlags(); calibLoading = false;
  clearCalibTimer();
  syncButtonStates();
  renderStatus();
  restoreMenuModalFocus(retFocus);
}
function onTuningModalClose() {
  if (tuningModalOpen()) return;
  tuningModalEpoch++;
  tuningFetchSeq++;
  tuningRobotId = '';
  setTuningModalTitle(null);
  tuningBusy = tuningOpsInFlight > 0;
  syncTuningButtons(tuningBusy);
  restoreMenuModalFocus();
}
function onRobotModalClose() {
  if (isModalIdOpen('robot_modal')) return;
  robotModalEpoch++;
  restoreMenuModalFocus();
}
function onVisibilityChange() {
  if (document.hidden) { clearPollTimer(); clearCalibTimer(); resetPointerState(); return; }
  void poll();
  if (isCalibOn() && calibModalVisible()) void refreshCalib();
}
function syncQuietOptSummary() {
  const sum = document.querySelector?.('#sec_clean_opts > summary');
  if (!sum) return;
  sum.textContent = document.getElementById('quiet_test_cb')?.checked ? 'Options (Quiet Test ON)' : 'Options';
}
function bindCalibDirtyInputs() {
  const mark = () => { calibManualDirty = true; calibManualEditSeq++; };
  document.getElementById('cal_model_select')?.addEventListener('change', () => { calibModelDirty = true; calibModelEditSeq++; });
  ['cal_shape_select', 'cal_wall_select', 'cm_lds_is_cw'].forEach((id) => {
    document.getElementById(id)?.addEventListener('change', mark);
  });
  MANUAL_KIN_KEYS.forEach((k) => {
    document.getElementById(`cm_${k}`)?.addEventListener('input', mark);
  });
}
function bindControlInputs() {
  MAP_LAYER_IDS.forEach(([_k, id]) => document.getElementById(id)?.addEventListener('change', toggleMapLayers));
  document.getElementById('layer_outlines_cb')?.addEventListener('change', (ev) => { showOutlines = !!ev?.target?.checked; saveLayerPrefs(); draw(); });
  document.getElementById('layer_live_scan_cb')?.addEventListener('change', (ev) => { showLiveScan = !!ev?.target?.checked; saveLayerPrefs(); draw(); });
  document.getElementById('rooms_select_all')?.addEventListener('change', (ev) => toggleAllRooms(ev.target.checked));
  document.getElementById('floor_select')?.addEventListener('change', (ev) => switchFloor(ev.target.value));
  document.getElementById('robot_select')?.addEventListener('change', (ev) => void switchRobot(ev.target.value));
  document.getElementById('robot_default_floor')?.addEventListener('change', (ev) => void updateRobotDefaultFloor(ev.target.value));
  document.getElementById('cal_shape_select')?.addEventListener('change', (ev) => syncCalibShapeVisibility(ev.target.value));
  document.getElementById('quiet_test_cb')?.addEventListener('change', syncQuietOptSummary);
  document.getElementById('sec_diag')?.addEventListener('toggle', realignOpenMenus);
  document.getElementById('sec_cal_adv')?.addEventListener('toggle', syncCppTabindex);
  bindCalibDirtyInputs();
  syncQuietOptSummary();
  document.getElementById('robot_dlg_form')?.addEventListener('submit', (ev) => void saveRobotModal(ev));
  document.getElementById('rd_model')?.addEventListener('change', onRobotModelSelectChange);
  document.getElementById('theme_select')?.addEventListener('change', (ev) => { applyTheme(ev.target.value); saveUiPrefs(); });
  document.getElementById('calib_modal')?.addEventListener('close', onCalibModalClose);
  document.getElementById('tuning_modal')?.addEventListener('close', onTuningModalClose);
  document.getElementById('robot_modal')?.addEventListener('close', onRobotModalClose);
  document.addEventListener?.('visibilitychange', onVisibilityChange);
  window.addEventListener?.('blur', resetPointerState);
  bindMenuDismiss();
  document.addEventListener?.('keydown', handleKeydown);
}
function runMenuAction(btnId, fn) {
  closeMenus();
  return withBusy(btnId, fn);
}
function finishApiRetry(hadPending) {
  pollInFlight = false;
  pollPending = false;
  syncApiBanner();
  if (hadPending && !startupLoadError && !document.hidden) {
    if (pollTimer) clearTimeout(pollTimer);
    pollTimer = setTimeout(poll, 0);
    return;
  }
  scheduleNextPoll();
}
async function runApiRetry() {
  pollInFlight = true;
  apiRetryInFlight = true;
  const txt = document.getElementById('api_err_txt');
  if (txt) txt.innerText = 'Retrying connection...';
  let hadPending = false;
  try {
    robotsRetryAfter = 0;
    await ensureStartupLoaded();
    if (!startupLoadError || floorReloadDirty) await fetchAndApplyState({ skipStartup: true });
  } catch (e) {
    handlePollError(e);
  } finally {
    apiRetryInFlight = false;
    hadPending = pollPending;
  }
  finishApiRetry(hadPending);
}
async function retryApiStartup() {
  if (floorSwitchInFlight || pollInFlight) { setFoot('Refresh already in progress...'); showToast('Refresh already in progress...'); return; }
  await withBusy('btn_api_retry', runApiRetry);
}
function bindUiEvents() {
  const clicks = [
    ['btn_api_retry', retryApiStartup],
    ['btn_toast_close', hideToast],
    ['btn_clear_err', () => withBusy('btn_clear_err', () => callApi('api/error/clear'))],
    ['m_select', () => setMode('select')], ['m_nav', () => setMode('nav')],
    ['m_pose', () => setMode('set_pose')],
    ['m_ko', () => setMode('draw_ko')], ['m_bo', () => setMode('draw_bo')],
    ['m_div', () => setMode('draw_divider')],
    ['btn_map_home', () => runMenuAction('btn_map_home', () => startMapping('stock_clean'))],
    ['btn_quiet_remap', () => runMenuAction('btn_quiet_remap', () => startMapping('quiet_remap'))],
    ['btn_save_map', saveMap], ['btn_stop_map', stopMapping],
    ['btn_engage', () => runMenuAction('btn_engage', () => callApi('api/engage'))],
    ['btn_undock', () => runMenuAction('btn_undock', () => callApi('api/undock'))],
    ['btn_disengage', () => runMenuAction('btn_disengage', () => callApi('api/disengage'))],
    ['btn_calib', openCalib], ['btn_tuning', openTuningModal],
    ['btn_robot_add', () => openRobotModal(false)], ['btn_robot_edit', () => openRobotModal(true)],
    ['btn_robot_del', deleteOtherRobot], ['rd_cancel', closeRobotModal],
    ['btn_tuning_close', closeTuningModal], ['btn_tuning_save', saveTuningModal],
    ['btn_tuning_reset_all', resetAllTuning],
    ['btn_cal_load_preset', loadCalibModelPreset], ['btn_cal_save_manual', saveManualCalib],
    ['btn_cal_auto_all', startAutoCalAll],
    ['btn_floor_add', createFloor], ['btn_floor_rename', renameFloor], ['btn_floor_del', deleteFloor],
    ['btn_onboard_calib', openCalib], ['btn_onboard_map', () => withBusy('btn_onboard_map', () => startMapping('stock_clean'))],
    ['btn_rotate_view', toggleViewRotation],
    ['btn_zoom_out', () => setZoom(zoomFactor - 0.25)],
    ['btn_zoom_in', () => setZoom(zoomFactor + 0.25)],
    ['btn_zoom_reset', () => setZoom(1)],
    ['btn_pause_resume', pauseOrResumeClean], ['btn_stop_clean', stopClean],
    ['btn_dock', returnToDock],
    ['draw_save_btn', finishPoly], ['draw_undo_btn', undoDraftPoint],
    ['draw_remove_pt_btn', () => removeDraftPoint()],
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
  ['ui_dialog', 'tuning_modal', 'robot_modal', 'calib_modal'].forEach((id) => {
    document.getElementById(id)?.addEventListener?.('close', restoreToastHost);
  });
  bindControlInputs();
}
function isInteractiveRole(target) {
  if (!target) return false;
  if (target.getAttribute?.('role') === 'button') return true;
  return typeof target.closest === 'function' && !!target.closest('[role="button"]');
}
function isInteractiveTarget(target) {
  const tag = String(target?.tagName || '').toUpperCase();
  if (isInteractiveRole(target)) return true;
  return tag === 'BUTTON' || tag === 'SUMMARY' || tag === 'SELECT' || tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'A';
}
function handleEscapeKey() {
  if (closeMenus()) return;
  if (mode !== 'select' && mode !== 'nav') { setMode('select'); return; }
  if (mode === 'select' && highlightedItem) { highlightedItem = null; renderLists(); draw(); }
}
function isUndoKey(ev) {
  return Boolean((ev.ctrlKey || ev.metaKey) && String(ev.key).toLowerCase() === 'z');
}
function handleDrawNameEnter(ev, minPts) {
  if (ev.key === 'Enter' && polyPts.length >= minPts) { ev.preventDefault?.(); void finishPoly(); }
}
function isRemovePointKey(ev) {
  return ev.key === 'Delete' || ev.key === 'Backspace';
}
function handleDrawMapKey(ev, minPts) {
  if (mode === 'edit_divider' && isRemovePointKey(ev) && selectedVertexIdx >= 0) {
    ev.preventDefault?.(); removeDraftPoint(selectedVertexIdx); return;
  }
  if (mode !== 'edit_divider' && isUndoKey(ev) && polyPts.length > 0) {
    ev.preventDefault?.(); undoDraftPoint(); return;
  }
  handleDrawNameEnter(ev, minPts);
}
function handleDrawKey(ev) {
  const minPts = isDividerDrawMode(mode) ? 2 : 3;
  if (ev.target?.id === 'draw_name') { handleDrawNameEnter(ev, minPts); return; }
  if (isInteractiveTarget(ev.target)) return;
  handleDrawMapKey(ev, minPts);
}
function closeFallbackModalOnEsc(ev) {
  const uiDlg = document.getElementById('ui_dialog');
  if (isFallbackDlgOpen(uiDlg)) { ev?.preventDefault?.(); uiDlg.oncancel?.(ev); return true; }
  if (uiDlg?.open) return false;
  const pairs = [['tuning_modal', closeTuningModal], ['robot_modal', closeRobotModal], ['calib_modal', closeCalib]];
  for (const [id, closeFn] of pairs) {
    const el = document.getElementById(id);
    if (isDialogElOpen(id, el) && typeof el?.showModal !== 'function') { ev?.preventDefault?.(); closeFn(); return true; }
  }
  return false;
}
function anyModalVisible() {
  return Boolean(activeModalEl());
}
function maybeTrapFallbackTab(ev) {
  const dlg = ev.key === 'Tab' ? topFallbackModalEl() : null;
  if (!dlg) return false;
  trapFallbackModalTab(ev, dlg);
  return true;
}
function handleKeydown(ev) {
  if (ev.key === 'Escape' && closeFallbackModalOnEsc(ev)) return;
  if (maybeTrapFallbackTab(ev)) return;
  if (anyModalVisible()) return;
  if (ev.key === 'Escape') { handleEscapeKey(); return; }
  if (isDrawMode(mode)) handleDrawKey(ev);
}

mapWrap.addEventListener('wheel', (ev) => {
  if (!ev.deltaY || Math.abs(ev.deltaX || 0) > Math.abs(ev.deltaY)) return;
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
    pinchResidualTouch = false;
    if (mode === 'set_pose') { ev.preventDefault(); return; }
    const t = ev.touches[0];
    const pt = eventWorldXY({ clientX: t.clientX, clientY: t.clientY });
    if (pt && hasInteractiveDraftHandleAt(pt[0], pt[1], 20)) ev.preventDefault();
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
  } else if (dragVertexIdx >= 0 || mode === 'set_pose') {
    ev.preventDefault();
  }
}, { passive: false });
const onTouchEnd = (ev) => {
  const n = ev.touches ? ev.touches.length : 0;
  if (touchPinching && n < 2) {
    pinchResidualTouch = n >= 1;
    activePointers.clear();
    endPinch();
  } else if (pinchResidualTouch && n === 0) {
    pinchResidualTouch = false;
    suppressClickUntil = Date.now() + 400;
  }
};
cv.addEventListener('touchend', onTouchEnd);
cv.addEventListener('touchcancel', onTouchEnd);
window.addEventListener('resize', () => {
  const nw = window.innerWidth || 0;
  const onlyHeightShift = zoomFactor > 1.01 && Math.abs(nw - lastWinW) < 2;
  lastWinW = nw;
  if (!onlyHeightShift) recomputeZoomLayout(true);
  if (calibModalVisible()) syncCppTabindex();
  realignOpenMenus();
});
cv.addEventListener('pointerdown', handlePointerDown);
cv.addEventListener('pointermove', handlePointerMove);
window.addEventListener('pointerup', handlePointerUp);
window.addEventListener('pointercancel', handlePointerCancel);
cv.addEventListener('mousemove', (ev) => {
  if (!meta || !canHoverDraft() || dragVertexIdx >= 0) return;
  const pt = eventWorldXY(ev);
  if (!pt) return;
  hoverWorld = pt;
  draw();
});
cv.addEventListener('mouseleave', () => {
  if (!hoverWorld) return;
  hoverWorld = null; draw();
});
cv.addEventListener('contextmenu', (ev) => {
  if (mode !== 'edit_divider' || !meta) return;
  const pt = eventWorldXY(ev);
  const vIdx = pt ? findDraftVertexAt(pt[0], pt[1], 14) : -1;
  if (vIdx < 0) return;
  ev.preventDefault?.();
  removeDraftPoint(vIdx);
});
cv.addEventListener('click', async (ev) => {
  if (suppressClickOnce || Date.now() < suppressClickUntil) { suppressClickOnce = false; suppressClickUntil = 0; return; }
  if (!meta) return;
  const pt = eventWorldXY(ev);
  if (!pt) return;
  const [wx, wy] = pt;
  if (mode === 'nav') {
    if (floorSwitchInFlight || deleteOpInFlight || floorReloadDirty || isCalibOn() || isRobotBusyForNav()) {
      setFoot('Navigation unavailable while robot or floor is busy.');
      return;
    }
    void callApi('api/navigate', { x: wx, y: wy, yaw: 0.0, has_yaw: false });
  }
  else if (mode === 'draw_ko' || mode === 'draw_bo') { drawEpoch++; polyPts.push([Number(wx.toFixed(3)), Number(wy.toFixed(3))]); syncDrawButtons(); draw(); }
  else if (mode === 'draw_divider') await handleDividerClick(wx, wy);
  else if (mode === 'edit_divider') handleEditDividerClick(wx, wy);
  else if (mode === 'select') handleSelectRoomClick(wx, wy);
});

void init();
