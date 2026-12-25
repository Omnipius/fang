import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { pathToFileURL } from 'node:url';
import vm from 'node:vm';

const appJsPath = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../app/static/app.js');
const appJsUrl = pathToFileURL(appJsPath).href;
const appJsSrc = fs.readFileSync(appJsPath, 'utf8');

function makeElement(tag = 'div') {
  const listeners = new Map();
  return {
    tagName: tag.toUpperCase(),
    innerHTML: '',
    innerText: '',
    textContent: '',
    className: '',
    value: '',
    checked: false,
    indeterminate: false,
    style: {},
    children: [],
    classList: {
      add() {}, remove() {}, toggle() {},
    },
    appendChild(child) { this.children.push(child); return child; },
    addEventListener(name, fn) { listeners.set(name, fn); },
    _emit(name, ev = {}) { const fn = listeners.get(name); if (fn) return fn(ev); },
    getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 300 }; },
    getContext() {
      return {
        clearRect() {}, save() {}, restore() {}, drawImage() {},
        beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
        fill() {}, stroke() {}, setLineDash() {}, strokeText() {},
        fillText() {}, arc() {}, fillRect() {},
      };
    },
  };
}

function loadAppSandbox(fetchHandler = null) {
  const els = new Map();
  const getEl = (id) => {
    if (!els.has(id)) els.set(id, makeElement());
    return els.get(id);
  };
  const fetches = [];
  const createdImages = [];
  const winListeners = new Map();
  const timers = [];
  const rafs = [];
  const alerts = [];
  let confirmAns = true;
  let promptAns = 'Kitchen';

  class FakeImage {
    constructor() { this.onload = null; this.complete = false; this.naturalWidth = 0; this._src = ''; createdImages.push(this); }
    set src(v) { this._src = v; }
    get src() { return this._src; }
  }

  const sandbox = {
    console,
    Math,
    Number,
    Array,
    Set,
    JSON,
    Date,
    Object,
    Image: FakeImage,
    performance: { now: () => 1000 },
    requestAnimationFrame: (cb) => { rafs.push(cb); return rafs.length; },
    setTimeout: (cb) => { timers.push(cb); return timers.length; },
    clearTimeout: () => {},
    setInterval: () => 1,
    alert: (m) => { alerts.push(m); },
    confirm: () => confirmAns,
    prompt: () => promptAns,
    fetch: async (url, opt) => {
      fetches.push({ url, opt });
      if (fetchHandler) return fetchHandler(url, opt);
      return {
        ok: true,
        status: 200,
        json: async () => (url === 'api/meta' ? { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] } : url === 'api/zones' ? { cleaning_zones: [], keepout_zones: [], room_dividers: [] } : { status: {}, mission: {} }),
      };
    },
    window: {
      addEventListener(name, fn) { winListeners.set(name, fn); },
      _emit(name, ev = {}) { const fn = winListeners.get(name); if (fn) return fn(ev); },
    },
    document: {
      getElementById: getEl,
      createElement: (tag) => makeElement(tag),
      createTextNode: (t) => ({ nodeType: 3, textContent: t }),
    },
  };
  // Strip trailing init() auto-run so tests control execution cleanly
  const patched = appJsSrc.replace(/\n(?:void\s+)?init\(\);\s*$/, '\n');
  vm.createContext(sandbox);
  vm.runInContext(patched, sandbox, { filename: appJsUrl });
  return {
    sandbox, getEl, fetches, createdImages, timers, rafs, alerts,
    setConfirm: (v) => { confirmAns = v; },
    setPrompt: (v) => { promptAns = v; },
    win: sandbox.window,
  };
}

test('segPhaseRank and manualPreview preserve finished route preview', () => {
  const { sandbox } = loadAppSandbox();
  assert.equal(sandbox.segPhaseRank('edge'), 0);
  assert.equal(sandbox.segPhaseRank('furniture_reengage'), 1);
  assert.equal(sandbox.segPhaseRank('transit_stripe'), 2);
  const doneMission = { state: 'done', actual_path: [[0, 0, 1]] };
  assert.equal(sandbox.isSegCompleted([[0, 0], [1, 0], 'edge', 'lr', 1], doneMission), true);
  vm.runInContext('manualPreview = true;', sandbox);
  assert.equal(sandbox.isSegCompleted([[0, 0], [1, 0], 'edge', 'lr', 1], doneMission), false);
});

test('refreshCleanedImg double-buffers offscreen before swapping', () => {
  const { sandbox, createdImages } = loadAppSandbox();
  const initialImg = vm.runInContext('cleanedImg', sandbox);
  sandbox.refreshCleanedImg('api/cleaned.png?v=1');
  // Still points to old image while offscreen image has not loaded
  assert.equal(vm.runInContext('cleanedImg', sandbox), initialImg);
  const loader = createdImages[createdImages.length - 1];
  loader.complete = true;
  loader.naturalWidth = 100;
  loader.onload();
  assert.equal(vm.runInContext('cleanedImg', sandbox), loader);
});

test('startClean(false) blocks empty selection and eStop/returnToDock hit correct endpoints', async () => {
  const { sandbox, getEl, fetches } = loadAppSandbox();
  await sandbox.startClean(false);
  assert.equal(fetches.length, 0);
  assert.match(getEl('foot').innerText, /Select at least one room/i);

  await sandbox.eStop();
  await sandbox.returnToDock();
  assert.ok(fetches.some((f) => f.url === 'api/estop'));
  assert.ok(fetches.some((f) => f.url === 'api/dock'));
});

test('renderLists escapes keep-out names via DOM textContent instead of innerHTML', () => {
  const { sandbox, getEl } = loadAppSandbox();
  vm.runInContext(`zones = { cleaning_zones: [], room_dividers: [], keepout_zones: [{ id: 'ko1', name: '<img src=x onerror=alert(1)>', enabled: true }] };`, sandbox);
  sandbox.renderLists();
  const koList = getEl('ko_list');
  assert.equal(koList.children.length, 1);
  assert.equal(koList.children[0].innerHTML, '');
  assert.equal(koList.children[0].children[0].textContent, '<img src=x onerror=alert(1)>');
});

test('wrapAngle normalizes angles into [-pi, pi]', () => {
  const { sandbox } = loadAppSandbox();
  assert.ok(Math.abs(sandbox.wrapAngle(3 * Math.PI) - Math.PI) < 1e-6);
  assert.ok(Math.abs(sandbox.wrapAngle(-2.5 * Math.PI) - (-0.5 * Math.PI)) < 1e-6);
});

test('map layers default to legs only and toggle independently', () => {
  const { sandbox, getEl, createdImages } = loadAppSandbox();
  assert.equal(
    sandbox.buildMapUrl(),
    'api/map.png?legs=1&lidar=0&ir_both=0&ir_only=0&glass=0&low=0&recessed=0',
  );
  getEl('layer_legs_cb').checked = true;
  getEl('layer_lidar_cb').checked = true;
  getEl('layer_ir_both_cb').checked = false;
  getEl('layer_ir_only_cb').checked = true;
  getEl('layer_glass_cb').checked = false;
  getEl('layer_low_cb').checked = true;
  getEl('layer_recessed_cb').checked = false;
  sandbox.toggleMapLayers();
  const lastSrc = createdImages[createdImages.length - 1].src;
  assert.match(lastSrc, /^api\/map\.png\?legs=1&lidar=1&ir_both=0&ir_only=1&glass=0&low=1&recessed=0&t=\d+$/);
});

test('index.html layer checkboxes match app.js defaults and swatches', () => {
  const htmlPath = path.resolve(path.dirname(appJsPath), 'index.html');
  const html = fs.readFileSync(htmlPath, 'utf8');
  const expected = [
    ['layer_legs_cb', true, '#0ea5e9'],
    ['layer_lidar_cb', false, '#1d4ed8'],
    ['layer_ir_both_cb', false, '#6d28d9'],
    ['layer_ir_only_cb', false, '#db2777'],
    ['layer_glass_cb', false, '#14b8a6'],
    ['layer_low_cb', false, '#ea580c'],
    ['layer_recessed_cb', false, '#ca8a04'],
  ];
  for (const [id, isChecked, hex] of expected) {
    const re = new RegExp(`id="${id}"([^>]*)>[^<]*<span class="lswatch" style="background:${hex}"`);
    const m = html.match(re);
    assert.ok(m, `Missing or mismatched checkbox/swatch for ${id} (${hex})`);
    assert.equal(/\bchecked\b/.test(m[1]), isChecked, `Unexpected default checked state for ${id}`);
    assert.match(m[1], /onchange="toggleMapLayers\(\)"/);
  }
});

test('drawDockMarker renders dock footprint and index.html includes Dock legend', () => {
  const htmlPath = path.resolve(path.dirname(appJsPath), 'index.html');
  const html = fs.readFileSync(htmlPath, 'utf8');
  assert.match(html, /class="lswatch" style="background:#10b981;border:1px solid #fde047"><\/span>Dock/);

  const { sandbox } = loadAppSandbox();
  const labels = [];
  vm.runInContext(
    `meta = { width: 100, height: 100, resolution: 0.05, origin: [-1, -1, 0] };
     Object.assign(ctx, {
       save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
       fill() { globalThis.__filled = (globalThis.__filled || 0) + 1; },
       stroke() { globalThis.__stroked = (globalThis.__stroked || 0) + 1; },
       fillText(t) { globalThis.__labels.push(t); },
       strokeText() {},
       setLineDash() {},
       arc() {},
     });`,
    sandbox,
  );
  sandbox.__labels = labels;
  sandbox.__filled = 0;
  sandbox.__stroked = 0;
  sandbox.drawDockMarker({ x: 0, y: 0, yaw: 0, wall_x: -0.28, wall_y: 0, width_m: 0.25, depth_m: 0.065 });
  assert.ok(sandbox.__filled >= 1);
  assert.ok(sandbox.__stroked >= 1);
  assert.deepEqual(sandbox.__labels, ['DOCK']);
});

test('drawFurnitureOutlines renders rects/tripods and index.html includes Outlines toggle', () => {
  const htmlPath = path.resolve(path.dirname(appJsPath), 'index.html');
  const html = fs.readFileSync(htmlPath, 'utf8');
  assert.match(html, /id="layer_outlines_cb"\s+onchange="draw\(\)"/);

  const { sandbox } = loadAppSandbox();
  vm.runInContext(
    `meta = { width: 100, height: 100, resolution: 0.05, origin: [-1, -1, 0] };
     Object.assign(ctx, {
       save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
       fill() { globalThis.__oFilled = (globalThis.__oFilled || 0) + 1; },
       stroke() { globalThis.__oStroked = (globalThis.__oStroked || 0) + 1; },
       setLineDash() {},
       arc() { globalThis.__oArcs = (globalThis.__oArcs || 0) + 1; },
     });`,
    sandbox,
  );
  sandbox.__oFilled = 0;
  sandbox.__oStroked = 0;
  sandbox.__oArcs = 0;
  sandbox.drawFurnitureOutlines([
    { kind: 'rect3', corners: [[0, 0], [0.4, 0], [0.4, 0.4], [0, 0.4]], inferred_corner: [0, 0.4] },
    { kind: 'tripod', corners: [[1, 1], [1.4, 1], [1.2, 1.35]] },
  ]);
  assert.equal(sandbox.__oFilled, 2);
  assert.equal(sandbox.__oStroked, 3);
  assert.equal(sandbox.__oArcs, 1);
});

test('renderLists escapes brush-off zone names via DOM textContent and finishPoly hits brush_off endpoint', async () => {
  const { sandbox, getEl, fetches } = loadAppSandbox();
  vm.runInContext(`zones = { cleaning_zones: [], room_dividers: [], keepout_zones: [], brush_off_zones: [{ id: 'bo1', name: '<b>Rug</b>', enabled: true }] };`, sandbox);
  sandbox.renderLists();
  assert.equal(getEl('bo_cnt').innerText, 1);
  const boList = getEl('bo_list');
  assert.equal(boList.children.length, 1);
  assert.equal(boList.children[0].innerHTML, '');
  assert.equal(boList.children[0].children[0].textContent, '<b>Rug</b>');

  sandbox.setMode('draw_bo');
  assert.equal(getEl('draw_name').value, 'Brush-Off');
  vm.runInContext('polyPts = [[0,0],[1,0],[1,1]];', sandbox);
  await sandbox.finishPoly();
  assert.ok(fetches.some((f) => f.url === 'api/zones/brush_off'));
});

test('setMode(draw_bo) activates drawbar and draw() renders first clicked vertex dot', () => {
  const { sandbox, getEl } = loadAppSandbox();
  const classOps = { drawbarShow: null, mBoActive: false };
  getEl('drawbar').classList.toggle = (cls, val) => { if (cls === 'show') classOps.drawbarShow = val; };
  getEl('m_bo').classList.add = (cls) => { if (cls === 'active') classOps.mBoActive = true; };

  sandbox.setMode('draw_bo');
  assert.equal(classOps.drawbarShow, true);
  assert.equal(classOps.mBoActive, true);
  assert.equal(getEl('draw_name').value, 'Brush-Off');

  vm.runInContext(
    `meta = { width: 100, height: 100, resolution: 0.05, origin: [-1, -1, 0] };
     globalThis.__arcs = 0;
     Object.assign(ctx, { arc() { globalThis.__arcs += 1; } });
     polyPts = [[1, 1]];
     draw();`,
    sandbox,
  );
  assert.ok(sandbox.__arcs >= 1);
});

test('renderStatus shows err_banner on mission fault even when error_state is null', () => {
  const { sandbox, getEl } = loadAppSandbox();
  vm.runInContext(
    `st = { version: '0.0.1-alpha.172', nav_state: 'standby', error_state: null, status: { engaged: false }, mission: { state: 'fault', message: 'Localization lost' }, keepout_sync: { ok: true } };
     renderStatus();`,
    sandbox,
  );
  assert.equal(getEl('err_banner').style.display, 'flex');
  assert.equal(getEl('err_txt').innerText, 'Localization lost');
});

test('pose animation snaps large jumps, skips unchanged, and eases small steps', () => {
  const { sandbox, rafs } = loadAppSandbox();
  sandbox.updateTargetPose(null);
  sandbox.updateTargetPose([1.0, 2.0, 0.0]);
  assert.deepEqual(Array.from(vm.runInContext('animPose', sandbox)), [1.0, 2.0, 0.0]);
  sandbox.updateTargetPose([1.0005, 2.0005, 0.001]);
  assert.equal(rafs.length, 0);
  sandbox.updateTargetPose([1.1, 2.05, 0.2]);
  assert.equal(rafs.length, 1);
  sandbox.stepAnim(1110);
  const mid = vm.runInContext('animPose', sandbox);
  assert.ok(mid[0] > 1.0 && mid[0] < 1.1);
  assert.equal(rafs.length, 2);
  sandbox.stepAnim(1300);
  const end = vm.runInContext('animPose', sandbox);
  assert.ok(Math.abs(end[0] - 1.1) < 1e-6);
  sandbox.updateTargetPose([5.0, 5.0, 1.0]);
  assert.deepEqual(Array.from(vm.runInContext('animPose', sandbox)), [5.0, 5.0, 1.0]);
});

test('zoom layout, wheel, resize, and loadMeta/init manage canvas scaling', async () => {
  const { sandbox, getEl, win } = loadAppSandbox();
  await sandbox.loadMeta();
  assert.equal(getEl('cv').width, 400);
  sandbox.setZoom(1.5);
  assert.equal(getEl('zoom_lbl').innerText, '150%');
  sandbox.setZoom(1.0);
  assert.equal(getEl('zoom_lbl').innerText, '100%');
  let prevented = false;
  getEl('map_wrap')._emit('wheel', { deltaY: -100, preventDefault() { prevented = true; } });
  assert.equal(prevented, true);
  assert.equal(getEl('zoom_lbl').innerText, '125%');
  getEl('map_wrap')._emit('wheel', { deltaY: 100, preventDefault() {} });
  assert.equal(getEl('zoom_lbl').innerText, '100%');
  win._emit('resize');
  assert.equal(getEl('zoom_lbl').innerText, '100%');
  await sandbox.init();
  assert.equal(getEl('cv').height, 400);
});

test('poll handles mapping refresh, exited mapping, live env change, cleaned img, and errors', async () => {
  let stateObj = {
    stack_mode: 'mapping',
    nav_state: 'navigating',
    status: { live_env_version: 1, amcl: [1, 1, 0] },
    mission: { state: 'running', cleaned_version: 2, actual_path: [[0, 0, 1]] },
    preview: { segments: [[[0, 0], [1, 0], 'edge', 'r1', 0]] },
  };
  let metaObj = { width: 120, height: 100, resolution: 0.05, origin: [-1, -1, 0] };
  let failNext = false;
  const { sandbox, getEl, createdImages } = loadAppSandbox(async (url) => {
    if (failNext) return { ok: false, status: 503, json: async () => ({}) };
    const body = url === 'api/meta' ? metaObj : url === 'api/zones' ? { cleaning_zones: [{ id: 'r1', name: 'LR', polygon: [[0, 0], [2, 0], [2, 2]] }], keepout_zones: [], room_dividers: [] } : stateObj;
    return { ok: true, status: 200, json: async () => body };
  });
  await sandbox.poll();
  assert.equal(getEl('cv').width, 480);
  stateObj = { ...stateObj, stack_mode: 'standby', status: { live_env_version: 2, odom: [0, 0, 0] }, mission: { state: 'idle', cleaned_version: 0 } };
  await sandbox.poll();
  stateObj = { ...stateObj, status: { live_env_version: 3, amcl: [0.5, 0.5, 0] } };
  await sandbox.poll();
  assert.ok(createdImages.some((i) => i.src.includes('e=3_')));
  failNext = true;
  await sandbox.poll();
  assert.match(getEl('foot').innerText, /HTTP 503/);
  await sandbox.saveMap();
  failNext = false;
  await sandbox.saveMap();
  const saveOk = loadAppSandbox(async (url) => ({
    ok: true,
    status: 200,
    json: async () => (url === 'api/mapping/save' ? { message: 'Saved', dock_calibration: { dock_wall_target_m: 0.28, dock_rear_angle_deg: 180 } } : url === 'api/meta' ? metaObj : { status: {}, mission: {} }),
  }));
  await saveOk.sandbox.saveMap();
  assert.match(saveOk.getEl('foot').innerText, /Dock cal:/);
});

test('canvas mouse, click, drawing, room selection, and zone CRUD actions work', async () => {
  const { sandbox, getEl, fetches, alerts, setConfirm, setPrompt } = loadAppSandbox(async (url) => ({
    ok: true,
    status: 200,
    json: async () => {
      if (url === 'api/meta') return { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] };
      if (url === 'api/zones') return { cleaning_zones: [{ id: 'r1', name: 'LR', color: '#38bdf8', area_m2: 12, polygon: [[0, 0], [5, 0], [5, 5], [0, 5]] }], keepout_zones: [{ id: 'k1', name: 'KO', enabled: false, polygon: [[1, 1], [2, 1], [2, 2]] }], brush_off_zones: [{ id: 'b1', name: 'BO', enabled: false, polygon: [[2, 2], [3, 2], [3, 3]] }], room_dividers: [{ id: 'd1', points: [[0, 2], [4, 2]] }] };
      if (url === 'api/simulate_plan') return { preview: { segments: [] }, sim_path: [[0, 0], [1, 1]], summary: { dur_s: 10, dist_m: 2, collisions: 0, sim_mean_cm: 1, sim_p90_cm: 2 } };
      if (url === 'api/clean_zones') return { stats: { waypoint_count: 15 } };
      return { success: true, message: 'OK', status: {}, mission: {} };
    },
  }));
  await sandbox.loadMeta();
  await sandbox.refreshZones();
  assert.equal(sandbox.pointInPoly(1, 1, [[0, 0], [2, 0], [2, 2], [0, 2]]), true);
  assert.equal(sandbox.pointInPoly(5, 5, [[0, 0], [2, 0], [2, 2], [0, 2]]), false);
  // Select room via canvas click
  getEl('cv')._emit('click', { clientX: 50, clientY: 250 });
  sandbox.toggleAllRooms(true);
  sandbox.toggleAllRooms(false);
  sandbox.toggleRoomSelection('r1');
  sandbox.toggleRoomSelection('r1');
  // Nav mode click
  sandbox.setMode('nav');
  getEl('cv')._emit('click', { clientX: 50, clientY: 250 });
  // Divider mode 2 clicks + hover
  sandbox.setMode('draw_divider');
  getEl('cv')._emit('click', { clientX: 20, clientY: 200 });
  getEl('cv')._emit('mousemove', { clientX: 100, clientY: 200 });
  getEl('cv')._emit('mouseleave');
  getEl('cv')._emit('mousemove', { clientX: 100, clientY: 200 });
  await getEl('cv')._emit('click', { clientX: 100, clientY: 200 });
  // Keep-out polygon <3 alert then save
  sandbox.setMode('draw_ko');
  await sandbox.finishPoly();
  assert.equal(alerts.length, 1);
  getEl('cv')._emit('click', { clientX: 20, clientY: 200 });
  getEl('cv')._emit('mousemove', { clientX: 60, clientY: 200 });
  getEl('cv')._emit('click', { clientX: 60, clientY: 200 });
  getEl('cv')._emit('mousemove', { clientX: 60, clientY: 160 });
  getEl('cv')._emit('click', { clientX: 60, clientY: 160 });
  await sandbox.finishPoly();
  // CRUD helpers
  await sandbox.toggleKeepout('k1');
  await sandbox.delKeepout('k1');
  await sandbox.toggleBrushOff('b1');
  await sandbox.delBrushOff('b1');
  setPrompt('');
  await sandbox.renameRoom('r1', 'LR');
  setPrompt('Living Room');
  await sandbox.renameRoom('r1', 'LR');
  await sandbox.delDivider('d1');
  setConfirm(false);
  await sandbox.resetRooms();
  setConfirm(true);
  await sandbox.resetRooms();
  await sandbox.previewClean();
  await sandbox.simClean();
  await sandbox.startClean(true);
  assert.equal(getEl('preview_stats').innerText, 'Cleaning 15 pts');
  assert.ok(fetches.some((f) => f.url === 'api/navigate'));
  assert.ok(fetches.some((f) => f.url === 'api/zones/dividers'));
  assert.ok(fetches.some((f) => f.url === 'api/zones/keepout/k1/toggle'));
  assert.ok(fetches.some((f) => f.url === 'api/zones/brush_off/b1/toggle'));
  assert.ok(fetches.some((f) => f.url === 'api/zones/rooms/r1/rename'));
  assert.ok(fetches.some((f) => f.url === 'api/zones/reset_rooms'));
  assert.ok(fetches.some((f) => f.url === 'api/preview_coverage'));
  assert.ok(fetches.some((f) => f.url === 'api/simulate_plan'));
  // Exercise row event callbacks
  getEl('rooms_list').children[0].children[0].children[0].onchange();
  getEl('rooms_list').children[0].children[1].onclick();
  getEl('div_list').children[0].children[1].onclick();
  getEl('ko_list').children[0].children[1].onclick();
  getEl('ko_list').children[0].children[2].onclick();
});

test('renderStatus badges, error details, and draw() overlays render all branches', () => {
  const { sandbox, getEl } = loadAppSandbox();
  getEl('layer_outlines_cb').checked = true;
  vm.runInContext(`
    meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0], dock: { x: 0.5, y: 0.5, yaw: 0 }, furniture_outlines: [{ kind: 'rect4', corners: [[0,0],[1,0],[1,1],[0,1]] }, { kind: 'bad' }] };
    zones = { cleaning_zones: [{ id: 'r1', name: 'LR', color: '#38bdf8', polygon: [[0,0],[2,0],[2,2],[0,2]] }], room_dividers: [{ id: 'd1', points: [[0,1],[2,1]] }], keepout_zones: [{ id: 'k1', enabled: true, polygon: [[0,0],[1,0],[1,1]] }, { id: 'k2', enabled: false, polygon: [[0,0],[1,0],[1,1]] }], brush_off_zones: [{ id: 'b1', enabled: true, polygon: [[1,1],[2,1],[2,2]] }, { id: 'b2', enabled: false, polygon: [[1,1],[2,1],[2,2]] }] };
    selectedRooms.add('r1');
    preview = { segments: [[[0,0],[1,0],'edge','r1',0], [[1,0],[2,0],'edge_rev','r1',1], [[2,0],[2,1],'transit_stripe','r1',2], [[2,1],[1,1],'stripe','r1',3], [[1,1],[0,1],'edge','done_z',0]] };
    simPath = [[0,0],[1,0],[2,0]];
    mapImg.complete = true;
    cleanedImg.complete = true; cleanedImg.naturalWidth = 100;
    st = {
      version: '0.0.1-alpha.173',
      nav_state: 'navigating',
      status: { engaged: true, fuel_pct: 80, raw_fuel_pct: 90, ext_pwr: 1, vac_rpm: 8000, brush_rpm: 1200, valid_rays: 300, lds_hz: 5, lds_source: 'uart', scan_age_s: 2.0, active_nav_path: [[0,0],[1,1]], amcl: [1,1,0.5] },
      mission: { state: 'running', message: 'Cleaning', cleaned_version: 1, active_zone_id: 'r1', active_phase: 'furniture', phase_wp_seq: 1, completed_zones: ['done_z'], actual_path: [[0,0,1],[0.5,0,0],[1,0,1]] },
      last_motion: { smoothness_grade: 'A', distance_m: 12.3, stop_count: 1, stops_per_min: 0.5, stopped_pct: 5 },
      error_state: { code: 'E1', message: 'Stuck', pose: [1.2, 2.3], clearances: { fwd: 0.1, left: 0.2, right: 0.3, rear: 0.4 } },
      keepout_sync: { ok: false, message: 'Syncing' },
      scan: [[0.5, 0.5], [1.0, 1.0]],
    };
    renderStatus();
    draw();
  `, sandbox);
  assert.match(getEl('badges').innerHTML, /Battery: 80% \(raw 90%\) \(Docked\)/);
  assert.match(getEl('badges').innerHTML, /LDS: 300 \(5Hz uart\)/);
  assert.match(getEl('motion_txt').innerText, /Motion: A/);
  assert.match(getEl('err_txt').innerText, /\[E1\] Stuck/);
  assert.equal(getEl('ko_sync').innerText, 'Syncing');
  assert.equal(sandbox.isActiveZoneSegDone('stripe', 0, { active_phase: 'done' }), true);
  assert.equal(sandbox.isActiveZoneSegDone('stripe', 0, { active_phase: 'bogus' }), false);
  assert.equal(sandbox.isSegSupersededByNav([[0, 0], [1, 0], 'edge', 'r1', 1], { active_zone_id: 'r1', active_phase: 'edge', phase_wp_seq: 1 }, true), true);
  // Stale scan early return
  vm.runInContext('st.status.scan_age_s = 5.0; drawLiveScan(st.status);', sandbox);
  assert.equal(sandbox.segStrokeColor('stripe'), '#22d3ee');
  assert.equal(sandbox.segStrokeColor('transit_stripe'), '#64748b');
});

test('calibration modal lifecycle, toggles, step, apply, and reset work', async () => {
  let stepErr = false;
  let applyErr = false;
  const { sandbox, getEl, timers } = loadAppSandbox(async (url) => ({
    ok: true,
    status: 200,
    json: async () => {
      if (url === 'api/calibration') {
        return {
          active: true,
          progress: 1,
          total_steps: 4,
          message: 'Running',
          draft: { right_wall: { wall_sensor_zero_mm: 50 }, front_wall: { turret_to_front_mm: 245 }, rear_wall: { turret_to_rear_mm: 91 }, spin: { rms_residual_mm: 2.1 } },
          preview: { wheel_base_m: 0.255, d_front_x: 0.15, d_half_w: 0.168, d_rear_r: 0.18, laser_x_offset: -0.09, laser_y_offset: 0, turret_to_front_m: 0.245, turret_to_rear_m: 0.091, wall_sensor_zero_mm: 50, lds_is_cw: false },
          geom_cmd: '#GEOM 1',
          cpp_snippet: 'const float WB = 0.255f;',
        };
      }
      if (url === 'api/calibration/step' && stepErr) return { error: 'Step failed' };
      if (url === 'api/calibration/apply' && applyErr) return { error: 'Apply failed' };
      return { ok: true };
    },
  }));
  sandbox.openCalib();
  await sandbox.refreshCalib();
  assert.equal(getEl('calib_modal').style.display, 'block');
  assert.equal(getEl('cal_rw').innerText, '50 mm');
  assert.match(getEl('calib_status').innerText, /Running \(1\/4\)/);
  assert.ok(timers.length >= 1);
  getEl('calib_cpp').style.display = 'none';
  sandbox.toggleCpp();
  assert.equal(getEl('calib_cpp').style.display, 'block');
  sandbox.toggleCpp();
  assert.equal(getEl('calib_cpp').style.display, 'none');
  stepErr = true;
  await sandbox.runCalibStep('spin');
  assert.match(getEl('calib_status').innerText, /Step failed/);
  applyErr = true;
  await sandbox.applyCalib();
  assert.match(getEl('calib_status').innerText, /Apply failed/);
  applyErr = false;
  await sandbox.applyCalib();
  await sandbox.resetCalib();
  assert.deepEqual(Array.from(sandbox.formatCalibStatus({ error: 'Boom' })), ['ERROR: Boom', '#fca5a5']);
  assert.deepEqual(Array.from(sandbox.formatCalibStatus({ active: false, message: 'Done' })), ['Done', '#86efac']);
  sandbox.closeCalib();
  assert.equal(getEl('calib_modal').style.display, 'none');
});
