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
  const attrs = new Map();
  return {
    tagName: tag.toUpperCase(),
    innerHTML: '',
    innerText: '',
    textContent: '',
    className: '',
    value: '',
    checked: false,
    indeterminate: false,
    hidden: false,
    disabled: false,
    selected: false,
    open: false,
    scrollLeft: 0,
    scrollTop: 0,
    style: {},
    children: [],
    classList: {
      add() {}, remove() {}, toggle() {},
    },
    setAttribute(k, v) { attrs.set(k, String(v)); },
    getAttribute(k) { return attrs.get(k); },
    replaceChildren(...nodes) { this.children = nodes; },
    appendChild(child) { this.children.push(child); return child; },
    removeChild(child) { const i = this.children.indexOf(child); if (i >= 0) this.children.splice(i, 1); return child; },
    insertBefore(child, ref) { const i = this.children.indexOf(ref); if (i >= 0) this.children.splice(i, 0, child); else this.children.push(child); return child; },
    addEventListener(name, fn) { listeners.set(name, fn); },
    _emit(name, ev = {}) { const fn = listeners.get(name); if (fn) return fn(ev); },
    showModal() { this.open = true; },
    close() { this.open = false; },
    focus() {},
    getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 300 }; },
    getContext() {
      return {
        clearRect() {}, save() {}, restore() {}, translate() {}, rotate() {}, drawImage() {},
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
  const docListeners = new Map();
  const timers = [];
  const rafs = [];
  const alerts = [];
  const storageMap = new Map();
  let confirmAns = true;
  let promptAns = 'Kitchen';

  class FakeImage {
    constructor() { this.onload = null; this.complete = false; this.naturalWidth = 0; this._src = ''; createdImages.push(this); }
    set src(v) { this._src = v; }
    get src() { return this._src; }
  }

  const sandbox = {
    console, Math, Number, Array, Set, Map, JSON, Date, Object, Promise, encodeURIComponent,
    Image: FakeImage,
    localStorage: {
      getItem: (k) => (storageMap.has(k) ? storageMap.get(k) : null),
      setItem: (k, v) => { storageMap.set(k, String(v)); },
    },
    performance: { now: () => 1000 },
    requestAnimationFrame: (cb) => { rafs.push(cb); return rafs.length; },
    setTimeout: (cb) => { timers.push(cb); return timers.length; },
    clearTimeout: () => {},
    setInterval: () => 1,
    clearInterval: () => {},
    alert: (m) => { alerts.push(m); },
    confirm: () => confirmAns,
    prompt: () => promptAns,
    fetch: async (url, opt) => {
      fetches.push({ url, opt });
      if (fetchHandler) return fetchHandler(url, opt);
      return {
        ok: true,
        status: 200,
        json: async () => (url === 'api/meta' ? { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] } : url === 'api/zones' ? { cleaning_zones: [], keepout_zones: [], room_dividers: [] } : url === 'api/floors' ? { active_floor_id: 'main', floors: [{ id: 'main', name: 'Main Floor' }] } : url === 'api/robots' ? { active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] } : { status: {}, mission: {} }),
      };
    },
    window: {
      addEventListener(name, fn) { winListeners.set(name, fn); },
      _emit(name, ev = {}) { const fn = winListeners.get(name); if (fn) return fn(ev); },
    },
    document: {
      hidden: false,
      getElementById: getEl,
      createElement: (tag) => makeElement(tag),
      createElementNS: (_ns, tag) => makeElement(tag),
      createTextNode: (t) => ({ nodeType: 3, textContent: t }),
      addEventListener: (name, fn) => { docListeners.set(name, fn); },
      _emit: (name, ev = {}) => { const fn = docListeners.get(name); if (fn) return fn(ev); },
    },
  };
  const patched = appJsSrc.replace(/\n(?:void\s+)?init\(\);\s*$/, '\n');
  vm.createContext(sandbox);
  vm.runInContext(patched, sandbox, { filename: appJsUrl });
  return {
    sandbox, getEl, fetches, createdImages, timers, rafs, alerts, storageMap,
    setConfirm: (v) => { confirmAns = v; },
    setPrompt: (v) => { promptAns = v; },
    win: sandbox.window,
    doc: sandbox.document,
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
  assert.notEqual(sandbox.segStrokeColor('edge_rev'), '#fb923c');
});

test('refreshCleanedImg double-buffers offscreen before swapping', () => {
  const { sandbox, createdImages } = loadAppSandbox();
  const initialImg = vm.runInContext('cleanedImg', sandbox);
  sandbox.refreshCleanedImg('api/cleaned.png?v=1');
  assert.equal(vm.runInContext('cleanedImg', sandbox), initialImg);
  const loader = createdImages[createdImages.length - 1];
  loader.complete = true;
  loader.naturalWidth = 100;
  loader.onload();
  assert.equal(vm.runInContext('cleanedImg', sandbox), loader);
});

test('startClean(false) blocks empty selection and safety actions hit correct endpoints', async () => {
  const { sandbox, getEl, fetches } = loadAppSandbox();
  await sandbox.startClean(false);
  assert.equal(fetches.length, 0);
  assert.match(getEl('foot').innerText, /Select at least one room/i);

  await sandbox.returnToDock();
  await sandbox.stopClean();
  await sandbox.pauseOrResumeClean();
  vm.runInContext(`st = { mission: { state: 'paused' } };`, sandbox);
  await sandbox.pauseOrResumeClean();
  assert.ok(fetches.some((f) => f.url === 'api/dock'));
  assert.ok(fetches.some((f) => f.url === 'api/stop'));
  assert.ok(fetches.some((f) => f.url === 'api/pause'));
  assert.ok(fetches.some((f) => f.url === 'api/resume'));
});

test('renderLists escapes keep-out names via DOM textContent and uses distinct room colors', () => {
  const { sandbox, getEl } = loadAppSandbox();
  vm.runInContext(`zones = { cleaning_zones: [{ id: 'r1', name: 'A', color: '#38bdf8', polygon: [[0,0],[1,0],[1,1]] }, { id: 'r2', name: 'B', color: '#38bdf8', polygon: [[2,0],[3,0],[3,1]] }], room_dividers: [{ id: 'd1', points: [[1.5,0],[1.5,2]] }], keepout_zones: [{ id: 'ko1', name: '<img src=x onerror=alert(1)>', enabled: true }], brush_off_zones: [] };`, sandbox);
  sandbox.renderLists();
  const koList = getEl('ko_list');
  assert.equal(koList.children.length, 1);
  assert.equal(koList.children[0].innerHTML, '');
  assert.equal(koList.children[0].children[0].textContent, '<img src=x onerror=alert(1)>');
  assert.equal(koList.children[0].children[1].textContent, 'Rename');
  assert.equal(koList.children[0].children[2].className, 'ok sm');
  const rooms = getEl('rooms_list').children;
  assert.notEqual(rooms[0].children[0].children[1].style.background, rooms[1].children[0].children[1].style.background);
  assert.match(getEl('div_list').children[0].children[0].textContent, /\u2194/);
});

test('wrapAngle normalizes angles into [-pi, pi]', () => {
  const { sandbox } = loadAppSandbox();
  assert.ok(Math.abs(sandbox.wrapAngle(3 * Math.PI) - Math.PI) < 1e-6);
  assert.ok(Math.abs(sandbox.wrapAngle(-2.5 * Math.PI) - (-0.5 * Math.PI)) < 1e-6);
});

test('map layers persist in localStorage and toggle independently', () => {
  const { sandbox, getEl, createdImages, storageMap } = loadAppSandbox();
  sandbox.loadLayerPrefs();
  assert.equal(getEl('layer_outlines_cb').checked, true, 'outlines should default ON with empty storage');
  assert.equal(getEl('layer_live_scan_cb').checked, true, 'live scan should default ON with empty storage');
  assert.equal(getEl('sec_diag_layers').open, false, 'sensor diagnostics should stay collapsed by default');
  assert.equal(
    sandbox.buildMapUrl(),
    'api/map.png?legs=1&live_obs=1&lidar=0&ir_both=0&ir_only=0&glass=0&low=0&recessed=0',
  );
  getEl('layer_legs_cb').checked = true;
  getEl('layer_live_obs_cb').checked = false;
  getEl('layer_live_scan_cb').checked = false;
  getEl('layer_lidar_cb').checked = true;
  getEl('layer_ir_both_cb').checked = false;
  getEl('layer_ir_only_cb').checked = true;
  getEl('layer_glass_cb').checked = false;
  getEl('layer_low_cb').checked = true;
  getEl('layer_recessed_cb').checked = false;
  getEl('layer_outlines_cb').checked = false;
  sandbox.toggleMapLayers();
  const lastSrc = createdImages[createdImages.length - 1].src;
  assert.match(lastSrc, /^api\/map\.png\?legs=1&live_obs=0&lidar=1&ir_both=0&ir_only=1&glass=0&low=1&recessed=0&t=\d+$/);
  assert.ok(storageMap.has('neato_nav2_layers_v2'));
  getEl('layer_lidar_cb').checked = false;
  getEl('layer_live_obs_cb').checked = true;
  getEl('layer_live_scan_cb').checked = true;
  getEl('layer_outlines_cb').checked = true;
  sandbox.loadLayerPrefs();
  assert.equal(getEl('layer_lidar_cb').checked, true);
  assert.equal(getEl('layer_live_obs_cb').checked, false);
  assert.equal(getEl('layer_live_scan_cb').checked, false);
  assert.equal(getEl('layer_outlines_cb').checked, false);
  // drawLiveScan skips drawing when live_scan is disabled
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0] }; st = { scan: [[1, 1]], status: { scan_age_s: 0.1 } }; globalThis.__scanRects = 0; ctx.fillRect = () => { globalThis.__scanRects++; };', sandbox);
  sandbox.drawLiveScan({ scan_age_s: 0.1 });
  assert.equal(vm.runInContext('globalThis.__scanRects', sandbox), 0);
  getEl('layer_live_scan_cb').checked = true;
  sandbox.drawLiveScan({ scan_age_s: 0.1 });
  assert.equal(vm.runInContext('globalThis.__scanRects', sandbox), 1);
  getEl('layer_outlines_cb').checked = true;
  sandbox.toggleMapLayers();
  getEl('layer_outlines_cb').checked = false;
  sandbox.loadLayerPrefs();
  assert.equal(getEl('layer_outlines_cb').checked, true);
});

test('index.html has zero inline event handlers and matches layer checkboxes & swatches', () => {
  const htmlPath = path.resolve(path.dirname(appJsPath), 'index.html');
  const html = fs.readFileSync(htmlPath, 'utf8');
  assert.equal(/\son[a-z]+\s*=/i.test(html), false, 'index.html must not contain inline event handlers (CSP)');
  assert.match(html, /<dialog id="calib_modal"/);
  assert.match(html, /<dialog id="ui_dialog"/);
  assert.equal(/<summary>[^<]*<button/.test(html), false, 'Button must not be nested inside <summary>');
  assert.match(html, /id="layer_outlines_cb"[^>]*\bchecked\b/, 'layer_outlines_cb must be checked by default');
  assert.doesNotMatch(html, /btn_reset_rooms/, 'Merge All button must be removed');
  assert.doesNotMatch(html, /Merge All/, 'Merge All label must be removed');
  assert.match(html, /<div class="list-header">\s*<label[^>]*><input type="checkbox" id="rooms_select_all"/);
  assert.match(html, /<details class="legend-diag" id="sec_diag_layers">/);
  assert.match(html, /<details class="sec" id="sec_diag">/);
  assert.doesNotMatch(html, /btn_estop/, 'Giant E-Stop button must be removed');
  assert.doesNotMatch(html, /E-Stop/, 'E-Stop label must be removed');
  const menuRobot = html.slice(html.indexOf('id="menu_robot"'), html.indexOf('id="menu_mapping"'));
  assert.doesNotMatch(menuRobot, /btn_engage|btn_undock|btn_disengage|floor_select|theme_select/);
  const menuMapping = html.slice(html.indexOf('id="menu_mapping"'), html.indexOf('id="menu_settings"'));
  assert.match(menuMapping, /id="floor_select"/);
  const menuSettings = html.slice(html.indexOf('id="menu_settings"'), html.indexOf('</header>'));
  assert.match(menuSettings, /id="theme_select"/);
  assert.match(menuSettings, /id="sec_diag"/);
  assert.ok(html.indexOf('id="foot"') < html.indexOf('id="map_wrap"'), '#foot instruction hint must appear above #map_wrap');
  const rotBtnMatch = html.match(/<button id="btn_rotate_view"[^>]*>([\s\S]*?)<\/button>/);
  assert.ok(rotBtnMatch, 'Rotate button missing');
  assert.match(rotBtnMatch[0], /aria-label="Rotate map view 90 degrees"/);
  assert.match(rotBtnMatch[0], /class="sm icon-btn"/);
  assert.match(rotBtnMatch[1], /<svg class="icon-svg"[^>]*aria-hidden="true"/);
  assert.doesNotMatch(rotBtnMatch[1], /Rotate/);
  assert.doesNotMatch(html, /id="ko_sync"/);
  assert.doesNotMatch(html, /Vac ON/);
  assert.match(html, /<details class="sec-mini" id="sec_clean_opts">/);
  const diagSec = html.slice(html.indexOf('id="sec_diag"'), html.indexOf('</header>'));
  assert.match(diagSec, /id="diag_badges"/);
  assert.match(diagSec, /id="motion_txt"/);
  assert.match(diagSec, /id="btn_engage"/);
  assert.match(diagSec, /id="btn_undock"/);
  assert.match(diagSec, /id="btn_disengage"/);
  const diagPart = html.slice(html.indexOf('id="sec_diag_layers"'));
  const expected = [
    ['layer_legs_cb', true, '#0ea5e9'],
    ['layer_live_scan_cb', true, '#38bdf8'],
    ['layer_live_obs_cb', true, '#dc2626'],
    ['layer_lidar_cb', false, '#1d4ed8'],
    ['layer_ir_both_cb', false, '#6d28d9'],
    ['layer_ir_only_cb', false, '#db2777'],
    ['layer_glass_cb', false, '#14b8a6'],
    ['layer_low_cb', false, '#ea580c'],
    ['layer_recessed_cb', false, '#ca8a04'],
  ];
  const topLayerIds = new Set(['layer_legs_cb', 'layer_live_scan_cb', 'layer_live_obs_cb']);
  for (const [id, isChecked, hex] of expected) {
    const scope = topLayerIds.has(id) ? html : diagPart;
    const re = new RegExp(`id="${id}"([^>]*)>[^<]*<span class="lswatch[^"]*" style="background:${hex}"`);
    const m = scope.match(re);
    assert.ok(m, `Missing or mismatched checkbox/swatch for ${id} (${hex})`);
    assert.equal(/\bchecked\b/.test(m[1]), isChecked, `Unexpected default checked state for ${id}`);
  }
  assert.doesNotMatch(diagPart, /layer_live_scan_cb|layer_live_obs_cb/);
});

test('drawDockMarker renders dock footprint and index.html includes Dock legend', () => {
  const htmlPath = path.resolve(path.dirname(appJsPath), 'index.html');
  const html = fs.readFileSync(htmlPath, 'utf8');
  assert.match(html, /class="lswatch lswatch-box" style="background:#10b981;border:1px solid #fde047"><\/span>Dock/);

  const { sandbox } = loadAppSandbox();
  const labels = [];
  vm.runInContext(
    `meta = { width: 100, height: 100, resolution: 0.05, origin: [-1, -1, 0] };
     Object.assign(ctx, {
       save() {}, restore() {}, translate() {}, rotate() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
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
  assert.match(html, /id="layer_outlines_cb"/);

  const { sandbox } = loadAppSandbox();
  vm.runInContext(
    `meta = { width: 100, height: 100, resolution: 0.05, origin: [-1, -1, 0] };
     Object.assign(ctx, {
       save() {}, restore() {}, translate() {}, rotate() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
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

test('renderLists escapes brush-off names and finishPoly uses dialog/endpoint', async () => {
  const { sandbox, getEl, fetches } = loadAppSandbox();
  vm.runInContext(`zones = { cleaning_zones: [], room_dividers: [], keepout_zones: [], brush_off_zones: [{ id: 'bo1', name: '<b>Rug</b>', enabled: true }] };`, sandbox);
  sandbox.renderLists();
  assert.equal(getEl('bo_cnt').innerText, 1);
  assert.equal(getEl('bo_list').children[0].children[0].textContent, '<b>Rug</b>');
  sandbox.setMode('draw_bo');
  assert.equal(getEl('draw_name').value, 'Brush-Off');
  vm.runInContext('polyPts = [[0,0],[1,0],[1,1]];', sandbox);
  await sandbox.finishPoly();
  assert.ok(fetches.some((f) => f.url === 'api/zones/brush_off'));
});

test('renderStatus uses DOM badges, standby battery label, onboarding, and fault hints', () => {
  const { sandbox, getEl } = loadAppSandbox();
  vm.runInContext(
    `meta = { width: 160, height: 160, resolution: 0.05, origin: [0, 0, 0] };
     zones = { cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [] };
     st = { version: '0.0.1-alpha.178', nav_state: 'standby', error_state: null, last_known_fuel_pct: 64, status: { engaged: false, fuel_valid: false }, mission: { state: 'fault', message: 'Localization lost' }, keepout_sync: { ok: true } };
     renderStatus();
     renderOnboarding();`,
    sandbox,
  );
  assert.equal(getEl('badges').innerHTML, '');
  const badgeTexts = getEl('badges').children.map((el) => el.textContent);
  assert.ok(badgeTexts.includes('Battery: Last 64%'));
  assert.equal(getEl('err_banner').style.display, 'flex');
  assert.match(getEl('err_hint').innerText, /recognizable wall/i);
  assert.equal(getEl('onboarding_card').hidden, false);
  vm.runInContext(`st.last_known_fuel_pct = null; renderStatus();`, sandbox);
  assert.ok(getEl('badges').children.some((el) => el.textContent === 'Battery: --'));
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

test('zoom layout, pointer pan/pinch/vertex drag, and init resilience work', async () => {
  let down = true;
  const { sandbox, getEl, win, doc } = loadAppSandbox(async (url) => {
    if (down) throw new Error('booting');
    return {
      ok: true,
      status: 200,
      json: async () => (url === 'api/meta' ? { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] } : url === 'api/zones' ? { cleaning_zones: [], keepout_zones: [], room_dividers: [] } : url === 'api/floors' ? { active_floor: 'f1', floors: [{ id: 'f1', name: 'First' }, { id: 'f2', name: 'Second' }] } : url === 'api/robots' ? { active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] } : { status: {}, mission: {} }),
    };
  });
  await sandbox.init();
  assert.equal(getEl('api_banner').hidden, false);
  down = false;
  await sandbox.poll();
  assert.equal(getEl('api_banner').hidden, true);
  await sandbox.loadMeta();
  await sandbox.loadFloors();
  assert.equal(getEl('floor_select').children.length, 2);
  assert.equal(getEl('floor_select').children[0].selected, true);
  assert.equal(getEl('floor_select').children[1].selected, false);
  await sandbox.switchFloor('f1');
  assert.equal(getEl('cv').width, 400);
  sandbox.setZoom(1.5);
  assert.equal(getEl('zoom_lbl').innerText, '150%');
  // Pointer drag pan while zoomed
  getEl('cv')._emit('pointerdown', { pointerId: 1, clientX: 50, clientY: 50 });
  getEl('cv')._emit('pointermove', { pointerId: 1, clientX: 20, clientY: 30 });
  win._emit('pointerup', { pointerId: 1 });
  assert.equal(getEl('map_wrap').scrollLeft, 30);
  // Two-pointer pinch zoom
  getEl('cv')._emit('pointerdown', { pointerId: 1, clientX: 0, clientY: 0 });
  getEl('cv')._emit('pointerdown', { pointerId: 2, clientX: 100, clientY: 0 });
  getEl('cv')._emit('pointermove', { pointerId: 2, clientX: 200, clientY: 0 });
  win._emit('pointerup', { pointerId: 1 });
  win._emit('pointerup', { pointerId: 2 });
  assert.ok(vm.runInContext('zoomFactor', sandbox) > 1.5);
  sandbox.setZoom(1.0);
  // Draft vertex drag
  sandbox.setMode('draw_ko');
  vm.runInContext('polyPts = [[1.0, 4.0]];', sandbox);
  getEl('cv')._emit('pointerdown', { pointerId: 3, clientX: 80, clientY: 57 });
  getEl('cv')._emit('pointermove', { pointerId: 3, clientX: 120, clientY: 80 });
  win._emit('pointerup', { pointerId: 3 });
  assert.ok(vm.runInContext('polyPts[0][0]', sandbox) > 1.0);
  doc._emit('visibilitychange');
  win._emit('resize');
  assert.equal(getEl('zoom_lbl').innerText, '100%');
});

test('poll handles quiet_remap live refresh, delta path accumulation, aspect sync, and errors', async () => {
  let stateObj = {
    stack_mode: 'remap',
    nav_state: 'navigating',
    status: { live_env_version: 1, amcl: [1, 1, 0], engaged: true },
    mission: { state: 'running', cleaned_version: 2, actual_path_offset: 0, actual_path: [[0, 0, 1]] },
    preview: { segments: [[[0, 0], [1, 0], 'edge', 'r1', 0]] },
  };
  let metaObj = { width: 120, height: 100, resolution: 0.05, origin: [-1, -1, 0] };
  let failNext = false;
  const { sandbox, getEl, createdImages, fetches } = loadAppSandbox(async (url) => {
    if (failNext) return { ok: false, status: 503, json: async () => ({}) };
    const body = url === 'api/meta' ? metaObj : url === 'api/zones' ? { cleaning_zones: [{ id: 'r1', name: 'LR', polygon: [[0, 0], [2, 0], [2, 2]] }], keepout_zones: [], room_dividers: [] } : stateObj;
    return { ok: true, status: 200, json: async () => body };
  });
  await sandbox.poll();
  assert.equal(getEl('cv').width, 480);
  assert.equal(getEl('cv').style.aspectRatio, '480 / 400');
  stateObj = { ...stateObj, mission: { state: 'running', cleaned_version: 2, actual_path_offset: 1, actual_path: [[0.5, 0, 1]] } };
  await sandbox.poll();
  assert.ok(fetches.some((f) => f.url === 'api/state?since_path_idx=1'));
  assert.equal(vm.runInContext('accumulatedPath.length', sandbox), 2);
  stateObj = { ...stateObj, stack_mode: 'standby', status: { live_env_version: 2, odom: [0, 0, 0] }, mission: { state: 'idle', cleaned_version: 0 } };
  createdImages.forEach((i) => i.onload?.());
  await sandbox.poll();
  createdImages.forEach((i) => i.onload?.());
  stateObj = { ...stateObj, status: { live_env_version: 3, amcl: [0.5, 0.5, 0] } };
  await sandbox.poll();
  assert.ok(createdImages.some((i) => i.src.includes('e=3_')));
  failNext = true;
  await sandbox.poll();
  assert.match(getEl('foot').innerText, /HTTP 503/);
  assert.equal(getEl('api_banner').hidden, false);
});

test('zone CRUD, dialog confirm/prompt, mapping confirm, and calibration cancel work', async () => {
  const { sandbox, getEl, fetches, setConfirm, setPrompt } = loadAppSandbox(async (url) => ({
    ok: true,
    status: 200,
    json: async () => {
      if (url === 'api/meta') return { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] };
      if (url === 'api/zones') return { cleaning_zones: [{ id: 'r1', name: 'LR', color: '#38bdf8', area_m2: 12, polygon: [[0, 0], [5, 0], [5, 5], [0, 5]] }], keepout_zones: [{ id: 'k1', name: 'KO', enabled: false, polygon: [[1, 1], [2, 1], [2, 2]] }], brush_off_zones: [{ id: 'b1', name: 'BO', enabled: false, polygon: [[2, 2], [3, 2], [3, 3]] }], room_dividers: [{ id: 'd1', points: [[0, 2], [4, 2]] }] };
      if (url === 'api/simulate_plan') return { preview: { segments: [] }, sim_path: [[0, 0], [1, 1]], summary: { dur_s: 95, dist_m: 2, collisions: 0, sim_mean_cm: 1, sim_p90_cm: 2 } };
      if (url === 'api/clean_zones') return { stats: { waypoint_count: 15 } };
      if (url === 'api/calibration') return { active: true, progress: 1, total_steps: 4, message: 'Spinning', draft: {}, saved: {}, geom_cmd: '#GEOM', cpp_snippet: '' };
      return { success: true, message: 'OK', status: {}, mission: {} };
    },
  }));
  await sandbox.loadMeta();
  await sandbox.refreshZones();
  // Dialog-backed confirm/prompt flow
  const cProm = sandbox.uiConfirm('Proceed?');
  getEl('ui_dlg_ok').onclick();
  assert.equal(await cProm, true);
  const pProm = sandbox.uiPrompt('Name?', 'Old');
  getEl('ui_dlg_input').value = 'New';
  getEl('ui_dlg_ok').onclick();
  assert.equal(await pProm, 'New');
  const aProm = sandbox.uiAlert('Hi');
  getEl('ui_dlg_ok').onclick();
  assert.equal(await aProm, true);

  // Use fallback branch (remove showModal) for concise CRUD assertions
  getEl('ui_dialog').showModal = undefined;
  setConfirm(true);
  setPrompt('Living Room');
  await sandbox.startMapping('quiet_remap');
  vm.runInContext("st.stack_mode = 'mapping';", sandbox);
  await sandbox.stopMapping();
  await sandbox.saveMap();
  await sandbox.delKeepout('k1');
  await sandbox.delBrushOff('b1');
  await sandbox.renameRoom('r1', 'LR');
  await sandbox.delDivider('d1');
  await sandbox.previewClean();
  await sandbox.simClean();
  assert.match(getEl('preview_stats').innerText, /Est\. 1m 35s/);
  await sandbox.startClean(true);
  assert.equal(getEl('preview_stats').innerText, 'Cleaning 15 waypoints');
  getEl('menu_robot').open = true;
  sandbox.openCalib();
  assert.equal(getEl('menu_robot').open, false);
  await sandbox.refreshCalib();
  assert.equal(getEl('btn_calib_cancel').hidden, false);
  await sandbox.cancelCalib();
  await sandbox.resetCalib();
  sandbox.closeCalib();
  assert.ok(fetches.some((f) => f.url === 'api/mapping/start'));
  assert.ok(fetches.some((f) => f.url === 'api/mapping/stop'));
  assert.ok(fetches.some((f) => f.url === 'api/calibration/cancel'));
  assert.ok(fetches.some((f) => f.url === 'api/zones/rooms/r1/rename'));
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
      version: '0.0.1-alpha.178',
      nav_state: 'navigating',
      status: { engaged: true, fuel_valid: true, fuel_pct: 80, raw_fuel_pct: 90, ext_pwr: 1, vac_rpm: 8000, brush_rpm: 1200, valid_rays: 300, lds_hz: 5, lds_source: 'uart', scan_age_s: 2.0, active_nav_path: [[0,0],[1,1]], amcl: [1,1,0.5] },
      mission: { state: 'running', message: 'Cleaning', cleaned_version: 1, active_zone_id: 'r1', active_phase: 'furniture', phase_wp_seq: 1, completed_zones: ['done_z'], actual_path: [[0,0,1],[0.5,0,0],[1,0,1]] },
      last_motion: { smoothness_grade: 'A', distance_m: 12.3, stop_count: 1, stops_per_min: 0.5, stopped_pct: 5 },
      error_state: { code: 'E_STUCK', message: 'Stuck', pose: [1.2, 2.3], clearances: { fwd: 0.1, left: 0.2, right: 0.3, rear: 0.4 } },
      keepout_sync: { ok: false, message: 'Syncing' },
      scan: [[0.5, 0.5], [1.0, 1.0]],
    };
    renderStatus();
    draw();
  `, sandbox);
  const badgeTexts = getEl('badges').children.map((el) => el.textContent);
  assert.equal(badgeTexts.length, 3);
  assert.ok(badgeTexts.includes('Fault'));
  assert.ok(badgeTexts.includes('Battery: 80% (Docked)'));
  assert.ok(badgeTexts.includes('Keepout Unsynced'));
  assert.equal(getEl('diag_ver').textContent, 'v0.0.1-alpha.178');
  const diagTexts = getEl('diag_badges').children.map((el) => el.textContent);
  assert.ok(diagTexts.includes('Bridge: Connected'));
  assert.ok(diagTexts.includes('Raw Fuel: 90%'));
  assert.ok(diagTexts.includes('Vac/Brush: 8000/1200 RPM'));
  assert.ok(diagTexts.includes('LDS: 300 (5Hz uart)'));
  assert.match(getEl('motion_txt').innerText, /Motion: A/);
  assert.match(getEl('err_txt').innerText, /\[E_STUCK\] Stuck/);
  assert.match(getEl('err_hint').innerText, /Keep-Out/i);
  assert.equal(sandbox.segStrokeColor('edge'), '#06b6d4');
  assert.equal(sandbox.segStrokeColor('stripe'), '#06b6d4');
  assert.equal(sandbox.segStrokeColor('edge_rev'), '#64748b');
  assert.equal(sandbox.segStrokeColor('transit_stripe'), '#64748b');
});

test('mergeMissionPath resets on run_id/path_rev change and setZoom anchors focal point', () => {
  const { sandbox, getEl } = loadAppSandbox();
  const wrap = getEl('map_wrap');
  const cv = getEl('cv');
  wrap.scrollLeft = 0; wrap.scrollTop = 0;
  wrap.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 300 });
  cv.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400 * sandbox._getZoom?.() || 400, height: 300 });
  vm.runInContext(`
    meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] };
    cv.width = 400; cv.height = 300;
    baseDispW = 400; baseDispH = 300;
    zoomFactor = 1.0;
    cv.getBoundingClientRect = () => ({ left: -(mapWrap.scrollLeft || 0), top: -(mapWrap.scrollTop || 0), width: 400 * zoomFactor, height: 300 * zoomFactor });
    setZoom(2.0, 300, 150, true);
  `, sandbox);
  assert.equal(wrap.scrollLeft, 300);
  assert.equal(wrap.scrollTop, 150);
  assert.equal(vm.runInContext('zoomFactor', sandbox), 2);
  vm.runInContext('closeMenus("menu_robot")', sandbox);
  getEl('menu_mapping').open = true;
  getEl('menu_robot').open = true;
  vm.runInContext('closeMenus("menu_robot")', sandbox);
  assert.equal(getEl('menu_mapping').open, false);
  assert.equal(getEl('menu_robot').open, true);
  const reset1 = vm.runInContext(`
    accumulatedPath = [[0,0,1],[1,0,1]];
    lastRunId = 1; lastPathRev = 0;
    mergeMissionPath({ run_id: 2, path_rev: 0, actual_path_offset: 1, actual_path: [[2,0,1]] });
  `, sandbox);
  assert.equal(reset1, true);
  assert.equal(vm.runInContext('accumulatedPath.length', sandbox), 0);
  const reset2 = vm.runInContext(`
    accumulatedPath = [[0,0,1],[1,0,1]];
    lastRunId = 2; lastPathRev = 0;
    mergeMissionPath({ run_id: 2, path_rev: 1, actual_path_offset: 2, actual_path: [[2,0,1]] });
  `, sandbox);
  assert.equal(reset2, true);
});

test('onboarding shows on unmapped meta and floor CRUD/revert work cleanly', async () => {
  const { sandbox, getEl, fetches } = loadAppSandbox();
  vm.runInContext(`
    meta = { width: 160, height: 160, resolution: 0.05, origin: [-4, -4, 0], has_real_map: false };
    zones = { cleaning_zones: [{ id: 'whole', name: 'Whole Floor', polygon: [[0,0],[1,0],[1,1]] }] };
    st = { stack_mode: 'standby', status: { engaged: false }, mission: { state: 'idle' } };
    renderOnboarding();
    syncButtonStates();
  `, sandbox);
  assert.equal(getEl('onboarding_card').hidden, false);
  assert.equal(getEl('btn_clean_all').disabled, true);
  assert.equal(getEl('btn_preview').disabled, true);
  assert.equal(getEl('btn_quiet_remap').disabled, true);
  // Simulate failed floor activation reverting dropdown without wiping preview
  vm.runInContext(`preview = { segments: [[0,0,'stripe']] };`, sandbox);
  const origFetch = sandbox.fetch;
  sandbox.fetch = async (url, opt) => {
    if (String(url).includes('/activate')) return { ok: false, status: 409, json: async () => ({ error: 'Busy' }) };
    return origFetch(url, opt);
  };
  await sandbox.switchFloor('upstairs');
  assert.equal(vm.runInContext('preview !== null', sandbox), true);
  sandbox.fetch = origFetch;
  assert.ok(fetches.length >= 0);
});

test('Toasts, HTTP 200 success:false honesty, theme, rotation, a11y, and round hull', async () => {
  const { sandbox, getEl, storageMap } = loadAppSandbox();
  // HTTP 200 {success:false} shows toast & does not overwrite preview or claim success
  vm.runInContext(`preview = { segments: [[0, 0, 'stripe']] };`, sandbox);
  const origFetch = sandbox.fetch;
  sandbox.fetch = async () => ({ ok: true, status: 200, json: async () => ({ success: false, message: 'No floorplan loaded' }) });
  await sandbox.previewClean();
  assert.equal(getEl('toast_box').hidden, false);
  assert.equal(getEl('toast_txt').innerText, 'No floorplan loaded');
  assert.equal(getEl('api_banner').hidden, true);
  assert.equal(vm.runInContext('preview.segments.length', sandbox), 1);
  await sandbox.simClean();
  assert.match(getEl('foot').innerText, /No floorplan loaded/);
  sandbox.hideToast();
  assert.equal(getEl('toast_box').hidden, true);
  sandbox.fetch = origFetch;

  // formatMissionText avoids "idle - Idle" redundancy
  assert.equal(sandbox.formatMissionText({ state: 'idle', message: 'Idle' }), 'Idle');
  assert.equal(sandbox.formatMissionText({ state: 'running', message: 'Kitchen' }), 'running - Kitchen');

  // dividerLabel never leaks raw coordinates
  assert.equal(sandbox.dividerLabel({ points: [[1.23, 4.56], [7.89, 0.12]] }, 0), 'Divider 1');

  // aria-pressed & Navigate hint
  sandbox.setMode('nav');
  assert.equal(getEl('m_nav').getAttribute('aria-pressed'), 'true');
  assert.equal(getEl('m_select').getAttribute('aria-pressed'), 'false');
  assert.match(getEl('foot').innerText, /send the robot/i);

  // syncDrawButtons disables Save < 3 pts & Undo empty
  vm.runInContext(`polyPts = []; syncDrawButtons();`, sandbox);
  assert.equal(getEl('draw_save_btn').disabled, true);
  assert.equal(getEl('draw_undo_btn').disabled, true);
  vm.runInContext(`polyPts = [[0,0],[1,0],[1,1]]; syncDrawButtons();`, sandbox);
  assert.equal(getEl('draw_save_btn').disabled, false);
  assert.equal(getEl('draw_undo_btn').disabled, false);

  // Theme & view rotation persist in localStorage
  const rootAttrs = new Map();
  sandbox.document.documentElement = {
    setAttribute(k, v) { rootAttrs.set(k, v); },
    getAttribute(k) { return rootAttrs.get(k); },
    removeAttribute(k) { rootAttrs.delete(k); },
  };
  sandbox.applyTheme('light');
  assert.equal(sandbox.document.documentElement.getAttribute('data-theme'), 'light');
  sandbox.applyTheme('auto');
  assert.equal(sandbox.document.documentElement.getAttribute('data-theme'), undefined);
  sandbox.toggleViewRotation();
  assert.equal(getEl('btn_rotate_view').getAttribute('aria-pressed'), 'true');
  assert.ok(storageMap.has('neato_nav2_ui_v1'));
  // Rotated canvas swaps intrinsic dims & inverse-maps pointer coords cleanly
  vm.runInContext(`meta = { width: 200, height: 100, resolution: 0.05, origin: [0, 0, 0] }; S = 2; syncCanvasDimensions();`, sandbox);
  assert.equal(getEl('cv').width, 200);
  assert.equal(getEl('cv').height, 400);
  const [mx, my] = sandbox.displayPxToMapPx(100, 50);
  assert.equal(mx, 50);
  assert.equal(my, 100);
  sandbox.toggleViewRotation();

  // Calibration copy adapts to left/none wall_sensor & Save disabled on empty draft
  sandbox.renderCalibData({ active: false, message: 'Ready', draft: {}, saved: { wheel_base_m: 0.255, d_half_w: 0.168, wall_sensor: 'left', chassis_shape: 'round' } });
  assert.equal(getEl('btn_calib_apply').disabled, true);
  assert.match(getEl('cal_rw_title').innerText, /Left/);
  assert.match(getEl('calib_user_summary').innerText, /Round/);
  sandbox.updateCalibWallCopy({ wall_sensor: 'none' });
  assert.match(getEl('cal_rw_title').innerText, /Optional/);

  // Round robot hull draws arc path cleanly
  vm.runInContext(`
    meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0], chassis_shape: 'round', chassis_radius_m: 0.18 };
    drawRobotHull({ amcl: [1.0, 1.0, 0.0] });
  `, sandbox);

  // Keyboard Ctrl+Z undo while drawing
  vm.runInContext(`setMode('draw_ko'); polyPts = [[0,0],[1,0]]; handleKeydown({ key: 'z', ctrlKey: true, preventDefault() {} });`, sandbox);
  assert.equal(vm.runInContext('polyPts.length', sandbox), 1);

  // Verify index.html removes aria-live spam on #badges and wraps ui_dialog in form
  const html = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.doesNotMatch(html, /id="badges"[^>]*aria-live/);
  assert.match(html, /id="sr_status"/);
  assert.match(html, /<form method="dialog" id="ui_dlg_form">/);
  assert.match(html, /<details class="legend-sec"/);
});

test('Upright rotated text, zoom+rotate recompute, Ctrl+Z guards, sorted dividerLabel, standby docked', () => {
  const { sandbox, getEl } = loadAppSandbox();
  const rots = [];
  sandbox.__rots = rots;
  vm.runInContext(`
    meta = { width: 200, height: 100, resolution: 0.05, origin: [0, 0, 0] };
    S = 2; viewRotated = true; syncCanvasDimensions();
    Object.assign(ctx, { save() {}, restore() {}, translate() {}, rotate(a) { globalThis.__rots.push(a); } });
    drawUprightText(10, 20, () => {});
  `, sandbox);
  assert.deepEqual(rots, [-Math.PI / 2]);

  // recomputeZoomLayout keeps zoomFactor 2.0 while recalculating unit layout first
  vm.runInContext(`zoomFactor = 2.0; recomputeZoomLayout();`, sandbox);
  assert.equal(vm.runInContext('zoomFactor', sandbox), 2.0);
  assert.equal(getEl('zoom_lbl').innerText, '200%');

  // Ctrl+Z inside INPUT does not pop polygon vertex; Ctrl+Z in draw_divider pops vertex
  vm.runInContext(`setMode('draw_ko'); polyPts = [[0,0],[1,0]]; handleKeydown({ key: 'z', ctrlKey: true, target: { tagName: 'INPUT' }, preventDefault() {} });`, sandbox);
  assert.equal(vm.runInContext('polyPts.length', sandbox), 2);
  vm.runInContext(`setMode('draw_divider'); polyPts = [[0,0]]; handleKeydown({ key: 'z', ctrlKey: true, target: { tagName: 'BODY' }, preventDefault() {} });`, sandbox);
  assert.equal(vm.runInContext('polyPts.length', sandbox), 0);

  // dividerLabel sorts room names alphabetically regardless of normal sign
  vm.runInContext(`zones = { cleaning_zones: [
    { id: 'r1', name: 'Powder Room', polygon: [[0,0],[1,0],[1,2],[0,2]] },
    { id: 'r2', name: 'Hallway', polygon: [[1,0],[2,0],[2,2],[1,2]] },
  ], room_dividers: [], keepout_zones: [], brush_off_zones: [] };`, sandbox);
  assert.equal(sandbox.dividerLabel({ points: [[1, 0], [1, 2]] }, 0), 'Hallway \u2194 Powder Room');
  assert.equal(sandbox.dividerLabel({ points: [[1, 2], [1, 0]] }, 0), 'Hallway \u2194 Powder Room');

  // formatBatteryBadge indicates standby (Docked)
  vm.runInContext(`st = { last_known_fuel_pct: null, last_known_ext_pwr: 1 };`, sandbox);
  assert.equal(sandbox.formatBatteryBadge({ engaged: false, fuel_valid: false }), 'Battery: -- (Docked)');

  // styles.css defines >=44px mobile secondary controls and high-contrast disabled tokens
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /\.menu-pop>summary\{min-height:44px/);
  assert.match(css, /button\.sm\{min-height:44px;min-width:44px/);
  assert.match(css, /--btn-disabled-bg/);
  assert.match(css, /button\.warn:disabled/);
  assert.match(css, /\.err-banner \.sub\{color:#fecaca\}/);
  assert.doesNotMatch(css, /button:disabled\{opacity:0\.45/);
});

test('Right-click/blur pointer reset, calib draft button, divider undo, engaged invalid fuel', async () => {
  const { sandbox, getEl } = loadAppSandbox();
  // Right-click ignored by handlePointerDown
  vm.runInContext(`meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }; activePointers.clear();`, sandbox);
  sandbox.handlePointerDown({ pointerId: 9, pointerType: 'mouse', button: 2, clientX: 10, clientY: 10 });
  assert.equal(vm.runInContext('activePointers.size', sandbox), 0);

  // resetPointerState clears wedged pointers & pinch state
  vm.runInContext(`activePointers.set(1, { x: 1, y: 1 }); pinchStartDist = 50; suppressClickOnce = true; resetPointerState();`, sandbox);
  assert.equal(vm.runInContext('activePointers.size', sandbox), 0);
  assert.equal(vm.runInContext('pinchStartDist', sandbox), 0);
  assert.equal(vm.runInContext('suppressClickOnce', sandbox), false);

  // syncButtonStates keeps btn_calib_apply enabled when hasCalibDraft is true
  vm.runInContext(`hasCalibDraft = true; activeCalibFlag = false; syncButtonStates();`, sandbox);
  assert.equal(getEl('btn_calib_apply').disabled, false);

  // handleDividerClick enables Undo button after 1st click
  vm.runInContext(`setMode('draw_divider');`, sandbox);
  await sandbox.handleDividerClick(1.0, 2.0);
  assert.equal(getEl('draw_undo_btn').disabled, false);

  // formatBatteryBadge never shows false 0% when engaged && !fuel_valid
  vm.runInContext(`st = { last_known_fuel_pct: null, last_known_ext_pwr: 0 };`, sandbox);
  assert.equal(sandbox.formatBatteryBadge({ engaged: true, fuel_valid: false, fuel_pct: 0 }), 'Battery: --');

  // live standby battery & charging state display without "Last"
  vm.runInContext(`st = { standby_fuel_live: true, last_known_fuel_pct: 100, last_known_ext_pwr: 1, last_known_charging: 1, last_known_raw_fuel_pct: 100 };`, sandbox);
  assert.equal(sandbox.formatBatteryBadge({ engaged: false, fuel_valid: false }), 'Battery: 100% (Charging)');

  // updateTargetPose([0, 0, 0]) never overwrites known non-origin animPose when disengaged
  vm.runInContext(`st = { status: { engaged: false } }; animPose = [2.4, 3.1, 0.5]; updateTargetPose([0, 0, 0]);`, sandbox);
  assert.deepEqual(Array.from(vm.runInContext('animPose', sandbox)), [2.4, 3.1, 0.5]);

  // resetFloorUiState clears stale floor overlays
  vm.runInContext(`accumulatedPath = [[1,1]]; selectedRooms.add('r1'); preview = { waypoints: [1] }; resetFloorUiState();`, sandbox);
  assert.equal(vm.runInContext('accumulatedPath.length', sandbox), 0);
  assert.equal(vm.runInContext('selectedRooms.size', sandbox), 0);
  assert.equal(vm.runInContext('preview', sandbox), null);
  assert.equal(vm.runInContext('animPose', sandbox), null);
});

test('polyline divider drawbar, explicit save, failure preservation, and longest-segment label', async () => {
  let failSave = true;
  const posted = [];
  const { sandbox, getEl } = loadAppSandbox(async (url, opt) => {
    if (url === 'api/zones/dividers') {
      posted.push(JSON.parse(opt.body));
      if (failSave) return { ok: true, status: 200, json: async () => ({ success: false, message: 'Bad divider' }) };
      return { ok: true, status: 200, json: async () => ({ success: true, divider: { id: 'd1' } }) };
    }
    return {
      ok: true,
      status: 200,
      json: async () => ({
        cleaning_zones: [
          { id: 'r1', name: 'Kitchen', polygon: [[0, 0], [2, 0], [2, 4], [0, 4]] },
          { id: 'r2', name: 'Dining', polygon: [[2, 0], [4, 0], [4, 4], [2, 4]] },
        ],
        room_dividers: [], keepout_zones: [], brush_off_zones: [],
      }),
    };
  });
  sandbox.setMode('draw_divider');
  assert.equal(getEl('draw_save_btn').style.display, '');
  assert.equal(getEl('draw_save_btn').innerText, 'Save Divider');
  assert.equal(getEl('draw_save_btn').disabled, true);
  assert.match(getEl('draw_hint').innerText, /2\+ points/i);

  sandbox.handleDividerClick(1.0, 1.0);
  assert.equal(getEl('draw_save_btn').disabled, true);
  sandbox.handleDividerClick(2.0, 1.0);
  assert.equal(getEl('draw_save_btn').disabled, false);
  assert.equal(posted.length, 0, '2nd click must not auto-submit polyline divider');
  sandbox.handleDividerClick(2.0, 3.0);
  assert.equal(vm.runInContext('polyPts.length', sandbox), 3);

  // Failed save keeps draft points intact
  await sandbox.finishPoly();
  assert.equal(posted.length, 1);
  assert.equal(posted[0].points.length, 3);
  assert.equal(vm.runInContext('polyPts.length', sandbox), 3);
  assert.equal(vm.runInContext('mode', sandbox), 'draw_divider');

  // Successful save via Enter clears draft and exits draw mode
  failSave = false;
  sandbox.handleKeydown({ key: 'Enter', target: { tagName: 'BODY' }, preventDefault() {} });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(posted.length, 2);
  assert.equal(vm.runInContext('mode', sandbox), 'select');
  assert.equal(vm.runInContext('polyPts.length', sandbox), 0);

  // dividerLabel picks the longest segment of a polyline
  vm.runInContext(`zones = { cleaning_zones: [
    { id: 'r1', name: 'Kitchen', polygon: [[0,0],[2,0],[2,4],[0,4]] },
    { id: 'r2', name: 'Dining', polygon: [[2,0],[4,0],[4,4],[2,4]] },
    { id: 'r3', name: 'Foyer', polygon: [[0,4],[4,4],[4,6],[0,6]] },
  ], room_dividers: [], keepout_zones: [], brush_off_zones: [] };`, sandbox);
  const lbl = sandbox.dividerLabel({ points: [[1.9, 4.0], [2.0, 4.0], [2.0, 0.0]] }, 0);
  assert.equal(lbl, 'Dining \u2194 Kitchen');
});

test('bidirectional divider/zone highlight, room .selected, Escape/prune/reset clearing', async () => {
  const { sandbox, getEl } = loadAppSandbox(async (url) => ({
    ok: true,
    status: 200,
    json: async () => (url === 'api/zones'
      ? { cleaning_zones: [{ id: 'r1', name: 'LR', polygon: [[0, 0], [4, 0], [4, 4], [0, 4]] }], room_dividers: [], keepout_zones: [], brush_off_zones: [] }
      : { status: {}, mission: {} }),
  }));
  vm.runInContext(`
    meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] };
    S = 4; cv.width = 400; cv.height = 400;
    zones = {
      cleaning_zones: [{ id: 'r1', name: 'LR', color: '#38bdf8', polygon: [[0,0],[4,0],[4,4],[0,4]] }],
      room_dividers: [{ id: 'd1', points: [[2,0],[2,2],[3,2]] }],
      keepout_zones: [{ id: 'k1', name: 'Rug', enabled: true, polygon: [[0.5,0.5],[1.5,0.5],[1.5,1.5],[0.5,1.5]] }],
      brush_off_zones: [{ id: 'b1', name: 'Tassel', enabled: true, polygon: [[2.5,2.5],[3.5,2.5],[3.5,3.5],[2.5,3.5]] }],
    };
    renderLists();
  `, sandbox);

  // Clicking divider label highlights it & sets aria-pressed=true without nested button role; stopPropagation prevents double-toggle
  const divRow = getEl('div_list').children[0];
  const divLbl = divRow.children[0];
  assert.equal(divRow.getAttribute('role'), undefined);
  assert.equal(divLbl.getAttribute('role'), 'button');
  assert.equal(divLbl.getAttribute('aria-pressed'), 'false');
  divRow.onclick({ target: { tagName: 'BUTTON' } });
  assert.equal(vm.runInContext('highlightedItem', sandbox), null);
  let stopped = false;
  divLbl.onclick({ target: { tagName: 'SPAN' }, stopPropagation() { stopped = true; } });
  assert.equal(stopped, true);
  assert.equal(getEl('div_list').children[0].className, 'item selectable highlighted');
  assert.equal(getEl('div_list').children[0].children[0].getAttribute('aria-pressed'), 'true');
  // Calling draw renders highlighted divider halo & white core
  const lw = [];
  sandbox.__lw = lw;
  vm.runInContext(`
    Object.defineProperty(ctx, 'lineWidth', { set(v) { globalThis.__lw.push(v); }, get() { return 1; } });
    drawOneDivider(zones.room_dividers[0]);
  `, sandbox);
  assert.ok(lw.includes(9) && lw.includes(5) && lw.includes(3));

  // Enter/Space toggles highlight on KO label
  getEl('ko_list').children[0].children[0].onkeydown({ key: ' ', target: { tagName: 'SPAN' }, preventDefault() {} });
  assert.equal(getEl('ko_list').children[0].className, 'item selectable highlighted');

  // Canvas hit priority: divider -> KO -> BO -> room (clears highlight & marks .selected) -> empty background
  sandbox.handleSelectRoomClick(2.02, 1.0);
  assert.equal(vm.runInContext('highlightedItem.kind + ":" + highlightedItem.id', sandbox), 'divider:d1');
  sandbox.handleSelectRoomClick(1.0, 1.0);
  assert.equal(vm.runInContext('highlightedItem.kind + ":" + highlightedItem.id', sandbox), 'keepout:k1');
  sandbox.handleSelectRoomClick(3.0, 3.0);
  assert.equal(vm.runInContext('highlightedItem.kind + ":" + highlightedItem.id', sandbox), 'brush_off:b1');
  sandbox.handleSelectRoomClick(0.2, 3.5);
  assert.equal(vm.runInContext('highlightedItem', sandbox), null);
  assert.equal(getEl('rooms_list').children[0].className, 'item selected');

  // Escape in select mode clears highlight
  sandbox.toggleHighlight('keepout', 'k1');
  sandbox.handleKeydown({ key: 'Escape', target: { tagName: 'BODY' } });
  assert.equal(vm.runInContext('highlightedItem', sandbox), null);

  // resetFloorUiState clears highlight
  sandbox.toggleHighlight('brush_off', 'b1');
  sandbox.resetFloorUiState();
  assert.equal(vm.runInContext('highlightedItem', sandbox), null);

  // refreshZones prunes deleted highlighted item
  sandbox.toggleHighlight('divider', 'd1');
  await sandbox.refreshZones();
  assert.equal(vm.runInContext('highlightedItem', sandbox), null);

  assert.equal(sandbox.formatHeaderStatus({ engaged: true }, null)[0], 'Ready');
  // Mission fault/recharging/stopping header status, Raw Fuel 0%, and pose selection
  vm.runInContext(`st = { mission: { state: 'fault' }, status: { engaged: false } };`, sandbox);
  assert.equal(sandbox.formatHeaderStatus({ engaged: false }, null)[0], 'Fault');
  vm.runInContext(`st = { mission: { state: 'recharging' }, status: { engaged: false } };`, sandbox);
  assert.equal(sandbox.formatHeaderStatus({ engaged: false }, null)[0], 'Recharging');
  vm.runInContext(`st = { mission: { state: 'stopping' }, status: { engaged: false } };`, sandbox);
  assert.equal(sandbox.formatHeaderStatus({ engaged: false }, null)[0], 'Stopping');
  vm.runInContext(`st = { status: { engaged: false, fuel_valid: true, raw_fuel_pct: 0 } }; renderBadges(st.status, null);`, sandbox);
  assert.ok(getEl('diag_badges').children.some((el) => el.textContent === 'Raw Fuel: 0%'));
  // Engaged robot with stale last_known_ext_pwr=1 does not falsely show (Docked)
  vm.runInContext(`st = { last_known_ext_pwr: 1, last_known_charging: 1 };`, sandbox);
  assert.equal(sandbox.batteryStatusSuffix({ engaged: true, ext_pwr: 0, charging_active: false }), '');
  // pickDisplayPose falls back to non-origin odom when amcl is [0,0,0]
  assert.deepEqual(Array.from(sandbox.pickDisplayPose({ amcl: [0, 0, 0], odom: [1.5, 2.0, 0.3] })), [1.5, 2.0, 0.3]);
  // Reverse hit-test: Brush-Off over Keep-Out selects Brush-Off first
  vm.runInContext(`
    meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] };
    S = 4; cv.width = 400; cv.height = 400;
    zones = {
      cleaning_zones: [{ id: 'r1', name: 'LR', polygon: [[0,0],[4,0],[4,4],[0,4]] }],
      room_dividers: [],
      keepout_zones: [{ id: 'k1', name: 'KO', enabled: true, polygon: [[0,0],[4,0],[4,4],[0,4]] }],
      brush_off_zones: [{ id: 'b1', name: 'BO', enabled: true, polygon: [[0,0],[4,0],[4,4],[0,4]] }],
    };
  `, sandbox);
  sandbox.handleSelectRoomClick(2.0, 2.0);
  assert.equal(vm.runInContext('highlightedItem.kind + ":" + highlightedItem.id', sandbox), 'brush_off:b1');
  // Canvas has tabindex="0" and colored button hover contrast rule is fixed
  const htmlI = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(htmlI, /<canvas id="cv" tabindex="0"/);
  const cssI = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(cssI, /button:not\(\.active\):not\(\.primary\):not\(\.ok\):not\(\.warn\):not\(\.danger\):hover:not\(:disabled\)/);
  assert.match(cssI, /details\.sec>summary>span:first-child::before/);
  // Exiting draw mode back to select restores default footer hint
  sandbox.setMode('draw_divider');
  assert.match(getEl('foot').innerText, /2\+ points/i);
  sandbox.setMode('select');
  assert.match(getEl('foot').innerText, /Click the map to select zones/i);
  // Divider draft vertex hit-testing works in draw_divider mode
  sandbox.setMode('draw_divider');
  vm.runInContext('polyPts = [[1.0, 2.0], [2.0, 2.0]];', sandbox);
  const [vx, vy] = sandbox.worldToCanvas(1.0, 2.0);
  const [wx, wy] = sandbox.canvasToWorld(vx, vy);
  assert.equal(sandbox.findDraftVertexAt(wx, wy, 12), 0);
  // Empty lists render placeholder hints and mark Select All label disabled
  vm.runInContext(`zones = { cleaning_zones: [], room_dividers: [], keepout_zones: [], brush_off_zones: [] }; renderLists();`, sandbox);
  assert.equal(getEl('rooms_list').children[0].className, 'list-empty');
  assert.equal(getEl('div_list').children[0].className, 'list-empty');
  // CSS rules for selected/highlighted/selectable rows exist
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /\.item\.selected\{/);
  assert.match(css, /\.item\.highlighted\{/);
  assert.match(css, /\.item\.selectable\{/);
});

test('Role=button Enter guard, mapping Stop, startup banner, large path delta, Escape menu, calib failure, fault priority', async () => {
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/meta')) return { ok: false, status: 503, json: async () => ({ error: 'Meta down' }) };
    if (url.includes('api/floors')) return { ok: false, status: 404, json: async () => ({ error: 'Not found' }) };
    if (url.includes('api/state')) return { ok: true, status: 200, json: async () => ({ mission: { state: 'idle' }, status: { engaged: false }, stack_mode: 'standby' }) };
    if (url.includes('api/calibration/step')) return { ok: true, status: 200, json: async () => ({ success: false, error: 'Sensor missing' }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, fetches } = ctx;
  // 1. Startup api/meta 503 stays visible even after api/state 200; 404 api/floors stops retrying
  await sandbox.fetchAndApplyState();
  assert.equal(getEl('api_banner').hidden, false);
  assert.equal(vm.runInContext('floorsLoaded', sandbox), true);
  // 2. Enter on role="button" row must NOT auto-submit active divider draft
  sandbox.setMode('draw_divider');
  vm.runInContext('polyPts = [[0,0],[1,1]];', sandbox);
  fetches.length = 0;
  sandbox.handleKeydown({ key: 'Enter', target: { tagName: 'DIV', getAttribute: (k) => (k === 'role' ? 'button' : null) }, preventDefault() {} });
  assert.equal(fetches.length, 0);
  // 3. Escape with open popover menu closes menu without wiping polyPts
  getEl('menu_robot').open = true;
  sandbox.handleKeydown({ key: 'Escape', target: { tagName: 'DIV' }, preventDefault() {} });
  assert.equal(getEl('menu_robot').open, false);
  assert.equal(vm.runInContext('mode', sandbox), 'draw_divider');
  assert.equal(vm.runInContext('polyPts.length', sandbox), 2);
  // 4. Stop routes to api/mapping/stop during mapping stack mode (with confirm)
  getEl('ui_dialog').showModal = undefined;
  ctx.setConfirm(true);
  vm.runInContext(`st = { stack_mode: 'mapping', mission: { state: 'idle' }, status: { engaged: true } };`, sandbox);
  fetches.length = 0;
  await sandbox.stopClean();
  assert.ok(fetches.some((f) => f.url.includes('api/mapping/stop')));
  // 5. Large offset=0 full path does not throw RangeError
  const big = new Array(200000).fill([1, 2, 1]);
  vm.runInContext('accumulatedPath = [];', sandbox);
  sandbox.applyPathDelta({ actual_path_offset: 0, actual_path: big }, false);
  assert.equal(vm.runInContext('accumulatedPath.length', sandbox), 200000);
  // 6. formatHeaderStatus prioritizes Fault over Docking
  vm.runInContext(`st = { docking_active: true, mission: { state: 'fault' }, status: { engaged: true } };`, sandbox);
  assert.equal(sandbox.formatHeaderStatus({ engaged: true }, null)[0], 'Fault');
  // 7. syncCleanButtons disables btn_map_home during active clean
  vm.runInContext(`st = { stack_mode: 'standby', status: { engaged: true }, mission: { state: 'running' } };`, sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_map_home').disabled, true);
  // 8. runCalibAction surfaces HTTP 200 success:false and disables btn_cal_rw for wall_sensor='none'
  getEl('calib_modal').open = true;
  await sandbox.runCalibStep('right_wall');
  assert.match(getEl('calib_status').innerText, /Sensor missing/);
  sandbox.updateCalibWallCopy({ wall_sensor: 'none' });
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_cal_rw').disabled, true);
  // 9. restoreFocusedKey handles quotes without throwing
  assert.doesNotThrow(() => sandbox.restoreFocusedKey('ko:a"b\\c'));
});

test('Stop Map label/confirm, docking block, suffix mismatch refetch, alignMenuBody, focus return, malformed meta, non-404 floors', async () => {
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 0, height: 0, origin: null }) };
    if (url.includes('api/floors')) return { ok: false, status: 500, json: async () => ({ error: 'Boom' }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, fetches, setConfirm } = ctx;
  // 1. syncCleanButtons disables clean buttons while docking; syncStopButtonLabel switches to Stop Map
  vm.runInContext(`
    zones = { cleaning_zones: [{ id: 'r1', name: 'LR', polygon: [[0,0],[1,0],[1,1]] }], keepout_zones: [], room_dividers: [] };
    selectedRooms.add('r1');
    meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0], has_real_map: true };
    st = { stack_mode: 'standby', docking_active: true, status: { engaged: true }, mission: { state: 'idle' } };
    syncButtonStates();
  `, sandbox);
  assert.equal(getEl('btn_clean_sel').disabled, true);
  assert.equal(getEl('btn_clean_all').disabled, true);
  vm.runInContext(`st = { stack_mode: 'mapping', status: { engaged: true }, mission: { state: 'idle' } }; syncButtonStates();`, sandbox);
  assert.equal(getEl('btn_stop_clean').innerText, 'Stop Map');
  // 2. stopClean cancels when user declines confirm during mapping
  getEl('ui_dialog').showModal = undefined;
  setConfirm(false);
  fetches.length = 0;
  await sandbox.stopClean();
  assert.equal(fetches.length, 0);
  // 3. applyPathDelta resets on suffix mismatch when resetDue is false
  vm.runInContext('accumulatedPath = [[0,0,1],[1,0,1]];', sandbox);
  assert.equal(sandbox.applyPathDelta({ actual_path_offset: 5, actual_path: [[2,0,1]] }, false), true);
  assert.equal(vm.runInContext('accumulatedPath.length', sandbox), 0);
  // 4. loadMeta throws on malformed meta; loadFloors surfaces non-404 errors
  await assert.rejects(() => sandbox.loadMeta(), /Invalid map metadata/);
  await sandbox.loadFloors();
  assert.equal(getEl('api_banner').hidden, false);
  assert.match(getEl('api_err_txt').innerText, /Startup load error/i);
  // 5. resetFloorUiState clears manualPreview, polyPts, and exits draw mode
  sandbox.setMode('draw_ko');
  vm.runInContext('manualPreview = true; polyPts = [[0,0]]; resetFloorUiState();', sandbox);
  assert.equal(vm.runInContext('manualPreview', sandbox), false);
  assert.equal(vm.runInContext('polyPts.length', sandbox), 0);
  assert.equal(vm.runInContext('mode', sandbox), 'select');
  // 6. alignMenuBody flips menu left when near left viewport edge
  const fakeBody = { style: {} };
  const fakeMenu = { querySelector: () => fakeBody, getBoundingClientRect: () => ({ left: 10, right: 120 }) };
  sandbox.alignMenuBody(fakeMenu);
  assert.equal(fakeBody.style.left, '0px');
  assert.equal(fakeBody.style.right, 'auto');
  // 7. closeOneMenu returns focus to summary when menu held focus
  let focused = false;
  const fakeSum = { focus() { focused = true; } };
  const menuEl = getEl('menu_robot');
  menuEl.open = true;
  menuEl.contains = () => true;
  menuEl.querySelector = () => fakeSum;
  assert.equal(sandbox.closeOneMenu('menu_robot'), true);
  assert.equal(menuEl.open, false);
  assert.equal(focused, true);
});

test('Inactive floor delete, startup error isolation, pollEpoch, safe mutations, calib busy, live-region guard, simPath clear, h1/wrap', async () => {
  let failFloors = false;
  let failMeta = false;
  const ctx = loadAppSandbox((url, opt) => {
    if (url.includes('api/floors') && (!opt || opt.method === 'GET')) {
      if (failFloors) return { ok: false, status: 500, json: async () => ({ error: 'Temp floor fail' }) };
      return { ok: true, status: 200, json: async () => ({ active_floor: 'f1', floors: [{ id: 'f1', name: 'Main' }, { id: 'f2', name: 'Upstairs' }] }) };
    }
    if (url.includes('api/floors/f2/activate')) return { ok: true, status: 200, json: async () => ({ success: true, active_floor: 'f2' }) };
    if (url.includes('api/meta')) {
      if (failMeta) return { ok: false, status: 503, json: async () => ({ error: 'Meta down' }) };
      return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    }
    if (url.includes('api/zones/keepout/k1/toggle')) return { ok: false, status: 500, json: async () => ({ error: 'Toggle fail' }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true, stats: { waypoint_count: 5 } }) };
  });
  const { sandbox, getEl, fetches, setConfirm } = ctx;
  // 1. loadFloors tracks inactive floors and disables Delete on 1 floor; deletes inactive floor on 2 floors
  await sandbox.loadFloors();
  assert.equal(getEl('btn_floor_del').disabled, false);
  getEl('ui_dialog').showModal = undefined;
  setConfirm(true);
  fetches.length = 0;
  await sandbox.deleteFloor();
  assert.ok(fetches.some((f) => f.url === 'api/floors/f2' && f.opt?.method === 'DELETE'));
  vm.runInContext(`knownFloors = [{ id: 'f1', name: 'Main' }]; activeFloorId = 'f1'; syncFloorDeleteButton();`, sandbox);
  assert.equal(getEl('btn_floor_del').disabled, true);
  // 2. Post-startup loadFloors failure does NOT poison startupLoadError
  vm.runInContext('metaLoaded = true; zonesLoaded = true; floorsLoaded = true; startupLoadError = "";', sandbox);
  failFloors = true;
  await sandbox.loadFloors();
  assert.equal(vm.runInContext('startupLoadError', sandbox), '');
  assert.equal(getEl('toast_box').hidden, false);
  failFloors = false;
  // 3. switchFloor leaves lastActiveFloor unchanged and sets floorReloadDirty when loadMeta fails; pollEpoch increments
  vm.runInContext('lastActiveFloor = "f1";', sandbox);
  const epBefore = vm.runInContext('pollEpoch', sandbox);
  failMeta = true;
  await sandbox.switchFloor('f2');
  assert.equal(vm.runInContext('lastActiveFloor', sandbox), 'f1');
  assert.equal(vm.runInContext('floorReloadDirty', sandbox), true);
  assert.ok(vm.runInContext('pollEpoch', sandbox) > epBefore);
  failMeta = false;
  // 4. Failed zone mutation preserves preview_stats
  getEl('preview_stats').innerText = 'Est. 1m 0s';
  await sandbox.toggleKeepout('k1');
  assert.equal(getEl('preview_stats').innerText, 'Est. 1m 0s');
  // 5. alignMenuBody measures width, applyUnitZoomLayout clears maxHeight, setTextIfChanged avoids rewrite
  const body = { style: {}, getBoundingClientRect: () => ({ width: 220 }) };
  sandbox.alignMenuBody({ querySelector: () => body, getBoundingClientRect: () => ({ left: 10, right: 190 }) });
  assert.equal(body.style.left, '0px');
  getEl('cv').style.maxHeight = '70vh';
  sandbox.applyUnitZoomLayout();
  assert.equal(getEl('cv').style.maxHeight, '');
  let writes = 0;
  let txtVal = 'Same';
  Object.defineProperty(getEl('mission_txt'), 'innerText', { get: () => txtVal, set: (v) => { writes++; txtVal = v; }, configurable: true });
  sandbox.setTextIfChanged('mission_txt', 'Same');
  assert.equal(writes, 0);
  sandbox.setTextIfChanged('mission_txt', 'Updated');
  assert.equal(writes, 1);
  // 6. syncCalibButtons respects non-engaged busy state and busyIds on cancel
  vm.runInContext(`st = { stack_mode: 'mapping', nav_state: 'standby', status: { engaged: false }, mission: { state: 'idle' } }; activeCalibFlag = false; syncButtonStates();`, sandbox);
  assert.equal(getEl('btn_cal_fw').disabled, true);
  vm.runInContext(`activeCalibFlag = true; busyIds.add('btn_calib_cancel'); syncCalibButtons(false);`, sandbox);
  assert.equal(getEl('btn_calib_cancel').disabled, true);
  vm.runInContext(`busyIds.delete('btn_calib_cancel');`, sandbox);
  // 7. simPath clears on dispatchCleanRequest and running state
  vm.runInContext(`simPath = [[0,0],[1,1]];`, sandbox);
  await sandbox.dispatchCleanRequest(true);
  assert.equal(vm.runInContext('simPath', sandbox), null);
  vm.runInContext(`simPath = [[0,0],[1,1]]; applyPolledUiState({ state: 'running' }, { engaged: true });`, sandbox);
  assert.equal(vm.runInContext('simPath', sandbox), null);
  // 8. index.html uses <h1> + ui_dlg_select; styles.css wraps banners and aligns --map-max-h
  const html = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(html, /<h1[^>]*>__ROBOT_NAME__ Control<\/h1>/);
  assert.match(html, /id="ui_dlg_select"/);
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /\.banner\{[^}]*flex-wrap:wrap/);
  assert.match(css, /overflow-wrap:anywhere/);
  assert.match(css, /--map-max-h:58vh/);
});

test('Epoch-safe fetchMissionState, syncActiveFloor self-reload, img seq/onerror, horizontal wheel, active preview disabled, menu clamp, calib aria', async () => {
  let stateResp = { active_floor: 'f1', mission: { state: 'idle', actual_path_offset: 0, actual_path: [[1, 1, 1]] }, status: { engaged: false } };
  let failActivate = false;
  let failReloadMeta = false;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/floors/f2/activate')) {
      return failActivate ? { ok: false, status: 500, json: async () => ({ error: 'boom' }) } : { ok: true, status: 200, json: async () => ({ success: true, active_floor: 'f2' }) };
    }
    if (url.includes('api/floors')) return { ok: true, status: 200, json: async () => ({ active_floor: 'f2', floors: [{ id: 'f1', name: 'Main' }, { id: 'f2', name: 'Upstairs' }] }) };
    if (url.includes('api/meta')) return failReloadMeta ? { ok: false, status: 503, json: async () => ({ error: 'meta down' }) } : { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    if (url.includes('api/state')) return { ok: true, status: 200, json: async () => stateResp };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. fetchMissionState does not overwrite global st when pollEpoch advances mid-request
  vm.runInContext(`st = { keep: true }; accumulatedPath = []; pollEpoch = 1;`, sandbox);
  const origReq = sandbox.apiRequest;
  sandbox.apiRequest = async () => { vm.runInContext('pollEpoch = 2;', sandbox); return stateResp; };
  assert.equal(await sandbox.fetchMissionState(1), false);
  assert.equal(vm.runInContext('st.keep', sandbox), true);
  assert.equal(vm.runInContext('accumulatedPath.length', sandbox), 0);
  sandbox.apiRequest = origReq;
  // 2. syncActiveFloorFromPoll returns new epoch on self-reload so applySyncedState runs
  vm.runInContext(`lastActiveFloor = 'f1'; st = { active_floor: 'f2', mission: { state: 'idle' }, status: { engaged: false } };`, sandbox);
  const epNow = vm.runInContext('pollEpoch', sandbox);
  const newEp = await sandbox.syncActiveFloorFromPoll();
  assert.ok(newEp > epNow);
  // 3. resetFloorUiState bumps mapLoadSeq & cleanedLoadSeq and clears mapImg; loadBufferedImg calls onerror
  const mSeq0 = vm.runInContext('mapLoadSeq', sandbox);
  const cSeq0 = vm.runInContext('cleanedLoadSeq', sandbox);
  sandbox.resetFloorUiState();
  assert.ok(vm.runInContext('mapLoadSeq', sandbox) > mSeq0);
  assert.ok(vm.runInContext('cleanedLoadSeq', sandbox) > cSeq0);
  let errFired = false;
  sandbox.loadBufferedImg('bad.png', { ok: () => true }, () => {}, () => { errFired = true; });
  const img = ctx.createdImages[ctx.createdImages.length - 1];
  img.onerror();
  assert.equal(errFired, true);
  // 4. Horizontal wheel passes through without preventDefault or zoom change
  let prevented = false;
  vm.runInContext('zoomFactor = 1.5;', sandbox);
  getEl('map_wrap')._emit('wheel', { deltaX: 40, deltaY: 0, clientX: 10, clientY: 10, preventDefault() { prevented = true; } });
  assert.equal(prevented, false);
  assert.equal(vm.runInContext('zoomFactor', sandbox), 1.5);
  // 5. btn_preview and btn_sim disabled while mission running
  vm.runInContext(`st = { stack_mode: 'standby', status: { engaged: true }, mission: { state: 'running' } }; syncButtonStates();`, sandbox);
  assert.equal(getEl('btn_preview').disabled, true);
  assert.equal(getEl('btn_sim').disabled, true);
  // 6. Post-activation reload error reports "Switched to f2" rather than "Floor switch failed"
  failReloadMeta = true;
  await sandbox.switchFloor('f2');
  assert.match(getEl('foot').innerText, /Switched to f2/i);
  failReloadMeta = false;
  // 7. alignMenuBody clamps inside viewport width
  sandbox.window.innerWidth = 360;
  const mb = { style: {}, getBoundingClientRect: () => ({ width: 320 }) };
  sandbox.alignMenuBody({ querySelector: () => mb, getBoundingClientRect: () => ({ left: 104, right: 168 }) });
  assert.equal(mb.style.left, '-96px');
  // 8. toggleCpp updates aria-expanded
  getEl('calib_cpp').style.display = 'none';
  sandbox.toggleCpp();
  assert.equal(getEl('btn_calib_cpp').getAttribute('aria-expanded'), 'true');
  const html = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(html, /id="btn_calib_cpp"[^>]*aria-controls="calib_cpp"/);
});

test('Stale epoch guard in applySyncedState, touch pinch guard, cleaned onErr reset, preview preserve on failed clean, fallback focus', async () => {
  let cleanResp = { ok: false, status: 500, json: async () => ({ success: false, message: 'Clean failed' }) };
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/clean_zones')) return cleanResp;
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. applySyncedState returns early if epoch changed before/after syncActiveFloorFromPoll and after syncMapFromPoll
  vm.runInContext(`pollEpoch = 1; lastActiveFloor = 'f1'; lastZonesVer = 1; st = { zones_version: 2, active_floor: 'f2', mission: { state: 'idle' }, status: { live_env_version: 1 } };`, sandbox);
  const origSyncFloor = sandbox.syncActiveFloorFromPoll;
  const origZonesSync = sandbox.syncZonesVersionFromPoll;
  let floorCalled = false;
  let zonesCalled = false;
  sandbox.syncActiveFloorFromPoll = async () => { floorCalled = true; return null; };
  sandbox.syncZonesVersionFromPoll = async () => { zonesCalled = true; };
  await sandbox.applySyncedState(0);
  assert.equal(floorCalled, false);
  assert.equal(zonesCalled, false);
  sandbox.syncActiveFloorFromPoll = async () => { vm.runInContext('pollEpoch = 5;', sandbox); return null; };
  await sandbox.applySyncedState(1);
  assert.equal(zonesCalled, false);
  vm.runInContext('pollEpoch = 1;', sandbox);
  sandbox.syncActiveFloorFromPoll = async () => { vm.runInContext('pollEpoch = 2;', sandbox); return 2; };
  await sandbox.applySyncedState(1);
  assert.equal(zonesCalled, false);
  sandbox.syncZonesVersionFromPoll = origZonesSync;
  sandbox.syncActiveFloorFromPoll = origSyncFloor;
  vm.runInContext(`pollEpoch = 10; lastLiveEnvVer = 0; lastStackMode = 'standby'; st = { stack_mode: 'mapping', active_floor: 'f1', zones_version: 1, mission: { state: 'idle' }, status: { live_env_version: 2 } };`, sandbox);
  const origMapSync = sandbox.syncMapFromPoll;
  sandbox.syncMapFromPoll = async () => { vm.runInContext('pollEpoch = 11;', sandbox); };
  await sandbox.applySyncedState(10);
  assert.equal(vm.runInContext('lastLiveEnvVer', sandbox), 0);
  assert.equal(vm.runInContext('lastStackMode', sandbox), 'standby');
  sandbox.syncMapFromPoll = origMapSync;
  // 2. handlePointerDown & handlePointerMove ignore 2-pointer / touchPinching input instead of starting single-pointer pan
  vm.runInContext(`meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; zoomFactor = 2.0; touchPinching = true; activePointers.clear(); panState = null;`, sandbox);
  sandbox.handlePointerDown({ pointerId: 1, pointerType: 'mouse', button: 0, clientX: 20, clientY: 20 });
  assert.equal(vm.runInContext('panState', sandbox), null);
  vm.runInContext(`dragVertexIdx = 0;`, sandbox);
  sandbox.handlePointerMove({ pointerId: 1, pointerType: 'mouse', clientX: 30, clientY: 30 });
  assert.equal(vm.runInContext('suppressClickOnce', sandbox), false);
  vm.runInContext(`touchPinching = false; dragVertexIdx = -1; activePointers.clear();`, sandbox);
  // 3. syncCleanedFromState resets lastCleanedVer when api/cleaned.png fails to load
  vm.runInContext(`lastCleanedVer = -1;`, sandbox);
  sandbox.syncCleanedFromState({ cleaned_version: 7 });
  assert.equal(vm.runInContext('lastCleanedVer', sandbox), 7);
  ctx.createdImages[ctx.createdImages.length - 1].onerror();
  assert.equal(vm.runInContext('lastCleanedVer', sandbox), -1);
  // 4. dispatchCleanRequest preserves manualPreview and simPath on failed clean_zones
  vm.runInContext(`manualPreview = true; simPath = [[0,0],[1,1]];`, sandbox);
  await sandbox.dispatchCleanRequest(true);
  assert.equal(vm.runInContext('manualPreview', sandbox), true);
  assert.equal(vm.runInContext('simPath.length', sandbox), 2);
  cleanResp = { ok: true, status: 200, json: async () => ({ success: true, stats: { waypoint_count: 3 } }) };
  await sandbox.dispatchCleanRequest(true);
  assert.equal(vm.runInContext('manualPreview', sandbox), false);
  assert.equal(vm.runInContext('simPath', sandbox), null);
  // 5. restoreFocusedKey falls back to first row in same list or section summary when deleted key is missing
  let summaryFocused = false;
  getEl('ko_list').querySelector = () => null;
  getEl('ko_list').closest = () => ({ querySelector: () => ({ focus() { summaryFocused = true; } }) });
  sandbox.restoreFocusedKey('keepout:deleted:del');
  assert.equal(summaryFocused, true);
});

test('Floor reload epoch guards, touchPinching unwedge, clearPlanOverlays, drawEpoch save race, undo drag reset, drawbar focus return, zone op guard, clean empty resp', async () => {
  let cleanResp = { ok: true, status: 200, json: async () => ({}) };
  let holdSave = null;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/clean_zones')) return cleanResp;
    if (url.includes('api/zones/dividers')) {
      return new Promise((resolve) => { holdSave = () => resolve({ ok: true, status: 200, json: async () => ({ success: true }) }); });
    }
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/floors')) return { ok: true, status: 200, json: async () => ({ active_floor: 'f2', floors: [{ id: 'f1', name: 'A' }, { id: 'f2', name: 'B' }] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, fetches } = ctx;
  // 1. handlePointerUp with 0 pointers clears wedged touchPinching; 3 pointers still pinch without pan
  vm.runInContext(`meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; touchPinching = true; activePointers.set(1, {x:0,y:0});`, sandbox);
  sandbox.handlePointerUp({ pointerId: 1 });
  assert.equal(vm.runInContext('touchPinching', sandbox), false);
  // 2. clearPlanOverlays clears preview, simPath, manualPreview, and stats
  vm.runInContext(`preview = { segments: [1] }; simPath = [[0,0]]; manualPreview = true;`, sandbox);
  getEl('preview_stats').innerText = 'Est. 1m';
  sandbox.clearPlanOverlays();
  assert.equal(vm.runInContext('preview', sandbox), null);
  assert.equal(vm.runInContext('simPath', sandbox), null);
  assert.equal(vm.runInContext('manualPreview', sandbox), false);
  assert.equal(getEl('preview_stats').innerText, '');
  // 3. undoDraftPoint clears dragVertexIdx so pointermove cannot re-insert popped vertex
  sandbox.setMode('draw_ko');
  vm.runInContext(`polyPts = [[0,0],[1,1]]; dragVertexIdx = 1;`, sandbox);
  sandbox.undoDraftPoint();
  assert.equal(vm.runInContext('polyPts.length', sandbox), 1);
  assert.equal(vm.runInContext('dragVertexIdx', sandbox), -1);
  sandbox.handlePointerMove({ pointerId: 1, clientX: 50, clientY: 50 });
  assert.equal(vm.runInContext('polyPts.length', sandbox), 1);
  // 4. finishDivider does not yank mode back to select if user switched modes during save
  sandbox.setMode('draw_divider');
  vm.runInContext(`polyPts = [[0,0],[1,1]];`, sandbox);
  const saveProm = sandbox.finishDivider();
  sandbox.setMode('draw_ko');
  holdSave();
  await saveProm;
  assert.equal(vm.runInContext('mode', sandbox), 'draw_ko');
  // 5. withZoneOp prevents duplicate concurrent toggle calls
  const opCalls = [];
  let releaseOp = null;
  const p1 = sandbox.withZoneOp('k1', () => new Promise((r) => { opCalls.push('hit'); releaseOp = r; }));
  const p2 = sandbox.withZoneOp('k1', async () => { opCalls.push('dup'); });
  releaseOp();
  await Promise.all([p1, p2]);
  assert.deepEqual(opCalls, ['hit']);
  // 6. dispatchCleanRequest ignores empty {} 200 response
  vm.runInContext(`manualPreview = true; simPath = [[0,0],[1,1]];`, sandbox);
  await sandbox.dispatchCleanRequest(true);
  assert.equal(vm.runInContext('manualPreview', sandbox), true);
  assert.equal(vm.runInContext('simPath.length', sandbox), 2);
  // 7. resetFloorUiState clears lastLiveEnvVer and st overlays
  vm.runInContext(`lastLiveEnvVer = 5; st = { version: 'v1', scan: [[1,1]], status: { active_nav_path: [[0,0]], amcl: [1,1,0], odom: [1,1,0] }, mission: { actual_path: [[0,0,1]] } }; resetFloorUiState();`, sandbox);
  assert.equal(vm.runInContext('lastLiveEnvVer', sandbox), -1);
  assert.equal(vm.runInContext('st.scan.length', sandbox), 0);
  assert.equal(vm.runInContext('st.status.amcl', sandbox), null);
  assert.equal(vm.runInContext('st.version', sandbox), 'v1');
  // 8. reloadActiveFloorFromPoll bails cleanly if pollEpoch advances mid-await
  vm.runInContext(`floorReloadDirty = true; lastActiveFloor = 'f1';`, sandbox);
  const origLoadFloors = sandbox.loadFloors;
  sandbox.loadFloors = async () => { vm.runInContext('pollEpoch++;', sandbox); };
  assert.equal(await sandbox.reloadActiveFloorFromPoll(), null);
  assert.equal(vm.runInContext('floorReloadDirty', sandbox), true);
  sandbox.loadFloors = origLoadFloors;
});

test('LoadFloors seq/bool guard, reload abort on failed loadFloors, undo focus return, save focus return, clean stats clear, mobile select 44px', async () => {
  let failFloors = false;
  let holdFloors = null;
  let cleanResp = { ok: true, status: 200, json: async () => ({ success: true }) };
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/clean_zones')) return cleanResp;
    if (url.includes('api/floors')) {
      if (holdFloors) return new Promise((resolve) => { holdFloors = () => resolve({ ok: true, status: 200, json: async () => ({ active_floor: 'old', floors: [{ id: 'old', name: 'Old' }] }) }); });
      if (failFloors) return { ok: false, status: 500, json: async () => ({ error: 'floor err' }) };
      return { ok: true, status: 200, json: async () => ({ active_floor: 'f2', floors: [{ id: 'f1', name: 'A' }, { id: 'f2', name: 'B' }] }) };
    }
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, doc } = ctx;
  // 1. loadFloors drops stale response when pollEpoch advances mid-flight
  vm.runInContext(`activeFloorId = 'cur'; knownFloors = [{ id: 'cur', name: 'Cur' }];`, sandbox);
  holdFloors = true;
  const flProm = sandbox.loadFloors();
  vm.runInContext('pollEpoch++;', sandbox);
  holdFloors();
  assert.equal(await flProm, false);
  assert.equal(vm.runInContext('activeFloorId', sandbox), 'cur');
  holdFloors = null;
  // 2. reloadActiveFloorFromPoll keeps floorReloadDirty=true when loadFloors fails, and skips already-loaded assets on retry
  failFloors = true;
  vm.runInContext('floorsLoaded = false; metaLoaded = false; zonesLoaded = false; floorReloadDirty = true;', sandbox);
  assert.equal(await sandbox.reloadActiveFloorFromPoll(), null);
  assert.equal(vm.runInContext('floorReloadDirty', sandbox), true);
  failFloors = false;
  vm.runInContext('floorsLoaded = true; metaLoaded = true; zonesLoaded = true; floorReloadDirty = true;', sandbox);
  assert.equal(await sandbox.reloadActiveFloorFromPoll(), 1);
  assert.equal(vm.runInContext('floorReloadDirty', sandbox), false);
  // 3. undoDraftPoint moves focus to #draw_cancel_btn when removing last point from focused undo button
  let cancelFocused = false;
  getEl('draw_cancel_btn').focus = () => { cancelFocused = true; };
  sandbox.setMode('draw_ko');
  vm.runInContext('polyPts = [[0,0]];', sandbox);
  doc.activeElement = getEl('draw_undo_btn');
  sandbox.undoDraftPoint();
  assert.equal(cancelFocused, true);
  // 4. dispatchCleanRequest clears stale preview_stats when success has no waypoint_count
  getEl('preview_stats').innerText = 'Est. 2m 0s';
  await sandbox.dispatchCleanRequest(true);
  assert.equal(getEl('preview_stats').innerText, '');
  // 5. styles.css enforces 44px touch height on select inside @media(max-width:760px)
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /@media\(max-width:760px\)\{[\s\S]*select,input\[type=text\],input\[type=number\],textarea\{min-height:44px;font-size:16px\}/);
});

test('Drawbar focus capture/restore, non-stealing focus, preview clear, floor commit guard, startup error, fallback select sync, mobile 44px', async () => {
  let failZoneSave = true;
  let failMeta = false;
  let failFloors = false;
  let failActivate = false;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/zones/keepout') || url.includes('api/zones/dividers')) {
      return failZoneSave ? { ok: true, status: 200, json: async () => ({ success: false, message: 'Bad' }) } : { ok: true, status: 200, json: async () => ({ success: true }) };
    }
    if (url.includes('api/floors/f2/activate')) {
      return failActivate ? { ok: true, status: 200, json: async () => ({ success: false, message: 'Busy' }) } : { ok: true, status: 200, json: async () => ({ success: true, active_floor: 'f2' }) };
    }
    if (url.includes('api/floors')) {
      return failFloors ? { ok: false, status: 500, json: async () => ({ error: 'fl down' }) } : { ok: true, status: 200, json: async () => ({ active_floor: 'f1', floors: [{ id: 'f1', name: 'A' }, { id: 'f2', name: 'B' }] }) };
    }
    if (url.includes('api/meta')) {
      return failMeta ? { ok: false, status: 503, json: async () => ({ error: 'meta down' }) } : { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    }
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    if (url.includes('api/clean_zones')) return { ok: true, status: 200, json: async () => ({ success: true, stats: { waypoint_count: 4 } }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, doc } = ctx;
  // 1. finishPoly captures fromDrawbar BEFORE withBusy disables button and restores #draw_save_btn focus on error when focus dropped to body
  let saveBtnFocused = false;
  getEl('draw_save_btn').focus = () => { saveBtnFocused = true; };
  getEl('drawbar').contains = (el) => el === getEl('draw_save_btn');
  sandbox.setMode('draw_ko');
  vm.runInContext('polyPts = [[0,0],[1,0],[1,1]];', sandbox);
  doc.activeElement = getEl('draw_save_btn');
  await sandbox.finishPoly();
  assert.equal(saveBtnFocused, false); // still on draw_save_btn, not lost
  doc.activeElement = doc.body;
  // simulate focus lost during save
  const origCallApi = sandbox.callApi;
  sandbox.callApi = async (u, b, m) => { doc.activeElement = doc.body; return origCallApi(u, b, m); };
  doc.activeElement = getEl('draw_save_btn');
  await sandbox.finishPoly();
  assert.equal(saveBtnFocused, true);
  // 2. restoreDrawbarFocus never steals focus if user tabbed to an unrelated control during save
  let modeFocused = false;
  getEl('m_ko').focus = () => { modeFocused = true; };
  doc.activeElement = getEl('btn_dock');
  sandbox.restoreDrawbarFocus('select', 'draw_ko', true);
  assert.equal(modeFocused, false);
  doc.activeElement = doc.body;
  sandbox.restoreDrawbarFocus('select', 'draw_ko', true);
  assert.equal(modeFocused, true);
  sandbox.callApi = origCallApi;
  failZoneSave = false;
  // 3. applyPolledUiState clears preview_stats when simPath was shown on transition into running
  vm.runInContext('simPath = [[0,0],[1,1]];', sandbox);
  getEl('preview_stats').innerText = 'Est. 1m 20s';
  sandbox.applyPolledUiState({ state: 'running' }, { engaged: true });
  assert.equal(getEl('preview_stats').innerText, '');
  // 4. applyCleanDispatchSuccess clears stale preview object
  vm.runInContext('preview = { segments: [[0,0,"stripe"]] };', sandbox);
  sandbox.applyCleanDispatchSuccess({ stats: { waypoint_count: 4 } });
  assert.equal(vm.runInContext('preview', sandbox), null);
  // 5. applyActivatedFloor leaves lastActiveFloor untouched when loadMeta throws or returns false
  vm.runInContext('lastActiveFloor = "f1"; activeFloorId = "f1"; floorReloadDirty = false;', sandbox);
  failMeta = true;
  await assert.rejects(() => sandbox.applyActivatedFloor('f2', { active_floor: 'f2' }), /meta down/);
  assert.equal(vm.runInContext('lastActiveFloor', sandbox), 'f1');
  assert.equal(vm.runInContext('floorReloadDirty', sandbox), true);
  failMeta = false;
  const origLoadMeta = sandbox.loadMeta;
  sandbox.loadMeta = async () => false;
  vm.runInContext('floorReloadDirty = false;', sandbox);
  await sandbox.applyActivatedFloor('f2', { active_floor: 'f2' });
  assert.equal(vm.runInContext('lastActiveFloor', sandbox), 'f1');
  assert.equal(vm.runInContext('floorReloadDirty', sandbox), true);
  sandbox.loadMeta = origLoadMeta;
  // 6. ensureStartupLoaded keeps startupLoadError until all 3 (meta, zones, floors) succeed
  vm.runInContext('metaLoaded = true; zonesLoaded = true; floorsLoaded = false; floorReloadDirty = false; startupLoadError = "Startup load error: prev";', sandbox);
  failFloors = true;
  await sandbox.ensureStartupLoaded();
  assert.notEqual(vm.runInContext('startupLoadError', sandbox), '');
  failFloors = false;
  await sandbox.ensureStartupLoaded();
  assert.equal(vm.runInContext('startupLoadError', sandbox), '');
  // 7. switchFloor syncs #floor_select back to activeFloorId when fallback loadFloors fails
  vm.runInContext('activeFloorId = "f1";', sandbox);
  getEl('floor_select').value = 'f2';
  failActivate = true;
  failFloors = true;
  await sandbox.switchFloor('f2');
  assert.equal(getEl('floor_select').value, 'f1');
  failActivate = false;
  failFloors = false;
  // 8. styles.css adds mobile 44px min-height on summary/text/toggle controls
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /@media\(max-width:760px\)\{[\s\S]*select,input\[type=text\],input\[type=number\],textarea\{min-height:44px;font-size:16px\}/);
  assert.match(css, /@media\(max-width:760px\)\{[\s\S]*\.lchip\.ltoggle\{min-height:44px/);
  assert.match(css, /@media\(max-width:760px\)\{[\s\S]*\.adv-box>summary\{min-height:44px/);
});

test('Running preview clear, retry guard, quiet rollback, calib paused/stopping, stale preview/sim drop, mission stats clear, mobile labels/dlg wrap', async () => {
  let holdPreview = null;
  let floorStatus = 404;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/preview_coverage')) {
      return new Promise((resolve) => { holdPreview = () => resolve({ ok: true, status: 200, json: async () => ({ success: true, segments: [[0, 0, 'stripe']] }) }); });
    }
    if (url.includes('api/floors')) {
      return { ok: false, status: floorStatus, json: async () => ({ error: 'floor fail' }) };
    }
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. applyPolledUiState clears stale preview on transition into running even when server preview absent
  vm.runInContext(`preview = { segments: [[0,0,'stripe']] }; manualPreview = true; st = {};`, sandbox);
  sandbox.applyPolledUiState({ state: 'running' }, { engaged: true });
  assert.equal(vm.runInContext('preview', sandbox), null);
  assert.equal(vm.runInContext('manualPreview', sandbox), false);
  // 2. applyCleanDispatchSuccess sets activeMissionStatsShown and idle transition clears #preview_stats
  sandbox.applyCleanDispatchSuccess({ stats: { waypoint_count: 9 } });
  assert.equal(getEl('preview_stats').innerText, 'Cleaning 9 waypoints');
  sandbox.applyPolledUiState({ state: 'idle' }, { engaged: false });
  assert.equal(getEl('preview_stats').innerText, '');
  // 3. isCalibBlocked blocks paused and stopping mission states
  vm.runInContext(`st = { stack_mode: 'standby', nav_state: 'standby', mission: { state: 'paused' } };`, sandbox);
  assert.equal(sandbox.isCalibBlocked(false), true);
  vm.runInContext(`st = { stack_mode: 'standby', nav_state: 'standby', mission: { state: 'stopping' } };`, sandbox);
  assert.equal(sandbox.isCalibBlocked(false), true);
  // 4. rollbackFloorSelect suppresses toast/foot overwrite and resets #floor_select on 404 and 500
  vm.runInContext(`activeFloorId = 'f1'; floorsLoaded = true;`, sandbox);
  getEl('floor_select').value = 'f2';
  getEl('foot').innerText = 'Original switch error';
  getEl('toast_box').hidden = true;
  floorStatus = 404;
  await sandbox.rollbackFloorSelect();
  assert.equal(getEl('floor_select').value, 'f1');
  getEl('floor_select').value = 'f2';
  floorStatus = 500;
  await sandbox.rollbackFloorSelect();
  assert.equal(getEl('floor_select').value, 'f1');
  assert.equal(getEl('foot').innerText, 'Original switch error');
  assert.equal(getEl('toast_box').hidden, true);
  // 5. retryApiStartup is blocked during floorSwitchInFlight
  vm.runInContext(`floorSwitchInFlight = true;`, sandbox);
  getEl('api_banner').hidden = false;
  await sandbox.retryApiStartup();
  assert.equal(getEl('api_banner').hidden, false);
  vm.runInContext(`floorSwitchInFlight = false;`, sandbox);
  // 6. previewClean drops stale response if clearPlanOverlays / dispatch happened mid-flight
  vm.runInContext(`st = { mission: { state: 'idle' } }; preview = null;`, sandbox);
  const pProm = sandbox.previewClean();
  sandbox.clearPlanOverlays();
  holdPreview();
  await pProm;
  assert.equal(vm.runInContext('preview', sandbox), null);
  // 7. styles.css ensures mobile 44px row labels and wrapped modal headers/footers
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /\.dlg-head\{[^}]*gap:8px/);
  assert.match(css, /\.step-foot\{[^}]*flex-wrap:wrap;gap:6px/);
  assert.match(css, /@media\(max-width:760px\)\{[\s\S]*\.item>label,\.item\.selectable>\.row-lbl\{min-height:44px/);
});

test('Stale poll keeps clean stats, pollPending re-poll, preview duplicate guard & busy check, retryApiStartup safety, 409 poll resync, label wrap', async () => {
  let holdPreview = null;
  let resolveCount = 0;
  let failFloors = true;
  let conflictOnce = true;
  let statePolls = 0;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/preview_coverage')) {
      return new Promise((resolve) => {
        resolveCount++;
        holdPreview = () => resolve({ ok: true, status: 200, json: async () => ({ success: true, segments: [[0, 0, 'stripe']] }) });
      });
    }
    if (url.includes('api/conflict_test')) {
      if (conflictOnce) { conflictOnce = false; return { ok: false, status: 409, json: async () => ({ error: 'Busy' }) }; }
      return { ok: true, status: 200, json: async () => ({ success: true }) };
    }
    if (url.includes('api/floors')) return failFloors ? { ok: false, status: 500, json: async () => ({ error: 'fl down' }) } : { ok: true, status: 200, json: async () => ({ active_floor: 'f1', floors: [] }) };
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    if (url.includes('api/state')) { statePolls++; return { ok: true, status: 200, json: async () => ({ mission: { state: 'idle' }, status: { engaged: false } }) }; }
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. Stale poll (captured before cleanDispatchEpoch bump) does NOT wipe "Cleaning N waypoints"
  vm.runInContext('cleanDispatchEpoch = 0; activeMissionStatsShown = false; simPath = null; st = {};', sandbox);
  const dEpBefore = vm.runInContext('cleanDispatchEpoch', sandbox);
  sandbox.applyCleanDispatchSuccess({ stats: { waypoint_count: 12 } });
  assert.equal(getEl('preview_stats').innerText, 'Cleaning 12 waypoints');
  sandbox.applyPolledUiState({ state: 'idle' }, { engaged: false }, dEpBefore);
  assert.equal(getEl('preview_stats').innerText, 'Cleaning 12 waypoints');
  sandbox.applyPolledUiState({ state: 'idle' }, { engaged: false });
  assert.equal(getEl('preview_stats').innerText, '');
  // 2. Duplicate previewClean click while busy does NOT clobber the legitimate in-flight request
  vm.runInContext(`st = { mission: { state: 'idle' }, stack_mode: 'standby', docking_active: false }; preview = null;`, sandbox);
  const p1 = sandbox.previewClean();
  const p2 = sandbox.previewClean();
  holdPreview();
  await Promise.all([p1, p2]);
  assert.equal(resolveCount, 1);
  assert.equal(vm.runInContext('preview.segments.length', sandbox), 1);
  // 3. isPlanOverlayStale rejects paused, mapping, and docking_active
  vm.runInContext(`st = { mission: { state: 'paused' }, stack_mode: 'standby' };`, sandbox);
  assert.equal(sandbox.isPlanOverlayStale(vm.runInContext('planOverlaySeq', sandbox), vm.runInContext('pollEpoch', sandbox)), true);
  vm.runInContext(`st = { mission: { state: 'idle' }, stack_mode: 'mapping' };`, sandbox);
  assert.equal(sandbox.isPlanOverlayStale(vm.runInContext('planOverlaySeq', sandbox), vm.runInContext('pollEpoch', sandbox)), true);
  vm.runInContext(`st = { mission: { state: 'idle' }, stack_mode: 'standby', docking_active: true };`, sandbox);
  assert.equal(sandbox.isPlanOverlayStale(vm.runInContext('planOverlaySeq', sandbox), vm.runInContext('pollEpoch', sandbox)), true);
  // 4. retryApiStartup keeps #api_banner visible on failure, does not double-poll, and notifies when busy
  await new Promise((r) => setTimeout(r, 10));
  vm.runInContext(`metaLoaded = true; zonesLoaded = true; floorsLoaded = false; startupLoadError = 'err'; pollInFlight = false; floorSwitchInFlight = false;`, sandbox);
  getEl('api_banner').hidden = false;
  const pollsBefore = statePolls;
  await sandbox.retryApiStartup();
  assert.equal(getEl('api_banner').hidden, false);
  assert.equal(statePolls, pollsBefore);
  vm.runInContext('pollInFlight = true;', sandbox);
  await sandbox.retryApiStartup();
  assert.match(getEl('foot').innerText, /in progress/i);
  vm.runInContext('pollInFlight = false;', sandbox);
  failFloors = false;
  // 5. callApi triggers poll() on HTTP 409 & styles.css wraps .item label
  const polls409 = statePolls;
  await sandbox.callApi('api/conflict_test', {});
  await new Promise((r) => setTimeout(r, 10));
  assert.ok(statePolls > polls409);
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /\.item label\{[^}]*overflow-wrap:anywhere/);
});

test('WithBusy re-enable & focus restore, runApiRetry pollPending/timer recovery, calib 409 resync, banner flicker guard, room toggle planOverlaySeq', async () => {
  let statePolls = 0;
  let calibGets = 0;
  let calibStatus = 409;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/calibration/step')) return { ok: false, status: calibStatus, json: async () => ({ error: 'Busy cal' }) };
    if (url.includes('api/calibration')) { calibGets++; return { ok: true, status: 200, json: async () => ({ active: false, draft: {}, saved: {} }) }; }
    if (url.includes('api/floors')) return { ok: false, status: 500, json: async () => ({ error: 'fl down' }) };
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    if (url.includes('api/state')) { statePolls++; return { ok: true, status: 200, json: async () => ({ mission: { state: 'idle' }, status: { engaged: false } }) }; }
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, doc } = ctx;
  // 1. withBusy re-enables unmanaged buttons (#btn_api_retry, #btn_clear_err) and restores focus if dropped to body
  let retryFocused = false;
  getEl('btn_api_retry').focus = () => { retryFocused = true; };
  doc.activeElement = getEl('btn_api_retry');
  await sandbox.withBusy('btn_api_retry', async () => { doc.activeElement = doc.body; });
  assert.equal(getEl('btn_api_retry').disabled, false);
  assert.equal(retryFocused, true);
  await sandbox.withBusy('btn_clear_err', async () => {});
  assert.equal(getEl('btn_clear_err').disabled, false);
  // 2. runApiRetry clears stranded pollPending and reschedules timer on failure
  vm.runInContext(`metaLoaded = true; zonesLoaded = true; floorsLoaded = false; startupLoadError = 'err'; pollPending = true; pollTimer = null;`, sandbox);
  await sandbox.runApiRetry();
  assert.equal(vm.runInContext('pollPending', sandbox), false);
  assert.equal(vm.runInContext('pollInFlight', sandbox), false);
  assert.ok(vm.runInContext('pollTimer', sandbox) !== null);
  clearTimeout(vm.runInContext('pollTimer', sandbox));
  // 3. apiRequest does NOT hide #api_banner while startupLoadError is non-empty
  vm.runInContext(`startupLoadError = 'Startup fail';`, sandbox);
  getEl('api_banner').hidden = false;
  await sandbox.apiRequest('api/state', null, 'GET');
  assert.equal(getEl('api_banner').hidden, false);
  // 4. runCalibAction triggers poll() + refreshCalib({preserveStatus:true}) on HTTP 409 without wiping ERROR text
  getEl('calib_modal').open = true;
  const p0 = statePolls, c0 = calibGets;
  await sandbox.runCalibStep('spin');
  await new Promise((r) => setTimeout(r, 15));
  assert.ok(statePolls > p0);
  assert.ok(calibGets > c0);
  assert.match(getEl('calib_status').innerText, /Busy cal/);
  // 5. toggleRoomSelection & toggleAllRooms bump planOverlaySeq
  const seq0 = vm.runInContext('planOverlaySeq', sandbox);
  sandbox.toggleRoomSelection('r1');
  assert.equal(vm.runInContext('planOverlaySeq', sandbox), seq0 + 1);
  sandbox.toggleAllRooms(true);
  assert.equal(vm.runInContext('planOverlaySeq', sandbox), seq0 + 2);
});

test('CalibLoadSeq stale guard, applyCalib okMsg, menu focus, pollLoadError banner & retry focus, room toggle overlay clear', async () => {
  let resolveStaleCalib = null;
  let stateFail = false;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/calibration/apply')) return { ok: true, status: 200, json: async () => ({ success: true }) };
    if (url.includes('api/calibration')) {
      if (resolveStaleCalib === 'HOLD') {
        return new Promise((res) => { resolveStaleCalib = () => res({ ok: true, status: 200, json: async () => ({ active: true, draft: {}, message: 'stale' }) }); });
      }
      return { ok: true, status: 200, json: async () => ({ active: false, draft: {}, message: 'Saved calibrated kinematics' }) };
    }
    if (url.includes('api/state')) {
      if (stateFail) return { ok: false, status: 503, json: async () => ({ error: 'state down' }) };
      return { ok: true, status: 200, json: async () => ({ mission: { state: 'idle' }, status: { engaged: false } }) };
    }
    if (url.includes('api/floors')) return { ok: true, status: 200, json: async () => ({ active_floor: 'f1', floors: [] }) };
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, doc } = ctx;
  // 1. Stale refreshCalib response discarded after handleCalibActionError bumps calibLoadSeq
  resolveStaleCalib = 'HOLD';
  const staleP = sandbox.refreshCalib();
  sandbox.handleCalibActionError(Object.assign(new Error('Conflict 409'), { status: 409 }));
  resolveStaleCalib();
  await staleP;
  assert.match(getEl('calib_status').innerText, /Conflict 409/);
  assert.equal(vm.runInContext('activeCalibFlag', sandbox), false);
  // 2. applyCalib preserves user-facing okMsg after refreshCalib
  getEl('calib_modal').open = true;
  await sandbox.applyCalib();
  assert.match(getEl('calib_status').innerText, /next bridge connect/);
  // 3. runMenuAction closes menu before withBusy disables button
  const menuEl = getEl('menu_mapping');
  let sumFocused = false;
  menuEl.open = true;
  menuEl.contains = () => true;
  menuEl.querySelector = () => ({ focus() { sumFocused = true; } });
  let menuOpenDuringFn = true;
  await sandbox.runMenuAction('btn_map_home', async () => { menuOpenDuringFn = menuEl.open; });
  assert.equal(menuOpenDuringFn, false);
  assert.equal(sumFocused, true);
  // 4. Unrelated 200 apiRequest does not clear pollLoadError; runApiRetry clears banner & shifts focus off hidden banner
  getEl('calib_modal').open = false;
  await new Promise((r) => setTimeout(r, 15));
  vm.runInContext('metaLoaded = true; zonesLoaded = true; floorsLoaded = true; startupLoadError = "";', sandbox);
  stateFail = true;
  sandbox.handlePollError(new Error('poll down'));
  assert.equal(getEl('api_banner').hidden, false);
  await sandbox.apiRequest('api/calibration', null, 'GET');
  assert.equal(getEl('api_banner').hidden, false);
  stateFail = false;
  let mSelectFocused = false;
  getEl('m_select').focus = () => { mSelectFocused = true; };
  getEl('api_banner').contains = (el) => el === getEl('btn_api_retry');
  doc.activeElement = getEl('btn_api_retry');
  await sandbox.runApiRetry();
  clearTimeout(vm.runInContext('pollTimer', sandbox));
  assert.equal(getEl('api_banner').hidden, true);
  assert.equal(mSelectFocused, true);
  // 5. toggleRoomSelection & toggleAllRooms clear stale preview/sim overlays when idle, preserve when busy
  vm.runInContext(`meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }; st = { mission: { state: 'idle' }, stack_mode: 'standby', docking_active: false }; preview = { segments: [[[0,0],[1,1],'stripe']] }; simPath = [[0,0]];`, sandbox);
  sandbox.toggleRoomSelection('r1');
  assert.equal(vm.runInContext('preview', sandbox), null);
  assert.equal(vm.runInContext('simPath', sandbox), null);
  vm.runInContext(`preview = { segments: [[[0,0],[1,1],'stripe']] }; simPath = [[0,0]];`, sandbox);
  sandbox.toggleAllRooms(true);
  assert.equal(vm.runInContext('preview', sandbox), null);
  vm.runInContext(`st = { mission: { state: 'running' }, stack_mode: 'nav', docking_active: false }; preview = { segments: [[[0,0],[1,1],'stripe']] };`, sandbox);
  sandbox.toggleRoomSelection('r2');
  assert.ok(vm.runInContext('preview', sandbox) !== null);
});

test('Retry real withBusy focus, hidden ancestor check, calib 409 persist, immediate abort, preview dismiss, pollPending drain, pinch click suppress', async () => {
  let stateOk = true;
  let calibActive = true;
  let stepRefreshFail = false;
  let stateGets = 0;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/calibration/step')) return { ok: true, status: 200, json: async () => ({ started: true, step: 'spin' }) };
    if (url.includes('api/calibration')) {
      if (stepRefreshFail) return { ok: false, status: 500, json: async () => ({ error: 'cal get fail' }) };
      return { ok: true, status: 200, json: async () => ({ active: calibActive, progress: 1, total_steps: 13, message: 'Spinning', draft: {}, saved: {} }) };
    }
    if (url.includes('api/state')) {
      stateGets++;
      if (!stateOk) return { ok: false, status: 503, json: async () => ({ error: 'state down' }) };
      return { ok: true, status: 200, json: async () => ({ mission: { state: 'idle', run_id: 7 }, status: { engaged: false }, preview: { segments: [[[0,0],[1,1],'stripe']] } }) };
    }
    if (url.includes('api/floors')) return { ok: true, status: 200, json: async () => ({ active_floor: 'f1', floors: [] }) };
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, doc } = ctx;
  // 1. Real withBusy('btn_api_retry', runApiRetry) shifts focus to #m_select when banner hides
  let mFocused = false;
  getEl('m_select').focus = () => { mFocused = true; };
  getEl('btn_api_retry').closest = () => (getEl('api_banner').hidden ? getEl('api_banner') : null);
  vm.runInContext('metaLoaded = true; zonesLoaded = true; floorsLoaded = true; startupLoadError = ""; pollLoadError = "err";', sandbox);
  getEl('api_banner').hidden = false;
  doc.activeElement = getEl('btn_api_retry');
  await sandbox.withBusy('btn_api_retry', () => { doc.activeElement = doc.body; return sandbox.runApiRetry(); });
  clearTimeout(vm.runInContext('pollTimer', sandbox));
  assert.equal(getEl('api_banner').hidden, true);
  assert.equal(mFocused, true);
  // 2. isElHidden detects closed <details>, closed <dialog>, and display:none ancestors
  assert.equal(sandbox.isElHidden({ hidden: false, style: {}, parentElement: { tagName: 'DETAILS', open: false } }), true);
  assert.equal(sandbox.isElHidden({ hidden: false, style: {}, parentElement: { tagName: 'DIALOG', open: false } }), true);
  assert.equal(sandbox.isElHidden({ hidden: false, style: {}, parentElement: { tagName: 'DIV', style: { display: 'none' } } }), true);
  // 3. calibTimer preserves 409 error while active, clears when idle
  sandbox.handleCalibActionError(Object.assign(new Error('Busy 409'), { status: 409 }));
  sandbox.renderCalibData({ active: true, draft: {}, message: 'Spinning' });
  assert.match(getEl('calib_status').innerText, /Busy 409/);
  sandbox.renderCalibData({ active: false, draft: {}, message: 'Ready' });
  assert.equal(getEl('calib_status').innerText, 'Ready');
  // 4. runCalibStep sets activeCalibFlag even when follow-up refreshCalib fails; closeCalib bumps calibLoadSeq
  getEl('calib_modal').open = true;
  stepRefreshFail = true;
  vm.runInContext('activeCalibFlag = false; calibActionsInFlight = 0; st = { nav_state: "standby", status: { engaged: false }, mission: { state: "idle" } };', sandbox);
  await sandbox.runCalibStep('spin');
  assert.equal(vm.runInContext('activeCalibFlag', sandbox), true);
  stepRefreshFail = false;
  const cSeq0 = vm.runInContext('calibLoadSeq', sandbox);
  sandbox.closeCalib();
  assert.equal(vm.runInContext('calibLoadSeq', sandbox), cSeq0 + 1);
  // 5. Stale st.preview does NOT re-appear after clearPlanOverlays on same run_id
  vm.runInContext(`activeCalibFlag = false; meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; st = { mission: { state: 'idle', run_id: 7 }, preview: { segments: [[[0,0],[1,1],'stripe']] } }; preview = st.preview;`, sandbox);
  sandbox.toggleRoomSelection('r1');
  assert.equal(vm.runInContext('preview', sandbox), null);
  vm.runInContext(`st.preview = { segments: [[[0,0],[1,1],'stripe']] };`, sandbox);
  assert.equal(sandbox.shouldAdoptServerPreview({ state: 'idle', run_id: 7 }), false);
  assert.equal(sandbox.shouldAdoptServerPreview({ state: 'running', run_id: 8 }), true);
  // 6. runApiRetry drains pollPending when startup succeeds
  const s0 = stateGets;
  ctx.timers.length = 0;
  vm.runInContext('pollPending = true; startupLoadError = "";', sandbox);
  await sandbox.runApiRetry();
  assert.ok(ctx.timers.length >= 1);
  await ctx.timers[ctx.timers.length - 1]();
  assert.ok(stateGets >= s0 + 2);
  // 7. endPinch suppresses clicks only when a pinch actually occurred
  sandbox.endPinch();
  assert.equal(vm.runInContext('suppressClickOnce', sandbox), false);
  const beforeTs = Date.now();
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] };', sandbox);
  sandbox.beginPinch(10, 10, 50, 50);
  sandbox.endPinch();
  assert.equal(vm.runInContext('suppressClickOnce', sandbox), false);
  assert.ok(vm.runInContext('suppressClickUntil', sandbox) >= beforeTs + 300);
});

test('Normal clicks pass through endPinch, calibApply disabled during action, focus restore & modal guard, deep/drawbar hidden, err_banner focus, hidden finishApiRetry', async () => {
  let holdCalib = null;
  let calibGets = 0;
  let stateGets = 0;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/calibration/reset')) {
      return new Promise((res) => { holdCalib = () => res({ ok: true, status: 200, json: async () => ({ success: true, status: { active: false, draft: { spin: { rms_residual_mm: 1 } }, message: 'Reset' } }) }); });
    }
    if (url.includes('api/calibration')) {
      calibGets++;
      return { ok: true, status: 200, json: async () => ({ active: false, draft: { spin: { rms_residual_mm: 1 } }, message: 'Ready' }) };
    }
    if (url.includes('api/state')) { stateGets++; return { ok: true, status: 200, json: async () => ({ mission: { state: 'idle' }, status: { engaged: false } }) }; }
    if (url.includes('api/floors')) return { ok: true, status: 200, json: async () => ({ active_floor: 'f1', floors: [] }) };
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, doc } = ctx;
  // 1. Normal single pointerdown/pointerup does NOT suppress click; resetPointerState clears suppressClickUntil
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; suppressClickUntil = 0; suppressClickOnce = false;', sandbox);
  sandbox.handlePointerDown({ pointerId: 1, pointerType: 'mouse', button: 0, clientX: 20, clientY: 20 });
  sandbox.handlePointerUp({ pointerId: 1, pointerType: 'mouse', button: 0, clientX: 20, clientY: 20 });
  assert.equal(vm.runInContext('suppressClickUntil', sandbox), 0);
  vm.runInContext('suppressClickUntil = Date.now() + 400;', sandbox);
  sandbox.resetPointerState();
  assert.equal(vm.runInContext('suppressClickUntil', sandbox), 0);
  // 2. syncCalibButtons keeps btn_calib_apply disabled when calibActionsInFlight > 0
  vm.runInContext('hasCalibDraft = true; activeCalibFlag = false; calibActionsInFlight = 1;', sandbox);
  sandbox.syncCalibButtons(false);
  assert.equal(getEl('btn_calib_apply').disabled, true);
  // 3. runCalibAction clears calibActionsInFlight and restores focus to #btn_calib_reset
  let resetFocused = false;
  getEl('btn_calib_reset').focus = () => { resetFocused = true; };
  getEl('calib_modal').open = true;
  vm.runInContext('calibActionsInFlight = 0; activeCalibFlag = false; st = { nav_state: "standby", status: { engaged: false }, mission: { state: "idle" } };', sandbox);
  doc.activeElement = getEl('btn_calib_reset');
  const rp = sandbox.runCalibAction('btn_calib_reset', 'api/calibration/reset', {});
  doc.activeElement = doc.body;
  holdCalib();
  await rp;
  assert.equal(getEl('btn_calib_reset').disabled, false);
  assert.equal(resetFocused, true);
  // 4. focusBtnOrFallback uses #btn_calib_close while #calib_modal is open and skips disabled buttons
  let closeFocused = false;
  getEl('btn_calib_close').focus = () => { closeFocused = true; };
  getEl('btn_calib_close').disabled = false;
  getEl('btn_calib_cancel').hidden = true;
  sandbox.focusBtnOrFallback(getEl('btn_calib_cancel'));
  assert.equal(closeFocused, true);
  closeFocused = false;
  sandbox.focusBtnOrFallback({ hidden: false, disabled: true, style: {} });
  assert.equal(closeFocused, true);
  // 5. isElHidden walks multiple ancestor levels without closest and detects class-hidden #drawbar
  assert.equal(sandbox.isElHidden({ hidden: false, style: {}, parentElement: { tagName: 'DIV', style: {}, parentElement: { tagName: 'DETAILS', open: false } } }), true);
  const drawbar = { id: 'drawbar', tagName: 'DIV', hidden: false, style: {}, classList: { contains: (c) => c === 'drawbar' } };
  assert.equal(sandbox.isElHidden({ hidden: false, style: {}, parentElement: drawbar }), true);
  // 6. renderErrorBanner moves focus off #btn_clear_err before hiding #err_banner
  let mSelFocused = false;
  getEl('calib_modal').open = false;
  getEl('m_select').focus = () => { mSelFocused = true; };
  getEl('err_banner').contains = (el) => el === getEl('btn_clear_err');
  doc.activeElement = getEl('btn_clear_err');
  sandbox.renderErrorBanner(null, { state: 'idle' });
  assert.equal(getEl('err_banner').style.display, 'none');
  assert.equal(mSelFocused, true);
  // 7. handleCalibActionRes ignores response after modal closes; close listener ignores event while reopened
  const cg0 = calibGets;
  getEl('calib_modal').open = false;
  await sandbox.handleCalibActionRes({ status: { active: false, draft: {}, message: 'late' } }, 'done', vm.runInContext('calibLoadSeq', sandbox));
  assert.equal(calibGets, cg0);
  getEl('calib_modal').open = true;
  const seqBefore = vm.runInContext('calibLoadSeq', sandbox);
  sandbox.onCalibModalClose();
  assert.equal(vm.runInContext('calibLoadSeq', sandbox), seqBefore);
  // 8. finishApiRetry does not schedule immediate poll when document.hidden is true
  doc.hidden = true;
  ctx.timers.length = 0;
  vm.runInContext('startupLoadError = "";', sandbox);
  sandbox.finishApiRetry(true);
  assert.equal(ctx.timers.length, 0);
  doc.hidden = false;
});

test('CalibModalEpoch survives poll, cancel clears on idle, pointerup id guard, click clears suppressUntil, hidden finishPollCycle, banner/toast focus, engage inMap, calibApply html disabled', async () => {
  let rejectCancel = null;
  let cancelGetResp = { active: false, draft: {}, message: 'Cancelled' };
  let stateCalls = 0;
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/calibration/cancel')) {
      return new Promise((res, rej) => { rejectCancel = (err) => (err ? rej(err) : res({ ok: true, status: 200, json: async () => ({ success: true, cancelling: true, active: true }) })); });
    }
    if (url.includes('api/calibration')) return { ok: true, status: 200, json: async () => cancelGetResp };
    if (url.includes('api/state')) { stateCalls++; return { ok: true, status: 200, json: async () => ({ mission: { state: 'idle' }, status: { engaged: false } }) }; }
    if (url.includes('api/floors')) return { ok: true, status: 200, json: async () => ({ active_floor: 'f1', floors: [] }) };
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, doc } = ctx;
  // 1. calibTimer/refreshCalib bumping calibLoadSeq mid-action does NOT discard cancelCalib error
  getEl('calib_modal').open = true;
  vm.runInContext('activeCalibFlag = true; calibActionsInFlight = 0; st = { nav_state: "standby", status: { engaged: false }, mission: { state: "idle" } };', sandbox);
  const cp1 = sandbox.cancelCalib();
  cancelGetResp = { active: true, draft: {}, progress: 2, total_steps: 4, message: 'Spinning' };
  await sandbox.refreshCalib();
  rejectCancel(Object.assign(new Error('Cancel failed 500'), { status: 500 }));
  await cp1;
  assert.match(getEl('calib_status').innerText, /Cancel failed 500/);
  // 2. cancelCalib preserves transient text only while active; switches to 'Cancelled' when idle
  cancelGetResp = { active: false, draft: {}, message: 'Cancelled' };
  const cp2 = sandbox.cancelCalib();
  rejectCancel(null);
  await cp2;
  assert.equal(getEl('calib_status').innerText, 'Cancelled');
  // 3. Unrelated pointerup does NOT abort active pan/drag
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; zoomFactor = 2.0;', sandbox);
  sandbox.handlePointerDown({ pointerId: 1, pointerType: 'mouse', button: 0, clientX: 20, clientY: 20 });
  assert.ok(vm.runInContext('panState', sandbox) !== null);
  sandbox.handlePointerUp({ pointerId: 99, pointerType: 'mouse', button: 2, clientX: 30, clientY: 30 });
  assert.ok(vm.runInContext('panState', sandbox) !== null);
  sandbox.handlePointerUp({ pointerId: 1, pointerType: 'mouse', button: 0, clientX: 30, clientY: 30 });
  assert.equal(vm.runInContext('panState', sandbox), null);
  // 4. click clears suppressClickUntil when consuming synthetic post-drag click
  vm.runInContext('suppressClickOnce = true; suppressClickUntil = Date.now() + 400; mode = "draw_ko"; polyPts = [];', sandbox);
  await getEl('cv')._emit('click', { clientX: 10, clientY: 10 });
  assert.equal(vm.runInContext('suppressClickUntil', sandbox), 0);
  // 5. finishPollCycle skips immediate re-poll when document.hidden is true
  await new Promise((r) => setTimeout(r, 15));
  const sc0 = stateCalls;
  doc.hidden = true;
  vm.runInContext('pollInFlight = true; pollPending = true;', sandbox);
  sandbox.finishPollCycle();
  assert.equal(stateCalls, sc0);
  assert.equal(vm.runInContext('pollPending', sandbox), false);
  doc.hidden = false;
  // 6. setApiBanner('') uses fallbackFocusEl (#btn_calib_close when modal open); hideToast shifts focus
  let closeFocused = false;
  getEl('btn_calib_close').focus = () => { closeFocused = true; };
  getEl('btn_calib_close').disabled = false;
  getEl('api_banner').contains = (el) => el === getEl('btn_api_retry');
  doc.activeElement = getEl('btn_api_retry');
  sandbox.setApiBanner('');
  assert.equal(closeFocused, true);
  let mFocused = false;
  getEl('calib_modal').open = false;
  getEl('m_select').focus = () => { mFocused = true; };
  getEl('toast_box').hidden = false;
  getEl('toast_box').contains = (el) => el === getEl('btn_toast_close');
  doc.activeElement = getEl('btn_toast_close');
  sandbox.hideToast();
  assert.equal(getEl('toast_box').hidden, true);
  assert.equal(mFocused, true);
  // 7. btn_engage disabled during mapping/remap even when disengaged; index.html disables btn_calib_apply
  vm.runInContext('st = { stack_mode: "mapping", status: { engaged: false }, mission: { state: "idle" } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_engage').disabled, true);
  const html = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(html, /id="btn_calib_apply"[^>]*disabled/);
});

test('PointerId move guard, clearDragPanState, calibTimer cleared on error, calibCancelPending persists while active, openCalib resets text, visibilitychange clears pollTimer', async () => {
  let rejectCancel = null;
  let calGet = { active: false, draft: {}, message: 'Spin complete' };
  const ctx = loadAppSandbox((url) => {
    if (url.includes('api/calibration/cancel')) {
      return new Promise((res, rej) => { rejectCancel = (err) => (err ? rej(err) : res({ ok: true, status: 200, json: async () => ({ success: true, cancelling: true, active: true }) })); });
    }
    if (url.includes('api/calibration')) return { ok: true, status: 200, json: async () => calGet };
    if (url.includes('api/state')) return { ok: true, status: 200, json: async () => ({ mission: { state: 'idle' }, status: { engaged: false } }) };
    if (url.includes('api/floors')) return { ok: true, status: 200, json: async () => ({ active_floor: 'f1', floors: [] }) };
    if (url.includes('api/meta')) return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url.includes('api/robots')) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Neato', model: 'neato_d3_d7' }], models: [], tuning_schema: [] }) };
    if (url.includes('api/zones')) return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, doc } = ctx;
  // 1. handlePointerMove ignores unrelated pointerId during drag/pan; reset/mode/undo clear pointer IDs
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; zoomFactor = 2.0; mode = "draw_ko"; polyPts = [[0,0]];', sandbox);
  vm.runInContext('panState = { x: 20, y: 20, sl: 10, st: 10, moved: false }; panPointerId = 1;', sandbox);
  sandbox.handlePointerMove({ pointerId: 99, clientX: 80, clientY: 80 });
  assert.equal(vm.runInContext('panState.moved', sandbox), false);
  vm.runInContext('panState = null; panPointerId = null; dragVertexIdx = 0; dragPointerId = 1;', sandbox);
  sandbox.handlePointerMove({ pointerId: 99, clientX: 80, clientY: 80 });
  assert.deepEqual(Array.from(vm.runInContext('polyPts[0]', sandbox)), [0, 0]);
  sandbox.beginPinch(10, 10, 50, 50);
  assert.equal(vm.runInContext('dragPointerId', sandbox), null);
  assert.equal(vm.runInContext('panPointerId', sandbox), null);
  vm.runInContext('dragVertexIdx = 0; dragPointerId = 7; panState = { x: 0, y: 0, sl: 0, st: 0, moved: false }; panPointerId = 7;', sandbox);
  sandbox.resetFloorUiState();
  assert.equal(vm.runInContext('dragPointerId', sandbox), null);
  assert.equal(vm.runInContext('panState', sandbox), null);
  // 2. Non-409 calibration action error clears calibTimer when idle, keeps polling when active
  getEl('calib_modal').open = true;
  vm.runInContext('activeCalibFlag = false; calibActionsInFlight = 0; calibTimer = 12345; st = { nav_state: "standby", status: { engaged: false }, mission: { state: "idle" } };', sandbox);
  const errIdleP = sandbox.cancelCalib();
  rejectCancel(Object.assign(new Error('Boom 500'), { status: 500 }));
  await errIdleP;
  assert.equal(vm.runInContext('calibTimer', sandbox), null);
  assert.match(getEl('calib_status').innerText, /Boom 500/);
  vm.runInContext('activeCalibFlag = true; calibActionsInFlight = 0; calibTimer = null;', sandbox);
  const errP = sandbox.cancelCalib();
  rejectCancel(Object.assign(new Error('Boom 500'), { status: 500 }));
  await errP;
  assert.notEqual(vm.runInContext('calibTimer', sandbox), null);
  assert.match(getEl('calib_status').innerText, /Boom 500/);
  // 3. cancelCalib keeps 'Cancelling calibration...' while active across polls, clears once idle
  calGet = { active: true, draft: {}, progress: 2, total_steps: 4, message: 'Spinning' };
  const cP = sandbox.cancelCalib();
  rejectCancel(null);
  await cP;
  assert.equal(getEl('calib_status').innerText, 'Cancelling calibration...');
  await sandbox.refreshCalib();
  assert.equal(getEl('calib_status').innerText, 'Cancelling calibration...');
  calGet = { active: false, draft: {}, message: 'Cancelled' };
  await sandbox.refreshCalib();
  assert.equal(getEl('calib_status').innerText, 'Cancelled');
  // 4. openCalib resets stale status text before async refresh completes
  getEl('calib_status').innerText = 'ERROR: old';
  sandbox.openCalib();
  assert.equal(getEl('calib_status').innerText, 'Loading calibration...');
  // 5. visibilitychange listener to hidden clears pollTimer & pollPending without manual fallback
  sandbox.bindControlInputs();
  vm.runInContext('pollTimer = 999; pollPending = true;', sandbox);
  doc.hidden = true;
  doc._emit('visibilitychange');
  assert.equal(vm.runInContext('pollTimer', sandbox), null);
  assert.equal(vm.runInContext('pollPending', sandbox), false);
  doc.hidden = false;
});

test('Active calib error polling, visibility pause, openCalib reset, idle cancel, and touch pinch guard', async () => {
  let cancelReply = { success: false, error: 'cancel busy' };
  let calGets = 0;
  let calGet = { active: true, draft: { right_wall: { wall_sensor_zero_mm: 42 } }, progress: 1, total_steps: 4, message: 'Measuring' };
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/calibration/cancel') return { ok: true, status: 200, json: async () => cancelReply };
    if (url === 'api/calibration') { calGets++; return { ok: true, status: 200, json: async () => calGet }; }
    return { ok: true, status: 200, json: async () => ({ status: {}, mission: {} }) };
  });
  const { sandbox, getEl, doc } = ctx;
  sandbox.bindControlInputs();
  getEl('calib_modal').open = true;
  // 1. {success: false} while active preserves polling
  vm.runInContext('activeCalibFlag = true; calibActionsInFlight = 0; calibTimer = null;', sandbox);
  await sandbox.cancelCalib();
  assert.notEqual(vm.runInContext('calibTimer', sandbox), null);
  assert.match(getEl('calib_status').innerText, /cancel busy/);
  // 2. visibilitychange pauses calibTimer when hidden and refreshes/reschedules when visible
  doc.hidden = true;
  doc._emit('visibilitychange');
  assert.equal(vm.runInContext('calibTimer', sandbox), null);
  const calGetsBeforeResume = calGets;
  doc.hidden = false;
  doc._emit('visibilitychange');
  await new Promise((r) => setImmediate(r));
  assert.ok(calGets > calGetsBeforeResume);
  assert.notEqual(vm.runInContext('calibTimer', sandbox), null);
  // 3. openCalib clears stale readings, summary, cpp, and uses neutral status color
  getEl('cal_rw').innerText = '123 mm';
  getEl('calib_user_summary').innerText = 'OLD SUMMARY';
  getEl('calib_cpp').innerText = 'OLD CPP';
  getEl('calib_status').style.color = 'var(--calib-ok)';
  getEl('btn_calib_apply').disabled = false;
  sandbox.openCalib();
  assert.equal(getEl('cal_rw').innerText, '--');
  assert.equal(getEl('calib_user_summary').innerText, '');
  assert.equal(getEl('calib_cpp').innerText, '');
  assert.equal(getEl('calib_status').style.color, 'var(--muted)');
  assert.equal(getEl('btn_calib_apply').disabled, true);
  // 4. Synchronous idle cancelCalib does not overwrite 'Idle' with 'Cancelling calibration...'
  cancelReply = { success: true, status: { active: false, draft: {}, message: 'Idle' } };
  calGet = { active: false, draft: {}, message: 'Idle' };
  const idleCancelP = sandbox.handleCalibActionRes(cancelReply, 'Cancelling calibration...', vm.runInContext('calibModalEpoch', sandbox), true);
  assert.equal(getEl('calib_status').innerText, 'Idle');
  await idleCancelP;
  assert.equal(getEl('calib_status').innerText, 'Idle');
  // 5. onTouchEnd clears activePointers so handlePointerMove cannot restart pinch with a lifted finger
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; activePointers.set(1, { x: 20, y: 100 }); activePointers.set(2, { x: 100, y: 100 }); touchPinching = true; pinchStartDist = 80;', sandbox);
  getEl('cv')._emit('touchend', { touches: [{ clientX: 20, clientY: 100 }] });
  sandbox.handlePointerMove({ pointerId: 1, clientX: 110, clientY: 100 });
  assert.equal(vm.runInContext('pinchStartDist', sandbox), 0);
  assert.equal(vm.runInContext('activePointers.size', sandbox), 0);
});

test('Transient refreshCalib retry, pinch click release, real cancel idle shape, openCalib loading disable, colorWithAlpha', async () => {
  let failCalib = false;
  let calReply = { active: true, draft: {}, progress: 1, total_steps: 4, message: 'Spinning' };
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/calibration') {
      if (failCalib) return { ok: false, status: 503, json: async () => ({ error: 'transient 503' }) };
      return { ok: true, status: 200, json: async () => calReply };
    }
    return { ok: true, status: 200, json: async () => ({ status: {}, mission: {} }) };
  });
  const { sandbox, getEl } = ctx;
  getEl('calib_modal').open = true;
  // 1. Transient 503 in refreshCalib keeps polling while active
  vm.runInContext('activeCalibFlag = true; calibTimer = null;', sandbox);
  failCalib = true;
  await sandbox.refreshCalib();
  assert.notEqual(vm.runInContext('calibTimer', sandbox), null);
  assert.match(getEl('calib_status').innerText, /503/);
  failCalib = false;
  // 2. Real KinematicsCalibrator.cancel() shape {success:true, cancelling:true, active:false} does not flash 'Cancelling...'
  calReply = { active: false, draft: {}, message: 'Spin solved' };
  const realCancelP = sandbox.handleCalibActionRes({ success: true, cancelling: true, active: false }, 'Cancelling calibration...', vm.runInContext('calibModalEpoch', sandbox), true);
  assert.notEqual(getEl('calib_status').innerText, 'Cancelling calibration...');
  await realCancelP;
  assert.equal(getEl('calib_status').innerText, 'Spin solved');
  // 3. openCalib disables step buttons while initial GET api/calibration is in flight, then re-enables them
  sandbox.openCalib();
  assert.equal(getEl('btn_cal_sp').disabled, true);
  assert.equal(getEl('btn_calib_reset').disabled, true);
  await new Promise((r) => setImmediate(r));
  await new Promise((r) => setImmediate(r));
  assert.equal(getEl('btn_cal_sp').disabled, false);
  assert.equal(getEl('btn_calib_reset').disabled, false);
  // 4. endPinch leaves suppressClickOnce false so expired pinch never swallows next tap
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; zones.cleaning_zones = [{ id: "k", name: "K", color: "red", polygon: [[0,0],[4,0],[4,4],[0,4]] }]; S = 3; mode = "select";', sandbox);
  getEl('cv').width = 300; getEl('cv').height = 300;
  getEl('cv').getBoundingClientRect = () => ({ left: 0, top: 0, width: 300, height: 300 });
  sandbox.beginPinch(10, 10, 50, 50);
  sandbox.movePinch(10, 10, 70, 70);
  sandbox.endPinch();
  assert.equal(vm.runInContext('suppressClickOnce', sandbox), false);
  vm.runInContext('suppressClickUntil = Date.now() - 10000;', sandbox);
  await getEl('cv')._emit('click', { clientX: 60, clientY: 240 });
  assert.equal(vm.runInContext('selectedRooms.size', sandbox), 1);
  // 5. colorWithAlpha guards non-6-digit hex colors
  assert.equal(sandbox.colorWithAlpha('red', '55', 'rgba(96,165,250,0.33)'), 'rgba(96,165,250,0.33)');
  assert.equal(sandbox.colorWithAlpha('#112233', '55', 'fallback'), '#11223355');
});

test('RenameToggleZone fresh state, cancel 503 recovery, and defensive render guards', async () => {
  const posts = [];
  let failCal = false;
  const ctx = loadAppSandbox(async (url, opts) => {
    if (opts?.method === 'POST') posts.push({ url, body: JSON.parse(opts.body) });
    if (url === 'api/calibration') {
      if (failCal) return { ok: false, status: 503, json: async () => ({ error: 'transient 503' }) };
      return { ok: true, status: 200, json: async () => ({ active: true, draft: {}, message: 'Cancelling...' }) };
    }
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [{ id: 'k1', name: 'Renamed', enabled: true, polygon: [[0,0],[1,0],[1,1]] }], brush_off_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ status: {}, mission: {} }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. renameToggleZone uses fresh enabled/polygon and skips deleted zone
  vm.runInContext('zones.keepout_zones = [{ id: "k1", name: "Old", enabled: false, polygon: [[1,1],[2,1],[2,2]] }];', sandbox);
  sandbox.uiPrompt = async () => {
    vm.runInContext('zones.keepout_zones = [{ id: "k1", name: "Old", enabled: true, polygon: [[0,0],[3,0],[3,3]] }];', sandbox);
    return 'NewName';
  };
  await sandbox.renameToggleZone('keepout', { id: 'k1', name: 'Old', enabled: false, polygon: [[1,1],[2,1],[2,2]] }, 'Keep-Out');
  assert.equal(posts.length, 1);
  assert.deepEqual(posts[0].body, { id: 'k1', name: 'NewName', update_only: true });
  assert.equal('enabled' in posts[0].body, false);
  assert.equal('polygon' in posts[0].body, false);
  sandbox.uiPrompt = async () => {
    vm.runInContext('zones.keepout_zones = [];', sandbox);
    return 'Ghost';
  };
  await sandbox.renameToggleZone('keepout', { id: 'k1', name: 'Old', enabled: true, polygon: [[0,0],[3,0],[3,3]] }, 'Keep-Out');
  assert.equal(posts.length, 1);
  // 2. Transient 503 during calibCancelPending recovers status cleanly when GET succeeds again
  getEl('calib_modal').open = true;
  vm.runInContext('calibCancelPending = true; activeCalibFlag = true;', sandbox);
  failCal = true;
  await sandbox.refreshCalib();
  assert.match(getEl('calib_status').innerText, /503/);
  failCal = false;
  await sandbox.refreshCalib();
  assert.equal(getEl('calib_status').innerText, 'Cancelling calibration...');
  // 3. Defensive guards on metaChanged, formatErrDetails, roomLabelXY, drawOneRoomZone
  vm.runInContext('meta = { width: 10, height: 10, resolution: 0.05, origin: [0, 0, 0] };', sandbox);
  assert.equal(sandbox.metaChanged({ width: 10, height: 10 }), false);
  assert.match(sandbox.formatErrDetails({ code: 'E1', message: 'bad', pose: ['nope', null] }), /pose=\[0\.00, 0\.00\]/);
  assert.deepEqual(Array.from(sandbox.roomLabelXY({})), [0, 0]);
  sandbox.drawOneRoomZone({ id: 'empty', name: 'Empty', polygon: [] }, '#112233');
});

test('CalibPollErrShown precedence, unified zone lock/epoch/update_only, strict meta & pinch residual', async () => {
  const posts = [];
  let calReply = { active: true, draft: {}, progress: 1, total_steps: 4, message: 'Spinning' };
  const ctx = loadAppSandbox(async (url, opts) => {
    if (opts?.method === 'POST') posts.push({ url, body: JSON.parse(opts.body) });
    if (url === 'api/calibration') return { ok: true, status: 200, json: async () => calReply };
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [{ id: 'k1', name: 'Renamed', enabled: true, polygon: [[0,0],[1,0],[1,1]] }], brush_off_zones: [], room_dividers: [] }) };
    return { ok: true, status: 200, json: async () => ({ status: {}, mission: {} }) };
  });
  const { sandbox, getEl } = ctx;
  getEl('calib_modal').open = true;
  // 1. Explicit preserveStatus keeps 409 error and okMsg even when calibPollErrShown is true; c.error wins over cancel recovery
  vm.runInContext('calibPollErrShown = true;', sandbox);
  sandbox.setCalibStatusText('ERROR: 409 conflict', true);
  sandbox.renderCalibData({ active: true, draft: {}, message: 'Server', progress: 1, total_steps: 4 }, { preserveStatus: true });
  assert.equal(vm.runInContext('calibPollErrShown', sandbox), false);
  assert.equal(getEl('calib_status').innerText, 'ERROR: 409 conflict');
  vm.runInContext('calibPollErrShown = true; calibCancelPending = true;', sandbox);
  sandbox.renderCalibData({ active: true, draft: {}, error: 'Sensor timeout', message: 'Failed' });
  assert.match(getEl('calib_status').innerText, /Sensor timeout/);
  vm.runInContext('calibPollErrShown = true;', sandbox);
  sandbox.closeCalib();
  assert.equal(vm.runInContext('calibPollErrShown', sandbox), false);
  // 2. Rename uses update_only:true, shares zone lock with toggle, aborts on floor switch, and sets foot on missing cur
  vm.runInContext('zones.keepout_zones = [{ id: "k1", name: "Old", enabled: true, polygon: [[0,0],[1,0],[1,1]] }];', sandbox);
  sandbox.uiPrompt = async () => 'Renamed';
  await sandbox.renameToggleZone('keepout', { id: 'k1', name: 'Old' }, 'Keep-Out');
  assert.equal(posts[0].body.update_only, true);
  posts.length = 0;
  vm.runInContext('zoneOpsInFlight.add("__default__:zone:keepout:k1");', sandbox);
  await sandbox.renameToggleZone('keepout', { id: 'k1', name: 'Old' }, 'Keep-Out');
  assert.equal(posts.length, 0);
  assert.match(getEl('foot').innerText, /already in progress/);
  vm.runInContext('zoneOpsInFlight.delete("__default__:zone:keepout:k1");', sandbox);
  sandbox.uiPrompt = async () => { vm.runInContext('pollEpoch++;', sandbox); return 'WrongFloor'; };
  await sandbox.renameToggleZone('keepout', { id: 'k1', name: 'Old' }, 'Keep-Out');
  assert.equal(posts.length, 0);
  assert.match(getEl('foot').innerText, /Floor changed/);
  vm.runInContext('zones.keepout_zones = [];', sandbox);
  sandbox.uiPrompt = async () => 'Missing';
  await sandbox.renameToggleZone('keepout', { id: 'k1', name: 'Old' }, 'Keep-Out');
  assert.match(getEl('foot').innerText, /no longer exists/);
  // 3. applyPolledMeta preserves valid meta against malformed payload; zone renderers ignore null/bad entries
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [1, 2, 0] };', sandbox);
  sandbox.applyPolledMeta({ width: 10, height: 10 });
  assert.equal(vm.runInContext('meta.width', sandbox), 100);
  assert.deepEqual(Array.from(sandbox.roomLabelXY({ label_xy: ['bad', null], polygon: [null, [2, 4]] })), [2, 4]);
  sandbox.drawOneRoomZone({ id: 'x', polygon: [null, [1, 2]] }, '#112233');
  sandbox.drawOneDivider(null);
  sandbox.drawToggleZoneItem(null, 'keepout');
  // 4. Delayed single-finger release after 2-finger pinch pushes suppressClickUntil forward
  vm.runInContext('touchPinching = true; suppressClickUntil = 0;', sandbox);
  await getEl('cv')._emit('touchend', { touches: [{ clientX: 10, clientY: 10 }] });
  assert.equal(vm.runInContext('pinchResidualTouch', sandbox), true);
  vm.runInContext('suppressClickUntil = 0;', sandbox);
  await getEl('cv')._emit('touchend', { touches: [] });
  assert.equal(vm.runInContext('pinchResidualTouch', sandbox), false);
  assert.ok(vm.runInContext('suppressClickUntil', sandbox) > Date.now());
});

test('LoadMeta strictness, malformed zones normalization, cancel bypass, resetPointerState, and render guards', async () => {
  let metaResp = { width: 10, height: 10, resolution: true, origin: [0, 0] };
  let cancelCalled = false;
  let zonesResp = { cleaning_zones: [null, { id: 'r1', name: 'R1', polygon: [[0, 0], [2, 0], [2, 2]] }], keepout_zones: [], brush_off_zones: [], room_dividers: [null] };
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/meta') return { ok: true, status: 200, json: async () => metaResp };
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => zonesResp };
    if (url === 'api/calibration/cancel') { cancelCalled = true; return { ok: true, status: 200, json: async () => ({ success: true, active: false, status: { active: false, error: 'Abort err' } }) }; }
    if (url === 'api/calibration') return { ok: true, status: 200, json: async () => ({ active: false, draft: {}, error: 'Abort err' }) };
    return { ok: true, status: 200, json: async () => ({ status: {}, mission: {} }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. loadMeta rejects boolean resolution via isValidMeta
  await assert.rejects(() => sandbox.loadMeta(), /Invalid map metadata/);
  // 2. refreshZones normalizes null zone entries safely
  await sandbox.refreshZones();
  assert.equal(vm.runInContext('zones.cleaning_zones.length', sandbox), 1);
  assert.equal(vm.runInContext('zones.keepout_zones.length', sandbox), 0);
  assert.equal(vm.runInContext('zones.brush_off_zones.length', sandbox), 0);
  assert.equal(vm.runInContext('zones.room_dividers.length', sandbox), 0);
  const norm = sandbox.normalizeZonesPayload({ cleaning_zones: [null, { id: 'r1' }], keepout_zones: null, brush_off_zones: 'bad' });
  assert.equal(norm.cleaning_zones.length, 1);
  assert.equal(norm.keepout_zones.length, 0);
  assert.equal(norm.brush_off_zones.length, 0);
  assert.equal(sandbox.findPolyZoneAt([null, { id: 'k', polygon: [[0, 0], [1, 0], [1, 1]] }], 0.2, 0.2).id, 'k');
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] };', sandbox);
  assert.equal(sandbox.findDividerAtWorld(0, 0), null);
  vm.runInContext('highlightedItem = { kind: "keepout", id: "missing" };', sandbox);
  sandbox.pruneHighlight();
  assert.equal(vm.runInContext('highlightedItem', sandbox), null);
  // 3. cancelCalib bypasses calibActionsInFlight and does not overwrite res.status.error
  getEl('calib_modal').open = true;
  vm.runInContext('calibActionsInFlight = 1; activeCalibFlag = true;', sandbox);
  await sandbox.cancelCalib();
  assert.equal(cancelCalled, true);
  assert.match(getEl('calib_status').innerText, /Abort err/);
  // 4. resetPointerState clears pinchResidualTouch
  vm.runInContext('pinchResidualTouch = true;', sandbox);
  sandbox.resetPointerState();
  assert.equal(vm.runInContext('pinchResidualTouch', sandbox), false);
  // 5. withZoneOp gives feedback (foot + toast) when locked
  vm.runInContext('activeFloorId = "f1"; zoneOpsInFlight.add("f1:zone:keepout:k9");', sandbox);
  await sandbox.withZoneOp('zone:keepout:k9', async () => {});
  assert.match(getEl('foot').innerText, /already in progress/);
  assert.match(getEl('toast_txt').innerText, /already in progress/);
  // 6. eventWorldXY returns null on 0x0 rect; non-zone renderers handle malformed inputs
  getEl('cv').getBoundingClientRect = () => ({ left: 0, top: 0, width: 0, height: 0 });
  assert.equal(sandbox.eventWorldXY({ clientX: 5, clientY: 5 }), null);
  vm.runInContext('st.scan = [null, [1, 2]];', sandbox);
  sandbox.drawOnePreviewSeg([null, [1, 2]], {}, false);
  sandbox.drawStrokePath([null, [1, 2]], [], 1, '#fff');
  sandbox.drawActualSeg(null, [1, 2]);
  sandbox.drawLiveScan({});
});

test('Calib concurrency refcount, cancel err preservation, eventWorldXY null guards, strict zones/meta, floor switch, and render guards', async () => {
  let resolveStep, resolveCancel, zonesRefreshCalls = 0, navCalls = 0;
  let badZonesMode = 'none';
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/calibration/step') return new Promise((r) => { resolveStep = r; });
    if (url === 'api/calibration/cancel') return new Promise((r) => { resolveCancel = r; });
    if (url === 'api/calibration') return { ok: true, status: 200, json: async () => ({ active: false, draft: {}, message: 'Ready' }) };
    if (url === 'api/navigate') { navCalls++; return { ok: true, status: 200, json: async () => ({ success: true }) }; }
    if (url === 'api/zones/dividers' || url === 'api/zones/keepout' || url === 'api/zones/keepout/k1/toggle') {
      vm.runInContext('pollEpoch++;', sandbox);
      return { ok: true, status: 200, json: async () => ({ success: true }) };
    }
    if (url === 'api/mapping/save') {
      return Promise.resolve({ ok: true, json: async () => ({ success: true, message: 'Saved', dock_calibration: { dock_wall_target_m: 0.4, dock_rear_angle_deg: 180 } }) });
    }
    if (url === 'api/zones') {
      zonesRefreshCalls++;
      if (badZonesMode === 'bad_json') return { ok: true, status: 200, json: async () => { throw new SyntaxError('HTML'); } };
      if (badZonesMode === 'empty') return { ok: true, status: 200, json: async () => ({}) };
      if (badZonesMode === 'bad_field') return { ok: true, status: 200, json: async () => ({ cleaning_zones: 'bad' }) };
      return { ok: true, status: 200, json: async () => ({ cleaning_zones: [{ id: 'r1', name: 'R1', polygon: [[0, 0], [2, 0], [2, 2]] }], keepout_zones: [], brush_off_zones: [], room_dividers: [] }) };
    }
    return { ok: true, status: 200, json: async () => ({ status: {}, mission: {} }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. Concurrent runCalibStep + cancelCalib keeps ref-count active & ignores stale step reply
  getEl('calib_modal').open = true;
  const pStep = sandbox.runCalibStep('spin');
  const pCancel = sandbox.cancelCalib();
  assert.equal(vm.runInContext('calibActionsInFlight', sandbox), 2);
  resolveCancel({ ok: true, status: 200, json: async () => ({ success: true, active: false, status: { active: false, error: 'Abort err' } }) });
  await pCancel;
  assert.equal(vm.runInContext('calibActionsInFlight', sandbox), 1);
  assert.match(getEl('calib_status').innerText, /Abort err/);
  resolveStep({ ok: true, status: 200, json: async () => ({ success: true, started: true }) });
  await pStep;
  assert.equal(vm.runInContext('calibActionsInFlight', sandbox), 0);
  assert.equal(vm.runInContext('activeCalibFlag', sandbox), false);
  // 2. formatCalibStatus omits undefined steps
  assert.deepEqual(Array.from(sandbox.formatCalibStatus({ active: true })), ['Running...', 'var(--calib-warn)']);
  // 3. eventWorldXY null guards prevent phantom navigate on 0x0 rect or missing coords
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0] }; mode = "nav";', sandbox);
  getEl('cv').getBoundingClientRect = () => ({ left: 0, top: 0, width: 0, height: 0 });
  assert.equal(sandbox.eventWorldXY({}), null);
  await getEl('cv')._emit('click', { clientX: 10, clientY: 10 });
  assert.equal(navCalls, 0);
  // 4. refreshZones rejects bad JSON / {} / non-array field and preserves last-good state
  await sandbox.refreshZones();
  vm.runInContext('selectedRooms.add("r1");', sandbox);
  for (const m of ['bad_json', 'empty', 'bad_field']) {
    badZonesMode = m;
    await assert.rejects(() => sandbox.refreshZones());
    assert.equal(vm.runInContext('zones.cleaning_zones.length', sandbox), 1);
    assert.equal(vm.runInContext('selectedRooms.size', sandbox), 1);
  }
  badZonesMode = 'none';
  // 5. Floor switch mid-saveDrawnDivider, saveDrawnZone, toggleKeepout skips clearPlanOverlays & refreshZonesSafe
  const beforeCalls = zonesRefreshCalls;
  vm.runInContext('preview = { segments: [[[0,0],[1,1],"edge"]] }; polyPts = [[0,0],[1,0],[1,1]]; mode = "draw_divider";', sandbox);
  await sandbox.saveDrawnDivider(0, false);
  assert.ok(vm.runInContext('preview !== null', sandbox));
  vm.runInContext('mode = "draw_ko";', sandbox);
  await sandbox.saveDrawnZone(0, false);
  assert.ok(vm.runInContext('preview !== null', sandbox));
  await sandbox.toggleKeepout('k1');
  assert.ok(vm.runInContext('preview !== null', sandbox));
  assert.equal(zonesRefreshCalls, beforeCalls);
  // 6. Render, meta, zone ID, nearestRoomToPoint, floor-scoped lock & drawRobotHull guards
  vm.runInContext('preview = { segments: "bad" };', sandbox);
  sandbox.drawPreviewSegments({}, false);
  sandbox.drawOnePreviewSeg([[0, 0], [1, 1], 123], {}, false);
  assert.equal(sandbox.cleanZoneItems([null, [], { id: '' }, { id: 'ok' }]).length, 1);
  vm.runInContext('zones.cleaning_zones = [{ name: "NoId", polygon: [[0,0],[1,0],[1,1]] }, { id: "r2", name: "R2", polygon: [[0,0],[1,0],[1,1]] }];', sandbox);
  sandbox.toggleAllRooms(true);
  assert.deepEqual(Array.from(vm.runInContext('Array.from(selectedRooms)', sandbox)), ['r2']);
  vm.runInContext('zones.room_dividers = [{ points: [[1,0],[1,2]] }, { id: "d_ok", points: [[1.05,0],[1.05,2]] }];', sandbox);
  assert.equal(sandbox.findDividerAtWorld(1.0, 1.0, 20), 'd_ok');
  assert.equal(sandbox.isValidMeta({ width: '100', height: 100, resolution: 0.05, origin: [0, 0] }), false);
  assert.equal(sandbox.isValidMeta({ width: 10.5, height: 100, resolution: 0.05, origin: [0, 0] }), false);
  assert.equal(sandbox.isValidMeta({ width: 2e6, height: 100, resolution: 0.05, origin: [0, 0] }), false);
  vm.runInContext('zones.cleaning_zones = [{ id: "ghost", polygon: [] }, { id: "real", polygon: [[2,2],[3,2],[3,3]] }];', sandbox);
  assert.equal(sandbox.nearestRoomToPoint([0.1, 0.1]).id, 'real');
  vm.runInContext('activeFloorId = "f2"; zoneOpsInFlight.add("f1:zone:keepout:k2");', sandbox);
  let f2Ran = false;
  await sandbox.withZoneOp('zone:keepout:k2', async () => { f2Ran = true; });
  assert.equal(f2Ran, true);
  vm.runInContext('zones.cleaning_zones = [null, { id: "r3", name: "R3", polygon: [[0,0],[1,0],[1,1]] }];', sandbox);
  sandbox.renderLists();
  vm.runInContext('animPose = null;', sandbox);
  sandbox.drawRobotHull({ amcl: [NaN, 0, 0], odom: [0.5, 0.5, 0] });
});

test('Stale active calib refresh, focus restore, strict isFinitePose/floors, cleanZoneItems parity, __default__ lock, and calib hints', async () => {
  let resolveStep, resolveCancel, calibGets = 0, floorsResp = {};
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/calibration/step') return new Promise((r) => { resolveStep = r; });
    if (url === 'api/calibration/cancel') return new Promise((r) => { resolveCancel = r; });
    if (url === 'api/calibration') { calibGets++; return { ok: true, status: 200, json: async () => ({ active: false, draft: {}, message: 'Ready' }) }; }
    if (url === 'api/floors') return { ok: true, status: 200, json: async () => floorsResp };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl, doc } = ctx;
  // 1. Stale started:true reply triggers confirmation refreshCalib()
  getEl('calib_modal').open = true;
  const pStep = sandbox.runCalibStep('spin');
  const pCancel = sandbox.cancelCalib();
  resolveCancel({ ok: true, status: 200, json: async () => ({ success: true, active: false, status: { active: false, message: 'Ready' } }) });
  await pCancel;
  const getsBefore = calibGets;
  resolveStep({ ok: true, status: 200, json: async () => ({ success: true, started: true }) });
  await pStep;
  await new Promise((r) => setTimeout(r, 0));
  assert.ok(calibGets > getsBefore);
  // 2. Real focus() updating doc.activeElement keeps focus on #btn_calib_reset (not #btn_calib_close)
  const rst = getEl('btn_calib_reset'), cls = getEl('btn_calib_close');
  rst.focus = function () { doc.activeElement = this; };
  cls.focus = function () { doc.activeElement = this; };
  doc.activeElement = rst;
  vm.runInContext('activeCalibFlag = false; calibActionsInFlight = 0; st = { nav_state: "standby", status: { engaged: false }, mission: { state: "idle" } };', sandbox);
  await sandbox.runCalibAction('btn_calib_reset', 'api/calibration/reset', {});
  assert.equal(doc.activeElement, rst);
  // 3. Reopen hint when request still in flight & formatCalibProgress rejects (0/0)/negatives
  vm.runInContext('calibActionsInFlight = 1;', sandbox);
  sandbox.openCalib();
  assert.deepEqual(Array.from(sandbox.formatCalibStatus({ active: false, message: 'Ready' })), ['Waiting for previous request...', 'var(--calib-warn)']);
  vm.runInContext('calibActionsInFlight = 0; calibReopenedWhileInFlight = false;', sandbox);
  assert.equal(sandbox.formatCalibProgress({ progress: 0, total_steps: 0 }), '');
  assert.equal(sandbox.formatCalibProgress({ progress: -1, total_steps: 4 }), '');
  assert.equal(sandbox.formatCalibProgress({ progress: 2, total_steps: 4 }), ' (2/4)');
  // 4. loadFloors rejects invalid 200 {} and preserves knownFloors
  vm.runInContext('knownFloors = [{ id: "main", name: "Main" }]; activeFloorId = "main"; floorsLoaded = true;', sandbox);
  floorsResp = {};
  assert.equal(await sandbox.loadFloors({ quiet: true }), false);
  assert.equal(vm.runInContext('knownFloors.length', sandbox), 1);
  // 5. cleanZoneItems parity across syncSelectAllBox, missionActionFlags, renderOnboarding, drawZoneOverlays
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0] }; zones.cleaning_zones = [{ name: "NoId", polygon: [[0,0],[1,0],[1,1]] }]; selectedRooms.clear();', sandbox);
  sandbox.syncSelectAllBox();
  assert.equal(getEl('rooms_select_all').checked, false);
  assert.equal(getEl('rooms_select_all').indeterminate, false);
  assert.equal(sandbox.missionActionFlags('idle').zoneCount, 0);
  sandbox.renderOnboarding();
  assert.equal(getEl('onboarding_card').hidden, false);
  sandbox.drawZoneOverlays();
  // 6. Strict isFinitePose rejects [null, null, 0] and drawRobotHull falls back to odom
  assert.equal(sandbox.isFinitePose([null, null, 0]), false);
  assert.equal(sandbox.isFinitePose([1.5, 2.0, null]), true);
  let lastMoveX = null;
  const origGetCtx = getEl('cv').getContext;
  vm.runInContext('animPose = null;', sandbox);
  const origMoveTo = vm.runInContext('ctx.moveTo', sandbox);
  vm.runInContext('ctx.moveTo = (x, y) => { globalThis.__mx = x; };', sandbox);
  sandbox.drawRobotHull({ amcl: [null, null, 0], odom: [1.5, 2.0, 0] });
  lastMoveX = vm.runInContext('globalThis.__mx', sandbox);
  vm.runInContext('ctx.moveTo = () => {};', sandbox);
  assert.ok(lastMoveX > 10);
  void origGetCtx; void origMoveTo;
  // 7. Stable __default__ lock scope across pollEpoch increments when activeFloorId is empty
  vm.runInContext('activeFloorId = ""; pollEpoch = 1; zoneOpsInFlight.add("__default__:zone:keepout:k7"); pollEpoch = 2;', sandbox);
  let dupRan = false;
  await sandbox.withZoneOp('zone:keepout:k7', async () => { dupRan = true; });
  assert.equal(dupRan, false);
});

test('Reopened calib refresh, strict floors validation, isZoneEnabled parity, stale err preserve, scanAge, progress, highlight, drawRobotHull', async () => {
  let resolveStep, calibGets = 0, floorsResp = { floors: [null], active_floor: 'main' };
  const posts = [];
  const ctx = loadAppSandbox(async (url, opts) => {
    if (opts?.method === 'POST' && opts.body) posts.push({ url, body: JSON.parse(opts.body) });
    if (url === 'api/calibration/step') return new Promise((r) => { resolveStep = r; });
    if (url === 'api/calibration') { calibGets++; return { ok: true, status: 200, json: async () => ({ active: false, draft: {}, message: 'Ready' }) }; }
    if (url === 'api/floors') return { ok: true, status: 200, json: async () => floorsResp };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. Reopened calib modal refreshes when hanging prior step finally resolves
  getEl('calib_modal').open = true;
  const pStep = sandbox.runCalibStep('spin');
  sandbox.closeCalib();
  sandbox.openCalib();
  assert.equal(vm.runInContext('calibPreReopenInFlight > 0', sandbox), true);
  const getsBefore = calibGets;
  resolveStep({ ok: true, status: 200, json: async () => ({ success: true, started: true }) });
  await pStep;
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(vm.runInContext('calibPreReopenInFlight > 0', sandbox), false);
  assert.ok(calibGets > getsBefore);
  // 2. loadFloors rejects [null] / missing-id entries without corrupting knownFloors or crashing syncButtonStates
  vm.runInContext('knownFloors = [{ id: "main", name: "Main" }]; activeFloorId = "main"; floorsLoaded = true;', sandbox);
  assert.equal(await sandbox.loadFloors({ quiet: true }), false);
  assert.equal(vm.runInContext('knownFloors[0].id', sandbox), 'main');
  sandbox.syncButtonStates();
  floorsResp = { floors: [{ name: 'NoId' }], active_floor: 'main' };
  assert.equal(await sandbox.loadFloors({ quiet: true }), false);
  assert.equal(vm.runInContext('knownFloors[0].id', sandbox), 'main');
  // 3. isZoneEnabled parity across row, poly, and rename for "false", 0, null, [], {}
  for (const falsy of ['false', '0', 'off', '0.0', '-0', 0, null, [], {}]) {
    assert.equal(sandbox.isZoneEnabled({ enabled: falsy }), false);
  }
  assert.equal(sandbox.isZoneEnabled({ enabled: 'yes' }), true);
  assert.equal(sandbox.isZoneEnabled({}), true);
  const row = sandbox.makeToggleZoneRow({ id: 'k1', name: 'Rug', enabled: 'false', polygon: [[0,0],[1,0],[1,1]] }, 'Keep-Out', 'keepout', () => {}, () => {});
  assert.equal(row.children[2].textContent, 'OFF');
  vm.runInContext('zones.keepout_zones = [{ id: "k1", name: "Rug", enabled: "false", polygon: [[0,0],[1,0],[1,1]] }];', sandbox);
  await sandbox.submitToggleZoneRename('keepout', 'k1', 'Rug2');
  const koPost = posts.find(p => p.url === 'api/zones/keepout');
  assert.deepEqual(koPost.body, { id: 'k1', name: 'Rug2', update_only: true });
  assert.equal('enabled' in koPost.body, false);
  assert.equal('polygon' in koPost.body, false);
  // 4. maybeRefreshStaleActiveCalib preserves calibPreserveErr
  getEl('calib_modal').open = true;
  vm.runInContext('calibPreserveErr = true; calibActionSeq = 2; calibModalEpoch = 1;', sandbox);
  sandbox.setCalibStatusText('ERROR: Cancel refused', true);
  sandbox.maybeRefreshStaleActiveCalib({ started: true }, 1);
  await new Promise((r) => setTimeout(r, 0));
  assert.match(getEl('calib_status').innerText, /Cancel refused/);
  // 5. drawLiveScan ignores NaN scan_age_s
  let rects = 0;
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0] }; st.scan = [[1, 1]]; ctx.fillRect = () => { globalThis.__r = (globalThis.__r || 0) + 1; };', sandbox);
  sandbox.drawLiveScan({ scan_age_s: 'bad' });
  rects = vm.runInContext('globalThis.__r || 0', sandbox);
  assert.equal(rects, 0);
  // 6. formatCalibProgress rejects progress>total_steps and non-integers
  assert.equal(sandbox.formatCalibProgress({ progress: 5, total_steps: 4 }), '');
  assert.equal(sandbox.formatCalibProgress({ progress: 1.5, total_steps: 4 }), '');
  assert.equal(sandbox.formatCalibProgress({ progress: 3, total_steps: 4 }), ' (3/4)');
  // 7. highlightCollection filters whitespace IDs so pruneHighlight drops them
  vm.runInContext('zones.keepout_zones = [{ id: "   " }]; highlightedItem = { kind: "keepout", id: "   " };', sandbox);
  sandbox.pruneHighlight();
  assert.equal(vm.runInContext('highlightedItem', sandbox), null);
  // 8. drawRobotHull uses pickDisplayPose(s) (non-origin odom beats [0,0,0] amcl)
  vm.runInContext('animPose = null; ctx.moveTo = (x) => { globalThis.__rx = x; };', sandbox);
  sandbox.drawRobotHull({ amcl: [0, 0, 0], odom: [1.5, 2.0, 0] });
  assert.ok(vm.runInContext('globalThis.__rx', sandbox) > 10);
});

test('IsStrEnabled Python parity, reopened cancel 409 preserve, active_floor validation, strict scan_age_s, and round hull radius', async () => {
  let resolveStep, rejectCancel, floorsResp = { floors: [{ id: 'main', name: 'Main' }], active_floor: {} };
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/calibration/step') return new Promise((r) => { resolveStep = r; });
    if (url === 'api/calibration/cancel') return new Promise((_r, j) => { rejectCancel = j; });
    if (url === 'api/calibration') return { ok: true, status: 200, json: async () => ({ active: false, draft: {}, message: 'Ready' }) };
    if (url === 'api/floors') return { ok: true, status: 200, json: async () => floorsResp };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. Exact Python parity for special/radix/numeric strings
  for (const v of ['nan', 'NaN', '-nan', 'inf', '-inf', 'Infinity', '-Infinity', '+Infinity', '0_0', '0x0', '0b0', '0o0', '-0x0']) {
    assert.equal(sandbox.isZoneEnabled({ enabled: v }), false, `expected false for ${v}`);
  }
  for (const v of ['0x1', '0b1', '0o7', '0xnothex', 'yes']) {
    assert.equal(sandbox.isZoneEnabled({ enabled: v }), true, `expected true for ${v}`);
  }
  // 2. Reopened modal + cancelCalib 409 preserves error (not clobbered by stale finally)
  getEl('calib_modal').open = true;
  const pStep = sandbox.runCalibStep('spin');
  sandbox.closeCalib();
  sandbox.openCalib();
  const pCancel = sandbox.cancelCalib();
  resolveStep({ ok: true, status: 200, json: async () => ({ success: true, started: true }) });
  await pStep;
  rejectCancel(Object.assign(new Error('Cancel refused'), { status: 409 }));
  await pCancel;
  await new Promise((r) => setTimeout(r, 0));
  assert.match(getEl('calib_status').innerText, /Cancel refused/);
  // 3. Malformed / unmatched active_floor rejected and Delete stays disabled
  vm.runInContext('knownFloors = [{ id: "main", name: "Main" }]; activeFloorId = "main"; floorsLoaded = true;', sandbox);
  assert.equal(await sandbox.loadFloors({ quiet: true }), false);
  floorsResp = { floors: [{ id: 'main', name: 'Main' }], active_floor: 'ghost' };
  assert.equal(await sandbox.loadFloors({ quiet: true }), false);
  vm.runInContext('knownFloors = [{ id: "main", name: "Main" }, { id: "up", name: "Up" }]; activeFloorId = "ghost";', sandbox);
  sandbox.syncFloorDeleteButton();
  assert.equal(getEl('btn_floor_del').disabled, true);
  // 4. drawLiveScan rejects '', false, [], -1 scan_age_s
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0], chassis_shape: "round", chassis_radius_m: "bad" }; st.scan = [[1, 1]]; globalThis.__rc = 0; ctx.fillRect = () => { globalThis.__rc++; };', sandbox);
  for (const badAge of ['', false, [], -1]) {
    sandbox.drawLiveScan({ scan_age_s: badAge });
  }
  assert.equal(vm.runInContext('globalThis.__rc', sandbox), 0);
  // 5. traceRobotOutline guards non-finite and negative chassis_radius_m
  vm.runInContext('globalThis.__arcR = []; ctx.arc = (_x, _y, r) => { globalThis.__arcR.push(r); };', sandbox);
  sandbox.traceRobotOutline([0, 0, 0], (p) => [p[0] * 100, p[1] * 100], true);
  vm.runInContext('meta.chassis_radius_m = -0.5;', sandbox);
  sandbox.traceRobotOutline([0, 0, 0], (p) => [p[0] * 100, p[1] * 100], true);
  const radii = Array.from(vm.runInContext('globalThis.__arcR', sandbox));
  assert.ok(radii.length === 2 && radii.every((r) => Number.isFinite(r) && r > 10));
});

test('Pre-reopen calib settle order, underscore numeric parity, floor null/trim/delete guards, round radius, battery & dock guards', async () => {
  let resolveStep, resolveCancel;
  let floorsResp = { floors: [{ id: 'main', name: 'Main' }, { id: 'up', name: 'Up' }], active_floor: null, active_floor_id: 'up' };
  const calls = [];
  const ctx = loadAppSandbox(async (url, opts) => {
    calls.push({ url, method: opts?.method || 'GET' });
    if (url === 'api/calibration/step') return new Promise((r) => { resolveStep = r; });
    if (url === 'api/calibration/cancel') return new Promise((r) => { resolveCancel = r; });
    if (url === 'api/calibration') return { ok: true, status: 200, json: async () => ({ active: false, draft: {}, message: 'Cancelled' }) };
    if (url === 'api/floors') return { ok: true, status: 200, json: async () => floorsResp };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. Pre-reopen step settles BEFORE post-reopen cancelCalib() -> must show Cancelled, not Waiting...
  getEl('calib_modal').open = true;
  const pStep = sandbox.runCalibStep('spin');
  sandbox.closeCalib();
  sandbox.openCalib();
  const pCancel = sandbox.cancelCalib();
  resolveStep({ ok: true, status: 200, json: async () => ({ success: true, started: true }) });
  await pStep;
  resolveCancel({ ok: true, status: 200, json: async () => ({ success: true, cancelling: true, active: false }) });
  await pCancel;
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(getEl('calib_status').innerText, 'Cancelled');
  // 2. Strict PEP 515 & ASCII whitespace parity with Python zone_is_enabled
  for (const s of ['0_', '_0', '_', '__', '._', '0.__0', '0._0', '0_.0', '0_e0', '0e_0', '1e_', '0_e0_', '0x0_', '0x_0', '0x0__0', '\u0660', '\uff10', '\x1c0']) {
    assert.equal(sandbox.isZoneEnabled({ enabled: s }), true, `expected true for ${JSON.stringify(s)}`);
  }
  for (const s of ['0_0', '0x0_0', '0b0_0', '0o0_0', '0.0_0', '0e0_0', 'nan', '-inf']) {
    assert.equal(sandbox.isZoneEnabled({ enabled: s }), false, `expected false for ${JSON.stringify(s)}`);
  }
  // 3. resolveRawActiveFloor falls back on null/'', isValidFloorItem rejects padded IDs
  assert.equal(await sandbox.loadFloors({ quiet: true }), true);
  assert.equal(vm.runInContext('activeFloorId', sandbox), 'up');
  floorsResp = { floors: [{ id: ' main ', name: 'Main' }], active_floor: ' main ' };
  assert.equal(await sandbox.loadFloors({ quiet: true }), false);
  // 4. deleteFloor guards missing activeFloorId
  vm.runInContext('knownFloors = [{ id: "main", name: "Main" }, { id: "up", name: "Up" }]; activeFloorId = "";', sandbox);
  const preDel = calls.filter((c) => c.method === 'DELETE').length;
  await sandbox.deleteFloor();
  assert.equal(calls.filter((c) => c.method === 'DELETE').length, preDel);
  // 5. traceRobotOutline rejects boolean/array chassis_radius_m
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0], chassis_shape: "round", chassis_radius_m: true }; globalThis.__arcR2 = []; ctx.arc = (_x, _y, r) => { globalThis.__arcR2.push(r); };', sandbox);
  const bpt = (p) => { const [ox, oy] = sandbox.worldToCanvas(0, 0); return [ox + p[0] * 100, oy + p[1] * 100]; };
  sandbox.traceRobotOutline([0, 0, 0], bpt, true);
  vm.runInContext('meta.chassis_radius_m = [0.5];', sandbox);
  sandbox.traceRobotOutline([0, 0, 0], bpt, true);
  const radii2 = Array.from(vm.runInContext('globalThis.__arcR2', sandbox));
  assert.ok(Math.abs(radii2[0] - 16.8) < 0.01 && Math.abs(radii2[1] - 16.8) < 0.01);
  // 6. formatBatteryBadge and dockWorldOrigin reject non-numeric values
  vm.runInContext('st.last_known_fuel_pct = "bad"; st.standby_fuel_live = false;', sandbox);
  assert.equal(sandbox.formatBatteryBadge({ fuel_valid: false }), 'Battery: --');
  assert.equal(sandbox.formatBatteryBadge({ fuel_valid: true, fuel_pct: 'bad' }), 'Battery: --');
  assert.equal(sandbox.dockWorldOrigin({ x: '', y: false }), null);
});

test('Floor reset clears zones, calib_active locks, multi-sign radix, whitespace active_floor, battery/raw/dock/calib summary guards', async () => {
  const calls = [];
  const ctx = loadAppSandbox(async (url, opts) => {
    calls.push({ url, method: opts?.method || 'GET' });
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. resetFloorUiState clears zones and zonesLoaded immediately
  vm.runInContext('zones = { cleaning_zones: [{ id: "r1", name: "R1" }], keepout_zones: [{ id: "rug", name: "Rug" }], brush_off_zones: [], room_dividers: [] }; zonesLoaded = true; floorReloadDirty = true;', sandbox);
  sandbox.resetFloorUiState();
  assert.equal(vm.runInContext('zones.keepout_zones.length', sandbox), 0);
  assert.equal(vm.runInContext('zonesLoaded', sandbox), false);
  await sandbox.withZoneOp('ko:rug', async () => { calls.push({ url: 'mutated' }); });
  assert.equal(calls.filter((c) => c.url === 'mutated').length, 0);
  // 2. calib_active header badge and control locks
  vm.runInContext('floorReloadDirty = false; st = { calib_active: true, stack_mode: "standby", status: { engaged: false }, mission: { state: "idle" } };', sandbox);
  assert.deepEqual(Array.from(sandbox.formatHeaderStatus({ engaged: false }, null)), ['Calibrating', 'warn']);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_engage').disabled, true);
  assert.equal(getEl('btn_clean_all').disabled, true);
  assert.equal(getEl('btn_map_home').disabled, true);
  // 3. Multi-sign radix strings return true (matching Python)
  for (const s of ['++0x0', '--0x0', '+-0b0', '-+0o0', '++0x0_0']) {
    assert.equal(sandbox.isZoneEnabled({ enabled: s }), true, `expected true for ${s}`);
  }
  // 4. resolveRawActiveFloor falls back on whitespace-only active_floor
  assert.equal(sandbox.resolveRawActiveFloor({ active_floor: '   ', active_floor_id: 'up' }), 'up');
  // 5. formatBatteryBadge keeps Last prefix when engaged with invalid fuel; resolveRawFuelPct rejects ''/false/[]
  vm.runInContext('st.standby_fuel_live = true; st.last_known_fuel_pct = 85; st.last_known_raw_fuel_pct = false;', sandbox);
  assert.equal(sandbox.formatBatteryBadge({ engaged: true, fuel_valid: false }), 'Battery: Last 85%');
  assert.equal(sandbox.resolveRawFuelPct({ fuel_valid: true, raw_fuel_pct: '' }), null);
  assert.equal(sandbox.resolveRawFuelPct({ fuel_valid: false, engaged: false }), null);
  // 6. drawDockMarker and formatCalibUserSummary guard non-numeric values
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0] }; globalThis.__dockPts = []; ctx.lineTo = (x, y) => { globalThis.__dockPts.push([x, y]); };', sandbox);
  sandbox.drawDockMarker({ wall_x: 1, wall_y: 1, yaw: 'bad', width_m: true, depth_m: true });
  const dpts = Array.from(vm.runInContext('globalThis.__dockPts', sandbox));
  assert.ok(dpts.length > 0 && dpts.every((p) => Number.isFinite(p[0]) && Number.isFinite(p[1])));
  assert.equal(sandbox.formatCalibUserSummary({ wheel_base_m: 'bad' }), '');
  assert.equal(sandbox.formatCalibUserSummary({ wheel_base_m: 0.25, d_half_w: 'bad' }), 'Saved: D-shape · Wheelbase 0.250 m');
  // 7. toggleRoomSelection and toggleAllRooms clear highlightedItem
  vm.runInContext('zones.cleaning_zones = [{ id: "r1", name: "R1" }]; highlightedItem = { kind: "keepout", id: "k1" };', sandbox);
  sandbox.toggleRoomSelection('r1');
  assert.equal(vm.runInContext('highlightedItem', sandbox), null);
  vm.runInContext('highlightedItem = { kind: "keepout", id: "k1" };', sandbox);
  sandbox.toggleAllRooms(true);
  assert.equal(vm.runInContext('highlightedItem', sandbox), null);
});

test('Calib_active modal/dock locks, draw floor guard, switchFloor sync, stopClean recheck, trim/name/rawFuel/array parity', async () => {
  const posts = [];
  let resolveConfirm = null;
  const ctx = loadAppSandbox(async (url, opts) => {
    if ((opts?.method || 'GET') !== 'GET') posts.push(url);
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. st.calib_active locks reset/apply, shows cancel, disables btn_dock
  vm.runInContext('st = { calib_active: true, stack_mode: "standby", status: { engaged: false }, mission: { state: "idle" } }; activeCalibFlag = false; hasCalibDraft = true; calibLoading = false;', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_calib_reset').disabled, true);
  assert.equal(getEl('btn_calib_apply').disabled, true);
  assert.equal(getEl('btn_calib_cancel').disabled, false);
  assert.equal(getEl('btn_calib_cancel').hidden, false);
  assert.equal(getEl('btn_dock').disabled, true);
  // 2. floorPending blocks map_home/quiet_remap and draw_save_btn
  vm.runInContext('st.calib_active = false; floorSwitchInFlight = true; polyPts = [[0,0],[1,0],[1,1]]; mode = "draw_ko";', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_map_home').disabled, true);
  assert.equal(getEl('draw_save_btn').disabled, true);
  await sandbox.finishPoly();
  assert.equal(posts.length, 0);
  // 3. stopClean rechecks isMappingStackMode after confirm dialog
  vm.runInContext('floorSwitchInFlight = false; st.stack_mode = "mapping"; globalThis.uiConfirm = () => new Promise((r) => { globalThis.__rc = r; });', sandbox);
  const pStop = sandbox.stopClean();
  vm.runInContext('st.stack_mode = "standby"; globalThis.__rc(true);', sandbox);
  await pStop;
  assert.equal(posts.includes('api/mapping/stop'), false);
  // 4. trimOrFallbackFloor, rawFuelBadgeText, missing room name, and isZoneEnabled([])
  assert.equal(sandbox.trimOrFallbackFloor('   ', 'main'), 'main');
  assert.equal(sandbox.rawFuelBadgeText({ fuel_valid: true, raw_fuel_pct: null, engaged: false }, 72), 'Last Raw Fuel: 72%');
  assert.equal(sandbox.isZoneEnabled([]), false);
  vm.runInContext('zones.cleaning_zones = [{ id: "r1", polygon: [[0,0],[1,0],[1,1]] }, { id: "r2", name: "Kitchen", polygon: [[2,0],[3,0],[3,1]] }];', sandbox);
  const row = sandbox.makeRoomRow({ id: 'r1' }, '#fff');
  const renameBtn = row.children.find((c) => c.tagName === 'BUTTON');
  assert.equal(renameBtn.getAttribute('aria-label'), 'Rename r1');
});

test('Empty-zone preview/sim, dock floorPending, floor_select lock, meta reset, poll order, stopMapping recheck, fuel/calib/nav guards', async () => {
  const posts = [];
  const ctx = loadAppSandbox(async (url, opts) => {
    if ((opts?.method || 'GET') !== 'GET') posts.push(url);
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // 1. preview/sim disabled when zoneCount === 0; btn_dock disabled on floorPending; btn_engage disabled on st.calib_active
  vm.runInContext('zones = { cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [] }; st = { calib_active: true, stack_mode: "standby", status: { engaged: false }, mission: { state: "idle" } }; floorSwitchInFlight = true;', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_preview').disabled, true);
  assert.equal(getEl('btn_sim').disabled, true);
  assert.equal(getEl('btn_dock').disabled, true);
  assert.equal(getEl('btn_engage').disabled, true);
  assert.equal(getEl('floor_select').disabled, true);
  // 2. resetFloorUiState clears meta & metaLoaded; floorReloadNeeded true when dirty even if empty afl
  vm.runInContext('meta = { width: 10 }; metaLoaded = true; floorReloadDirty = true; lastActiveFloor = "main";', sandbox);
  sandbox.resetFloorUiState();
  assert.equal(vm.runInContext('meta', sandbox), null);
  assert.equal(vm.runInContext('metaLoaded', sandbox), false);
  assert.equal(sandbox.floorReloadNeeded(''), true);
  // 3. trimOrFallbackFloor on makeFloorOption and makeToggleZoneRow
  assert.equal(sandbox.makeFloorOption({ id: 'up', name: '   ' }, 'up').textContent, 'up');
  const trow = sandbox.makeToggleZoneRow({ id: 'k1', name: '   ' }, 'Keep-out', 'keepout', () => {}, () => {});
  assert.equal(trow.children.find((c) => c.tagName === 'SPAN').textContent, 'Keep-out');
  // 4. stopMapping rechecks isMappingStackMode after confirm
  vm.runInContext('floorSwitchInFlight = false; floorReloadDirty = false; st.calib_active = false; st.stack_mode = "mapping"; globalThis.uiConfirm = () => new Promise((r) => { globalThis.__rm = r; });', sandbox);
  const pStopMap = sandbox.stopMapping();
  vm.runInContext('st.stack_mode = "standby"; globalThis.__rm(true);', sandbox);
  await pStopMap;
  assert.equal(posts.includes('api/mapping/stop'), false);
  // 5. formatBatteryBadge falls back to cached fuel on non-numeric fuel_pct; rawFuelBadgeText gates standby_fuel_live by !engaged
  vm.runInContext('st.last_known_fuel_pct = 64; st.standby_fuel_live = false;', sandbox);
  assert.equal(sandbox.formatBatteryBadge({ fuel_valid: true, fuel_pct: 'bad', engaged: false }), 'Battery: Last 64%');
  vm.runInContext('st.standby_fuel_live = true;', sandbox);
  assert.equal(sandbox.formatBatteryBadge({ fuel_valid: true, fuel_pct: 'bad', engaged: false }), 'Battery: 64%');
  assert.equal(sandbox.rawFuelBadgeText({ fuel_valid: false, engaged: true }, 70), 'Last Raw Fuel: 70%');
  assert.equal(sandbox.rawFuelBadgeText({ fuel_valid: false, engaged: false }, 70), 'Raw Fuel: 70%');
  // 6. resetCalibDisplay collapses calib_cpp and resets aria-expanded
  getEl('calib_cpp').style.display = 'block';
  getEl('btn_calib_cpp').setAttribute('aria-expanded', 'true');
  sandbox.resetCalibDisplay();
  assert.equal(getEl('calib_cpp').style.display, 'none');
  assert.equal(getEl('btn_calib_cpp').getAttribute('aria-expanded'), 'false');
});

test('Room rename dialog includes color swatches and custom color picker with persistence', async () => {
  const html = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(html, /id="ui_dlg_color_wrap"/);
  assert.match(html, /id="ui_dlg_swatches"/);
  assert.match(html, /id="ui_dlg_color"/);
  const posts = [];
  const ctx = loadAppSandbox(async (url, opts) => {
    if ((opts?.method || 'GET') !== 'GET') posts.push({ url, body: JSON.parse(opts.body) });
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => ({ cleaning_zones: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  // Non-room_edit dialog hides color wrap
  const cProm = sandbox.uiConfirm('Sure?');
  assert.equal(getEl('ui_dlg_color_wrap').hidden, true);
  getEl('ui_dlg_cancel').onclick();
  assert.equal(await cProm, false);
  // room_edit dialog populates swatches, syncs preset click & custom oninput, and posts { name, color }
  const rProm = sandbox.renameRoom('r1', 'Living', '#38bdf8');
  assert.equal(getEl('ui_dlg_color_wrap').hidden, false);
  const swatches = getEl('ui_dlg_swatches').children;
  assert.ok(swatches.length >= 4);
  assert.equal(swatches[0].getAttribute('data-color'), '#38bdf8');
  assert.equal(swatches[0].getAttribute('aria-checked'), 'true');
  assert.equal(swatches[0].getAttribute('tabindex'), '0');
  assert.equal(swatches[1].getAttribute('tabindex'), '-1');
  swatches[2].onclick();
  assert.equal(getEl('ui_dlg_color').value, swatches[2].getAttribute('data-color'));
  assert.equal(swatches[2].getAttribute('aria-checked'), 'true');
  getEl('ui_dlg_color').value = '#12ab34';
  getEl('ui_dlg_color').oninput();
  assert.ok(swatches.every((s) => s.getAttribute('aria-checked') === 'false'));
  getEl('ui_dlg_input').value = 'Lounge';
  getEl('ui_dlg_ok').onclick();
  await rProm;
  assert.deepEqual(posts, [{ url: 'api/zones/rooms/r1/rename', body: { name: 'Lounge', color: '#12ab34' } }]);
  // Cancel does not POST
  const cancelProm = sandbox.renameRoom('r1', 'Lounge', '#12ab34');
  getEl('ui_dlg_cancel').onclick();
  await cancelProm;
  assert.equal(posts.length, 1);
  // distinctRoomColor honors color_custom: true even when two rooms share a color
  const used = new Set();
  assert.equal(sandbox.distinctRoomColor({ id: 'a', color: '#12ab34', color_custom: true }, 0, used), '#12ab34');
  assert.equal(sandbox.distinctRoomColor({ id: 'b', color: '#12ab34', color_custom: true }, 1, used), '#12ab34');
  const used2 = new Set();
  assert.equal(sandbox.distinctRoomColor({ id: 'c', color: '#12ab34' }, 0, used2), '#12ab34');
  assert.notEqual(sandbox.distinctRoomColor({ id: 'd', color: '#12ab34' }, 1, used2), '#12ab34');
});

test('Plan abort/mutual-exclusion, dirty color flag, arrow keys, invalid hex, live_obs poll gate, raw fuel', async () => {
  const posts = [];
  const ctx = loadAppSandbox(async (url, opts) => {
    if ((opts?.method || 'GET') !== 'GET') posts.push({ url, body: JSON.parse(opts.body) });
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => ({ cleaning_zones: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true, segments: [] }) };
  });
  const { sandbox, getEl } = ctx;
  // U3: unchanged color rename omits color field
  const renProm = sandbox.renameRoom('r1', 'Hall', '#38bdf8');
  getEl('ui_dlg_input').value = 'Foyer';
  getEl('ui_dlg_ok').onclick();
  await renProm;
  assert.deepEqual(posts[0], { url: 'api/zones/rooms/r1/rename', body: { name: 'Foyer' } });
  // U4: arrow key navigation on swatches updates tabindex, aria-checked, and marks color dirty
  const arrowProm = sandbox.renameRoom('r1', 'Foyer', '#38bdf8');
  const swWrap = getEl('ui_dlg_swatches');
  swWrap.onkeydown({ key: 'ArrowRight', preventDefault() {} });
  assert.equal(swWrap.children[1].getAttribute('aria-checked'), 'true');
  assert.equal(swWrap.children[1].getAttribute('tabindex'), '0');
  getEl('ui_dlg_ok').onclick();
  await arrowProm;
  assert.equal(posts[1].body.color, swWrap.children[1].getAttribute('data-color'));
  // U6: explicitRoomColor rejects invalid hex strings
  assert.equal(sandbox.explicitRoomColor({ color: 'bad', color_custom: true }, new Set()), '');
  assert.equal(sandbox.explicitRoomColor({ color: ' #38BDF8 ', color_custom: true }, new Set()), '#38bdf8');
  // U10: resolveRawFuelPct returns cached raw fuel even when engaged with invalid fuel
  vm.runInContext('st = { last_known_raw_fuel_pct: 70, last_known_fuel_pct: 64 };', sandbox);
  assert.equal(sandbox.resolveRawFuelPct({ engaged: true, fuel_valid: false }), 70);
  // U1/U2: preview sets aria-busy/label and locks sibling simulate button; CSS keeps cursor:wait
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /button\.busy:disabled\{cursor:wait\}/);
  assert.match(css, /\.dlg-color-pick input\[type="color"\]\{width:44px;height:44px/);
  vm.runInContext('planBusyKind = "preview"; zones = { cleaning_zones: [{ id: "r1", polygon: [[0,0],[1,0],[1,1]] }], keepout_zones: [], brush_off_zones: [], room_dividers: [] }; st = { stack_mode: "standby", status: { engaged: false }, mission: { state: "idle" } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_sim').disabled, true);
  assert.equal(getEl('btn_preview').disabled, true);
  // U8: resetFloorUiState clears canvas
  let cleared = false;
  vm.runInContext('cv.width = 100; cv.height = 100; ctx.clearRect = () => { globalThis.__cl = true; };', sandbox);
  sandbox.resetFloorUiState();
  cleared = vm.runInContext('globalThis.__cl', sandbox);
  assert.equal(cleared, true);
  // U9: syncMapFromPoll skips refetch when live_obs is false
  const prevImgs = ctx.createdImages.length;
  vm.runInContext('mapLayers.live_obs = false; lastLiveEnvVer = 1; st.stack_mode = "nav";', sandbox);
  await sandbox.syncMapFromPoll(2, 5000, 0);
  assert.equal(ctx.createdImages.length, prevImgs);
});

test('HTMLCollection swatches, plan abort/timeout/aria-live, and auto_cal guard', async () => {
  const toasts = [];
  const intervals = [];
  let pendingResolve = null;
  const ctx = loadAppSandbox(async (url, opts) => {
    if (url === 'api/preview_coverage' || url === 'api/simulate_plan') {
      return new Promise((resolve) => {
        pendingResolve = resolve;
        if (opts?.signal) opts.signal.addEventListener('abort', () => resolve({ aborted: true }));
      });
    }
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  const origAbortCtrl = globalThis.AbortController;
  sandbox.AbortController = origAbortCtrl;
  vm.runInContext('globalThis.__iv = [];', sandbox);
  sandbox.setInterval = (cb) => { intervals.push(cb); return intervals.length; };
  sandbox.showToast = (m) => { toasts.push(m); };
  // U1: non-Array HTMLCollection-like iterable works for syncDialogColorSwatches and arrow keys
  const rawBtns = [makeElement('button'), makeElement('button')];
  rawBtns[0].setAttribute('data-color', '#38bdf8');
  rawBtns[1].setAttribute('data-color', '#a855f7');
  const htmlColl = { length: 2, 0: rawBtns[0], 1: rawBtns[1], [Symbol.iterator]() { return rawBtns[Symbol.iterator](); } };
  assert.equal(Array.isArray(htmlColl), false);
  const swWrap = { children: htmlColl };
  sandbox.syncDialogColorSwatches(swWrap, '#a855f7');
  assert.equal(rawBtns[1].getAttribute('aria-checked'), 'true');
  assert.equal(rawBtns[1].getAttribute('tabindex'), '0');
  const colEl = makeElement('input');
  sandbox.onSwatchKeydown({ key: 'ArrowLeft', preventDefault() {} }, swWrap, colEl);
  assert.equal(rawBtns[0].getAttribute('aria-checked'), 'true');
  // H7: auto_cal marks robot busy for planning
  vm.runInContext('st = { stack_mode: "nav", mission: { state: "idle" }, status: { busy: "auto_cal" } };', sandbox);
  assert.equal(sandbox.isRobotBusyForPlan(), true);
  vm.runInContext('st = { stack_mode: "standby", mission: { state: "idle" }, status: {} };', sandbox);
  // U7: 1s elapsed ticks set aria-live=off and do NOT mutate #foot
  const pProm = sandbox.previewClean();
  getEl('foot').innerText = 'sentinel';
  assert.ok(intervals.length >= 1);
  intervals[0]();
  assert.equal(getEl('preview_stats').getAttribute('aria-live'), 'off');
  assert.equal(getEl('foot').innerText, 'sentinel');
  // U4: clearPlanOverlays aborts active plan request and restores aria-live=polite
  sandbox.clearPlanOverlays();
  if (pendingResolve) pendingResolve({ aborted: true });
  await pProm;
  assert.equal(getEl('preview_stats').getAttribute('aria-live'), 'polite');
  // U3: timeout sets timedOut message and toast
  const fakeReq = { ctrl: null, timedOut: true, timerId: null };
  vm.runInContext('planOverlaySeq = 5; pollEpoch = 2;', sandbox);
  sandbox.handlePlanAbort(fakeReq, 5, 2);
  assert.match(getEl('preview_stats').innerText, /timed out after 90s/i);
  assert.ok(toasts.some((t) => /timed out after 90s/i.test(t)));
  // U2: stale cancel after floor change does not overwrite foot
  getEl('foot').innerText = 'new floor';
  sandbox.handlePlanAbort({ ctrl: null, timedOut: false }, 1, 1);
  assert.equal(getEl('foot').innerText, 'new floor');
  // U5: preview/sim failure clears #preview_stats; running mission without active stats clears stale text
  getEl('preview_stats').innerText = 'Computing route preview... (5s)';
  sandbox.applyPreviewResponse({ success: false, message: 'boom' });
  assert.equal(getEl('preview_stats').innerText, '');
  getEl('preview_stats').innerText = 'Running kinematic simulation... (3s)';
  sandbox.applySimResponse({ success: false, message: 'boom2' });
  assert.equal(getEl('preview_stats').innerText, '');
  getEl('preview_stats').innerText = 'stale';
  vm.runInContext('activeMissionStatsShown = false;', sandbox);
  sandbox.syncRunningPreviewState({ state: 'running' });
  assert.equal(getEl('preview_stats').innerText, '');
});

test('Set Pose drag & aim, rect/round/d_shape hull, multi-robot, tuning, manual/preset calib', async () => {
  const calls = [];
  const ctx = loadAppSandbox(async (url, opts) => {
    const body = opts?.body ? JSON.parse(opts.body) : null;
    calls.push({ url, method: opts?.method || 'GET', body });
    if (url === 'api/meta') return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url === 'api/floors') return { ok: true, status: 200, json: async () => ({ active_floor_id: 'main', floors: [{ id: 'main', name: 'Main' }] }) };
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    if (url === 'api/robots' && !opts?.body) return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Slugo', model: 'neato_d3_d7', host: '10.5.20.125', port: 9100, default_floor: 'main', tuning: { lane_spacing_m: 0.19, suction_preset: 'normal', side_brush_enabled: false } }], models: [{ id: 'neato_d3_d7', label: 'Neato D3-D7', chassis_shape: 'd_shape' }, { id: 'generic_rect', label: 'Rect', chassis_shape: 'rect' }], tuning_schema: [{ key: 'lane_spacing_m', label: 'Lane Spacing', group: 'planning', type: 'float', unit: 'm', min: 0.12, max: 0.35, step: 0.005, default: 0.19 }, { key: 'suction_preset', label: 'Suction', group: 'driving', type: 'select', unit: '', options: ['eco', 'normal', 'turbo'], default: 'normal' }, { key: 'side_brush_enabled', label: 'Side Brush', group: 'sensors', type: 'bool', unit: '', default: false }] }) };
    if (url === 'api/robots' || url.startsWith('api/robots/default/activate') || url === 'api/robots/r2/activate') return { ok: true, status: 200, json: async () => ({ success: true, active_robot: 'r2', robot: { id: 'r2', name: 'Upstairs' }, robots: [{ id: 'default', name: 'Slugo', model: 'neato_d3_d7', host: '10.5.20.125', port: 9100, default_floor: 'main', tuning: {} }, { id: 'r2', name: 'Upstairs', model: 'generic_rect', host: '10.5.20.126', port: 9100, default_floor: 'main', tuning: {} }], models: [{ id: 'neato_d3_d7', label: 'Neato D3-D7' }], tuning_schema: [] }) };
    if (url === 'api/robots/default/tuning' && (!opts?.method || opts.method === 'GET')) return { ok: true, status: 200, json: async () => ({ success: true, tuning: { lane_spacing_m: 0.21, suction_preset: 'normal', side_brush_enabled: false }, model_defaults: { lane_spacing_m: 0.19, suction_preset: 'normal', side_brush_enabled: false }, tuning_schema: [{ key: 'lane_spacing_m', label: 'Lane Spacing', group: 'planning', type: 'float', unit: 'm', min: 0.12, max: 0.35, step: 0.005, default: 0.19 }, { key: 'suction_preset', label: 'Suction', group: 'driving', type: 'select', unit: '', options: ['eco', 'normal', 'turbo'], default: 'normal' }, { key: 'side_brush_enabled', label: 'Side Brush', group: 'sensors', type: 'bool', unit: '', default: false }] }) };
    if (url === 'api/robots/default/tuning' || url === 'api/robots/default/tuning/reset') return { ok: true, status: 200, json: async () => ({ success: true, tuning: { lane_spacing_m: 0.19, suction_preset: 'normal', side_brush_enabled: false } }) };
    if (url === 'api/robots/default' && opts?.method === 'PATCH') return { ok: true, status: 200, json: async () => ({ success: true, active_robot: 'default', robots: [{ id: 'default', name: 'Slugo', model: 'neato_d3_d7', host: '10.5.20.125', port: 9100, default_floor: 'main', tuning: {} }], models: [{ id: 'neato_d3_d7', label: 'Neato D3-D7' }], tuning_schema: [] }) };
    return { ok: true, status: 200, json: async () => ({ success: true, saved: { chassis_shape: 'rect', wheel_base_m: 0.255 }, status: { active: false, saved: { chassis_shape: 'rect', wheel_base_m: 0.255 }, draft: {} } }) };
  });
  const { sandbox, getEl } = ctx;
  vm.runInContext('meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0], chassis_shape: "rect", d_front_x: 0.165, d_rear_r: 0.165, d_half_w: 0.165 }; st = { status: { amcl: [1,1,0] }, mission: {} };', sandbox);
  // Set Pose: drag-and-release commits POST api/initialpose
  sandbox.setMode('set_pose');
  assert.match(getEl('foot').innerText, /orientation/i);
  sandbox.startPosePointer({ pointerId: 1 }, [1.0, 1.0]);
  sandbox.aimPoseDraft([2.0, 1.0]);
  sandbox.finishPosePointer({ pointerId: 1 });
  await new Promise((r) => setTimeout(r, 10));
  const ipCall = calls.find((c) => c.url === 'api/initialpose');
  assert.ok(ipCall, 'expected POST api/initialpose');
  assert.ok(Math.abs(ipCall.body.yaw) < 0.01);
  // Set Pose: tap -> mouse follow aim -> second tap commits
  calls.length = 0;
  sandbox.setMode('set_pose');
  sandbox.startPosePointer({ pointerId: 2 }, [1.0, 1.0]);
  sandbox.finishPosePointer({ pointerId: 2 });
  assert.equal(calls.filter((c) => c.url === 'api/initialpose').length, 0);
  sandbox.aimPoseDraft([1.0, 2.0]);
  sandbox.startPosePointer({ pointerId: 3 }, [1.0, 2.0]);
  sandbox.finishPosePointer({ pointerId: 3 });
  await new Promise((r) => setTimeout(r, 10));
  const ipCall2 = calls.find((c) => c.url === 'api/initialpose');
  assert.ok(ipCall2 && Math.abs(ipCall2.body.yaw - Math.PI / 2) < 0.05);
  // Robot hull renders rect without errors
  sandbox.drawRobotHull({ amcl: [1, 1, 0] });
  assert.equal(sandbox.shapeLabel('rect'), 'Square / Rect');
  assert.equal(sandbox.shapeLabel('round'), 'Round');
  assert.equal(sandbox.shapeLabel('d_shape'), 'D-shape');
  // Robots, Tuning modal, Manual/Preset calib
  await sandbox.loadRobots();
  assert.equal(getEl('robot_select').children.length, 1);
  await sandbox.openTuningModal();
  assert.equal(getEl('tuning_body').children.length, 3);
  await sandbox.resetOneTuning('lane_spacing_m');
  assert.ok(calls.some((c) => c.url === 'api/robots/default/tuning/reset'));
  vm.runInContext(`MANUAL_KIN_KEYS.forEach((k) => { const el = document.getElementById('cm_' + k); if (el) el.value = '0.2'; });`, sandbox);
  await sandbox.saveManualCalib();
  assert.ok(calls.some((c) => c.url === 'api/calibration/manual'));
  getEl('calib_modal').open = true;
  const lpProm = sandbox.loadCalibModelPreset();
  getEl('ui_dlg_ok').onclick();
  await lpProm;
  assert.ok(calls.some((c) => c.url === 'api/calibration/preset'));
  await sandbox.startAutoCalAll();
  assert.ok(calls.some((c) => c.url === 'api/calibration/auto_start'));
  // Save tuning, restore all defaults, open/save/close robot modal, switch & delete robot
  await sandbox.saveTuningModal();
  assert.ok(calls.some((c) => c.url === 'api/robots/default/tuning' && c.method === 'PATCH'));
  const rstAllProm = sandbox.resetAllTuning();
  getEl('ui_dlg_ok').onclick();
  await rstAllProm;
  await sandbox.updateRobotDefaultFloor('main');
  sandbox.openRobotModal(false);
  getEl('rd_name').value = 'Upstairs';
  getEl('rd_host').value = '10.5.20.126';
  await sandbox.saveRobotModal({ preventDefault() {} });
  sandbox.openRobotModal(true);
  sandbox.closeRobotModal();
  await sandbox.switchRobot('r2');
  const delProm = sandbox.deleteOtherRobot();
  await Promise.resolve();
  getEl('ui_dlg_ok').onclick();
  await delProm;
  assert.ok(calls.some((c) => c.method === 'DELETE' && c.url.startsWith('api/robots/')));
  // Settings menu closes cleanly with closeMenus
  getEl('menu_settings').open = true;
  assert.equal(sandbox.closeMenus('menu_robot'), true);
  assert.equal(getEl('menu_settings').open, false);
});

test('Hidden CSS, pointercancel, validation, dirty guard, and tuning defaults', async () => {
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  const html = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(css, /\.menu-field\[hidden\],\.dlg-color-wrap\[hidden\]\{display:none\}/);
  assert.match(css, /\.sec-mini>summary/);
  assert.match(css, /@media\(max-width:520px\)\{\s*\.tuning-row\{grid-template-columns:1fr/);
  assert.match(html, /id="robot_dlg_status"/);
  assert.match(html, /id="rd_port"[^>]*required/);

  const calls = [];
  const { sandbox, getEl } = loadAppSandbox(async (url, opts) => {
      calls.push({ url, method: opts?.method || 'GET', body: opts?.body ? JSON.parse(opts.body) : null });
      if (url.endsWith('/tuning')) {
        return {
          ok: true, status: 200,
          json: async () => ({
            success: true,
            tuning: { lane_spacing_m: 0.21, max_linear_vel: 0.25 },
            model_defaults: { lane_spacing_m: 0.14, max_linear_vel: 0.20 },
            tuning_schema: [
              { key: 'lane_spacing_m', label: 'Lane Spacing', group: 'planning', type: 'float', unit: 'm', min: 0.12, max: 0.35, step: 0.005, default: 0.19 },
              { key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', unit: 'm/s', min: 0.05, max: 0.5, step: 0.01, default: 0.20 },
            ],
          }),
        };
      }
      if (url.endsWith('/tuning/reset')) {
        return { ok: true, status: 200, json: async () => ({ success: true, tuning: { lane_spacing_m: 0.14, max_linear_vel: 0.25 } }) };
      }
      if (url === 'api/robots') {
        return {
          ok: true, status: 200,
          json: async () => ({
            active_robot: 'default',
            robots: [{ id: 'default', name: 'Bot 1', model: 'generic_round', host: '10.0.0.1', port: 9100, default_floor: 'main', tuning: { lane_spacing_m: 0.21, max_linear_vel: 0.25 } }],
            models: [{ id: 'generic_round', label: 'Round', chassis_shape: 'round' }],
            tuning_schema: [
              { key: 'lane_spacing_m', label: 'Lane Spacing', group: 'planning', type: 'float', unit: 'm', min: 0.12, max: 0.35, step: 0.005, default: 0.19 },
              { key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', unit: 'm/s', min: 0.05, max: 0.5, step: 0.01, default: 0.20 },
            ],
          }),
        };
      }
      if (url.includes('/activate')) return { ok: false, status: 409, json: async () => ({ success: false, message: 'Busy' }) };
      return { ok: true, status: 200, json: async () => ({ success: true, status: { active: false, saved: { chassis_shape: 'd_shape' } } }) };
    });

  vm.runInContext(`meta = { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0], chassis_shape: 'd_shape' }; S = 4; cv.width = 400; cv.height = 400;`, sandbox);
  // U2: pointercancel clears poseDraft without calling initialpose
  sandbox.setMode('set_pose');
  assert.equal(getEl('cv').style.touchAction, 'none');
  vm.runInContext(`activePointers.set(9, { x: 10, y: 10 });`, sandbox);
  sandbox.startPosePointer({ pointerId: 9 }, [1.0, 1.0]);
  sandbox.handlePointerCancel({ pointerId: 9 });
  assert.equal(vm.runInContext('poseDraft', sandbox), null);
  assert.equal(calls.filter((c) => c.url === 'api/initialpose').length, 0);
  // U3: setMode resets suppressClickOnce / touchAction
  vm.runInContext(`suppressClickOnce = true; suppressClickUntil = Date.now() + 9999;`, sandbox);
  sandbox.setMode('select');
  assert.equal(vm.runInContext('suppressClickOnce', sandbox), false);
  assert.equal(getEl('cv').style.touchAction, '');
  // U8: handleKeydown ignores Escape when tuning_modal or robot_modal is open
  sandbox.setMode('set_pose');
  getEl('tuning_modal').open = true;
  sandbox.handleKeydown({ key: 'Escape' });
  assert.equal(vm.runInContext('mode', sandbox), 'set_pose');
  getEl('tuning_modal').open = false;
  // U4: validateNumInput rejects empty string and out-of-range
  const emptyRes = sandbox.validateNumInput({ value: '', min: '0.1', max: '1.0' }, 'Test');
  assert.equal(emptyRes.ok, false);
  const oorRes = sandbox.validateNumInput({ value: '2.5', min: '0.1', max: '1.0' }, 'Test');
  assert.equal(oorRes.ok, false);
  assert.equal(sandbox.validateNumInput({ value: '0.5', min: '0.1', max: '1.0' }, 'Test').ok, true);
  // U6: calibManualDirty skips overwriting manual inputs on poll
  getEl('cm_wheel_base_m').value = '0.2999';
  vm.runInContext(`calibManualDirty = true; renderCalibData({ active: false, saved: { chassis_shape: 'd_shape', wheel_base_m: 0.255 } });`, sandbox);
  assert.equal(getEl('cm_wheel_base_m').value, '0.2999');
  // U7 + U14: model_defaults rendered & resetOneTuning preserves sibling dirty input
  await sandbox.openTuningModal();
  const bodyHtml = JSON.stringify(getEl('tuning_body').children.map((g) => g.children.map((r) => r.children?.map((c) => c.textContent))));
  assert.match(bodyHtml, /def: 0\.14/);
  getEl('tn_max_linear_vel').value = '0.33';
  await sandbox.resetOneTuning('lane_spacing_m');
  assert.equal(getEl('tn_lane_spacing_m').value, '0.14');
  assert.equal(getEl('tn_max_linear_vel').value, '0.33');
  // U16: syncQuietOptSummary updates summary text
  getEl('quiet_test_cb').checked = true;
  const fakeSum = { textContent: 'Options' };
  const origQS = sandbox.document.querySelector;
  sandbox.document.querySelector = (sel) => (sel === '#sec_clean_opts > summary' ? fakeSum : origQS?.(sel));
  sandbox.syncQuietOptSummary();
  assert.equal(fakeSum.textContent, 'Options (Quiet Test ON)');
  // U18: drawPoseDraft calls drawUprightText centered on (rx, ry)
  const textCalls = [];
  vm.runInContext(`
    poseDraft = { x: 1.0, y: 1.0, yaw: 0 };
    viewRotated = true;
    ctx.strokeText = (t, x, y) => globalThis.__tc.push([t, x, y]);
    ctx.fillText = () => {};
  `, Object.assign(sandbox, { __tc: textCalls }));
  sandbox.drawPoseDraft();
  assert.ok(textCalls.some((c) => c[2] === -14));
  // U10: applyMenuOffset clears inline left/right when right-aligned fits
  const fakeBody = { style: { left: '12px', right: 'auto' }, getBoundingClientRect: () => ({ width: 200 }) };
  sandbox.applyMenuOffset(fakeBody, { left: 260, right: 320 });
  assert.equal(fakeBody.style.left, '');
  assert.equal(fakeBody.style.right, '');
});

test('SwitchRobot map refresh, pose race, int tuning, epochs, and aria-describedby', async () => {
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  const html = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(css, /\.tuning-row button,\.tuning-row input\[type="checkbox"\]\{justify-self:start\}/);
  assert.doesNotMatch(html, /id="cal_auto_msg"[^>]*aria-live/);

  const calls = [];
  const { sandbox, getEl } = loadAppSandbox(async (url, opts) => {
    calls.push({ url, method: opts?.method || 'GET', body: opts?.body ? JSON.parse(opts.body) : null });
    if (url === 'api/meta') return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0], chassis_shape: 'd_shape' }) };
    if (url === 'api/floors') return { ok: true, status: 200, json: async () => ({ active_floor: 'main', floors: [{ id: 'main', name: 'Main' }] }) };
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    if (url === 'api/robots') return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'B1', model: 'generic_round', host: '10.0.0.1', port: 9100, default_floor: 'main', tuning: { stop_dist_mm: 2 } }, { id: 'r2', name: 'B2', model: 'generic_rect', host: '10.0.0.2', port: 9100, default_floor: 'main', tuning: {} }], models: [{ id: 'generic_round', label: 'Round' }], tuning_schema: [{ key: 'stop_dist_mm', label: 'Stop Buffer', group: 'driving', type: 'int', unit: 'mm', min: 0, max: 5, step: 1, default: 2 }] }) };
    if (url === 'api/robots/r2/activate') return { ok: true, status: 200, json: async () => ({ success: true, active_robot: 'r2', robot: { id: 'r2', name: 'B2', default_floor: 'main' }, robots: [{ id: 'default', name: 'B1' }, { id: 'r2', name: 'B2', default_floor: 'main' }], models: [], tuning_schema: [] }) };
    if (url.endsWith('/tuning')) return { ok: true, status: 200, json: async () => ({ success: true, tuning: { stop_dist_mm: 2 }, model_defaults: { stop_dist_mm: 2 }, tuning_schema: [{ key: 'stop_dist_mm', label: 'Stop Buffer', group: 'driving', type: 'int', unit: 'mm', min: 0, max: 5, step: 1, default: 2 }] }) };
    if (url === 'api/calibration/auto_start') return { ok: true, status: 200, json: async () => ({ success: true, message: 'Auto-cal started' }) };
    if (url === 'api/calibration') return { ok: true, status: 200, json: async () => ({ active: true, saved: { chassis_shape: 'd_shape' }, draft: {} }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });

  vm.runInContext(`meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0], chassis_shape: 'd_shape' }; robotsData = { active_robot: 'default', robots: [{ id: 'default', name: 'B1' }, { id: 'r2', name: 'B2' }], models: [], tuning_schema: [] };`, sandbox);
  // U1: switchRobot refreshes map image & updates lastActiveFloor
  let mapRefreshSrc = '';
  sandbox.refreshMapImg = (src) => { mapRefreshSrc = src; };
  await sandbox.switchRobot('r2');
  assert.match(mapRefreshSrc, /^api\/map\.png/);
  assert.equal(vm.runInContext('lastActiveFloor', sandbox), 'main');
  assert.equal(vm.runInContext('floorSwitchInFlight', sandbox), false);
  // U2: applyPoseDraftResult does not clobber user who already changed mode
  sandbox.setMode('draw_ko');
  const dEp = vm.runInContext('drawEpoch', sandbox);
  sandbox.applyPoseDraftResult(1.0, 2.0, 0.5, { success: true }, dEp - 1);
  assert.equal(vm.runInContext('mode', sandbox), 'draw_ko');
  // U6 + U12: aria-describedby on tuning row & integer validation rejects 2.7
  await sandbox.openTuningModal();
  const tnRow = getEl('tuning_body').children[0].children[1];
  assert.equal(tnRow.children[2].id, 'tn_def_stop_dist_mm');
  const tnInp = getEl('tn_stop_dist_mm');
  tnInp.value = '2.7';
  const errMsg = sandbox.readTuningField({ key: 'stop_dist_mm', label: 'Stop Buffer', type: 'int' }, {});
  assert.match(errMsg, /whole number/i);
  // U10: handlePointerCancel ignores unrelated pointerId & restores hint on match
  sandbox.setMode('set_pose');
  vm.runInContext(`activePointers.set(1, { x: 0, y: 0 }); activePointers.set(2, { x: 5, y: 5 }); poseDraft = { x: 1, y: 1, yaw: 0, pointerId: 1, phase: 'drag', dragged: false };`, sandbox);
  sandbox.handlePointerCancel({ pointerId: 2 });
  assert.ok(vm.runInContext('poseDraft', sandbox));
  sandbox.handlePointerCancel({ pointerId: 1 });
  assert.equal(vm.runInContext('poseDraft', sandbox), null);
  // U3: startAutoCalAll sets activeCalibFlag
  vm.runInContext(`calibModalEpoch = 1;`, sandbox);
  await sandbox.startAutoCalAll();
  assert.equal(vm.runInContext('activeCalibFlag', sandbox), true);
});

test('AutoCal polling/cancel, switchRobot reload check, tuning pin/disable, pose hint, error fallback', async () => {
  const css = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /\.tuning-row>label\{min-height:44px;display:flex;align-items:center\}/);

  let autoStatusActive = true;
  let autoStopCalled = false;
  let failFloors = false;
  const reqs = [];
  const { sandbox, getEl } = loadAppSandbox(async (url, opts) => {
    reqs.push({ url, method: opts?.method || 'GET', body: opts?.body ? JSON.parse(opts.body) : null });
    if (url === 'api/calibration/auto_start') return { ok: true, status: 200, json: async () => ({ success: true, status: { message: 'Auto running' } }) };
    if (url === 'api/calibration/auto_status') return { ok: true, status: 200, json: async () => ({ active: autoStatusActive, message: autoStatusActive ? 'Spinning...' : 'Done' }) };
    if (url === 'api/calibration/auto_stop') { autoStopCalled = true; return { ok: true, status: 200, json: async () => ({ success: true, active: false }) }; }
    if (url === 'api/calibration') return { ok: true, status: 200, json: async () => ({ active: false, saved: { chassis_shape: 'd_shape' }, draft: {} }) };
    if (url === 'api/meta') return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0], chassis_shape: 'd_shape' }) };
    if (url === 'api/floors') return failFloors ? { ok: false, status: 500, json: async () => ({ message: 'boom' }) } : { ok: true, status: 200, json: async () => ({ active_floor: 'main', floors: [{ id: 'main', name: 'Main' }] }) };
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    if (url === 'api/robots') return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'B1', model: 'generic_round', host: '10.0.0.1', port: 9100, default_floor: 'main', tuning: { stop_dist_mm: 2 } }, { id: 'r2', name: 'B2', model: 'generic_rect', host: '10.0.0.2', port: 9100, default_floor: 'main', tuning: {} }], models: [{ id: 'generic_round', label: 'Round' }], tuning_schema: [{ key: 'stop_dist_mm', label: 'Stop Buffer', group: 'driving', type: 'int', unit: 'mm', min: 0, max: 5, step: 1, default: 2 }] }) };
    if (url === 'api/robots/r2/activate') return { ok: true, status: 200, json: async () => ({ success: true, active_robot: 'r2', robot: { id: 'r2', name: 'B2', default_floor: 'main' }, robots: [{ id: 'default', name: 'B1' }, { id: 'r2', name: 'B2', default_floor: 'main' }], models: [], tuning_schema: [] }) };
    if (url.endsWith('/tuning')) return { ok: true, status: 200, json: async () => ({ success: true, tuning: { stop_dist_mm: 2 }, model_defaults: { stop_dist_mm: 2 }, tuning_schema: [{ key: 'stop_dist_mm', label: 'Stop Buffer', group: 'driving', type: 'int', unit: 'mm', min: 0, max: 5, step: 1, default: 2 }] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });

  // U1: autoCalActive polls auto_status, cancels via auto_stop, and clears on active:false
  getEl('calib_modal').open = true;
  await sandbox.startAutoCalAll();
  assert.equal(vm.runInContext('autoCalActive', sandbox), true);
  await sandbox.refreshCalib();
  assert.equal(getEl('cal_auto_msg').innerText, 'Spinning...');
  autoStatusActive = false;
  await sandbox.refreshCalib();
  assert.equal(vm.runInContext('autoCalActive', sandbox), false);
  await sandbox.startAutoCalAll();
  await sandbox.cancelCalib();
  assert.equal(autoStopCalled, true);

  // U2: failed reload after activate keeps floorReloadDirty = true
  vm.runInContext(`meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; robotsData = { active_robot: 'default', robots: [{ id: 'default', name: 'B1' }, { id: 'r2', name: 'B2' }], models: [], tuning_schema: [] };`, sandbox);
  failFloors = true;
  await sandbox.switchRobot('r2');
  assert.equal(vm.runInContext('floorReloadDirty', sandbox), true);
  failFloors = false;

  // U4 + U6/U7: rst.id, syncTuningButtons, tuningRobotId pinned, Escape close listener bumps epoch
  await sandbox.openTuningModal();
  const rstBtn = getEl('tn_rst_stop_dist_mm');
  assert.ok(rstBtn);
  sandbox.syncTuningButtons(true);
  assert.equal(getEl('btn_tuning_save').disabled, true);
  assert.equal(rstBtn.disabled, true);
  sandbox.syncTuningButtons(false);
  assert.equal(getEl('btn_tuning_save').disabled, false);
  const tEp0 = vm.runInContext('tuningModalEpoch', sandbox);
  getEl('tuning_modal').open = false;
  sandbox.bindControlInputs();
  await getEl('tuning_modal')._emit('close', {});
  assert.ok(vm.runInContext('tuningModalEpoch', sandbox) > tEp0);

  // U5 + U8: pose hint order and resetPointerState restores SET_POSE_HINT
  sandbox.setMode('set_pose');
  vm.runInContext(`poseDraft = { x: 1, y: 2, yaw: 0, pointerId: 1, phase: 'drag', dragged: true };`, sandbox);
  sandbox.resetPointerState();
  assert.match(getEl('foot').innerText, /place robot/i);
  const dEp = vm.runInContext('drawEpoch', sandbox);
  sandbox.applyPoseDraftResult(1.25, 2.5, 0, { success: true }, dEp);
  assert.equal(vm.runInContext('mode', sandbox), 'select');
  assert.match(getEl('foot').innerText, /Pose updated to \(1\.25, 2\.50/);

  // U10: res.error fallback in silentToast modal handlers
  getEl('robot_modal').open = true;
  vm.runInContext(`robotModalEpoch = 3;`, sandbox);
  sandbox.applyRobotSaveRes({ success: false, error: 'Bad host' }, 'r2', 3);
  assert.equal(getEl('robot_dlg_status').innerText, 'Bad host');
  sandbox.applyAutoCalRes({ success: false, error: 'Auto err' });
  assert.equal(getEl('cal_auto_msg').innerText, 'Auto err');
});

test('Auto-calibration status polling/cancel, robot switch floor unlock, tuning disable, and stale commit refresh', async () => {
  const hits = [];
  let autoStatusResp = { active: true, message: 'Phase 2 walls...' };
  let activateResp = { success: true, active_robot: 'r2', robot: { id: 'r2', name: 'B2', default_floor: 'main' }, robots: [{ id: 'default', name: 'B1' }, { id: 'r2', name: 'B2', default_floor: 'main' }], models: [], tuning_schema: [] };
  const { sandbox, getEl } = loadAppSandbox(async (url) => {
    hits.push(url);
    if (url === 'api/calibration/auto_start') return { ok: true, status: 200, json: async () => ({ success: true, status: { message: 'Started' } }) };
    if (url === 'api/calibration/auto_stop') return { ok: true, status: 200, json: async () => ({ success: true }) };
    if (url === 'api/calibration/auto_status') return { ok: true, status: 200, json: async () => autoStatusResp };
    if (url === 'api/calibration') return { ok: true, status: 200, json: async () => ({ active: false, saved: { chassis_shape: 'd_shape' }, draft: {} }) };
    if (url === 'api/meta') return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] }) };
    if (url === 'api/floors') return { ok: true, status: 200, json: async () => ({ active_floor: 'main', floors: [{ id: 'main', name: 'Main' }] }) };
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [], room_dividers: [] }) };
    if (url === 'api/robots') return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'B1', tuning: { lane_spacing_m: 0.19 } }, { id: 'r2', name: 'B2', tuning: {} }], models: [], tuning_schema: [{ key: 'lane_spacing_m', label: 'Lane', group: 'planning', type: 'float', unit: 'm', min: 0.1, max: 0.4, step: 0.01, default: 0.19 }] }) };
    if (url === 'api/robots/r2/activate') return { ok: activateResp.success !== false, status: activateResp.success === false ? 409 : 200, json: async () => activateResp };
    if (url.endsWith('/tuning')) return { ok: true, status: 200, json: async () => ({ success: true, tuning: { lane_spacing_m: 0.19 }, model_defaults: { lane_spacing_m: 0.19 }, tuning_schema: [{ key: 'lane_spacing_m', label: 'Lane', group: 'planning', type: 'float', unit: 'm', min: 0.1, max: 0.4, step: 0.01, default: 0.19 }] }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });

  // Cancelling auto-cal keeps polling auto_status instead of reverting to idle manual calibration
  getEl('calib_modal').open = true;
  await sandbox.startAutoCalAll();
  hits.length = 0;
  await sandbox.cancelCalib();
  assert.equal(vm.runInContext('autoCalActive', sandbox), true);
  assert.ok(hits.includes('api/calibration/auto_status'));
  assert.ok(!hits.includes('api/calibration'));

  // Terminal error on active:false is preserved instead of overwritten with Ready
  autoStatusResp = { active: false, phase: 'error', message: 'Auto-cal failed', error: 'Wall lost' };
  await sandbox.refreshCalib();
  assert.equal(vm.runInContext('autoCalActive', sandbox), false);
  assert.equal(getEl('cal_auto_msg').innerText, 'Wall lost');
  assert.equal(getEl('calib_status').innerText, 'Wall lost');

  // HTTP 200 driver error clears autoCalActive and renders error color
  await sandbox.startAutoCalAll();
  autoStatusResp = { success: false, message: 'Driver error: timeout' };
  await sandbox.refreshCalib();
  assert.equal(vm.runInContext('autoCalActive', sandbox), false);
  assert.equal(getEl('calib_status').style.color, 'var(--calib-err)');

  // Reopening calibration modal adopts active auto-cal state from api/calibration
  sandbox.renderCalibData({ active: false, auto_cal_active: true, auto_cal: { active: true, message: 'Phase 3 odom' }, saved: {}, draft: {} });
  assert.equal(vm.runInContext('autoCalActive', sandbox), true);
  assert.equal(getEl('cal_auto_msg').innerText, 'Phase 3 odom');

  // Switching robots unlocks default floor selector even if a PATCH was in flight
  vm.runInContext(`meta = { width: 100, height: 100, resolution: 0.05, origin: [0,0,0] }; robotsData = { active_robot: 'default', robots: [{ id: 'default', name: 'B1' }, { id: 'r2', name: 'B2' }], models: [], tuning_schema: [] };`, sandbox);
  getEl('robot_default_floor').disabled = true;
  await sandbox.switchRobot('r2');
  assert.equal(getEl('robot_default_floor').disabled, false);

  // Failed robot activation preserves pre-existing floorReloadDirty flag
  vm.runInContext(`robotsData.active_robot = 'default'; floorReloadDirty = true;`, sandbox);
  activateResp = { success: false, message: 'Busy' };
  await sandbox.switchRobot('r2');
  assert.equal(vm.runInContext('floorReloadDirty', sandbox), true);

  // syncButtonStates keeps tuning controls disabled while a tuning operation is active
  await sandbox.openTuningModal();
  vm.runInContext('tuningBusy = true;', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_tuning_save').disabled, true);
  assert.equal(getEl('tn_rst_lane_spacing_m').disabled, true);
  vm.runInContext('tuningBusy = false;', sandbox);

  // Closing robot dialog mid-flight still refreshes robotsData after committed success
  vm.runInContext('robotModalEpoch = 10;', sandbox);
  sandbox.applyRobotSaveRes({ success: true, active_robot: 'default', robots: [{ id: 'default', name: 'B1' }, { id: 'r3', name: 'B3' }], models: [], tuning_schema: [] }, '', 9);
  assert.equal(vm.runInContext('robotsData.robots.length', sandbox), 2);
});

test('Calibration modal close preserves active calibration lock, robot mutations guard active robot, cancel poll recovers, and modal focus restores', async () => {
  const html = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(html, /id="btn_calib_cancel"[^>]*>Cancel Calibration</);

  let robotsResp = { active_robot: 'default', robots: [{ id: 'default', name: 'B1', tuning: {} }], models: [], tuning_schema: [] };
  const { sandbox, getEl, doc } = loadAppSandbox(async (url) => {
    if (url === 'api/robots') return { ok: true, status: 200, json: async () => robotsResp };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });

  // Closing calibration modal keeps activeCalibFlag/autoCalActive locked until next poll confirms idle
  getEl('calib_modal').open = true;
  vm.runInContext('activeCalibFlag = true; autoCalActive = true; st = { nav_state: "standby", status: { engaged: false }, mission: { state: "idle" } };', sandbox);
  sandbox.closeCalib();
  assert.equal(vm.runInContext('activeCalibFlag', sandbox), true);
  assert.equal(vm.runInContext('autoCalActive', sandbox), true);
  assert.equal(vm.runInContext('isCalibOn()', sandbox), true);
  vm.runInContext('activeCalibFlag = false; autoCalActive = false;', sandbox);

  // syncDeleteOpLock disables quiet remap, onboard map, and draw save controls
  vm.runInContext('deleteOpInFlight = true; syncDeleteOpLock();', sandbox);
  assert.equal(getEl('btn_quiet_remap').disabled, true);
  assert.equal(getEl('btn_onboard_map').disabled, true);
  assert.equal(getEl('draw_save_btn').disabled, true);
  vm.runInContext('deleteOpInFlight = false;', sandbox);

  // Driver busy auto_cal state keeps calibration badge and lock active
  vm.runInContext('st = { nav_state: "nav", status: { engaged: true, busy: "auto_cal" }, mission: { state: "idle" } };', sandbox);
  assert.equal(sandbox.isCalibOn(), true);
  assert.deepEqual(Array.from(sandbox.modeHeaderBadge()), ['Calibrating', 'warn']);

  // Stale robot save response for another active robot does not overwrite robotsData
  vm.runInContext('robotsData = { active_robot: "r2", robots: [{ id: "r2", name: "B2" }], models: [], tuning_schema: [] };', sandbox);
  sandbox.applyRobotSaveRes({ success: true, active_robot: 'default', robots: [{ id: 'default', name: 'B1' }], models: [], tuning_schema: [] }, 'default', 0);
  assert.equal(vm.runInContext('robotsData.active_robot', sandbox), 'r2');

  // Transient auto_status poll error recovers to cancelling message when poll resumes
  vm.runInContext('calibCancelPending = true; calibPollErrShown = true;', sandbox);
  sandbox.renderAutoCalStatus({ active: true, message: 'Phase 1 spin...' });
  assert.equal(vm.runInContext('calibPollErrShown', sandbox), false);
  assert.equal(getEl('calib_status').innerText, 'Cancelling calibration...');

  // fallbackFocusEl respects open tuning and robot modals
  getEl('tuning_modal').open = true;
  assert.equal(sandbox.fallbackFocusEl(), getEl('btn_tuning_close'));
  getEl('tuning_modal').open = false;
  getEl('robot_modal').open = true;
  assert.equal(sandbox.fallbackFocusEl(), getEl('rd_cancel'));
  getEl('robot_modal').open = false;

  // openTuningModal shows toast when no robot profiles load
  robotsResp = { active_robot: '', robots: [], models: [], tuning_schema: [] };
  await sandbox.openTuningModal();
  assert.match(getEl('toast_txt').innerText, /Unable to load robot profiles/i);
  void doc;
});

test('Auto-cal cancel routing, preset reset confirm, robot switch telemetry reset, tuning load guard, and calibration lock hint', async () => {
  const calls = [];
  let confirmAns = false;
  let tuningFail = false;
  const ctx = loadAppSandbox(async (url, opts) => {
    calls.push({ url, method: opts?.method || 'GET' });
    if (url === 'api/robots') return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Slugo', model: 'neato_d3_d7', tuning: {} }, { id: 'r2', name: 'Upstairs', model: 'generic_round', tuning: {} }], models: [], tuning_schema: [{ key: 'lane_spacing_m', label: 'Lane Spacing', group: 'planning', type: 'float', unit: 'm', min: 0.12, max: 0.35, step: 0.005, default: 0.19 }] }) };
    if (url === 'api/robots/default/tuning' && tuningFail) return { ok: false, status: 500, json: async () => ({ error: 'boom' }) };
    return { ok: true, status: 200, json: async () => ({ success: true, status: { active: false } }) };
  });
  const { sandbox, getEl } = ctx;
  sandbox.uiConfirm = async () => confirmAns;

  // cancelCalib routes to auto_stop when driver reports auto_cal busy before hydration
  vm.runInContext('autoCalActive = false; st = { nav_state: "nav", status: { engaged: true, busy: "auto_cal" }, mission: { state: "idle" } };', sandbox);
  await sandbox.cancelCalib();
  assert.ok(calls.some((c) => c.url === 'api/calibration/auto_stop'));

  // Edit robot preset change aborts PATCH when user declines confirmation
  calls.length = 0;
  vm.runInContext('robotsData = { active_robot: "default", robots: [{ id: "default", name: "Slugo", model: "neato_d3_d7" }], models: [], tuning_schema: [] }; robotEditId = "default";', sandbox);
  getEl('rd_model').value = 'generic_round';
  getEl('rd_name').value = 'Slugo';
  getEl('rd_host').value = '10.0.0.2';
  await sandbox.saveRobotModal();
  assert.equal(calls.filter((c) => c.method === 'PATCH').length, 0);
  confirmAns = true;
  await sandbox.saveRobotModal();
  assert.equal(calls.filter((c) => c.method === 'PATCH').length, 1);

  // resetRobotTelemetryState clears stale fault/battery and syncRobotTitle updates header/title
  vm.runInContext('st = { error_state: { code: "E1" }, last_known_fuel_pct: 55, nav_state: "nav", status: { engaged: true }, mission: { state: "running" } };', sandbox);
  sandbox.resetRobotTelemetryState();
  assert.equal(vm.runInContext('st.error_state', sandbox), null);
  assert.equal(vm.runInContext('st.last_known_fuel_pct', sandbox), null);
  assert.equal(vm.runInContext('st.nav_state', sandbox), 'standby');
  sandbox.syncRobotTitle({ name: 'Upstairs' });
  assert.equal(sandbox.document.title, 'Upstairs');
  assert.equal(getEl('app_title').textContent, 'Upstairs Control');

  // openTuningModal disables save/reset on failed fetch and displays neutral default hint
  tuningFail = true;
  await sandbox.openTuningModal();
  assert.equal(getEl('btn_tuning_save').disabled, true);
  assert.equal(getEl('btn_tuning_reset_all').disabled, true);
  assert.equal(sandbox.tuningDefLabel({ key: 'lane_spacing_m', default: 0.19 }, {}), 'def: —');

  // syncCalibButtons enables Auto-Calibrate All when engaged & idle and shows explanatory hint
  getEl('calib_modal').open = true;
  vm.runInContext('activeCalibFlag = false; autoCalActive = false; calibLoading = false; calibActionsInFlight = 0; calibPreserveErr = false; calibPollErrShown = false; st = { nav_state: "standby", stack_mode: "nav", status: { engaged: true }, mission: { state: "idle" } };', sandbox);
  sandbox.syncCalibButtons(true);
  assert.equal(getEl('btn_cal_auto_all').disabled, false);
  assert.equal(getEl('btn_cal_fw').disabled, true);
  assert.match(getEl('calib_status').innerText, /Auto-Calibrate All/i);

  // Saved summary prefix and busy robot button locking
  assert.match(sandbox.formatCalibUserSummary({ chassis_shape: 'd_shape', wheel_base_m: 0.2555, d_half_w: 0.168 }), /^Saved: D-shape/);
  vm.runInContext('robotsData = { active_robot: "default", robots: [{ id: "default" }, { id: "r2" }], models: [], tuning_schema: [] };', sandbox);
  sandbox.syncFloorSelectLock({ active: true, stopping: false, inMap: false, docking: false, calibOn: false });
  assert.equal(getEl('btn_robot_del').disabled, true);
  assert.equal(getEl('btn_robot_edit').disabled, true);

  // cal_model_select change does not dirty manual calibration; Enter in draw_name saves polygon
  sandbox.bindCalibDirtyInputs();
  vm.runInContext('calibManualDirty = false;', sandbox);
  getEl('cal_model_select')._emit('change');
  assert.equal(vm.runInContext('calibManualDirty', sandbox), false);
  let finished = false;
  sandbox.finishPoly = async () => { finished = true; };
  vm.runInContext('mode = "draw_ko"; polyPts = [[0,0],[1,0],[1,1]];', sandbox);
  sandbox.handleDrawKey({ key: 'Enter', target: { id: 'draw_name', tagName: 'INPUT' }, preventDefault() {} });
  assert.equal(finished, true);
});

test('Calibration errors persist past lock hints, tuning inputs disable cleanly, menu height clamps, edit guards missing profile, and stale auto-start is ignored', async () => {
  let autoStartResolve = null;
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/calibration/auto_start') return new Promise((resolve) => { autoStartResolve = resolve; });
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;

  // Calibration error paths set calibPreserveErr so syncCalibBlockedHint cannot overwrite #calib_status
  getEl('calib_modal').open = true;
  vm.runInContext('st = { nav_state: "standby", stack_mode: "nav", status: { engaged: true }, mission: { state: "idle" } }; calibBlockedHintShown = true;', sandbox);
  sandbox.applyAutoCalRes({ success: false, message: 'Battery too low' });
  assert.equal(vm.runInContext('calibPreserveErr', sandbox), true);
  sandbox.syncCalibButtons(true);
  assert.equal(getEl('calib_status').innerText, 'Battery too low');
  sandbox.clearCalibFlags();
  assert.equal(vm.runInContext('calibBlockedHintShown', sandbox), false);
  vm.runInContext('calibModalEpoch = 1; calibLoadSeq = 1;', sandbox);
  await sandbox.finishCalibSaveRes({ success: false, message: 'Bad geom' }, 'ok', 'fail', 1, 1, false);
  assert.equal(vm.runInContext('calibPreserveErr', sandbox), true);
  sandbox.syncCalibButtons(true);
  assert.equal(getEl('calib_status').innerText, 'Bad geom');
  sandbox.renderFreshCalibSave({ status: { active: false, draft: {} } }, 'Saved.');
  assert.equal(vm.runInContext('calibPreserveErr', sandbox), false);

  // syncTuningButtons disables inputs and renderTuningModal omits empty groups
  vm.runInContext('robotsData = { active_robot: "default", robots: [{ id: "default", name: "R1" }], models: [], tuning_schema: [{ key: "lane_spacing_m", label: "Lane", group: "planning", type: "float", min: 0.1, max: 0.3, step: 0.01, default: 0.19 }] }; tuningLoaded = false;', sandbox);
  sandbox.syncTuningButtons(false);
  assert.equal(getEl('tn_lane_spacing_m').disabled, true);
  sandbox.renderTuningModal({}, {});
  assert.equal(getEl('tuning_body').children.length, 1);

  // applyMenuOffset clamps dropdown maxHeight using trigger rect.bottom
  sandbox.window = { innerWidth: 390, innerHeight: 500 };
  const fakeBody = { style: {}, getBoundingClientRect: () => ({ width: 220 }) };
  sandbox.applyMenuOffset(fakeBody, { left: 20, right: 370, bottom: 140 });
  assert.equal(fakeBody.style.maxHeight, '348px');

  // btn_robot_edit disabled when no robot profile exists
  vm.runInContext('robotsData = { active_robot: "", robots: [], models: [], tuning_schema: [] }; robotActionsBusy = false;', sandbox);
  sandbox.syncRobotActionButtons();
  assert.equal(getEl('btn_robot_edit').disabled, true);
  assert.equal(getEl('btn_robot_edit').title, 'Robot profiles unavailable');

  // startAutoCalAll ignores stale response after calibActionSeq advances (e.g. concurrent cancel)
  vm.runInContext('calibModalEpoch = 2; calibActionSeq = 0; autoCalActive = false; activeCalibFlag = false;', sandbox);
  const startP = sandbox.startAutoCalAll();
  vm.runInContext('calibActionSeq++;', sandbox);
  autoStartResolve({ ok: true, status: 200, json: async () => ({ success: true, message: 'Started' }) });
  await startP;
  assert.equal(vm.runInContext('autoCalActive', sandbox), false);
});

test('Startup retries robots until loaded or 404, default floor select locks cleanly, auto-cal completion and cancel errors persist', async () => {
  let robotFails = 1;
  let robotStatus = 500;
  let robotCalls = 0;
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/robots') {
      robotCalls++;
      if (robotFails-- > 0) return { ok: false, status: robotStatus, json: async () => ({ error: 'fail' }) };
      return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'R1', default_floor: 'main' }], models: [], tuning_schema: [] }) };
    }
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;

  // ensureStartupLoaded retries loadRobots after transient 500, and stops on 404
  vm.runInContext('metaLoaded = true; zonesLoaded = true; floorsLoaded = true; robotsLoaded = false;', sandbox);
  await sandbox.ensureStartupLoaded();
  assert.equal(vm.runInContext('robotsLoaded', sandbox), false);
  vm.runInContext('robotsRetryAfter = 0;', sandbox);
  await sandbox.ensureStartupLoaded();
  assert.equal(vm.runInContext('robotsLoaded', sandbox), true);
  assert.equal(robotCalls, 2);
  robotFails = 1; robotStatus = 404;
  vm.runInContext('robotsLoaded = false;', sandbox);
  await sandbox.ensureStartupLoaded();
  assert.equal(vm.runInContext('robotsLoaded', sandbox), true);

  // robot_default_floor disabled when no active robot or busy
  vm.runInContext('robotsData = { active_robot: "", robots: [], models: [], tuning_schema: [] };', sandbox);
  sandbox.syncRobotActionButtons();
  assert.equal(getEl('robot_default_floor').disabled, true);
  vm.runInContext('robotsData = { active_robot: "default", robots: [{ id: "default", name: "R1" }], models: [], tuning_schema: [] }; robotActionsBusy = true;', sandbox);
  sandbox.syncRobotActionButtons();
  assert.equal(getEl('robot_default_floor').disabled, true);

  // Auto-cal completion message persists past syncCalibBlockedHint(true)
  getEl('calib_modal').open = true;
  vm.runInContext('robotActionsBusy = false; autoCalActive = true; activeCalibFlag = false; calibLoading = false; calibActionsInFlight = 0; calibPreserveErr = false; calibPollErrShown = false; st = { nav_state: "standby", stack_mode: "nav", status: { engaged: true }, mission: { state: "idle" } };', sandbox);
  sandbox.finishAutoCalStatus({ active: false, phase: 'done', message: 'Calibration complete.' });
  assert.equal(vm.runInContext('calibPreserveStatus', sandbox), true);
  sandbox.syncCalibButtons(true);
  assert.equal(getEl('calib_status').innerText, 'Calibration complete.');

  // Failed auto_stop error persists across subsequent running auto_status polls
  vm.runInContext('calibPreserveErr = true; calibCancelPending = false;', sandbox);
  getEl('calib_status').innerText = 'ERROR: Cancel failed';
  sandbox.applyAutoCalStatusText({ active: true, message: 'Still spinning' }, 'Still spinning', false);
  assert.equal(getEl('calib_status').innerText, 'ERROR: Cancel failed');
});

test('Poll retries robots list, calib preserve status resets cleanly, auto-cal surfaces active errors, and default floor restores focus', async () => {
  let robotCalls = 0;
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/robots') {
      robotCalls++;
      return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'R1', default_floor: 'main' }], models: [], tuning_schema: [] }) };
    }
    if (url === 'api/robots/default') {
      return { ok: true, status: 200, json: async () => ({ success: true, active_robot: 'default', robots: [{ id: 'default', name: 'R1', default_floor: 'upstairs' }], models: [], tuning_schema: [] }) };
    }
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;

  // fetchAndApplyState retries loadRobots even after startupDataReady() is true
  vm.runInContext('metaLoaded = true; zonesLoaded = true; floorsLoaded = true; robotsLoaded = false;', sandbox);
  await sandbox.syncStartupLists();
  assert.equal(robotCalls, 1);
  assert.equal(vm.runInContext('robotsLoaded', sandbox), true);

  // syncCalibPreserveStatus clears stale flag on non-preserved render and refuses to set on error
  vm.runInContext('calibPreserveStatus = true; calibPreserveErr = false;', sandbox);
  sandbox.syncCalibPreserveStatus({ error: '' }, {});
  assert.equal(vm.runInContext('calibPreserveStatus', sandbox), false);
  vm.runInContext('calibPreserveErr = true;', sandbox);
  sandbox.syncCalibPreserveStatus({ error: '' }, { preserveStatus: true });
  assert.equal(vm.runInContext('calibPreserveStatus', sandbox), false);
  vm.runInContext('calibPreserveErr = false;', sandbox);
  sandbox.syncCalibPreserveStatus({ error: 'boom' }, { preserveStatus: true });
  assert.equal(vm.runInContext('calibPreserveStatus', sandbox), false);

  // renderAutoCalStatus prefers data.error even while active: true
  vm.runInContext('calibPreserveErr = false; calibCancelPending = false;', sandbox);
  sandbox.renderAutoCalStatus({ active: true, error: 'Sensor timeout', message: 'Running...' });
  assert.equal(getEl('cal_auto_msg').innerText, 'Sensor timeout');
  assert.equal(getEl('calib_status').innerText, 'Sensor timeout');

  // updateRobotDefaultFloor restores focus to #robot_default_floor after completion
  vm.runInContext('activeCalibFlag = false; autoCalActive = false; robotActionsBusy = false;', sandbox);
  const sel = getEl('robot_default_floor');
  let focused = false;
  sel.focus = () => { focused = true; sandbox.document.activeElement = sel; };
  sandbox.document.activeElement = sel;
  vm.runInContext('robotsData = { active_robot: "default", robots: [{ id: "default", name: "R1", default_floor: "main" }], models: [], tuning_schema: [] };', sandbox);
  const floorP = sandbox.updateRobotDefaultFloor('upstairs');
  sandbox.document.activeElement = sandbox.document.body;
  await floorP;
  assert.equal(focused, true);

  // styles.css gives mobile tuning modal checkboxes an enlarged touch target
  const css = fs.readFileSync(path.join(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(css, /\.tuning-row input\[type="checkbox"\]\{width:44px;height:44px;min-width:44px;min-height:44px;margin:0\}/);
  assert.match(css, /\.tuning-row input\[type="number"\],\.tuning-row select\{width:100%\}/);
});

test('Calibration errors override preserveStatus and cancel state, auto_start handles already active, menu escape keeps focus, model select stays dirty, and robots load backs off', async () => {
  let robotCalls = 0;
  let robotShouldFail = false;
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/robots') {
      robotCalls++;
      if (robotShouldFail) return { ok: false, status: 500, json: async () => ({ error: 'db down' }) };
      return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'R1', model: 'neato_d3_d7', default_floor: 'main' }], models: [{ id: 'neato_d3_d7', name: 'Neato' }, { id: 'generic_round', name: 'Round' }], tuning_schema: [] }) };
    }
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;

  // shouldKeepCalibStatus returns false on c.error even when preserveStatus is true, and preserves calibPreserveErr
  vm.runInContext('calibPollErrShown = false; calibPreserveErr = false;', sandbox);
  assert.equal(sandbox.shouldKeepCalibStatus({ error: 'Encoder fault', active: false }, { preserveStatus: true }), false);
  sandbox.syncCalibStatusIfKept({ error: 'Encoder fault', active: false }, { preserveStatus: true });
  assert.equal(vm.runInContext('calibPreserveErr', sandbox), true);

  // applyAutoCalStatusText surfaces data.error even while cancel is pending
  vm.runInContext('calibPreserveErr = false; calibCancelPending = true;', sandbox);
  sandbox.applyAutoCalStatusText({ active: true, error: 'Bumper fault', message: 'Stopping...' }, 'Bumper fault', false);
  assert.equal(getEl('calib_status').innerText, 'Bumper fault');

  // applyAutoCalRes prefers res.status.error and polls when already active
  vm.runInContext('autoCalActive = false; activeCalibFlag = false;', sandbox);
  sandbox.applyAutoCalRes({ success: false, status: { error: 'Battery low', message: 'Idle' } });
  assert.equal(getEl('calib_status').innerText, 'Battery low');
  sandbox.applyAutoCalRes({ success: false, status: { active: true, message: 'Already running' } });
  assert.equal(vm.runInContext('autoCalActive', sandbox), true);
  assert.equal(vm.runInContext('calibPreserveErr', sandbox), false);

  // closeOneMenu focuses summary on Escape while robot default floor PATCH is in flight
  let sumFocused = false;
  const menu = getEl('menu_robot');
  menu.open = true;
  menu.contains = () => false;
  menu.querySelector = () => ({ focus: () => { sumFocused = true; } });
  sandbox.document.activeElement = sandbox.document.body;
  vm.runInContext('defaultFloorInFlight = true;', sandbox);
  sandbox.closeOneMenu('menu_robot');
  assert.equal(menu.open, false);
  assert.equal(sumFocused, true);

  // cal_model_select dirtiness blocks model reset without dirtying manual inputs
  getEl('calib_modal').open = true;
  vm.runInContext('calibManualDirty = false; calibModelDirty = true;', sandbox);
  assert.equal(sandbox.canSyncCalibModelSelect(), false);
  vm.runInContext('calibModelDirty = false;', sandbox);
  assert.equal(sandbox.canSyncCalibModelSelect(), true);

  // loadRobots records banner error, backs off poll retries, and resets on retry
  robotShouldFail = true;
  vm.runInContext('metaLoaded = true; zonesLoaded = true; floorsLoaded = true; robotsLoaded = false; robotsRetryAfter = 0;', sandbox);
  await sandbox.syncStartupLists();
  assert.equal(robotCalls, 1);
  assert.match(vm.runInContext('robotsLoadErr', sandbox), /db down/);
  await sandbox.syncStartupLists();
  assert.equal(robotCalls, 1); // backed off
  robotShouldFail = false;
  vm.runInContext('robotsRetryAfter = 0;', sandbox);
  await sandbox.syncStartupLists();
  assert.equal(robotCalls, 2);
  assert.equal(vm.runInContext('robotsLoadErr', sandbox), '');
  assert.equal(vm.runInContext('robotsLoaded', sandbox), true);
});

test('Post-startup robots error retries on Retry/poll, malformed robots payload errors, details summary focus works, auto_start errors surface, cancel relocates focus, and manual save keeps model select dirty', async () => {
  let robotMode = 'ok';
  let robotCalls = 0;
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/robots') {
      robotCalls++;
      if (robotMode === 'fail') return { ok: false, status: 500, json: async () => ({ error: 'robots down' }) };
      if (robotMode === 'bad') return { ok: true, status: 200, json: async () => ({}) };
      return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'R1', model: 'neato_d3_d7', default_floor: 'main' }], models: [{ id: 'neato_d3_d7', name: 'Neato' }], tuning_schema: [] }) };
    }
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;

  // Post-startup loadRobots() failure retries even when robotsLoaded === true
  vm.runInContext('metaLoaded = true; zonesLoaded = true; floorsLoaded = true; robotsLoaded = true; robotsRetryAfter = 0;', sandbox);
  robotMode = 'fail';
  await sandbox.loadRobots();
  assert.match(vm.runInContext('robotsLoadErr', sandbox), /robots down/);
  assert.equal(sandbox.needsRobotsReload(), false); // backed off
  vm.runInContext('robotsRetryAfter = 0;', sandbox);
  assert.equal(sandbox.needsRobotsReload(), true);
  robotMode = 'bad';
  await sandbox.syncStartupLists();
  assert.equal(robotCalls, 2);
  assert.match(vm.runInContext('robotsLoadErr', sandbox), /invalid response/);
  robotMode = 'ok';
  vm.runInContext('robotsRetryAfter = 0;', sandbox);
  await sandbox.syncStartupLists();
  assert.equal(vm.runInContext('robotsLoadErr', sandbox), '');
  assert.equal(vm.runInContext('robotsLoaded', sandbox), true);

  // Real DOM nesting: <summary> inside closed <details> is NOT hidden; outermost closed <details> summary wins
  const outer = { tagName: 'DETAILS', open: false, parentElement: null, hidden: false, style: {} };
  const outerSum = { tagName: 'SUMMARY', parentElement: outer, hidden: false, style: {}, disabled: false, closest: (sel) => (sel.includes('details:not([open])') ? outer : null) };
  const inner = { tagName: 'DETAILS', open: false, parentElement: outer, hidden: false, style: {} };
  const innerBtn = { tagName: 'BUTTON', parentElement: inner, hidden: false, style: {}, disabled: true };
  outer.querySelector = (q) => (q === ':scope > summary' ? outerSum : outerSum);
  inner.querySelector = () => ({ tagName: 'SUMMARY', parentElement: inner });
  assert.equal(sandbox.isElHidden(outerSum), false);
  assert.equal(sandbox.closedDetailsSummary(innerBtn), outerSum);

  // applyAutoCalRes treats error fields as errors even with active:true or success:true
  vm.runInContext('autoCalActive = false; activeCalibFlag = false; calibPreserveErr = false;', sandbox);
  sandbox.applyAutoCalRes({ success: true, status: { active: false, error: 'Not enough room' } });
  assert.equal(vm.runInContext('calibPreserveErr', sandbox), true);
  assert.equal(vm.runInContext('autoCalActive', sandbox), false);
  sandbox.applyAutoCalRes({ success: false, status: { active: true, error: 'Bumper fault' } });
  assert.equal(vm.runInContext('calibPreserveErr', sandbox), true);
  assert.equal(vm.runInContext('autoCalActive', sandbox), true);

  // syncCalibButtons relocates focus off #btn_calib_cancel before hiding/disabling it
  const cancelBtn = getEl('btn_calib_cancel');
  const closeBtn = getEl('btn_calib_close');
  let closeFocused = false;
  closeBtn.focus = () => { closeFocused = true; sandbox.document.activeElement = closeBtn; };
  sandbox.document.activeElement = cancelBtn;
  vm.runInContext('activeCalibFlag = false; autoCalActive = false; calibLoading = false; calibActionsInFlight = 0; st = { calib_active: false };', sandbox);
  sandbox.syncCalibButtons(false);
  assert.equal(closeFocused, true);
  assert.equal(cancelBtn.hidden, true);

  // menuHadClosingFocus rescues orphaned body focus during robotActionsBusy / floorSwitchInFlight
  const rMenu = getEl('menu_robot');
  rMenu.contains = () => false;
  sandbox.document.activeElement = sandbox.document.body;
  vm.runInContext('defaultFloorInFlight = false; robotActionsBusy = true; floorSwitchInFlight = false;', sandbox);
  assert.equal(sandbox.menuHadClosingFocus('menu_robot', rMenu), true);
  vm.runInContext('robotActionsBusy = false; floorSwitchInFlight = true;', sandbox);
  assert.equal(sandbox.menuHadClosingFocus('menu_mapping', rMenu), true);
  vm.runInContext('floorSwitchInFlight = false;', sandbox);
  assert.equal(sandbox.menuHadClosingFocus('menu_robot', rMenu), false);

  // renderFreshCalibSave keeps calibModelDirty when resetModel=false (manual save)
  vm.runInContext('calibManualDirty = true; calibModelDirty = true;', sandbox);
  sandbox.renderFreshCalibSave({ status: { draft: {}, saved: {} } }, 'Manual calibration saved.', false);
  assert.equal(vm.runInContext('calibManualDirty', sandbox), false);
  assert.equal(vm.runInContext('calibModelDirty', sandbox), true);

  // applyFloorsResponse clears stale #api_banner immediately when startupLoadError clears
  getEl('api_banner').hidden = false;
  vm.runInContext('metaLoaded = true; zonesLoaded = true; startupLoadError = "boot"; pollLoadError = ""; robotsLoadErr = "";', sandbox);
  sandbox.applyFloorsResponse(getEl('floor_select'), { active_floor: 'main', floors: [{ id: 'main', name: 'Main' }] });
  assert.equal(getEl('api_banner').hidden, true);
});

test('Hidden details summary, mapping busy focus, dialog fallback focus, robots err clear, calib edit seq guards, and retry banner stability', async () => {
  let resolvePreset;
  let robotOk = true;
  let retryStep = null;
  const ctx = loadAppSandbox(async (url) => {
    if (url === 'api/calibration/preset') return new Promise((r) => { resolvePreset = r; });
    if (url === 'api/robots') {
      if (!robotOk) return { ok: false, status: 500, json: async () => ({ error: 'robots boom' }) };
      return { ok: true, status: 200, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'R1', model: 'neato_d3_d7', default_floor: 'main' }], models: [{ id: 'neato_d3_d7', name: 'Neato' }], tuning_schema: [] }) };
    }
    if (url === 'api/meta' && retryStep) { retryStep(); }
    return { ok: true, status: 200, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0], floors: [{ id: 'main', name: 'Main' }], active_floor: 'main', cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [], status: {}, mission: {} }) };
  });
  const { sandbox, getEl } = ctx;

  // <summary> of a hidden <details> is hidden; closed visible <details> summary stays visible
  const hiddenDet = { tagName: 'DETAILS', open: false, hidden: true, parentElement: null, style: {} };
  const hiddenSum = { tagName: 'SUMMARY', parentElement: hiddenDet, hidden: false, style: {}, disabled: false };
  assert.equal(sandbox.isElHidden(hiddenSum), true);
  hiddenDet.hidden = false;
  hiddenDet.style = { display: 'none' };
  assert.equal(sandbox.isElHidden(hiddenSum), true);
  hiddenDet.style = {};
  assert.equal(sandbox.isElHidden(hiddenSum), false);

  // menuControlBusy('menu_mapping') includes robotActionsBusy
  vm.runInContext('floorSwitchInFlight = false; robotActionsBusy = true;', sandbox);
  assert.equal(sandbox.menuControlBusy('menu_mapping'), true);
  vm.runInContext('robotActionsBusy = false;', sandbox);

  // uiDialogFallbackBtn skips hidden cancel button and picks #ui_dlg_ok
  const dlg = getEl('ui_dialog'), cancel = getEl('ui_dlg_cancel'), ok = getEl('ui_dlg_ok');
  dlg.open = true; cancel.hidden = true; ok.hidden = false; ok.disabled = false;
  assert.equal(sandbox.activeModalFallbackBtn(), ok);
  cancel.hidden = false; cancel.disabled = false;
  assert.equal(sandbox.activeModalFallbackBtn(), cancel);
  dlg.open = false;

  // commitRobotsData clears robotsLoadErr
  vm.runInContext('robotsLoadErr = "stale"; robotsRetryAfter = 9999999999999;', sandbox);
  sandbox.commitRobotsData({ active_robot: 'default', robots: [{ id: 'default', name: 'R1', default_floor: 'main' }], models: [], tuning_schema: [] }, false);
  assert.equal(vm.runInContext('robotsLoadErr', sandbox), '');
  assert.equal(vm.runInContext('robotsRetryAfter', sandbox), 0);

  // loadCalibModelPreset preserves in-flight manual/model edits and reports failed loadRobots()
  getEl('calib_modal').open = true;
  vm.runInContext('calibManualDirty = false; calibModelDirty = false; calibManualEditSeq = 0; calibModelEditSeq = 0;', sandbox);
  robotOk = false;
  const pPreset = sandbox.loadCalibModelPreset();
  getEl('ui_dlg_ok').onclick();
  await new Promise((r) => setTimeout(r, 0));
  vm.runInContext('calibManualDirty = true; calibManualEditSeq++; calibModelDirty = true; calibModelEditSeq++;', sandbox);
  resolvePreset({ ok: true, status: 200, json: async () => ({ success: true, status: { draft: {}, saved: {} } }) });
  await pPreset;
  assert.match(getEl('calib_status').innerText, /Failed to refresh robot list/);
  assert.equal(vm.runInContext('calibManualDirty', sandbox), true);
  assert.equal(vm.runInContext('calibModelDirty', sandbox), true);

  // In-flight edit seq prevents renderFreshCalibSave from wiping dirty flag on successful save
  robotOk = true;
  vm.runInContext('calibManualEditSeq = 5; calibModelEditSeq = 2; calibManualDirty = true; calibModelDirty = true;', sandbox);
  sandbox.renderFreshCalibSave({ status: { draft: {}, saved: {} } }, 'Saved.', true, { manSeq: 4, modSeq: 1 });
  assert.equal(vm.runInContext('calibManualDirty', sandbox), true);
  assert.equal(vm.runInContext('calibModelDirty', sandbox), true);

  // runApiRetry keeps "Retrying connection..." visible while requests resolve
  let bannerDuringFetch = '';
  getEl('api_banner').hidden = false;
  retryStep = () => { bannerDuringFetch = getEl('api_err_txt').innerText; };
  vm.runInContext('startupLoadError = "down"; metaLoaded = false; zonesLoaded = false; floorsLoaded = false; robotsLoaded = false;', sandbox);
  await sandbox.runApiRetry();
  assert.equal(bannerDuringFetch, 'Retrying connection...');
  assert.equal(vm.runInContext('apiRetryInFlight', sandbox), false);
});

test('Toast moves into open dialog modal and restores to body on close', async () => {
  const ctx = loadAppSandbox(async () => ({ ok: true, status: 200, json: async () => ({ success: true }) }));
  const { sandbox, getEl, doc } = ctx;
  const bodyKids = [];
  const modalKids = [];
  doc.body = doc.body || {};
  doc.body.appendChild = (el) => { bodyKids.push(el); el.parentElement = doc.body; };
  const dlg = getEl('tuning_modal');
  dlg.appendChild = (el) => { modalKids.push(el); el.parentElement = dlg; };
  const toast = getEl('toast_box');
  let hides = 0, shows = 0;
  toast.hidePopover = () => { hides++; };
  toast.showPopover = () => { shows++; };
  dlg.open = true;
  sandbox.showToast('Notice inside modal', 0);
  assert.equal(toast.parentElement, dlg);
  assert.equal(shows, 1);
  sandbox.showToast('Refreshed notice', 0);
  assert.ok(hides >= 1);
  assert.equal(shows, 2);
  sandbox.closeTuningModal();
  sandbox.restoreToastHost();
  assert.equal(toast.parentElement, doc.body);
  assert.equal(shows, 3);
  // Opening a modal while a toast is visible restores/moves toast into the modal
  dlg.open = true;
  sandbox.restoreToastHost();
  assert.equal(toast.parentElement, dlg);
  assert.equal(shows, 4);
});

test('Overlay staleness, toast focus order, preset epoch guard, and delete locking behave safely', async () => {
  const { sandbox, getEl, doc, fetches } = loadAppSandbox(async (url) => ({
    ok: true,
    status: 200,
    json: async () => (url === 'api/zones'
      ? { zones_version: 9, cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [] }
      : { success: true }),
  }));
  // refreshZones clears stale plan overlay when zones_version advances beyond overlayZonesVer
  vm.runInContext('overlayZonesVer = 5; lastZonesVer = 5; preview = { segments: [[[0,0],[1,0]]] }; manualPreview = true; st = { status: {}, mission: { state: "idle" } };', sandbox);
  await sandbox.refreshZones();
  assert.equal(vm.runInContext('preview', sandbox), null);
  assert.equal(vm.runInContext('lastZonesVer', sandbox), 9);

  // Stale preview/sim responses clear stats and update footer
  sandbox.applyPreviewResponse({ stale: true });
  assert.match(getEl('foot').innerText, /discarded/i);
  assert.equal(getEl('preview_stats').innerText, '');
  sandbox.applySimResponse({ stale: true });
  assert.match(getEl('foot').innerText, /simulation discarded/i);

  // Toast focus restoration runs AFTER showPopover()
  const events = [];
  const toast = getEl('toast_box');
  const closeBtn = getEl('btn_toast_close');
  const dlg = getEl('tuning_modal');
  doc.body = doc.body || {};
  doc.body.appendChild = (el) => { el.parentElement = doc.body; };
  dlg.appendChild = (el) => { el.parentElement = dlg; };
  toast.contains = (el) => el === closeBtn;
  toast.parentElement = doc.body;
  toast.hidden = false;
  toast.showPopover = () => { events.push('show'); };
  toast.hidePopover = () => { events.push('hide'); };
  closeBtn.focus = () => { events.push('focus'); };
  doc.activeElement = closeBtn;
  dlg.open = true;
  sandbox.restoreToastHost();
  assert.deepEqual(events.slice(-2), ['show', 'focus']);

  // loadCalibModelPreset aborts if calibModalEpoch changes while confirm dialog is open
  getEl('calib_modal').open = true;
  const pPre = sandbox.loadCalibModelPreset();
  vm.runInContext('calibModalEpoch++;', sandbox);
  getEl('ui_dlg_ok').onclick();
  await pPre;
  assert.equal(fetches.some((f) => f.url === 'api/calibration/preset'), false);

  // Updating an already-visible toast in the same host preserves #btn_toast_close focus
  events.length = 0;
  toast.parentElement = doc.body;
  dlg.open = false;
  doc.activeElement = closeBtn;
  sandbox.showToast('Updated notice', 0);
  assert.deepEqual(events.slice(-2), ['show', 'focus']);

  // Stale preview response clears existing canvas overlay immediately
  vm.runInContext('preview = { segments: [[[0,0],[1,0]]] }; manualPreview = true; simPath = [[0,0],[1,0]];', sandbox);
  sandbox.applyPreviewResponse({ stale: true });
  assert.equal(vm.runInContext('preview', sandbox), null);
  assert.equal(vm.runInContext('simPath', sandbox), null);

  // clearCalibDirtyOnSave preserves calibModelDirty unless explicitly cleared (resetCalib), and keeps it if edited mid-flight
  vm.runInContext('calibModelDirty = true; calibModelEditSeq = 3;', sandbox);
  sandbox.clearCalibDirtyOnSave({ saved: true }, 'Calibration saved', null, '', 3, false);
  assert.equal(vm.runInContext('calibModelDirty', sandbox), true);
  sandbox.clearCalibDirtyOnSave({ saved: true }, 'Reset', null, '', 2, true);
  assert.equal(vm.runInContext('calibModelDirty', sandbox), true);
  sandbox.clearCalibDirtyOnSave({ saved: true }, 'Reset', null, '', 3, true);
  assert.equal(vm.runInContext('calibModelDirty', sandbox), false);
});

test('Auto-cal stays enabled when idle awake, robot edit sends diff only, zone 404 refreshes, closed modal toasts errors', async () => {
  const fetches = [];
  const toasts = [];
  const ctx = loadAppSandbox(async (url, opts) => {
    fetches.push({ url, method: opts?.method || 'GET', body: opts?.body ? JSON.parse(opts.body) : null });
    if (url.startsWith('api/zones/keepout/') && opts?.method === 'DELETE') {
      return { ok: false, status: 404, json: async () => ({ success: false, message: 'Keep-out not found' }) };
    }
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => ({ cleaning_zones: [], keepout_zones: [] }) };
    if (url === 'api/robots/r1' && opts?.method === 'PATCH') {
      return { ok: true, status: 200, json: async () => ({ success: true, active_robot: 'r1', robots: [{ id: 'r1', name: 'Renamed', model: 'neato_d3_d7', host: '10.0.0.1', port: 9100, bridge_switch_entity: '', default_floor: 'main' }] }) };
    }
    if (url === 'api/calibration/manual') return { ok: false, status: 500, json: async () => ({ success: false, message: 'Save boom' }) };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  const origToast = sandbox.showToast;
  sandbox.showToast = (m, d) => { toasts.push(String(m)); return origToast(m, d); };

  // 1. Auto-Calibrate All enabled when Nav2 is awake in idle (no job); manual steps locked with sleep hint
  getEl('calib_modal').open = true;
  vm.runInContext('st = { nav_state: "idle", stack_mode: "ready", status: { engaged: false }, mission: { state: "idle" } }; calibLoading = false; activeCalibFlag = false; calibPreserveErr = false; calibPollErrShown = false; calibPreserveStatus = false;', sandbox);
  sandbox.syncCalibButtons(false);
  assert.equal(getEl('btn_cal_auto_all').disabled, false);
  assert.equal(getEl('btn_cal_fw').disabled, true);
  assert.match(getEl('calib_status').innerText, /Sleep bridge/);

  // 2. Editing only robot Name sends { name } only and keeps plan overlays; unchanged edit skips API
  vm.runInContext('robotsData = { active_robot: "r1", robots: [{ id: "r1", name: "Old", model: "neato_d3_d7", host: "10.0.0.1", port: 9100, bridge_switch_entity: "", default_floor: "main" }] }; robotEditId = "r1"; preview = { segments: [[[0,0],[1,0]]] };', sandbox);
  getEl('rd_name').value = 'Old';
  getEl('rd_model').value = 'neato_d3_d7';
  getEl('rd_host').value = '10.0.0.1';
  getEl('rd_port').value = '9100';
  getEl('rd_switch').value = '';
  getEl('rd_floor').value = 'main';
  await sandbox.saveRobotModal();
  assert.equal(fetches.filter((f) => f.url === 'api/robots/r1').length, 0);
  vm.runInContext('robotEditId = "r1";', sandbox);
  getEl('rd_name').value = 'Renamed';
  await sandbox.saveRobotModal();
  const patch = fetches.find((f) => f.url === 'api/robots/r1');
  assert.deepEqual(patch.body, { name: 'Renamed' });
  assert.ok(vm.runInContext('preview', sandbox));

  // 3. Delete 404 refreshes zones
  vm.runInContext('globalThis.uiConfirm = async () => true;', sandbox);
  await sandbox.delKeepout('ko_gone');
  assert.equal(fetches.some((f) => f.url === 'api/zones'), true);

  // 4. Closed modal error toasts user instead of silently dropping feedback
  getEl('calib_modal').open = false;
  getEl('robot_modal').open = false;
  await sandbox.finishCalibSaveRes({ success: false, message: 'Save boom' }, 'ok', 'fail', 0, 0, false);
  sandbox.handleRobotSaveErr({ success: false, message: 'Robot boom' }, vm.runInContext('robotModalEpoch', sandbox));
  await sandbox.finishTuningFullRes({ success: false, message: 'Tune boom' }, -1, 'ok', 'fail');
  assert.equal(toasts.includes('Save boom'), true);
  assert.equal(toasts.includes('Robot boom'), true);
  assert.equal(toasts.includes('Tune boom'), true);

  // 5. External power reflects as Docked in header (without redundant Battery suffix); btn_dock stays enabled in standby
  vm.runInContext('st = { stack_mode: "standby", nav_state: "standby", last_known_ext_pwr: 1, status: { engaged: false, ext_pwr: 0 }, mission: { state: "idle" } }; floorReloadDirty = false; floorSwitchInFlight = false; calibLoading = false; activeCalibFlag = false;', sandbox);
  assert.deepEqual(Array.from(sandbox.formatHeaderStatus({ engaged: false, ext_pwr: 0 }, null)), ['Docked', 'ok']);
  sandbox.renderHeaderBadges({ engaged: false, ext_pwr: 0, fuel_valid: true, fuel_pct: 95 }, null);
  assert.equal(getEl('badges').children[1].textContent, 'Battery: 95%');
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_dock').disabled, false);
  assert.deepEqual(Array.from(sandbox.formatHeaderStatus({ engaged: true, ext_pwr: 1 }, null)), ['Docked', 'ok']);
  vm.runInContext('st.status = { engaged: true, ext_pwr: 1 };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_dock').disabled, true);
  // Sleep Bridge enabled when nav_state === 'idle' (awake and disengaged)
  vm.runInContext('st = { stack_mode: "ready", nav_state: "idle", status: { engaged: false, ext_pwr: 0 }, mission: { state: "idle" } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_disengage').disabled, false);
  // Keepout sync warning toast & diagnostic badge (covers both keepout_sync_ok and nav2_reload_ok)
  sandbox.warnKeepoutSync({ keepout_sync_ok: false, keepout_sync_msg: 'Disk full' });
  sandbox.warnKeepoutSync({ nav2_reload_ok: false, message: 'Reload failed' });
  assert.equal(toasts.includes('Disk full'), true);
  assert.equal(toasts.includes('Reload failed'), true);
  vm.runInContext('st.last_known_charging = 1; st.last_known_ext_pwr = 0;', sandbox);
  assert.equal(sandbox.batteryStatusSuffix({ engaged: false, ext_pwr: 0 }), '');
  vm.runInContext('st.last_known_charging = 1; st.last_known_ext_pwr = null;', sandbox);
  assert.equal(sandbox.batteryStatusSuffix({ engaged: false, ext_pwr: 0 }), ' (Charging)');
  assert.deepEqual(Array.from(sandbox.formatHeaderStatus({ engaged: false, ext_pwr: 0 }, null)), ['Docked', 'ok']);
  vm.runInContext('st.last_known_charging = 1; st.last_known_ext_pwr = 1;', sandbox);
  assert.equal(sandbox.isRobotDocked({ engaged: false, passive_mapping: true, ext_pwr: 0 }), false);
  assert.equal(sandbox.batteryStatusSuffix({ engaged: false, passive_mapping: true, ext_pwr: 0, charging_active: false }), '');
  // Keepout rename triggers warnKeepoutSync on nav2_reload_ok: false
  vm.runInContext('zones.keepout_zones = [{ id: "ko1", name: "Old", polygon: [[0,0],[1,0],[1,1]] }];', sandbox);
  const origApi = sandbox.callApi;
  sandbox.callApi = async (u) => (u === 'api/zones/keepout' ? { success: true, nav2_reload_ok: false, message: 'Rename reload failed' } : { success: true });
  await sandbox.submitToggleZoneRename('keepout', 'ko1', 'New', vm.runInContext('pollEpoch', sandbox));
  sandbox.callApi = origApi;
  assert.equal(toasts.includes('Rename reload failed'), true);
  vm.runInContext('st.keepout_sync = { ok: false, message: "Mask failed" };', sandbox);
  sandbox.renderDiagnosticBadges({ engaged: false }, null);
  assert.equal(getEl('diag_badges').children.some((c) => c.textContent === 'Mask failed'), true);
  // Stale calib action toasts error and refreshes meta when saved
  sandbox.handleStaleCalibActionRes({ success: false, error: 'Calib err' });
  assert.equal(toasts.includes('Calib err'), true);
  vm.runInContext('st.stack_mode = "mapping";', sandbox);
  assert.deepEqual(Array.from(sandbox.formatHeaderStatus({ engaged: true, ext_pwr: 1 }, null)), ['Mapping', 'ok']);
  vm.runInContext('st = { stack_mode: "standby", nav_state: "standby", last_known_ext_pwr: 0, status: { engaged: false, ext_pwr: 0 }, mission: { state: "idle" } };', sandbox);
  assert.deepEqual(Array.from(sandbox.formatHeaderStatus({ engaged: false, ext_pwr: 0 }, null)), ['Standby', '']);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_dock').disabled, false);
});

test('Charging guard, sleep bridge lockouts, and mapping keepout warnings', async () => {
  const { sandbox, getEl } = loadAppSandbox(async (u) => ({
    ok: true, status: 200,
    json: async () => ({ success: true, keepout_sync_ok: false, keepout_sync_msg: `warn:${u}`, nav2_reload_ok: false }),
  }));
  const toasts = [];
  sandbox.showToast = (m) => toasts.push(String(m));
  // Stale charging_active must not show (Charging) when ext_pwr is 0
  assert.equal(sandbox.batteryStatusSuffix({ engaged: true, ext_pwr: 0, charging_active: true }), '');
  assert.equal(sandbox.batteryStatusSuffix({ engaged: true, ext_pwr: 1, charging_active: true }), ' (Charging)');
  // Sleep Bridge must be disabled while engaged during mapping, docking, calibration, or active clean
  vm.runInContext('floorSwitchInFlight = false; deleteOpInFlight = false; floorReloadDirty = false;', sandbox);
  assert.equal(sandbox.canSleepIdleBridge(true, true, { active: false, stopping: false, docking: false, calibOn: false }), false);
  assert.equal(sandbox.canSleepIdleBridge(true, false, { active: true, stopping: false, docking: false, calibOn: false }), false);
  assert.equal(sandbox.canSleepIdleBridge(true, false, { active: false, stopping: false, docking: true, calibOn: false }), false);
  assert.equal(sandbox.canSleepIdleBridge(true, false, { active: false, stopping: false, docking: false, calibOn: true }), false);
  assert.equal(sandbox.canSleepIdleBridge(true, false, { active: false, stopping: false, docking: false, calibOn: false }), true);
  // startMapping, saveMap, and stopMapping surface keepout_sync_ok: false warnings
  sandbox.loadMetaSafe = async () => true;
  sandbox.loadMeta = async () => true;
  sandbox.refreshMapImg = () => {};
  vm.runInContext('globalThis.uiConfirm = async () => true; st.stack_mode = "mapping";', sandbox);
  await sandbox.startMapping('quiet_remap');
  await sandbox.saveMap();
  await sandbox.stopMapping();
  await sandbox.runStopCleanApi(true);
  assert.equal(toasts.includes('warn:api/mapping/start'), true);
  assert.equal(toasts.includes('warn:api/mapping/save'), true);
  assert.equal(toasts.includes('warn:api/mapping/stop'), true);
  vm.runInContext('st = { stack_mode: "mapping", nav_state: "mapping", mission: { state: "idle" }, status: { engaged: true } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_save_map').disabled, false);
  // Stale non-live status.ext_pwr/charging_active ignored when !isLiveStatus(s)
  vm.runInContext('st = { stack_mode: "ready", nav_state: "idle", last_known_ext_pwr: 0, last_known_charging: 0, keepout_sync: { ok: false, message: "Corrupt zones" }, mission: { state: "idle" }, status: { engaged: false, passive_mapping: false, ext_pwr: 1, charging_active: true } };', sandbox);
  assert.equal(sandbox.isRobotDocked(vm.runInContext('st.status', sandbox)), false);
  assert.equal(sandbox.isRobotCharging(vm.runInContext('st.status', sandbox)), false);
  sandbox.renderHeaderBadges(vm.runInContext('st.status', sandbox), null);
  assert.equal(getEl('badges').children.some((c) => c.textContent === 'Keepout Unsynced'), true);
  // nav_starting locks floor/robot controls & btn_engage; active/docking locks btn_engage & btn_undock
  vm.runInContext('st = { stack_mode: "nav", nav_state: "standby", nav_starting: true, mission: { state: "idle" }, status: { engaged: false, ext_pwr: 1 } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_engage').disabled, true);
  assert.equal(getEl('floor_select').disabled, true);
  assert.equal(getEl('robot_select').disabled, true);
  vm.runInContext('st = { stack_mode: "nav", nav_state: "navigating", nav_starting: false, mission: { state: "running" }, status: { engaged: true, ext_pwr: 1 } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_undock').disabled, true);
  vm.runInContext('st.status.engaged = false; st.docking_active = true;', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_engage').disabled, true);
  // btn_save_map and btn_stop_map mutually lock via busyIds
  vm.runInContext('st = { stack_mode: "mapping", nav_state: "mapping", mission: { state: "idle" }, status: { engaged: true } }; busyIds.add("btn_save_map");', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_stop_map').disabled, true);
  assert.equal(getEl('btn_stop_clean').disabled, true);
  vm.runInContext('busyIds.delete("btn_save_map"); busyIds.add("btn_stop_map");', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_save_map').disabled, true);
  vm.runInContext('busyIds.delete("btn_stop_map");', sandbox);
  // bridgeOpBusy locks Sleep Bridge, Dock, Mapping, Auto-Cal, and Undock; deleteOpInFlight keeps draw_save_btn disabled
  vm.runInContext('st = { stack_mode: "nav", nav_state: "idle", nav_starting: true, mission: { state: "idle" }, status: { engaged: false, ext_pwr: 1 } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_disengage').disabled, true);
  assert.equal(getEl('btn_dock').disabled, true);
  assert.equal(getEl('btn_map_home').disabled, true);
  assert.equal(getEl('btn_cal_auto_all').disabled, true);
  vm.runInContext('st = { stack_mode: "nav", nav_state: "idle", nav_starting: false, undock_active: true, mission: { state: "idle" }, status: { engaged: true, ext_pwr: null, charging_active: true } };', sandbox);
  assert.equal(sandbox.missionActionFlags('idle').dockedEngaged, true);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_undock').disabled, true);
  assert.equal(getEl('btn_disengage').disabled, true);
  vm.runInContext('st.undock_active = false;', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_undock').disabled, false);
  assert.equal(sandbox.isRobotCharging({ engaged: true, ext_pwr: false, charging_active: true }), false);
  vm.runInContext('polyPts = [[0,0],[1,0],[1,1]]; mode = "draw_ko"; deleteOpInFlight = true; floorSwitchInFlight = false; floorReloadDirty = false;', sandbox);
  sandbox.syncDrawButtons();
  assert.equal(getEl('draw_save_btn').disabled, true);
  assert.equal(sandbox.guardDrawFloorReady(), false);
  vm.runInContext('deleteOpInFlight = false;', sandbox);
  // bridgeOpBusy blocks nav/pose planning; standalone navigating locks controls; lock hints stay accurate
  vm.runInContext('st = { stack_mode: "nav", nav_state: "idle", nav_starting: true, mission: { state: "idle" }, status: { engaged: false } };', sandbox);
  assert.equal(sandbox.isRobotBusyForPlan(), true);
  assert.equal(sandbox.poseCommitBlocked(), true);
  assert.match(sandbox.calibBlockedHint(false), /bridge operation/i);
  assert.match(sandbox.robotDeleteTitle(true, false), /bridge operation/i);
  assert.match(sandbox.robotEditTitle(true, true), /bridge operation/i);
  vm.runInContext('st = { stack_mode: "nav", nav_state: "navigating", nav_starting: false, mission: { state: "idle" }, status: { engaged: true } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_disengage').disabled, true);
  assert.equal(getEl('btn_clean_all').disabled, true);
  assert.equal(getEl('floor_select').disabled, true);
  assert.equal(getEl('robot_select').disabled, true);
  assert.equal(sandbox.isRobotBusyForPlan(), true);
  vm.runInContext('st = { stack_mode: "nav", nav_state: "idle", nav_starting: false, undock_active: false, mission: { state: "idle" }, status: { engaged: false } }; floorSwitchInFlight = true;', sandbox);
  assert.match(sandbox.floorDeleteTitle(true, 1), /floor reload or delete/i);
  assert.match(sandbox.robotDeleteTitle(true, false), /floor reload or delete/i);
  assert.match(sandbox.robotEditTitle(true, true), /floor reload or delete/i);
  assert.match(sandbox.floorDeleteTitle(false, 0, 1), /add another floor/i);
  vm.runInContext('floorSwitchInFlight = false; floorReloadDirty = true;', sandbox);
  assert.match(sandbox.busyLockMsg('connecting bridge'), /floor reload or delete/i);
  vm.runInContext('floorReloadDirty = false; st.keepout_sync = { ok: false, message: "bad" }; st.nav_starting = true; st.undock_active = true;', sandbox);
  sandbox.resetRobotTelemetryState();
  assert.equal(vm.runInContext('st.nav_starting', sandbox), false);
  assert.equal(vm.runInContext('st.undock_active', sandbox), false);
  assert.equal(vm.runInContext('st.keepout_sync.ok', sandbox), true);
  vm.runInContext('activeCalibFlag = true; st = { stack_mode: "standby", nav_state: "standby", mission: { state: "idle" }, status: {} };', sandbox);
  assert.equal(sandbox.isRobotBusyForPlan(), true);
  vm.runInContext('activeCalibFlag = false; st = { stack_mode: "nav", nav_state: "navigating", mission: { state: "idle" }, status: { engaged: true } };', sandbox);
  assert.equal(sandbox.isRobotBusyForNav(), false);
  assert.equal(sandbox.isRobotBusyForPlan(), true);
  vm.runInContext('deleteOpInFlight = true;', sandbox);
  assert.equal(sandbox.poseCommitBlocked(), true);
  sandbox.syncButtonStates();
  assert.match(getEl('btn_dock').title, /floor reload or delete/i);
  vm.runInContext('deleteOpInFlight = false; st = { stack_mode: "standby", nav_state: "standby", mission: { state: "idle" }, status: { engaged: false, ext_pwr: 1 } };', sandbox);
  sandbox.syncButtonStates();
  assert.match(getEl('btn_undock').title, /connect bridge first/i);
  assert.match(getEl('btn_disengage').title, /already in standby/i);
  assert.match(getEl('btn_pause_resume').title, /start a cleaning mission/i);
  assert.equal(sandbox.handleStopDockError({ docking: false, dock_error: 'Dock refused', disengaged: true, message: 'Bridge asleep' }, false), true);
  assert.match(getEl('foot').innerText, /Bridge asleep — Dock refused/);
  assert.equal(sandbox.formatFailMsg('api/stop', { success: false, message: 'Driver error', docking: false, dock_error: 'busy' }), 'Driver error — busy');
  vm.runInContext('busyIds.add("btn_dock");', sandbox);
  assert.equal(sandbox.dockBtnTitle({ docking: false, dockedEngaged: false }, true), 'Returning to dock...');
  vm.runInContext('busyIds.delete("btn_dock");', sandbox);
  assert.equal(sandbox.floorDeleteTitle(false, 0, 0, false), 'Floor list unavailable');
  vm.runInContext('floorReloadDirty = true;', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_calib').disabled, true);
  assert.match(getEl('btn_calib').title, /floor reload or delete/i);
  assert.equal(getEl('btn_floor_add').disabled, true);
  assert.equal(sandbox.deleteActionBlocked(), true);
  assert.equal(getEl('btn_robot_del').disabled, true);
  assert.equal(getEl('floor_select').disabled, true);
  vm.runInContext('floorReloadDirty = false; st = { stack_mode: "standby", nav_state: "standby", bridge_switch_dirty: true, mission: { state: "idle" }, status: { engaged: false } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_disengage').disabled, false);
  assert.match(getEl('btn_disengage').title, /retry turning off/i);
  vm.runInContext('st = { stack_mode: "nav", nav_state: "idle", bridge_switch_dirty: true, mission: { state: "idle" }, status: { engaged: false } };', sandbox);
  sandbox.syncButtonStates();
  assert.match(getEl('btn_disengage').title, /release test mode/i);
  sandbox.resetRobotTelemetryState();
  assert.equal(vm.runInContext('st.bridge_switch_dirty', sandbox), false);
  assert.equal(sandbox.handleStopDockError({ docking: false, dock_error: 'busy', message: 'Stopped' }, false), true);
  assert.match(getEl('foot').innerText, /Stopped — busy/);
  assert.equal(sandbox.handleStopDockError({ docking: false, dock_error: 'busy', message: 'Stopped; dock refused: busy' }, false), true);
  assert.equal(getEl('foot').innerText, 'Stopped; dock refused: busy');
  const origReload = sandbox.reloadActiveFloorFromPoll;
  vm.runInContext('activeFloorId = "floor1"; lastActiveFloor = "old"; floorReloadDirty = false; reloadActiveFloorFromPoll = async () => pollEpoch;', sandbox);
  await sandbox.commitReloadedFloor('floor2');
  assert.equal(vm.runInContext('lastActiveFloor', sandbox), 'floor1');
  sandbox.reloadActiveFloorFromPoll = origReload;
  // applySyncedState aborts map sync when floorReloadDirty stays true, yet updates live fault/stop/banner UI
  getEl('err_banner').style.display = 'none';
  let finishedSynced = false;
  vm.runInContext('floorReloadDirty = true; pollLoadError = ""; startupLoadError = ""; st = { version: "1", stack_mode: "nav", nav_state: "idle", active_floor: "floor2", error_state: { code: "E_TEST", message: "boom" }, mission: { state: "running" }, status: { engaged: true, fuel_valid: true, fuel_pct: 90, ext_pwr: 0 } }; syncActiveFloorFromPoll = async () => null;', sandbox);
  sandbox.finishSyncedState = async () => { finishedSynced = true; };
  await sandbox.applySyncedState(vm.runInContext('pollEpoch', sandbox));
  assert.equal(finishedSynced, false);
  assert.equal(getEl('btn_stop_clean').disabled, false);
  assert.equal(getEl('err_banner').style.display, 'flex');
  assert.notEqual(vm.runInContext('pollLoadError', sandbox), '');
  // handleLoadFloorsError during floorReloadDirty sets pollLoadError and avoids identical toast spam
  let toastCount = 0;
  const origToast = sandbox.showToast;
  sandbox.showToast = () => { toastCount++; };
  vm.runInContext('floorsLoaded = true; floorReloadDirty = true; pollLoadError = "";', sandbox);
  sandbox.handleLoadFloorsError(new Error('500 fail'));
  sandbox.handleLoadFloorsError(new Error('500 fail'));
  assert.equal(toastCount, 1);
  assert.match(vm.runInContext('pollLoadError', sandbox), /500 fail/);
  sandbox.showToast = origToast;
  // finishSwitchRobotOk clears floor state and runs loadFloors even when loadMetaSafe fails
  let floorsCalledOnSwitch = false;
  vm.runInContext('floorsLoaded = true; knownFloors = [{ id: "old", name: "Old" }]; activeFloorId = "old"; lastActiveFloor = "old"; loadMetaSafe = async () => false; loadFloors = async () => { floorsCalledOnSwitch = true; knownFloors = [{ id: "n1", name: "New" }]; activeFloorId = "n1"; return true; }; refreshZonesSafe = async () => false; loadRobots = async () => {}; renderRobotControls = () => {};', sandbox);
  sandbox.loadFloors = async () => { floorsCalledOnSwitch = true; vm.runInContext('knownFloors = [{ id: "n1", name: "New" }]; activeFloorId = "n1";', sandbox); return true; };
  await sandbox.finishSwitchRobotOk({ robots: [] }, 'r2');
  assert.equal(floorsCalledOnSwitch, true);
  assert.equal(vm.runInContext('floorsLoaded', sandbox), false);
  assert.equal(vm.runInContext('lastActiveFloor', sandbox), '');
  assert.equal(vm.runInContext('activeFloorId', sandbox), 'n1');
  // Retry Switch Off label/SR/actionable header badge + stays labelled when busy/blocked
  vm.runInContext('floorReloadDirty = false; lastSrKey = ""; st = { version: "1", stack_mode: "standby", nav_state: "standby", bridge_switch_dirty: true, keepout_sync: { ok: true }, mission: { state: "idle" }, status: { engaged: false, fuel_valid: true, fuel_pct: 90, ext_pwr: 1 } };', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_disengage').innerText, 'Retry Switch Off');
  sandbox.renderHeaderBadges(vm.runInContext('st.status', sandbox), null);
  const swBtn = getEl('badges').children.find((n) => n.textContent === 'Switch Still On');
  assert.ok(swBtn && swBtn.tagName === 'BUTTON' && swBtn.className === 'badge warn badge-btn');
  let disFocused = false;
  let stoppedProp = false;
  let secSumFocused = false;
  getEl('btn_disengage').focus = () => { disFocused = true; };
  const fakeSecSum = { focus: () => { secSumFocused = true; } };
  getEl('sec_diag').querySelector = () => fakeSecSum;
  swBtn.onclick({ stopPropagation: () => { stoppedProp = true; } });
  assert.equal(stoppedProp, true);
  assert.equal(getEl('menu_settings').open, true);
  assert.equal(getEl('sec_diag').open, true);
  assert.equal(disFocused, true);
  // Badge stability reconciles in place without detaching swBtn (even across battery & keepout changes)
  const badgesHost = getEl('badges');
  let detachCalls = 0;
  const origRemove = badgesHost.removeChild.bind(badgesHost);
  const origReplace = badgesHost.replaceChildren.bind(badgesHost);
  badgesHost.removeChild = (c) => { if (c === swBtn) detachCalls++; return origRemove(c); };
  badgesHost.replaceChildren = (...n) => { detachCalls++; return origReplace(...n); };
  const swBtnSame = badgesHost.children.find((n) => n.textContent === 'Switch Still On');
  sandbox.renderHeaderBadges(vm.runInContext('st.status', sandbox), null);
  assert.equal(badgesHost.children.find((n) => n.textContent === 'Switch Still On'), swBtnSame);
  sandbox.document.activeElement = swBtnSame;
  vm.runInContext('st.status.fuel_pct = 88; st.keepout_sync = { ok: false, message: "ko err" };', sandbox);
  sandbox.renderHeaderBadges(vm.runInContext('st.status', sandbox), null);
  assert.equal(detachCalls, 0);
  // Retry Switch Off remains enabled even when floorReloadDirty is stuck
  vm.runInContext('floorReloadDirty = true;', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_disengage').disabled, false);
  assert.equal(getEl('btn_disengage').innerText, 'Retry Switch Off');
  // Clearing swDirty while swBtn is focused restores focus to fallbackFocusEl
  let fbFocused = false;
  getEl('m_select').focus = () => { fbFocused = true; };
  vm.runInContext('floorReloadDirty = false; st.bridge_switch_dirty = false; st.keepout_sync = { ok: true };', sandbox);
  sandbox.renderHeaderBadges(vm.runInContext('st.status', sandbox), null);
  assert.equal(fbFocused, true);
  badgesHost.removeChild = origRemove;
  badgesHost.replaceChildren = origReplace;
  vm.runInContext('st.bridge_switch_dirty = true;', sandbox);
  sandbox.renderHeaderBadges(vm.runInContext('st.status', sandbox), null);
  // Disabled btn_disengage falls back to focusing #sec_diag summary
  getEl('btn_disengage').disabled = true;
  sandbox.openSwitchRetryPanel({ stopPropagation: () => {} });
  assert.equal(secSumFocused, true);
  getEl('btn_disengage').disabled = false;
  // reloadActiveFloorFromPoll catches thrown loadMeta and applySyncedState runs applyDirtyFloorTelemetry
  getEl('err_banner').style.display = 'none';
  sandbox.clearPollTimer?.();
  await new Promise((r) => setImmediate(r));
  vm.runInContext('pollInFlight = false; floorReloadDirty = false; metaLoaded = false; floorsLoaded = true; zonesLoaded = true; pollLoadError = ""; startupLoadError = ""; st.error_state = { code: "E_META", message: "meta err" }; st.mission = { state: "running" }; syncActiveFloorFromPoll = reloadActiveFloorFromPoll;', sandbox);
  sandbox.loadMeta = async () => { throw new Error('meta boom'); };
  assert.equal(await sandbox.reloadActiveFloorFromPoll('floor2'), null);
  assert.match(vm.runInContext('pollLoadError', sandbox), /Floor asset reload failed: meta boom/);
  await sandbox.applySyncedState(vm.runInContext('pollEpoch', sandbox));
  assert.equal(getEl('btn_stop_clean').disabled, false);
  assert.equal(getEl('err_banner').style.display, 'flex');
  vm.runInContext('st = { version: "1", stack_mode: "standby", nav_state: "standby", bridge_switch_dirty: true, keepout_sync: { ok: true }, mission: { state: "idle" }, status: { engaged: false, fuel_valid: true, fuel_pct: 88, ext_pwr: 1 } }; floorReloadDirty = false;', sandbox);
  // CSS contrast & badge alignment rules
  const cssTxt = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(cssTxt, /\.badges\{[^}]*align-items:center/);
  assert.match(cssTxt, /--badge-warn-btn-border:#b45309/);
  assert.match(cssTxt, /button\.badge\.warn\{background:var\(--panel\);color:var\(--badge-warn-text\);border-color:var\(--badge-warn-btn-border\)\}/);
  // Stale same-epoch loadMeta/refreshZones return false without throwing on invalid payload
  const staleCtx = loadAppSandbox((url) => {
    if (url.includes('api/meta')) { vm.runInContext('metaLoadSeq++;', staleCtx.sandbox); return { ok: true, status: 200, json: async () => ({ bad: true }) }; }
    if (url.includes('api/zones')) { vm.runInContext('zonesLoadSeq++;', staleCtx.sandbox); return { ok: true, status: 200, json: async () => ({ bad: true }) }; }
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  assert.equal(await staleCtx.sandbox.loadMeta(), false);
  assert.equal(await staleCtx.sandbox.refreshZones(), false);
  // First header badge render clears initial "Loading..." placeholder, then reconciles in place
  const loadCtx = loadAppSandbox();
  const loadHost = loadCtx.getEl('badges');
  loadHost.children = [{ textContent: 'Loading...' }];
  loadCtx.sandbox.renderHeaderBadges({ engaged: false, fuel_valid: true, fuel_pct: 80, ext_pwr: 1 }, null);
  assert.equal(loadHost.children.some((n) => n.textContent === 'Loading...'), false);
  let loadReplCalls = 0;
  loadHost.replaceChildren = () => { loadReplCalls++; };
  loadCtx.sandbox.renderHeaderBadges({ engaged: false, fuel_valid: true, fuel_pct: 75, ext_pwr: 1 }, null);
  assert.equal(loadReplCalls, 0);
  // disengageBtnTitle reports active job (not floor reload) when Retry Switch Off ignores floorReloadDirty
  vm.runInContext('st = { stack_mode: "standby", nav_state: "standby", bridge_switch_dirty: true, mission: { state: "running" }, status: { engaged: false } }; floorReloadDirty = true;', sandbox);
  assert.equal(sandbox.disengageBtnTitle(false, false, { active: true }), 'Stop active job before retrying switch off');
  // Keepout Unsynced badge is an actionable button with accessible label, focus restore, and SR status
  const koCtx = loadAppSandbox();
  let koStop = false, koSumFocused = false, koFbFocused = false;
  koCtx.getEl('sec_diag').querySelector = () => ({ focus: () => { koSumFocused = true; } });
  koCtx.getEl('m_select').focus = () => { koFbFocused = true; };
  vm.runInContext('lastSrKey = ""; st = { keepout_sync: { ok: false, message: "sync timeout" }, status: { engaged: false, fuel_valid: true, fuel_pct: 90, ext_pwr: 1 } };', koCtx.sandbox);
  koCtx.sandbox.renderBadges(vm.runInContext('st.status', koCtx.sandbox), null);
  const koBtn = koCtx.getEl('badges').children.find((n) => n.textContent === 'Keepout Unsynced');
  assert.ok(koBtn && koBtn.tagName === 'BUTTON' && koBtn.className === 'badge warn badge-btn');
  assert.match(koBtn.getAttribute('aria-label'), /sync timeout/);
  assert.match(koCtx.getEl('sr_status').textContent, /Keepout: sync timeout/);
  koBtn.onclick({ stopPropagation: () => { koStop = true; } });
  assert.equal(koStop, true);
  assert.equal(koCtx.getEl('menu_settings').open, true);
  assert.equal(koCtx.getEl('sec_diag').open, true);
  assert.equal(koSumFocused, true);
  koCtx.sandbox.document.activeElement = koBtn;
  vm.runInContext('st.keepout_sync = { ok: true, message: "" };', koCtx.sandbox);
  koCtx.sandbox.renderBadges(vm.runInContext('st.status', koCtx.sandbox), null);
  assert.equal(koFbFocused, true);
  assert.doesNotMatch(koCtx.getEl('sr_status').textContent, /Keepout:/);
  sandbox.renderDiagnosticBadges(vm.runInContext('st.status', sandbox), null);
  assert.ok(getEl('diag_badges').children.some((n) => n.textContent === 'Bridge: Switch Still On' && n.className === 'badge warn'));
  sandbox.updateSrStatus(vm.runInContext('st.status', sandbox), null);
  assert.match(getEl('sr_status').textContent, /Bridge: Switch Still On/);
  vm.runInContext('busyIds.add("btn_disengage");', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_disengage').innerText, 'Retry Switch Off');
  assert.match(getEl('btn_disengage').title, /retrying switch off/i);
  vm.runInContext('busyIds.delete("btn_disengage"); st.bridge_switch_dirty = false;', sandbox);
  sandbox.syncButtonStates();
  assert.equal(getEl('btn_disengage').innerText, 'Sleep Bridge');
  sandbox.updateSrStatus(vm.runInContext('st.status', sandbox), null);
  assert.match(getEl('sr_status').textContent, /Bridge: Standby/);
  // Stale refreshCalib started before startAutoCalAll must not clear activeCalibFlag or overwrite start errors
  let resolveStaleCal;
  const acCtx = loadAppSandbox((url) => {
    if (url === 'api/calibration') return new Promise((r) => { resolveStaleCal = r; });
    if (url === 'api/calibration/auto_start') return Promise.resolve({ ok: true, json: async () => ({ success: true, status: { active: true, message: 'Auto-cal running' } }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  acCtx.getEl('calib_modal').open = true;
  const staleP = acCtx.sandbox.refreshCalib();
  await acCtx.sandbox.startAutoCalAll();
  resolveStaleCal({ ok: true, json: async () => ({ success: true, active: false, status: 'Ready' }) });
  await staleP;
  assert.equal(vm.runInContext('activeCalibFlag', acCtx.sandbox), true);
  assert.equal(vm.runInContext('autoCalActive', acCtx.sandbox), true);
  assert.equal(acCtx.getEl('btn_calib_cancel').hidden, false);
  assert.ok(acCtx.timers.length > 0);
  let resolveStaleErr;
  const aeCtx = loadAppSandbox((url) => {
    if (url === 'api/calibration') return new Promise((r) => { resolveStaleErr = r; });
    if (url === 'api/calibration/auto_start') return Promise.resolve({ ok: true, json: async () => ({ success: false, error: 'Robot on dock' }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  aeCtx.getEl('calib_modal').open = true;
  const staleErrP = aeCtx.sandbox.refreshCalib();
  await aeCtx.sandbox.startAutoCalAll();
  resolveStaleErr({ ok: true, json: async () => ({ success: true, active: false, status: 'Ready' }) });
  await staleErrP;
  assert.equal(aeCtx.getEl('calib_status').innerText, 'Robot on dock');
  assert.equal(vm.runInContext('calibPreserveErr', aeCtx.sandbox), true);
  // Duplicate startAutoCalAll / saveManualCalib calls while in flight do not bump sequence counters
  let resolveAutoDup;
  const dupCtx = loadAppSandbox((url) => {
    if (url === 'api/calibration/auto_start') return new Promise((r) => { resolveAutoDup = r; });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  dupCtx.getEl('calib_modal').open = true;
  const firstAutoP = dupCtx.sandbox.startAutoCalAll();
  const actSeqMid = vm.runInContext('calibActionSeq', dupCtx.sandbox);
  const loadSeqMid = vm.runInContext('calibLoadSeq', dupCtx.sandbox);
  await dupCtx.sandbox.startAutoCalAll();
  assert.equal(vm.runInContext('calibActionSeq', dupCtx.sandbox), actSeqMid);
  assert.equal(vm.runInContext('calibLoadSeq', dupCtx.sandbox), loadSeqMid);
  resolveAutoDup({ ok: true, json: async () => ({ success: true, status: { active: true, message: 'Auto running' } }) });
  await firstAutoP;
  assert.equal(vm.runInContext('autoCalActive', dupCtx.sandbox), true);
  assert.ok(dupCtx.timers.length > 0);
  let resolveManDup;
  const manDupCtx = loadAppSandbox((url) => {
    if (url === 'api/calibration/manual') return new Promise((r) => { resolveManDup = r; });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  manDupCtx.getEl('calib_modal').open = true;
  manDupCtx.sandbox.readManualCalibPayload = () => ({ payload: { chassis_shape: 'round', d_half_w: 0.17 } });
  const firstManP = manDupCtx.sandbox.saveManualCalib();
  const manSeqMid = vm.runInContext('calibLoadSeq', manDupCtx.sandbox);
  await manDupCtx.sandbox.saveManualCalib();
  assert.equal(vm.runInContext('calibLoadSeq', manDupCtx.sandbox), manSeqMid);
  resolveManDup({ ok: true, json: async () => ({ success: true, status: { active: false } }) });
  await firstManP;
  // Step measurement apply button reflects guided steps rather than auto-calibration
  const htmlSrc = fs.readFileSync(path.resolve(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(htmlSrc, /id="btn_calib_apply"[^>]*>Save Step Measurements<\/button>/);
  assert.doesNotMatch(htmlSrc, /Save Auto Measurements/);
  // autoCalActive clears when auto_stop reports inactive or calib res reports auto_cal_active=false
  vm.runInContext('autoCalActive = true; activeCalibFlag = true; calibCancelPending = true;', acCtx.sandbox);
  acCtx.sandbox.syncCancelPendingFlag({ active: false }, true);
  assert.equal(vm.runInContext('autoCalActive', acCtx.sandbox), false);
  assert.equal(vm.runInContext('activeCalibFlag', acCtx.sandbox), false);
  vm.runInContext('autoCalActive = true;', acCtx.sandbox);
  acCtx.sandbox.syncAutoCalFromCalibRes({ active: false, auto_cal_active: false });
  assert.equal(vm.runInContext('autoCalActive', acCtx.sandbox), false);
  // Closing and reopening tuning_modal keeps tuningBusy locked until the pre-reopen save finishes
  let resolveTuneSave, tuneResetCalls = 0;
  const tnCtx = loadAppSandbox((url, opt) => {
    if (url.endsWith('/tuning') && opt?.method === 'PATCH') return new Promise((r) => { resolveTuneSave = r; });
    if (url.endsWith('/tuning/reset')) { tuneResetCalls++; return Promise.resolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.2 } }) }); }
    if (url.endsWith('/tuning')) return Promise.resolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.18 }, model_defaults: { max_linear_vel: 0.2 } }) });
    if (url === 'api/robots') return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'default', robots: [{ id: 'default', name: 'Bot', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.18 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  await tnCtx.sandbox.openTuningModal();
  tnCtx.getEl('tn_max_linear_vel').value = '0.18';
  const tnSaveP = tnCtx.sandbox.saveTuningModal();
  tnCtx.sandbox.closeTuningModal();
  await tnCtx.sandbox.openTuningModal();
  assert.equal(vm.runInContext('tuningBusy', tnCtx.sandbox), true);
  assert.equal(tnCtx.getEl('btn_tuning_reset_all').disabled, true);
  await tnCtx.sandbox.resetOneTuning('max_linear_vel');
  assert.equal(tuneResetCalls, 0);
  resolveTuneSave({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.19 } }) });
  await tnSaveP;
  assert.equal(vm.runInContext('tuningBusy', tnCtx.sandbox), false);
  assert.equal(tnCtx.getEl('btn_tuning_reset_all').disabled, false);
  // Stale GET /tuning and failed loadRobots after close/reopen keep committed tuning & status; overlays stay scoped; detached focus rejected; finishAutoCalStatus polls
  let resolveStaleGet, resolveSaveRace, failRobots = false;
  const trCtx = loadAppSandbox((url, opt) => {
    if (url.endsWith('/tuning') && opt?.method === 'PATCH') return new Promise((r) => { resolveSaveRace = r; });
    if (url.endsWith('/tuning')) return new Promise((r) => { resolveStaleGet = r; });
    if (url === 'api/robots') return failRobots ? Promise.reject(new Error('offline')) : Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.18 } }, { id: 'bot_b', name: 'B', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.22 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const op1 = trCtx.sandbox.openTuningModal();
  await new Promise((r) => setImmediate(r));
  resolveStaleGet({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.18 }, model_defaults: { max_linear_vel: 0.2 } }) });
  await op1;
  trCtx.getEl('tn_max_linear_vel').value = '0.25';
  const saveRaceP = trCtx.sandbox.saveTuningModal();
  trCtx.sandbox.closeTuningModal();
  failRobots = false;
  const reopenP = trCtx.sandbox.openTuningModal();
  await new Promise((r) => setImmediate(r));
  const lateGet = resolveStaleGet;
  failRobots = true;
  resolveSaveRace({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.25 } }) });
  await saveRaceP;
  lateGet({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.18 }, model_defaults: { max_linear_vel: 0.2 } }) });
  await reopenP;
  assert.equal(vm.runInContext('lastTuningCommit.tuning.max_linear_vel', trCtx.sandbox), 0.25);
  assert.equal(trCtx.getEl('tuning_status').innerText, 'Tuning saved.');
  assert.equal(trCtx.sandbox.isFocusableEl({ isConnected: false, disabled: false, hidden: false, style: {} }), false);
  // Active-robot overlay scoping: Robot A commit does not clear Robot B overlays
  vm.runInContext('robotsData.active_robot = "bot_b"; previewPath = [[0,0],[1,1]];', trCtx.sandbox);
  trCtx.sandbox.clearPlanOverlaysForRobot('bot_a');
  assert.equal(vm.runInContext('previewPath.length', trCtx.sandbox), 2);
  // finishAutoCalStatus triggers an immediate api/state poll
  let statePolls = 0;
  const poCtx = loadAppSandbox((url) => { if (String(url).startsWith('api/state')) statePolls++; return Promise.resolve({ ok: true, json: async () => ({ success: true, status: {} }) }); });
  poCtx.sandbox.finishAutoCalStatus({ active: false, message: 'Done' });
  await new Promise((r) => setImmediate(r));
  assert.ok(statePolls >= 1);
  // Concurrent tuning commit preserves model_defaults/tuning_schema and respects tuningLoaded on GET failure
  let resolveOpenGet, resolveFailOp;
  const tcCtx = loadAppSandbox((url, opt) => {
    if (url.endsWith('/tuning') && opt?.method === 'PATCH') return new Promise((r) => { resolveFailOp = r; });
    if (url.endsWith('/tuning')) return new Promise((r) => { resolveOpenGet = r; });
    if (url === 'api/robots') return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.18 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const opBase = tcCtx.sandbox.openTuningModal();
  await new Promise((r) => setImmediate(r));
  resolveOpenGet({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.18 }, model_defaults: { max_linear_vel: 0.2 } }) });
  await opBase;
  vm.runInContext('recordTuningCommit("bot_a", { max_linear_vel: 0.27 }, "Tuning saved.")', tcCtx.sandbox);
  const opFail = tcCtx.sandbox.openTuningModal();
  await new Promise((r) => setImmediate(r));
  const lateOpenNull = resolveOpenGet;
  vm.runInContext('tuningWriteSeq++; lastTuningCommit = { rid: "bot_a", tuning: { max_linear_vel: 0.29 }, msg: "Tuning saved.", writeSeq: tuningWriteSeq };', tcCtx.sandbox);
  lateOpenNull({ ok: false, status: 500, json: async () => ({ success: false }) });
  await opFail;
  assert.equal(vm.runInContext('tuningLoaded', tcCtx.sandbox), false);
  assert.notEqual(tcCtx.getEl('tuning_status').innerText, 'Tuning saved.');
  // Concurrent commit with valid GET payload preserves model_defaults & tuning_schema
  const opGood = tcCtx.sandbox.openTuningModal();
  await new Promise((r) => setImmediate(r));
  const lateGood = resolveOpenGet;
  vm.runInContext('tuningWriteSeq++; lastTuningCommit = { rid: "bot_a", tuning: { max_linear_vel: 0.31 }, msg: "Tuning saved.", writeSeq: tuningWriteSeq };', tcCtx.sandbox);
  lateGood({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.18 }, model_defaults: { max_linear_vel: 0.22 }, tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', type: 'float', min: 0.05, max: 0.5, default: 0.22 }] }) });
  await opGood;
  assert.equal(vm.runInContext('tuningModelDefaults.max_linear_vel', tcCtx.sandbox), 0.22);
  assert.equal(tcCtx.getEl('tuning_status').innerText, 'Tuning saved.');
  // Failed tuning op after reopen does not replay an older commit
  tcCtx.getEl('tn_max_linear_vel').value = '0.35';
  const failSaveP = tcCtx.sandbox.saveTuningModal();
  tcCtx.sandbox.closeTuningModal();
  const reop2 = tcCtx.sandbox.openTuningModal();
  await new Promise((r) => setImmediate(r));
  resolveOpenGet({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.18 }, model_defaults: { max_linear_vel: 0.2 } }) });
  await reop2;
  tcCtx.getEl('tuning_status').innerText = 'Fresh open';
  resolveFailOp({ ok: true, json: async () => ({ success: false, message: 'boom' }) });
  await failSaveP;
  assert.equal(tcCtx.getEl('tuning_status').innerText, 'Fresh open');
  tcCtx.sandbox.clearTuningCommitForRobot('bot_a');
  assert.equal(vm.runInContext('lastTuningCommit', tcCtx.sandbox), null);
  // HTTP 200 { success: false }, empty {}, partial payloads, and invalid schema keep tuningLoaded false and reset model defaults
  tcCtx.sandbox.applyOpenedTuning({ success: false, message: 'Missing' }, { id: 'bot_a', tuning: {} });
  assert.equal(vm.runInContext('tuningLoaded', tcCtx.sandbox), false);
  assert.equal(Object.keys(vm.runInContext('tuningModelDefaults', tcCtx.sandbox)).length, 0);
  tcCtx.sandbox.applyFreshOpenedTuning({}, { id: 'bot_a', tuning: {} }, 0);
  assert.equal(vm.runInContext('tuningLoaded', tcCtx.sandbox), false);
  tcCtx.sandbox.applyOpenedTuning({ success: true, tuning: { max_linear_vel: 0.2 } }, { id: 'bot_a', tuning: {} });
  assert.equal(vm.runInContext('tuningLoaded', tcCtx.sandbox), false);
  tcCtx.sandbox.applyOpenedTuning({ success: true, model_defaults: { max_linear_vel: 0.2 } }, { id: 'bot_a', tuning: {} });
  assert.equal(vm.runInContext('tuningLoaded', tcCtx.sandbox), false);
  tcCtx.sandbox.applyOpenedTuning({ success: true, tuning: { max_linear_vel: 0.2 }, model_defaults: { max_linear_vel: 0.2 }, tuning_schema: 'bad' }, { id: 'bot_a', tuning: {} });
  assert.equal(Array.isArray(vm.runInContext('robotsData.tuning_schema', tcCtx.sandbox)), true);
  tcCtx.sandbox.applyOpenedTuning({ success: true, tuning: { max_linear_vel: 0.2 }, model_defaults: { max_linear_vel: 0.2 }, tuning_schema: [] }, { id: 'bot_a', tuning: {} });
  assert.ok(vm.runInContext('robotsData.tuning_schema.length', tcCtx.sandbox) > 0);
  // In-flight pre-reset tuning PATCH resyncs server truth & clears overlays when invalidated
  let resolveLateSave, lateGets = 0;
  const ivCtx = loadAppSandbox((url, opt) => {
    if (url.endsWith('/tuning') && opt?.method === 'PATCH') return new Promise((r) => { resolveLateSave = r; });
    if (url.endsWith('/tuning')) { lateGets++; return Promise.resolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: lateGets >= 3 ? 0.27 : 0.2 }, model_defaults: { max_linear_vel: 0.2 } }) }); }
    if (url === 'api/robots') return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7', robot_backend: 'esp32_bridge', tuning: { max_linear_vel: 0.2 } }], models: [{ id: 'neato_d3_d7', label: 'D3' }, { id: 'neato_d8_d10', label: 'D8' }, { id: 'custom', label: 'Custom' }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  await ivCtx.sandbox.openTuningModal();
  ivCtx.getEl('tn_max_linear_vel').value = '0.33';
  const lateP = ivCtx.sandbox.saveTuningModal();
  ivCtx.sandbox.closeTuningModal();
  ivCtx.sandbox.clearTuningCommitForRobot('bot_a');
  await ivCtx.sandbox.openTuningModal();
  resolveLateSave({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.33 } }) });
  await lateP;
  const ivRendered = [];
  const walkIv = (el) => { if (!el) return; if (el.id === 'tn_max_linear_vel') ivRendered.push(el.value); (el.children || []).forEach(walkIv); };
  walkIv(ivCtx.getEl('tuning_body'));
  assert.equal(ivRendered.at(-1), '0.27');
  assert.equal(vm.runInContext('lastTuningCommit', ivCtx.sandbox), null);
  // Open GET invalidated mid-flight retries once
  let midOpenRes, midGets = 0;
  const mgCtx = loadAppSandbox((url) => {
    if (url.endsWith('/tuning')) {
      midGets++;
      if (midGets === 1) return new Promise((r) => { midOpenRes = r; });
      return Promise.resolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.24 }, model_defaults: { max_linear_vel: 0.2 } }) });
    }
    if (url === 'api/robots') return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7', robot_backend: 'esp32_bridge', tuning: { max_linear_vel: 0.2 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const mgP = mgCtx.sandbox.openTuningModal();
  await new Promise((r) => setImmediate(r));
  mgCtx.sandbox.clearTuningCommitForRobot('bot_a');
  midOpenRes({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.18 }, model_defaults: { max_linear_vel: 0.2 } }) });
  await mgP;
  assert.equal(midGets, 2);
  const mgRendered = [];
  const walkEl = (el) => { if (!el) return; if (el.id === 'tn_max_linear_vel') mgRendered.push(el.value); (el.children || []).forEach(walkEl); };
  walkEl(mgCtx.getEl('tuning_body'));
  assert.equal(mgRendered.at(-1), '0.24');
  // Robot modal backend selector: revert D8->D3 restores esp32_bridge, D8->custom keeps ros2_cmd_vel, add mode preserves manual choice
  ivCtx.sandbox.openRobotModal(true);
  assert.equal(ivCtx.getEl('rd_backend').value, 'esp32_bridge');
  ivCtx.getEl('rd_model').value = 'neato_d8_d10';
  ivCtx.sandbox.onRobotModelSelectChange();
  assert.equal(ivCtx.getEl('rd_backend').value, 'ros2_cmd_vel');
  ivCtx.getEl('rd_model').value = 'neato_d3_d7';
  ivCtx.sandbox.onRobotModelSelectChange();
  assert.equal(ivCtx.getEl('rd_backend').value, 'esp32_bridge');
  ivCtx.getEl('rd_model').value = 'neato_d8_d10';
  ivCtx.sandbox.onRobotModelSelectChange();
  ivCtx.getEl('rd_model').value = 'custom';
  ivCtx.sandbox.onRobotModelSelectChange();
  assert.equal(ivCtx.getEl('rd_backend').value, 'ros2_cmd_vel');
  ivCtx.sandbox.closeRobotModal();
  ivCtx.sandbox.openRobotModal(false);
  ivCtx.getEl('rd_backend').value = 'ros2_cmd_vel';
  ivCtx.getEl('rd_model').value = 'generic_round';
  ivCtx.sandbox.onRobotModelSelectChange();
  assert.equal(ivCtx.getEl('rd_backend').value, 'ros2_cmd_vel');
  assert.match(ivCtx.sandbox.modelPresetResetMsg({ model: 'neato_d3_d7', robot_backend: 'esp32_bridge' }, { model: 'neato_d8_d10', robot_backend: 'ros2_cmd_vel' }), /transport backend/);
  assert.doesNotMatch(ivCtx.sandbox.modelPresetResetMsg({ model: 'neato_d3_d7', robot_backend: 'ros2_cmd_vel' }, { model: 'neato_d8_d10', robot_backend: 'ros2_cmd_vel' }), /transport backend/);
  vm.runInContext('recordTuningCommit("bot_a", { max_linear_vel: 0.28 }, "Saved")', ivCtx.sandbox);
  ivCtx.sandbox.applyRobotSaveRes({ success: true, active_robot: 'other_bot', robots: [] }, 'bot_a', 0, true);
  assert.equal(vm.runInContext('lastTuningCommit', ivCtx.sandbox), null);
  // D8 -> custom -> D3 restores esp32_bridge; D3 -> D8 keeping esp32_bridge includes explicit robot_backend in diff; effectiveNextBackend mirrors preset
  ivCtx.sandbox.closeRobotModal();
  ivCtx.sandbox.openRobotModal(true);
  ivCtx.getEl('rd_model').value = 'neato_d8_d10';
  ivCtx.sandbox.onRobotModelSelectChange();
  ivCtx.getEl('rd_model').value = 'custom';
  ivCtx.sandbox.onRobotModelSelectChange();
  ivCtx.getEl('rd_model').value = 'neato_d3_d7';
  ivCtx.sandbox.onRobotModelSelectChange();
  assert.equal(ivCtx.getEl('rd_backend').value, 'esp32_bridge');
  const explDiff = ivCtx.sandbox.diffRobotPayload({ model: 'neato_d3_d7', robot_backend: 'esp32_bridge' }, { model: 'neato_d8_d10', robot_backend: 'esp32_bridge' });
  assert.equal(explDiff.robot_backend, 'esp32_bridge');
  assert.equal(ivCtx.sandbox.effectiveNextBackend({ model: 'neato_d3_d7', robot_backend: 'esp32_bridge' }, { model: 'neato_d8_d10' }), 'ros2_cmd_vel');
  assert.equal(ivCtx.sandbox.defaultRobotBackend('vacra_bridge', 'generic_round'), 'esp32_bridge');
  assert.equal(ivCtx.sandbox.defaultRobotBackend('rooted_bridge', 'generic_round'), 'esp32_bridge');
  assert.equal(ivCtx.sandbox.defaultRobotBackend('tcp_bridge', 'generic_round'), 'esp32_bridge');
  assert.equal(ivCtx.sandbox.robotBackendLabel('esp32_bridge'), 'Vac\'Ra Bridge (TCP:9100)');
  assert.equal(ivCtx.sandbox.robotBackendLabel('ros2_cmd_vel'), 'ROS 2 Transport (/cmd_vel)');
  // ROS 2 transport state disables mapping, calibration wizard, and unconfigured dock/undock buttons
  vm.runInContext("st = Object.assign(st || {}, { robot_backend: 'ros2_cmd_vel', ros2_dock_service: false, ros2_undock_service: false });", ivCtx.sandbox);
  ivCtx.sandbox.syncButtonStates();
  assert.equal(ivCtx.getEl('btn_map_home').disabled, true);
  assert.equal(ivCtx.getEl('btn_dock').disabled, true);
  assert.equal(ivCtx.getEl('btn_undock').disabled, true);
  assert.equal(ivCtx.getEl('btn_engage').innerText, 'Connect Robot');
  assert.match(ivCtx.sandbox.calibBlockedHint(false), /ROS 2 transport/);
  // Robot modal hides and disables host/port/switch and updates hint when switching to ros2_cmd_vel
  ivCtx.getEl('rd_backend').value = 'ros2_cmd_vel';
  ivCtx.sandbox.syncRobotBackendFields();
  assert.equal(ivCtx.getEl('rd_host_wrap').hidden, true);
  assert.equal(ivCtx.getEl('rd_host').disabled, true);
  assert.equal(ivCtx.getEl('rd_port').disabled, true);
  assert.equal(ivCtx.getEl('rd_host').required, false);
  assert.match(ivCtx.getEl('rd_backend_hint').innerText, /ROS 2/);
  // Active ROS 2 state surfaces active blocker before idle ROS 2 hint
  vm.runInContext("st.nav_state = 'idle';", ivCtx.sandbox);
  assert.match(ivCtx.sandbox.calibBlockedHint(true), /Standby/);
  // Switching back to esp32_bridge clears stale ROS 2 mapping tooltip
  vm.runInContext("st.robot_backend = 'esp32_bridge';", ivCtx.sandbox);
  ivCtx.sandbox.syncButtonStates();
  assert.equal(ivCtx.getEl('btn_map_home').title || '', '');
  // resetRobotTelemetryState resets ROS 2 service flags and updates backend from robotObj
  ivCtx.sandbox.resetRobotTelemetryState({ robot_backend: 'ros2_cmd_vel', model: 'neato_d8_d10' });
  assert.equal(vm.runInContext('st.robot_backend', ivCtx.sandbox), 'ros2_cmd_vel');
  assert.equal(vm.runInContext('st.ros2_dock_service', ivCtx.sandbox), false);
  vm.runInContext("st.robot_backend = 'esp32_bridge';", ivCtx.sandbox);
  // tuningFetchSeq drops stale open GET that resolves after newer resync GET
  const seqResolvers = [];
  const sqCtx = loadAppSandbox((url) => {
    if (url.endsWith('/tuning')) return new Promise((r) => { seqResolvers.push(r); });
    if (url === 'api/robots') return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.2 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const sqOpen = sqCtx.sandbox.openTuningModal();
  await new Promise((r) => setImmediate(r));
  const sqResync = sqCtx.sandbox.resyncInvalidatedTuning('bot_a');
  await new Promise((r) => setImmediate(r));
  seqResolvers[1]({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.27 }, model_defaults: { max_linear_vel: 0.2 } }) });
  await sqResync;
  seqResolvers[0]({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.19 }, model_defaults: { max_linear_vel: 0.2 } }) });
  await sqOpen;
  const sqVals = [];
  const walkSq = (el) => { if (!el) return; if (el.id === 'tn_max_linear_vel') sqVals.push(el.value); (el.children || []).forEach(walkSq); };
  walkSq(sqCtx.getEl('tuning_body'));
  assert.equal(sqVals.at(-1), '0.27');
  // retryInvalidatedTuningOpen closes modal when active_robot changes during reload
  let activeSwap = 'bot_a';
  const rtCtx = loadAppSandbox((url) => {
    if (url.endsWith('/tuning')) return Promise.resolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.2 }, model_defaults: { max_linear_vel: 0.2 } }) });
    if (url === 'api/robots') return Promise.resolve({ ok: true, json: async () => ({ active_robot: activeSwap, robots: [{ id: activeSwap, name: activeSwap, model: 'neato_d3_d7', tuning: { max_linear_vel: 0.2 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  await rtCtx.sandbox.openTuningModal();
  activeSwap = 'bot_b';
  await rtCtx.sandbox.retryInvalidatedTuningOpen({ id: 'bot_a' }, vm.runInContext('tuningModalEpoch', rtCtx.sandbox), vm.runInContext('tuningFetchSeq', rtCtx.sandbox), true);
  assert.equal(rtCtx.getEl('tuning_modal').open, false);
  // finishTuningFullRes rejects missing res.tuning without poisoning lastTuningCommit
  vm.runInContext('lastTuningCommit = null;', ivCtx.sandbox);
  await ivCtx.sandbox.finishTuningFullRes({ success: true }, vm.runInContext('tuningModalEpoch', ivCtx.sandbox), 'Tuning saved.', 'Fail', 'bot_a');
  assert.equal(vm.runInContext('lastTuningCommit', ivCtx.sandbox), null);
  // resyncInvalidatedTuning captures tuningFetchSeq across await loadRobots() so newer open GET wins
  let holdResyncRobots;
  const raceGets = [];
  const rcCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return new Promise((r) => { holdResyncRobots = () => r({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.2 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) }); });
    if (url.endsWith('/tuning')) return new Promise((r) => { raceGets.push(r); });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  rcCtx.getEl('tuning_modal').open = true;
  vm.runInContext(`tuningRobotId = 'bot_a'; tuningModalEpoch = 1;`, rcCtx.sandbox);
  const rcResync = rcCtx.sandbox.resyncInvalidatedTuning('bot_a');
  await new Promise((r) => setImmediate(r));
  const rcNewer = rcCtx.sandbox.fetchAndApplyTuning({ id: 'bot_a', name: 'A', model: 'neato_d3_d7' }, 1, false);
  await new Promise((r) => setImmediate(r));
  raceGets[0]({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.31 }, model_defaults: { max_linear_vel: 0.2 } }) });
  await rcNewer;
  holdResyncRobots();
  await rcResync;
  assert.equal(raceGets.length, 1);
  // retryInvalidatedTuningOpen and resyncInvalidatedTuning fail closed on robots load error
  let failTuningRobots = false;
  const flCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return failTuningRobots ? Promise.resolve({ ok: false, status: 500, json: async () => ({ error: 'boom' }) }) : Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.2 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    if (url.endsWith('/tuning')) return Promise.resolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.2 }, model_defaults: { max_linear_vel: 0.2 } }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  await flCtx.sandbox.openTuningModal();
  failTuningRobots = true;
  await flCtx.sandbox.retryInvalidatedTuningOpen({ id: 'bot_a' }, vm.runInContext('tuningModalEpoch', flCtx.sandbox), vm.runInContext('tuningFetchSeq', flCtx.sandbox), true);
  assert.equal(vm.runInContext('tuningLoaded', flCtx.sandbox), false);
  assert.match(flCtx.getEl('tuning_status').innerText, /Failed to load tuning/);
  vm.runInContext('tuningLoaded = true;', flCtx.sandbox);
  await flCtx.sandbox.resyncInvalidatedTuning('bot_a');
  assert.equal(vm.runInContext('tuningLoaded', flCtx.sandbox), false);
  // finishTuningFullRes and finishSingleTuningRes show toast when needsTuningResync triggers with modal closed
  failTuningRobots = false;
  flCtx.sandbox.closeTuningModal();
  flCtx.getEl('toast_txt').innerText = '';
  await flCtx.sandbox.finishTuningFullRes({ success: true }, 0, 'Tuning saved.', 'Fail', 'bot_a');
  assert.equal(flCtx.getEl('toast_txt').innerText, 'Tuning saved.');
  failTuningRobots = true;
  flCtx.getEl('toast_txt').innerText = '';
  await flCtx.sandbox.finishSingleTuningRes({ success: true }, 0, 'max_linear_vel', 'bot_a');
  assert.match(flCtx.getEl('toast_txt').innerText, /Restored default for Max Drive Speed\. Could not refresh robot list\./);
  // Late bot_a resync after switching to bot_b and opening bot_b tuning does not bump tuningFetchSeq or strand bot_b
  let botBGetResolve;
  const swCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'B', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.2 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    if (url === 'api/robots/bot_b/tuning') return new Promise((r) => { botBGetResolve = r; });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const swOpen = swCtx.sandbox.openTuningModal();
  await new Promise((r) => setImmediate(r));
  swCtx.getEl('toast_txt').innerText = '';
  await swCtx.sandbox.resyncInvalidatedTuning('bot_a', 'Tuning saved.');
  assert.equal(swCtx.getEl('toast_txt').innerText, 'bot_a: Tuning saved.');
  botBGetResolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.25 }, model_defaults: { max_linear_vel: 0.2 } }) });
  await swOpen;
  assert.equal(vm.runInContext('tuningLoaded', swCtx.sandbox), true);
  assert.equal(vm.runInContext('tuningRobotId', swCtx.sandbox), 'bot_b');
  // Late bot_a resync while bot_b openTuningModal awaits loadRobots does not slam shut bot_b modal or flash bot_a toast
  let openRobotsRes, lateResyncHit = 0;
  const olCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') {
      lateResyncHit++;
      if (lateResyncHit === 1) return new Promise((r) => { openRobotsRes = r; });
      return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'B', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.2 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    }
    if (url.endsWith('/tuning')) return Promise.resolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.22 }, model_defaults: { max_linear_vel: 0.2 } }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  vm.runInContext(`tuningRobotId = 'bot_a';`, olCtx.sandbox);
  olCtx.getEl('toast_txt').innerText = '';
  const olOpen = olCtx.sandbox.openTuningModal();
  const olResync = olCtx.sandbox.resyncInvalidatedTuning('bot_a', 'Tuning saved.');
  assert.equal(olCtx.getEl('tuning_modal').open, true);
  assert.equal(lateResyncHit, 1);
  openRobotsRes({ ok: true, json: async () => ({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'B', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.2 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
  await Promise.all([olOpen, olResync]);
  assert.equal(olCtx.getEl('tuning_modal').open, true);
  assert.equal(vm.runInContext('tuningRobotId', olCtx.sandbox), 'bot_b');
  assert.equal(olCtx.getEl('toast_txt').innerText, '');
  // refreshRobotsForTuning with stale robotsLoadErr waits on superseding loadRobots promise
  const robotResolvers = [];
  const wrCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return new Promise((r) => { robotResolvers.push(r); });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  vm.runInContext(`robotsLoadErr = 'Robot list error: HTTP 500';`, wrCtx.sandbox);
  const wrP = wrCtx.sandbox.refreshRobotsForTuning();
  const wrSup = wrCtx.sandbox.loadRobots();
  robotResolvers[0]({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7' }], tuning_schema: [] }) });
  await new Promise((r) => setImmediate(r));
  robotResolvers[1]({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7' }], tuning_schema: [] }) });
  assert.equal(await wrSup, true);
  assert.equal(await wrP, true);
  // applySingleTuningReset fallback re-render invokes syncTuningButtons(true) and disables controls while tuningBusy is true
  const fbCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  const fbInp = fbCtx.getEl('tn_max_linear_vel'), fbRst = fbCtx.getEl('tn_rst_max_linear_vel');
  fbInp.disabled = false; fbRst.disabled = false;
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7' }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }; tuningBusy = true; tuningLoaded = true;`, fbCtx.sandbox);
  fbCtx.sandbox.applySingleTuningReset('unknown_key', { max_linear_vel: 0.2 });
  assert.deepEqual([fbInp.disabled, fbRst.disabled], [true, true]);
  // commitRobotsData does not discard newer in-flight loadRobots promise
  let holdCommitGet;
  const cmCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return new Promise((r) => { holdCommitGet = () => r({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Fresh A', model: 'neato_d3_d7' }], tuning_schema: [] }) }); });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const cmRefresh = cmCtx.sandbox.refreshRobotsForTuning();
  cmCtx.sandbox.commitRobotsData({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Stale A', model: 'neato_d3_d7' }], tuning_schema: [] }, false);
  holdCommitGet();
  assert.equal(await cmRefresh, true);
  assert.equal(vm.runInContext('robotsData.robots[0].name', cmCtx.sandbox), 'Fresh A');
  // finishResyncTarget preserves toast on robot change and avoids rendering another robot's tuning on failure
  const frCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  vm.runInContext(`robotsData = { active_robot: 'bot_b', robots: [{ id: 'bot_a', name: 'Alpha', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.2 } }, { id: 'bot_b', name: 'Beta', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.35 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }; tuningModalEpoch = 1;`, frCtx.sandbox);
  frCtx.sandbox.finishResyncTarget(true, 'bot_a', 1, 'Tuning saved.');
  assert.match(frCtx.getEl('toast_txt').innerText, /Alpha: Tuning saved\. Active robot changed\./);
  frCtx.sandbox.finishResyncTarget(false, 'bot_a', 1, 'Tuning saved.');
  assert.match(frCtx.getEl('toast_txt').innerText, /Alpha: Tuning saved\. Could not refresh robot list\./);
  // resyncOutsideActiveTuning does not overwrite Unable to load robot profiles on failed reopen
  let failReopenRobots;
  const roCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return new Promise((r) => { failReopenRobots = () => r({ ok: false, status: 500, json: async () => ({ error: 'down' }) }); });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const roOpen = roCtx.sandbox.openTuningModal();
  const roResync = roCtx.sandbox.resyncInvalidatedTuning('bot_a', 'Tuning saved.');
  failReopenRobots();
  await Promise.all([roOpen, roResync]);
  assert.equal(roCtx.getEl('toast_txt').innerText, 'Unable to load robot profiles.');
  // openTuningModal sets tuning_title to robot name and fetchAndApplyTuning surfaces 409 error text
  const ttCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Kitchen Bot', model: 'neato_d3_d7' }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    if (url.endsWith('/tuning')) return Promise.resolve({ ok: false, status: 409, json: async () => ({ message: 'robots.json corrupt' }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  await ttCtx.sandbox.openTuningModal();
  assert.equal(ttCtx.getEl('tuning_title').textContent, 'Tuning: Kitchen Bot');
  assert.match(ttCtx.getEl('tuning_status').innerText, /robots\.json corrupt/);
  // restoreMenuModalFocus moves focus from body to #menu_robot > summary
  let menuSumFocused = false;
  const fcCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  fcCtx.doc.activeElement = fcCtx.doc.body;
  fcCtx.doc.querySelector = (sel) => (sel === '#menu_robot > summary' ? { focus: () => { menuSumFocused = true; } } : null);
  fcCtx.sandbox.restoreMenuModalFocus();
  assert.equal(menuSumFocused, true);
  // openTuningModal waits on superseding loadRobots promise when robotsData starts empty
  const opResolvers = [];
  const opCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return new Promise((r) => { opResolvers.push(r); });
    if (url.endsWith('/tuning')) return Promise.resolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.22 }, model_defaults: { max_linear_vel: 0.2 } }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const opOpen = opCtx.sandbox.openTuningModal();
  const opSup = opCtx.sandbox.loadRobots();
  opResolvers[0]({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7' }], tuning_schema: [] }) });
  await new Promise((r) => setImmediate(r));
  opResolvers[1]({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7' }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
  await Promise.all([opOpen, opSup]);
  assert.equal(opCtx.getEl('tuning_modal').open, true);
  assert.equal(vm.runInContext('tuningRobotId', opCtx.sandbox), 'bot_a');
  // Pre-mutation GET api/robots in flight does not swallow mutation commit
  {
  let resolveMutStaleGet;
  const mutCtx = loadAppSandbox((url, opts) => {
    if (url === 'api/robots' && (!opts || opts.method === 'GET')) {
      return new Promise((r) => {
        resolveMutStaleGet = () => r({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Old', model: 'neato_d3_d7' }], tuning_schema: [] }) });
      });
    }
    return Promise.resolve({ ok: true, json: async () => ({ success: true, active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'New', model: 'neato_d3_d7' }], tuning_schema: [] }) });
  });
  const staleLoad = mutCtx.sandbox.loadRobots();
  const mutStartSeq = vm.runInContext('robotsLoadSeq', mutCtx.sandbox);
  assert.equal(mutCtx.sandbox.commitRobotsData({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'New', model: 'neato_d3_d7' }], tuning_schema: [] }, false, mutStartSeq), true);
  resolveMutStaleGet();
  await staleLoad;
  assert.equal(vm.runInContext('robotsData.robots[0].name', mutCtx.sandbox), 'New');
  // Orphaned pre-switch loadRobots does not clear activeRobotsLoadSeq for a newer post-switch load
  const swResolvers = [];
  const swCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return new Promise((r) => { swResolvers.push(r); });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const preSw = swCtx.sandbox.loadRobots();
  await swCtx.sandbox.finishSwitchRobotOk({ robot: { id: 'bot_b', name: 'Beta' }, active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'Beta', model: 'neato_d3_d7' }] }, 'bot_b');
  const postSw = swCtx.sandbox.loadRobots();
  const postSeq = vm.runInContext('activeRobotsLoadSeq', swCtx.sandbox);
  swResolvers[0]({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Old', model: 'neato_d3_d7' }], tuning_schema: [] }) });
  await preSw;
  assert.equal(vm.runInContext('activeRobotsLoadSeq', swCtx.sandbox), postSeq);
  swResolvers[1]({ ok: true, json: async () => ({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'Beta Fresh', model: 'neato_d3_d7' }], tuning_schema: [] }) });
  await postSw;
  assert.equal(vm.runInContext('robotsData.robots[0].name', swCtx.sandbox), 'Beta Fresh');
  // Reopened loading tuning modal preserves toast on success and avoids overwriting empty-list error
  const rsCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Alpha', model: 'neato_d3_d7', tuning: { max_linear_vel: 0.2 } }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  vm.runInContext(`tuningModalEpoch = 3; tuningRobotId = '';`, rsCtx.sandbox);
  rsCtx.getEl('tuning_modal').open = true;
  await rsCtx.sandbox.finishTuningFullRes({ success: true, tuning: { max_linear_vel: 0.25 } }, 1, 'Tuning saved.', 'Failed', 'bot_a');
  assert.match(rsCtx.getEl('toast_txt').innerText, /Tuning saved\./);
  let emptyReopen;
  const erCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return new Promise((r) => { emptyReopen = () => r({ ok: true, json: async () => ({ active_robot: '', robots: [], tuning_schema: [] }) }); });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const erOpen = erCtx.sandbox.openTuningModal();
  const erResync = erCtx.sandbox.resyncInvalidatedTuning('bot_a', 'Tuning saved.');
  emptyReopen();
  await Promise.all([erOpen, erResync]);
  assert.equal(erCtx.getEl('toast_txt').innerText, 'Unable to load robot profiles.');
  // applyFreshOpenedTuning preserves server _err when newer commit exists
  const errCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Alpha', model: 'neato_d3_d7' }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }; tuningWriteSeq = 1; lastTuningCommit = { rid: 'bot_a', tuning: { max_linear_vel: 0.3 }, msg: 'Saved', writeSeq: 1 };`, errCtx.sandbox);
  errCtx.sandbox.applyFreshOpenedTuning({ _err: 'robots.json corrupt' }, { id: 'bot_a', name: 'Alpha' }, 0);
  assert.match(errCtx.getEl('tuning_status').innerText, /robots\.json corrupt/);
  // finishResyncTarget failure preserves friendly title without resetting inputs to defaults
  const ftCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  ftCtx.getEl('tn_max_linear_vel').value = '0.35';
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Alpha', model: 'neato_d3_d7' }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }; tuningModalEpoch = 1;`, ftCtx.sandbox);
  ftCtx.sandbox.finishResyncTarget(false, 'bot_a', 1, 'Tuning saved.');
  assert.equal(ftCtx.getEl('tuning_title').textContent, 'Tuning: Alpha');
  assert.equal(ftCtx.getEl('tn_max_linear_vel').value, '0.35');
  assert.equal(ftCtx.getEl('tn_max_linear_vel').disabled, true);
  // restoreMenuModalFocus handles hidden fallback dialog, active ui_dialog, and #btn_onboard_calib
  let dlgCancelFocused = false, obFocused = false;
  const mfCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  const hiddenBtn = mfCtx.getEl('btn_calib_close');
  hiddenBtn.closest = (sel) => (sel.includes('dialog:not([open])') ? {} : null);
  mfCtx.doc.activeElement = hiddenBtn;
  mfCtx.getEl('ui_dialog').open = true;
  mfCtx.getEl('ui_dlg_cancel').focus = () => { dlgCancelFocused = true; };
  mfCtx.sandbox.restoreMenuModalFocus();
  assert.equal(dlgCancelFocused, true);
  mfCtx.getEl('ui_dialog').open = false;
  const obBtn = mfCtx.getEl('btn_onboard_calib');
  obBtn.focus = () => { obFocused = true; };
  mfCtx.doc.activeElement = obBtn;
  mfCtx.sandbox.openCalib();
  mfCtx.doc.activeElement = mfCtx.doc.body;
  mfCtx.sandbox.closeCalib();
  assert.equal(obFocused, true);
  // Concurrent completed load/mutation blocks stale commit and returns false
  const ccCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'Beta', model: 'neato_d3_d7' }], tuning_schema: [] }) }));
  const staleSeq = vm.runInContext('robotsLoadSeq', ccCtx.sandbox);
  ccCtx.sandbox.commitRobotsData({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'Renamed', model: 'neato_d3_d7' }], tuning_schema: [] }, false, staleSeq);
  assert.equal(ccCtx.sandbox.commitRobotsData({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Old', model: 'neato_d3_d7' }], tuning_schema: [] }, false, staleSeq), false);
  assert.equal(vm.runInContext('robotsData.robots[0].name', ccCtx.sandbox), 'Renamed');
  // applyRobotsPayload clears stale lastTuningOpenFailEp after recovery
  const lfCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Alpha', model: 'neato_d3_d7' }], tuning_schema: [] }) }));
  vm.runInContext('lastTuningOpenFailEp = 2; tuningModalEpoch = 2;', lfCtx.sandbox);
  await lfCtx.sandbox.resyncInvalidatedTuning('bot_a', 'Tuning saved.');
  assert.match(lfCtx.getEl('toast_txt').innerText, /Tuning saved\./);
  // disableFailedTuningResync keeps friendly title and shows retry message on empty body
  const fb2 = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  fb2.getEl('tuning_title').textContent = 'Tuning: Living Room';
  fb2.getEl('tuning_body').children = [];
  fb2.getEl('tuning_body').childNodes = [];
  fb2.sandbox.disableFailedTuningResync('bot_x');
  assert.equal(fb2.getEl('tuning_title').textContent, 'Tuning: Living Room');
  assert.ok(fb2.getEl('tuning_body').children.length > 0);
  // openCalib double call preserves original opener; tuningErrDetail surfaces HTTP 200 error
  let ob2Focused = false;
  const ocCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  const ob2 = ocCtx.getEl('btn_onboard_calib');
  ob2.focus = () => { ob2Focused = true; };
  ocCtx.doc.activeElement = ob2;
  ocCtx.sandbox.openCalib();
  ocCtx.getEl('calib_modal').open = true;
  ocCtx.doc.activeElement = ocCtx.getEl('btn_calib_close');
  ocCtx.sandbox.openCalib();
  ocCtx.doc.activeElement = ocCtx.doc.body;
  ocCtx.sandbox.closeCalib();
  assert.equal(ob2Focused, true);
  assert.equal(ocCtx.sandbox.tuningErrDetail({ success: false, message: 'Bad schema' }), 'Bad schema');
  // Non-native calib_modal fallback detected for toast reparenting and Escape close
  const nfCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  const calEl = nfCtx.getEl('calib_modal');
  calEl.showModal = undefined;
  calEl.close = undefined;
  calEl.open = undefined;
  calEl.style = { display: 'block' };
  assert.equal(nfCtx.sandbox.openDialogModalEl(), calEl);
  nfCtx.sandbox.handleKeydown({ key: 'Escape' });
  assert.equal(calEl.style.display, 'none');
  // Reopened tuning modal reloading same robot or closed mid-load still shows confirmation toast
  let sameRes;
  const srCtx = loadAppSandbox((url) => {
    if (url === 'api/robots') return new Promise((r) => { sameRes = () => r({ ok: true, json: async () => ({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Alpha', model: 'neato_d3_d7' }], tuning_schema: [{ key: 'max_linear_vel', label: 'Max Drive Speed', group: 'driving', type: 'float', min: 0.05, max: 0.5, default: 0.2 }] }) }); });
    if (url.endsWith('/tuning')) return Promise.resolve({ ok: true, json: async () => ({ success: true, tuning: { max_linear_vel: 0.22 }, model_defaults: { max_linear_vel: 0.2 } }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const srOpen = srCtx.sandbox.openTuningModal();
  const srResync = srCtx.sandbox.resyncInvalidatedTuning('bot_a', 'Tuning saved.');
  sameRes();
  await Promise.all([srOpen, srResync]);
  assert.match(srCtx.getEl('toast_txt').innerText, /Tuning saved\./);
  // Native openCalib double-call does not throw InvalidStateError
  const ndCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  const ndCal = ndCtx.getEl('calib_modal');
  ndCal.open = true;
  ndCal.showModal = () => { throw new Error('InvalidStateError'); };
  assert.doesNotThrow(() => ndCtx.sandbox.openCalib());
  // Non-native calib_modal starts hidden on empty display and opens with data-fallback-open
  const fb3 = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  const fbCal = fb3.getEl('calib_modal');
  fbCal.open = undefined; fbCal.showModal = undefined; fbCal.close = undefined;
  fbCal.style = { display: '' };
  assert.equal(fb3.sandbox.calibModalVisible(), false);
  fb3.sandbox.openCalib();
  assert.equal(fbCal.style.display, 'block');
  assert.equal(fb3.sandbox.calibModalVisible(), true);
  // closeFallbackModalOnEsc leaves ui_dialog in charge when open above fallback calib_modal
  fb3.getEl('ui_dialog').open = true;
  assert.equal(fb3.sandbox.closeFallbackModalOnEsc({ key: 'Escape' }), false);
  assert.equal(fbCal.style.display, 'block');
  // syncClosedTuningToast passes ok=false when loadRobots fails after manual close
  const scCtx = loadAppSandbox(() => Promise.resolve({ ok: false, status: 500, json: async () => ({ error: 'boom' }) }));
  vm.runInContext(`tuningRobotId = ''; tuningModalEpoch = 1;`, scCtx.sandbox);
  scCtx.getEl('tuning_modal').open = true;
  const scP = scCtx.sandbox.syncClosedTuningToast('bot_a', 'Tuning saved.');
  scCtx.getEl('tuning_modal').open = false;
  await scP;
  assert.match(scCtx.getEl('toast_txt').innerText, /Could not refresh robot list/);
  // applyRobotSaveRes refreshes meta on deferred same-robot commit; lastTuningOpenFailEp starts at -1
  const rmCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true, active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7' }], tuning_schema: [] }) }));
  assert.equal(vm.runInContext('lastTuningOpenFailEp', rmCtx.sandbox), -1);
  let metaHit = false;
  rmCtx.sandbox.maybeRefreshActiveMeta = () => { metaHit = true; };
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d3_d7' }], tuning_schema: [] }; activeRobotsLoadSeq = 2;`, rmCtx.sandbox);
  rmCtx.sandbox.applyRobotSaveRes({ success: true, active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A2', model: 'neato_d3_d7' }], tuning_schema: [] }, 'bot_a', 1, true, 0);
  assert.equal(metaHit, true);
  // applyOpenedTuning populates empty-state hint when tuning load fails with empty schema
  const aoCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true }) }));
  aoCtx.getEl('tuning_body').children = []; aoCtx.getEl('tuning_body').childNodes = [];
  aoCtx.sandbox.applyOpenedTuning({ _err: 'corrupt' }, { id: 'bot_a', name: 'Alpha' });
  assert.ok(aoCtx.getEl('tuning_body').children.length > 0);
  // refreshCalib marks blocked hint so later unblock transitions back to Ready
  const hbCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ active: false, draft: {}, saved: {}, preview: {} }) }));
  hbCtx.getEl('calib_modal').open = true;
  vm.runInContext(`st = { robot_backend: 'esp32_bridge', nav_state: 'standby', status: { engaged: true } }; calibBlockedHintShown = false;`, hbCtx.sandbox);
  hbCtx.sandbox.renderCalibData({ active: false, draft: {}, saved: {}, preview: {} });
  assert.match(hbCtx.getEl('calib_status').innerText, /Bridge connected/);
  assert.equal(vm.runInContext('calibBlockedHintShown', hbCtx.sandbox), true);
  vm.runInContext(`st.status.engaged = false;`, hbCtx.sandbox);
  hbCtx.sandbox.syncCalibBlockedHint(false);
  assert.equal(hbCtx.getEl('calib_status').innerText, 'Ready');
  // saveManualCalib and loadCalibModelPreset preserve save confirmation on ros2_cmd_vel standby
  const svCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true, status: { active: false, draft: {}, saved: {}, preview: {} } }) }));
  svCtx.getEl('calib_modal').open = true;
  svCtx.getEl('cal_shape_select').value = 'round';
  vm.runInContext(`st = { robot_backend: 'ros2_cmd_vel', nav_state: 'standby', status: { engaged: false } }; MANUAL_KIN_KEYS.forEach((k) => { const el = document.getElementById('cm_' + k); if (el) el.value = '0.15'; });`, svCtx.sandbox);
  svCtx.sandbox.renderFreshCalibSave({ status: { active: false, draft: {}, saved: {}, preview: {} } }, 'Manual calibration saved.');
  svCtx.sandbox.finishCalibModalOp(0, null, false);
  assert.equal(svCtx.getEl('calib_status').innerText, 'Manual calibration saved.');
  svCtx.sandbox.renderFreshCalibSave({ status: { active: false, draft: {}, saved: {}, preview: {} } }, 'Loaded neato_d8_d10 defaults.');
  svCtx.sandbox.syncCalibBlockedHint(false);
  assert.equal(svCtx.getEl('calib_status').innerText, 'Loaded neato_d8_d10 defaults.');
  // relocateFocusFromCalibCancel falls back to activeModalFallbackBtn when btn_calib_close is missing
  const fcCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({}) }));
  const origGetById = fcCtx.sandbox.document.getElementById;
  const cancelBtn = fcCtx.getEl('btn_calib_cancel');
  fcCtx.sandbox.document.activeElement = cancelBtn;
  fcCtx.sandbox.document.getElementById = (id) => (id === 'btn_calib_close' ? null : origGetById(id));
  assert.doesNotThrow(() => fcCtx.sandbox.relocateFocusFromCalibCancel(cancelBtn, false));
  // #rd_backend is linked to #rd_backend_hint via aria-describedby and live region; WCAG 2.5.3 labels match
  const idxHtml = fs.readFileSync(path.join(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(idxHtml, /<select id="rd_backend" aria-describedby="rd_backend_hint">/);
  assert.match(idxHtml, /<div id="rd_backend_hint" class="dlg-hint" role="status" aria-live="polite"><\/div>/);
  assert.match(idxHtml, /<select id="robot_default_floor" aria-label="Default Map"><\/select>/);
  assert.match(idxHtml, /<select id="theme_select" aria-label="UI Theme">/);
  assert.match(idxHtml, /<button id="btn_zoom_reset" class="sm" type="button" aria-label="Reset zoom \(1:1\)" title="Reset Zoom">1:1<\/button>/);
  // Operational lockout overrides preserved calibration save message while ROS 2 standby keeps it
  vm.runInContext(`st = { robot_backend: 'esp32_bridge', nav_state: 'standby', status: { engaged: false } }; calibPreserveStatus = false; calibPreserveWasBlocked = false;`, svCtx.sandbox);
  svCtx.sandbox.renderFreshCalibSave({ status: { active: false, draft: {}, saved: {}, preview: {} } }, 'Manual calibration saved.');
  assert.equal(svCtx.getEl('calib_status').innerText, 'Manual calibration saved.');
  vm.runInContext(`st.status.engaged = true;`, svCtx.sandbox);
  svCtx.sandbox.syncCalibBlockedHint(true);
  assert.match(svCtx.getEl('calib_status').innerText, /Bridge connected/);
  assert.equal(vm.runInContext('calibPreserveStatus', svCtx.sandbox), false);
  // calibPreserveWasBlocked clears on unblock so a later re-engage shows lockout hint
  vm.runInContext(`st.status.engaged = true; calibPreserveStatus = true; calibPreserveWasBlocked = true;`, svCtx.sandbox);
  svCtx.sandbox.syncCalibBlockedHint(true);
  vm.runInContext(`st.status.engaged = false;`, svCtx.sandbox);
  svCtx.sandbox.syncCalibBlockedHint(false);
  assert.equal(vm.runInContext('calibPreserveWasBlocked', svCtx.sandbox), false);
  vm.runInContext(`st.status.engaged = true;`, svCtx.sandbox);
  svCtx.sandbox.syncCalibBlockedHint(true);
  assert.match(svCtx.getEl('calib_status').innerText, /Bridge connected/);
  // Preset save, active robot edit, and applyRobotsPayload immediately sync st.robot_backend
  const bsCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({ success: true, active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d8_d10', robot_backend: 'ros2_cmd_vel' }], models: [] }) }));
  vm.runInContext(`st = { robot_backend: 'esp32_bridge', nav_state: 'standby', status: { engaged: false } }; robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d8_d10', robot_backend: 'ros2_cmd_vel' }], models: [] };`, bsCtx.sandbox);
  bsCtx.sandbox.finishRobotSaveMetaAndToast({ success: true, active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d8_d10', robot_backend: 'ros2_cmd_vel' }] }, 'bot_a', true, false);
  assert.equal(vm.runInContext('st.robot_backend', bsCtx.sandbox), 'ros2_cmd_vel');
  vm.runInContext(`st.robot_backend = 'esp32_bridge';`, bsCtx.sandbox);
  bsCtx.sandbox.applyRobotsPayload({ active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A', model: 'neato_d8_d10', robot_backend: 'ros2_cmd_vel' }], models: [] }, 5);
  assert.equal(vm.runInContext('st.robot_backend', bsCtx.sandbox), 'ros2_cmd_vel');
  // relocateFocusFromCalibCancel relocates focus when calib_modal is open and #btn_calib_close is disabled
  const fdCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({}) }));
  fdCtx.getEl('calib_modal').open = true;
  const fdCancel = fdCtx.getEl('btn_calib_cancel');
  const fdClose = fdCtx.getEl('btn_calib_close');
  const fdModel = fdCtx.getEl('cal_model_select');
  fdClose.disabled = true;
  fdModel.focus = () => { fdCtx.sandbox.document.activeElement = fdModel; };
  fdCtx.sandbox.document.activeElement = fdCancel;
  fdCtx.sandbox.relocateFocusFromCalibCancel(fdCancel, false);
  assert.equal(fdCtx.sandbox.document.activeElement, fdModel);
  const fdFb = fdCtx.getEl('m_select');
  fdModel.disabled = true;
  fdFb.focus = () => { fdCtx.sandbox.document.activeElement = fdFb; };
  fdCtx.sandbox.document.activeElement = fdCancel;
  assert.equal(fdCtx.sandbox.fallbackFocusEl(), fdFb);
  // makeToggleZoneRow includes visible ON/OFF text in aria-label (WCAG 2.5.3)
  const tzRowOn = fdCtx.sandbox.makeToggleZoneRow({ id: 'k1', name: 'Rug', enabled: true }, 'Keep-Out', 'keepout', () => {}, () => {});
  assert.equal(tzRowOn.children[2].getAttribute('aria-label'), 'Disable Rug (ON)');
  const tzRowOff = fdCtx.sandbox.makeToggleZoneRow({ id: 'k2', name: 'Rug', enabled: false }, 'Keep-Out', 'keepout', () => {}, () => {});
  assert.equal(tzRowOff.children[2].getAttribute('aria-label'), 'Enable Rug (OFF)');
  // menuModalFocusTarget skips disabled modal fallback button
  assert.equal(fdCtx.sandbox.menuModalFocusTarget(fdFb), fdFb);
  // renderCalibData keeps btn_calib_apply disabled when engaged even with a draft
  const apCtx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({}) }));
  apCtx.getEl('calib_modal').open = true;
  vm.runInContext(`st = { robot_backend: 'esp32_bridge', nav_state: 'standby', status: { engaged: true } };`, apCtx.sandbox);
  apCtx.sandbox.renderCalibData({ active: false, auto_cal_active: false, draft: { wheel_track_m: 0.25 }, saved: {}, preview: {} });
  assert.equal(apCtx.getEl('btn_calib_apply').disabled, true);
  // renderCalibData preserves calibCancelPending when auto_cal_active === true and c.active === false
  vm.runInContext(`calibCancelPending = true; calibPollErrShown = false;`, apCtx.sandbox);
  apCtx.getEl('calib_status').innerText = 'Cancelling calibration...';
  apCtx.sandbox.renderCalibData({ active: false, auto_cal_active: true, auto_cal: { active: true, message: 'Running' }, draft: {}, saved: {}, preview: {} });
  assert.equal(vm.runInContext('calibCancelPending', apCtx.sandbox), true);
  assert.equal(apCtx.getEl('calib_status').innerText, 'Cancelling calibration...');
  // Fallback-opened calib_modal (open === false, data-fallback-open="1") stays visible and focusable
  const dlg = apCtx.getEl('calib_modal');
  dlg.open = false; dlg.setAttribute('data-fallback-open', '1'); dlg.style.display = 'block';
  assert.equal(apCtx.sandbox.calibModalVisible(), true);
  assert.equal(apCtx.sandbox.isClosedContainer(dlg), false);
  const ccBtn = apCtx.getEl('btn_calib_close');
  ccBtn.parentElement = dlg;
  assert.equal(apCtx.sandbox.isElHidden(ccBtn), false);
  // showCalibDialog focuses btn_calib_close in fallback mode; hideCalibDialog clears data-fallback-open even if close() exists
  let focused = false;
  const removedAttrs = [];
  dlg.showModal = undefined;
  dlg.close = () => {};
  dlg.removeAttribute = (k) => { removedAttrs.push(k); };
  ccBtn.focus = () => { focused = true; };
  apCtx.sandbox.showCalibDialog(dlg);
  assert.equal(focused, true);
  assert.equal(dlg.getAttribute('role'), 'dialog');
  assert.equal(dlg.getAttribute('aria-modal'), 'true');
  // syncToastHost keeps toast_box on document.body for fallback-opened dialog
  const tb = apCtx.getEl('toast_box');
  tb.parentElement = apCtx.sandbox.document.body;
  assert.equal(apCtx.sandbox.toastHostEl(), apCtx.sandbox.document.body);
  // trapFallbackModalTab wraps Shift+Tab from first element to last element, bridges toast seam, and traps focusin
  let tabWrapped = false;
  let capturedSel = '';
  const lastBtn = apCtx.getEl('btn_calib_cancel');
  const tClose = apCtx.getEl('btn_toast_close');
  tb.hidden = false; tb.parentElement = apCtx.sandbox.document.body;
  tClose.disabled = false; tClose.hidden = false; tClose.style = {}; tClose.parentElement = tb;
  dlg.querySelectorAll = (sel) => { capturedSel = sel; return [ccBtn, lastBtn]; };
  dlg.contains = (el) => el === ccBtn || el === lastBtn || el === dlg;
  tb.contains = (el) => el === tClose || el === tb;
  const focEls = apCtx.sandbox.fallbackFocusableEls(dlg);
  assert.match(capturedSel, /\bsummary\b/);
  assert.ok(focEls.includes(tClose));
  apCtx.sandbox.document.activeElement = ccBtn;
  tClose.focus = () => { tabWrapped = true; };
  apCtx.sandbox.trapFallbackModalTab({ key: 'Tab', shiftKey: true, preventDefault: () => {} }, dlg);
  assert.equal(tabWrapped, true);
  let fwdToToast = false;
  tClose.focus = () => { fwdToToast = true; };
  apCtx.sandbox.document.activeElement = lastBtn;
  apCtx.sandbox.trapFallbackModalTab({ key: 'Tab', shiftKey: false, preventDefault: () => {} }, dlg);
  assert.equal(fwdToToast, true);
  let shiftFromToast = false;
  lastBtn.focus = () => { shiftFromToast = true; };
  apCtx.sandbox.document.activeElement = tClose;
  apCtx.sandbox.trapFallbackModalTab({ key: 'Tab', shiftKey: true, preventDefault: () => {} }, dlg);
  assert.equal(shiftFromToast, true);
  let strayFocused = 0;
  ccBtn.focus = () => { strayFocused++; };
  apCtx.sandbox.onFallbackModalFocusIn({ target: tClose });
  assert.equal(strayFocused, 0);
  apCtx.sandbox.onFallbackModalFocusIn({ target: { tagName: 'BUTTON', id: 'outside_btn' } });
  assert.equal(strayFocused, 1);
  // setElInert mirrors inert attribute alongside aria-hidden
  const inertAttrs = new Map();
  const inertTarget = { inert: false, setAttribute: (k, v) => inertAttrs.set(k, v), removeAttribute: (k) => inertAttrs.delete(k) };
  apCtx.sandbox.setElInert(inertTarget, true);
  assert.equal(inertTarget.inert, true);
  assert.equal(inertAttrs.get('inert'), '');
  assert.equal(inertAttrs.get('aria-hidden'), 'true');
  apCtx.sandbox.setElInert(inertTarget, false);
  assert.equal(inertTarget.inert, false);
  assert.equal(inertAttrs.has('inert'), false);
  assert.equal(inertAttrs.has('aria-hidden'), false);
  // Shift+Tab from dlg itself wraps to last focusable; overflowing pre.mono-box is included, non-overflowing excluded
  let dlgWrapToLast = false;
  tClose.focus = () => { dlgWrapToLast = true; };
  apCtx.sandbox.document.activeElement = dlg;
  apCtx.sandbox.trapFallbackModalTab({ key: 'Tab', shiftKey: true, preventDefault: () => {} }, dlg);
  assert.equal(dlgWrapToLast, true);
  const preOv = { tagName: 'PRE', isConnected: true, hidden: false, disabled: false, style: {}, scrollWidth: 400, clientWidth: 100 };
  const preFit = { tagName: 'PRE', isConnected: true, hidden: false, disabled: false, style: {}, scrollWidth: 80, clientWidth: 100 };
  dlg.querySelectorAll = () => [ccBtn, preOv, preFit, lastBtn];
  const preEls = apCtx.sandbox.fallbackFocusableEls(dlg);
  assert.equal(preEls.includes(preOv), true);
  assert.equal(preEls.includes(preFit), false);
  // isInsideVisibleToast requires #toast_box parentElement === document.body (matches fallbackToastCloseBtn)
  tb.parentElement = dlg;
  assert.equal(apCtx.sandbox.isInsideVisibleToast(tClose), false);
  tb.parentElement = apCtx.sandbox.document.body;
  // Fallback tuning_modal & robot_modal set data-fallback-open, role, aria-modal, and keep inert until last closes
  const rDlg = apCtx.getEl('robot_modal');
  const tDlg = apCtx.getEl('tuning_modal');
  const rAttrs = new Map(), tAttrs = new Map();
  rDlg.showModal = undefined; rDlg.close = undefined; rDlg.open = false;
  rDlg.setAttribute = (k, v) => rAttrs.set(k, v); rDlg.getAttribute = (k) => rAttrs.get(k); rDlg.removeAttribute = (k) => rAttrs.delete(k);
  tDlg.showModal = undefined; tDlg.close = undefined; tDlg.open = false;
  tDlg.setAttribute = (k, v) => tAttrs.set(k, v); tDlg.getAttribute = (k) => tAttrs.get(k); tDlg.removeAttribute = (k) => tAttrs.delete(k);
  apCtx.sandbox.openRobotModal(false);
  assert.equal(rAttrs.get('data-fallback-open'), '1');
  assert.equal(rAttrs.get('role'), 'dialog');
  assert.equal(rAttrs.get('aria-modal'), 'true');
  apCtx.sandbox.showDialogOnce('tuning_modal');
  assert.equal(tAttrs.get('data-fallback-open'), '1');
  assert.equal(apCtx.sandbox.topFallbackModalEl(), tDlg);
  assert.equal(rAttrs.get('aria-hidden'), 'true');
  apCtx.sandbox.closeTuningModal();
  assert.equal(tAttrs.has('data-fallback-open'), false);
  assert.equal(apCtx.sandbox.topFallbackModalEl(), rDlg);
  assert.equal(rAttrs.has('aria-hidden'), false);
  // openRobotModal does not bump epoch when already open
  const rEpBefore = vm.runInContext('robotModalEpoch', apCtx.sandbox);
  apCtx.sandbox.openRobotModal(true);
  assert.equal(vm.runInContext('robotModalEpoch', apCtx.sandbox), rEpBefore);
  apCtx.sandbox.closeRobotModal();
  assert.equal(rAttrs.has('data-fallback-open'), false);
  // syncCppTabindex toggles tabindex="0" for visible overflowing #calib_cpp
  const cppEl = apCtx.getEl('calib_cpp');
  const cppAttrs = new Map();
  cppEl.setAttribute = (k, v) => cppAttrs.set(k, v); cppEl.removeAttribute = (k) => cppAttrs.delete(k);
  cppEl.style.display = 'block'; cppEl.hidden = false; cppEl.scrollWidth = 400; cppEl.clientWidth = 100;
  dlg.id = 'calib_modal';
  apCtx.sandbox.fallbackFocusableEls(dlg);
  assert.equal(cppAttrs.get('tabindex'), '0');
  apCtx.sandbox.toggleCpp();
  assert.equal(cppAttrs.has('tabindex'), false);
  // menuModalFocusTarget restores preferred focus inside an open underlying fallback modal
  const innerPref = { tagName: 'BUTTON', id: 'btn_cal_load_preset', isConnected: true, hidden: false, disabled: false, style: {} };
  dlg.contains = (el) => el === ccBtn || el === lastBtn || el === innerPref || el === dlg;
  assert.equal(apCtx.sandbox.menuModalFocusTarget(innerPref), innerPref);
  // isModalIdOpen / anyModalVisible / activeModalEl recognize fallback-open dialogs even when .open is false
  const fT = apCtx.getEl('tuning_modal');
  fT.open = false; fT.setAttribute('data-fallback-open', '1');
  assert.equal(apCtx.sandbox.isModalIdOpen('tuning_modal'), true);
  assert.equal(apCtx.sandbox.tuningModalOpen(), true);
  assert.equal(apCtx.sandbox.anyModalVisible(), true);
  assert.equal(apCtx.sandbox.activeModalEl(), fT);
  fT.removeAttribute('data-fallback-open');
  dlg.contains = (el) => el === ccBtn || el === lastBtn || el === dlg;
  // showUiDialog mode:'select' uses fallback #ui_dialog picker and restores focus on close; missing element refuses >1 options
  const origDlgGet = dlg.getAttribute;
  dlg.getAttribute = (k) => (k === 'data-fallback-open' ? null : origDlgGet.call(dlg, k));
  apCtx.sandbox.hideCalibDialog(dlg);
  const uDlg = apCtx.getEl('ui_dialog');
  const uAttrs = new Map();
  let openerFocused = false;
  const openerBtn = { tagName: 'BUTTON', id: 'del_opener', isConnected: true, hidden: false, disabled: false, style: {}, focus: () => { openerFocused = true; } };
  apCtx.sandbox.document.activeElement = openerBtn;
  uDlg.showModal = undefined; uDlg.close = undefined; uDlg.open = false; uDlg.contains = () => false;
  uDlg.setAttribute = (k, v) => uAttrs.set(k, v); uDlg.getAttribute = (k) => uAttrs.get(k); uDlg.removeAttribute = (k) => uAttrs.delete(k);
  const selP = apCtx.sandbox.showUiDialog('Pick', 'Choose one', { mode: 'select', options: [{ id: 'a', name: 'A' }, { id: 'b', name: 'B' }] });
  assert.equal(uAttrs.get('data-fallback-open'), '1');
  apCtx.sandbox.document.activeElement = apCtx.sandbox.document.body;
  apCtx.getEl('ui_dlg_select').value = 'b';
  apCtx.getEl('ui_dlg_ok').onclick({ preventDefault: () => {} });
  assert.equal(await selP, 'b');
  assert.equal(openerFocused, true);
  assert.equal(await apCtx.sandbox.fallbackSelectDialog('Pick', { options: [{ id: 'a' }, { id: 'b' }] }), null);
  dlg.getAttribute = origDlgGet;
  apCtx.sandbox.showCalibDialog(dlg);
  // setFallbackModalInert includes #api_banner and #err_banner
  const inertSeen = [];
  const origQsa = apCtx.sandbox.document.querySelectorAll;
  apCtx.sandbox.document.querySelectorAll = (sel) => { inertSeen.push(sel); return []; };
  apCtx.sandbox.setFallbackModalInert(true);
  apCtx.sandbox.document.querySelectorAll = origQsa;
  assert.match(inertSeen[0], /#api_banner/);
  assert.match(inertSeen[0], /#err_banner/);
  removedAttrs.length = 0;
  apCtx.sandbox.hideCalibDialog(dlg);
  assert.deepEqual(removedAttrs, ['data-fallback-open', 'role', 'aria-modal', 'inert', 'aria-hidden']);
  assert.equal(dlg.style.display, 'none');
  const stylesCss = fs.readFileSync(path.join(path.dirname(appJsPath), 'styles.css'), 'utf8');
  assert.match(stylesCss, /dialog\.modal-dlg\[data-fallback-open="1"\]\{position:fixed;inset:0;margin:auto/);
  assert.doesNotMatch(stylesCss, /dialog\.modal-dlg\[data-fallback-open="1"\][^}]*transform:/);
  assert.match(stylesCss, /body\.fallback-modal-open::before/);
  assert.match(stylesCss, /dialog\.modal-dlg\[data-fallback-open="1"\]\[inert\]\{filter:brightness\(0\.55\);pointer-events:none\}/);
  assert.match(stylesCss, /#calib_summary\{overflow-wrap:anywhere\}/);
  // #sec_cal_adv toggle listener syncs C++ snippet tabindex; onRobotModalClose respects fallback-open state
  const indexHtml = fs.readFileSync(path.join(path.dirname(appJsPath), 'index.html'), 'utf8');
  assert.match(indexHtml, /<details id="sec_cal_adv" class="adv-box">/);
  const rm = apCtx.getEl('robot_modal');
  const rmAttrs = new Map([['data-fallback-open', '1']]);
  rm.open = false; rm.getAttribute = (k) => rmAttrs.get(k);
  const epBefore = vm.runInContext('robotModalEpoch', apCtx.sandbox);
  apCtx.sandbox.onRobotModalClose();
  assert.equal(vm.runInContext('robotModalEpoch', apCtx.sandbox), epBefore);
  rmAttrs.delete('data-fallback-open');
  apCtx.sandbox.onRobotModalClose();
  assert.equal(vm.runInContext('robotModalEpoch', apCtx.sandbox), epBefore + 1);
  // renderCalibData keeps preserved status when auto_cal_active === true and preserveStatus: true
  apCtx.getEl('calib_status').innerText = 'Saved message';
  apCtx.sandbox.renderCalibData({ active: false, auto_cal_active: true, auto_cal: { message: 'Running' }, draft: {}, saved: {}, preview: {} }, { preserveStatus: true });
  assert.equal(apCtx.getEl('calib_status').innerText, 'Saved message');
  assert.equal(vm.runInContext('activeCalibFlag', apCtx.sandbox), true);
  // applyAutoCalStatusText clears calibPreserveStatus/calibPreserveWasBlocked on live non-error update
  vm.runInContext(`calibCancelPending = false; calibPreserveStatus = true; calibPreserveWasBlocked = true; calibPreserveErr = false;`, apCtx.sandbox);
  apCtx.sandbox.applyAutoCalStatusText({ active: true, message: 'Step 2' }, 'Step 2', false, false);
  assert.equal(vm.runInContext('calibPreserveStatus', apCtx.sandbox), false);
  assert.equal(vm.runInContext('calibPreserveWasBlocked', apCtx.sandbox), false);
  // finishAutoCalStatus clears activeCalibFlag and clears #cal_auto_msg when empty
  apCtx.getEl('cal_auto_msg').innerText = 'Old running text';
  vm.runInContext(`autoCalActive = true; activeCalibFlag = true;`, apCtx.sandbox);
  apCtx.sandbox.finishAutoCalStatus({ active: false });
  assert.equal(vm.runInContext('activeCalibFlag', apCtx.sandbox), false);
  assert.equal(apCtx.getEl('cal_auto_msg').innerText, '');
  // Divider and zone delete buttons use inline SVG trash icons with preserved aria-labels
  const zoneDelBtn = tzRowOn.children[3];
  const divDelBtn = fdCtx.sandbox.makeDividerRow({ id: 'd1', name: 'Hall', points: [[0, 0], [1, 0]] }, 0).children[2];
  for (const b of [zoneDelBtn, divDelBtn]) {
    assert.equal(b.className, 'danger sm icon-btn');
    assert.equal(b.textContent, '');
    assert.equal(b.innerHTML, '');
    assert.equal(b.children.length, 1);
    assert.equal(b.children[0].tagName, 'SVG');
    assert.equal(b.children[0].getAttribute('aria-hidden'), 'true');
    assert.equal(b.children[0].children[0].tagName, 'PATH');
  }
  assert.match(zoneDelBtn.getAttribute('aria-label'), /^Delete /);
  assert.match(divDelBtn.getAttribute('aria-label'), /^Delete divider /);
  // makeSvgEl falls back to createElement when createElementNS is unavailable
  const origCreateNS = fdCtx.sandbox.document.createElementNS;
  delete fdCtx.sandbox.document.createElementNS;
  const fallbackIcon = fdCtx.sandbox.makeTrashIcon();
  fdCtx.sandbox.document.createElementNS = origCreateNS;
  assert.equal(fallbackIcon.tagName, 'SVG');
  assert.equal(fallbackIcon.children[0].tagName, 'PATH');
  // canvasLabelPx scales labels up on narrow mobile viewports and defaults safely when unmeasured
  const cvEl = fdCtx.getEl('cv');
  cvEl.width = 1000;
  cvEl.getBoundingClientRect = () => ({ left: 0, top: 0, width: 1000, height: 1000 });
  assert.equal(fdCtx.sandbox.canvasLabelPx(12, 12, 26), 12);
  cvEl.getBoundingClientRect = () => ({ left: 0, top: 0, width: 350, height: 350 });
  assert.equal(fdCtx.sandbox.canvasLabelPx(12, 12, 26), 26);
  cvEl.getBoundingClientRect = () => ({ left: 0, top: 0, width: 0, height: 0 });
  assert.equal(fdCtx.sandbox.canvasLabelPx(12, 12, 26), 12);
  // Mobile layout grid and icon-button CSS rules exist
  for (const pat of [/\.icon-btn\{/, /\.top-menus\{display:grid/, /\.map-toolbar \.btn-group\{display:grid/, /\.map-toolbar \.zoom-group\{display:grid;grid-template-columns:1fr 1fr 1fr auto 1fr/, /\.safety-bar\{display:grid/, /\.clean-actions\{display:grid/, /\.item\{flex-wrap:nowrap/]) {
    assert.match(stylesCss, pat);
  }
  const rotIdx = indexHtml.indexOf('id="btn_rotate_view"');
  const rstIdx = indexHtml.indexOf('id="btn_zoom_reset"');
  const outIdx = indexHtml.indexOf('id="btn_zoom_out"');
  assert.ok(rotIdx > 0 && rstIdx > rotIdx && outIdx > rstIdx, '1:1 reset button must sit between rotate and zoom out');
  for (const [lid, lbl] of [['layer_legs_cb', 'Furniture'], ['layer_outlines_cb', 'Outlines'], ['layer_live_scan_cb', 'Live Scan'], ['layer_live_obs_cb', 'Obstacles']]) {
    assert.match(indexHtml, new RegExp(`id="${lid}"[^>]*>\\s*<span[^>]*></span>${lbl}</label>`));
  }
  }
});

test('Failed map image load retries after throttle window and clears on recovery', async () => {
  const createdImgs = [];
  const ctx = loadAppSandbox(() => Promise.resolve({ ok: true, json: async () => ({}) }));
  ctx.sandbox.Image = function MockImage() {
    this.onload = null;
    this.onerror = null;
    this.src = '';
    createdImgs.push(this);
  };
  vm.runInContext(`st = { stack_mode: 'standby' }; lastStackMode = 'standby'; lastLiveEnvVer = 1; lastMapRefresh = 1000;`, ctx.sandbox);
  ctx.sandbox.refreshMapImg('api/map.png?t=1000');
  createdImgs.at(-1).onerror();
  assert.equal(vm.runInContext('mapLoadFailed', ctx.sandbox), true);
  assert.equal(vm.runInContext('mapLoadInFlight', ctx.sandbox), false);
  await ctx.sandbox.syncMapFromPoll(1, 2500);
  assert.equal(createdImgs.length, 1);
  await ctx.sandbox.syncMapFromPoll(1, 5000);
  assert.equal(createdImgs.length, 2);
  assert.match(createdImgs.at(-1).src, /r=5000/);
  assert.equal(vm.runInContext('mapLoadInFlight', ctx.sandbox), true);
  // In-flight retry is not superseded after 3s on slow link
  await ctx.sandbox.syncMapFromPoll(1, 9000);
  assert.equal(createdImgs.length, 2);
  createdImgs.at(-1).onload();
  assert.equal(vm.runInContext('mapLoadFailed', ctx.sandbox), false);
  assert.equal(vm.runInContext('mapLoadInFlight', ctx.sandbox), false);
  assert.equal(ctx.getEl('foot').innerText, vm.runInContext('DEFAULT_FOOT_HINT', ctx.sandbox));
  await ctx.sandbox.syncMapFromPoll(1, 15000);
  assert.equal(createdImgs.length, 2);
  // live_obs refresh updates lastMapRefresh so immediate error waits 3s
  vm.runInContext(`mapLayers.live_obs = true; lastMapRefresh = 0;`, ctx.sandbox);
  await ctx.sandbox.syncMapFromPoll(2, 20000);
  assert.equal(createdImgs.length, 3);
  assert.equal(vm.runInContext('lastMapRefresh', ctx.sandbox), 20000);
  createdImgs.at(-1).onerror();
  vm.runInContext(`lastLiveEnvVer = 2;`, ctx.sandbox);
  await ctx.sandbox.syncMapFromPoll(2, 21000);
  assert.equal(createdImgs.length, 3);
  // Floor switch in select mode clears stale map error from #foot
  ctx.sandbox.resetFloorUiState();
  assert.equal(ctx.getEl('foot').innerText, vm.runInContext('DEFAULT_FOOT_HINT', ctx.sandbox));
  // Poll recovery clears stale Status poll error without clobbering unrelated mode hint
  ctx.getEl('foot').innerText = 'Status poll error: down';
  ctx.sandbox.clearRecoveredPollErr();
  assert.equal(ctx.getEl('foot').innerText, vm.runInContext('DEFAULT_FOOT_HINT', ctx.sandbox));
  ctx.getEl('foot').innerText = 'Custom mode hint';
  ctx.sandbox.clearRecoveredPollErr();
  assert.equal(ctx.getEl('foot').innerText, 'Custom mode hint');
  // setFoot deduplicates identical writes on aria-live region
  let footWrites = 0, footVal = 'Same hint';
  const footEl = ctx.getEl('foot');
  Object.defineProperty(footEl, 'innerText', { get: () => footVal, set: (v) => { footWrites++; footVal = v; }, configurable: true });
  ctx.sandbox.setFoot('Same hint');
  assert.equal(footWrites, 0);
  ctx.sandbox.setFoot('New hint');
  assert.equal(footWrites, 1);
  // Active non-select mode hint is preserved on recovery; mapLoadFailed wins over poll recovery
  vm.runInContext(`mode = 'nav'; mapLoadFailed = false;`, ctx.sandbox);
  footVal = vm.runInContext('MAP_LOAD_ERR_MSG', ctx.sandbox);
  ctx.sandbox.restoreFootAfterRecovery((t) => t === vm.runInContext('MAP_LOAD_ERR_MSG', ctx.sandbox));
  assert.match(footVal, /send the robot there/);
  vm.runInContext(`mode = 'select'; mapLoadFailed = true;`, ctx.sandbox);
  footVal = 'Status poll error: temporary';
  ctx.sandbox.clearRecoveredPollErr();
  assert.equal(footVal, vm.runInContext('MAP_LOAD_ERR_MSG', ctx.sandbox));
  vm.runInContext(`mapLoadFailed = false; metaLoaded = false; zonesLoaded = true; floorsLoaded = true; startupLoadError = 'down'; pollLoadError = '';`, ctx.sandbox);
  footVal = 'Startup failed: down';
  ctx.sandbox.clearRecoveredPollErr();
  assert.equal(footVal, 'Startup failed: down');
  vm.runInContext(`metaLoaded = true;`, ctx.sandbox);
  ctx.sandbox.clearRecoveredPollErr();
  assert.equal(footVal, vm.runInContext('DEFAULT_FOOT_HINT', ctx.sandbox));
  vm.runInContext(`pollLoadError = 'Status poll error: down';`, ctx.sandbox);
  footVal = 'Floor list refresh failed: 500';
  ctx.sandbox.clearRecoveredPollErr();
  assert.equal(footVal, 'Floor list refresh failed: 500');
  vm.runInContext(`pollLoadError = 'Floor list refresh failed: 500';`, ctx.sandbox);
  ctx.sandbox.clearRecoveredPollErr();
  assert.equal(footVal, vm.runInContext('DEFAULT_FOOT_HINT', ctx.sandbox));
  for (const stale of ['Floor asset reload failed: 500', 'Switched to up, but reloading map/zones failed: 500. Retrying.']) {
    footVal = stale;
    ctx.sandbox.clearRecoveredPollErr();
    assert.equal(footVal, vm.runInContext('DEFAULT_FOOT_HINT', ctx.sandbox));
  }
  // Mapping & live_obs refreshes skip while mapLoadInFlight is within stall window, and recover after timeout
  const nowTs = Date.now();
  vm.runInContext(`st = { stack_mode: 'mapping', mission: {}, status: { live_env_version: 9 } }; mapLoadInFlight = true; mapLoadStartedAt = ${nowTs}; mapLayers.live_obs = true; lastLiveEnvVer = 2; lastMapRefresh = 0;`, ctx.sandbox);
  assert.equal(await ctx.sandbox.syncMapFromPoll(9, nowTs + 5000), false);
  vm.runInContext(`st.stack_mode = 'standby';`, ctx.sandbox);
  assert.equal(await ctx.sandbox.syncMapFromPoll(9, nowTs + 5000), false);
  await ctx.sandbox.finishSyncedState(vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(vm.runInContext('lastLiveEnvVer', ctx.sandbox), 2);
  assert.equal(vm.runInContext(`isMapLoadBusy(${nowTs + 16000})`, ctx.sandbox), false);
  assert.equal(await ctx.sandbox.syncMapFromPoll(9, nowTs + 16000), true);
  // Silently stalled map load in standby with unchanged live_env_version retries & surfaces MAP_LOAD_ERR_MSG
  vm.runInContext(`st.stack_mode = 'standby'; mapLoadFailed = false; mapLoadInFlight = true; mapLoadStartedAt = ${nowTs}; lastLiveEnvVer = 9;`, ctx.sandbox);
  assert.equal(vm.runInContext(`shouldRetryMapImg(${nowTs + 16000})`, ctx.sandbox), true);
  const imgsBeforeStall = createdImgs.length;
  await ctx.sandbox.syncMapFromPoll(9, nowTs + 16000);
  assert.equal(createdImgs.length, imgsBeforeStall + 1);
  assert.match(createdImgs.at(-1).src, new RegExp(`r=${nowTs + 16000}`));
  assert.equal(vm.runInContext('mapLoadFailed', ctx.sandbox), true);
  assert.equal(footVal, vm.runInContext('MAP_LOAD_ERR_MSG', ctx.sandbox));
  createdImgs.at(-1).onload();
  assert.equal(vm.runInContext('mapLoadFailed', ctx.sandbox), false);
  // Stalled map load in mapping mode and during live_env_version bump surfaces MAP_LOAD_ERR_MSG and aborts superseded image
  vm.runInContext(`st.stack_mode = 'mapping'; mapLoadFailed = false; mapLoadInFlight = true; mapLoadStartedAt = ${nowTs}; lastMapRefresh = 0;`, ctx.sandbox);
  const stalledMappingPrev = createdImgs.at(-1);
  vm.runInContext(`activeMapImgReq = null;`, ctx.sandbox);
  ctx.sandbox.refreshMapImg('api/map.png?t=' + nowTs, nowTs);
  const hungImg = createdImgs.at(-1);
  assert.notEqual(hungImg, stalledMappingPrev);
  footVal = 'Initial';
  await ctx.sandbox.syncMapFromPoll(9, nowTs + 16000);
  assert.equal(vm.runInContext('mapLoadFailed', ctx.sandbox), true);
  assert.equal(footVal, vm.runInContext('MAP_LOAD_ERR_MSG', ctx.sandbox));
  assert.equal(hungImg.src, '');
  assert.equal(hungImg.onload, null);
  // handleDirtyFloorListErr clears floorsLoaded so retry poll retries loadFloors()
  vm.runInContext(`floorsLoaded = true;`, ctx.sandbox);
  ctx.sandbox.handleDirtyFloorListErr('500');
  assert.equal(vm.runInContext('floorsLoaded', ctx.sandbox), false);
  // setMode('nav') writes #foot exactly once with unified hint
  footWrites = 0; footVal = 'Initial';
  ctx.sandbox.setMode('nav');
  assert.equal(footWrites, 1);
  assert.equal(footVal, vm.runInContext('NAV_MODE_HINT', ctx.sandbox));
  // refreshMapImgAt records timestamp so immediate failure waits 3s
  vm.runInContext(`mapLoadInFlight = false; mapLoadStartedAt = 0; lastMapRefresh = 0;`, ctx.sandbox);
  ctx.sandbox.refreshMapImgAt('api/map.png?t=50000', 50000);
  assert.equal(vm.runInContext('lastMapRefresh', ctx.sandbox), 50000);
});

test('robot-switch asset recovery, mapping refresh ordering, cleaned abort, and dirty floor single-fetch', async () => {
  let metaCalls = 0, floorCalls = 0, metaFail = false, floorFail = false;
  const createdImgs = [];
  const ctx = loadAppSandbox((url) => {
    if (url === 'api/meta') {
      metaCalls++;
      return metaFail ? Promise.reject(new Error('meta-down')) : Promise.resolve({ ok: true, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [-2, -2, 0] }) });
    }
    if (url === 'api/floors') {
      floorCalls++;
      return floorFail ? Promise.reject(new Error('floors-down')) : Promise.resolve({ ok: true, json: async () => ({ active_floor: 'f1', floors: [{ id: 'f1', name: 'Main' }] }) });
    }
    if (url === 'api/mapping/save') {
      return Promise.resolve({ ok: true, json: async () => ({ success: true, message: 'Saved', dock_calibration: { dock_wall_target_m: 0.4, dock_rear_angle_deg: 180 } }) });
    }
    if (url === 'api/zones') {
      return Promise.resolve({ ok: true, json: async () => ({ cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [] }) });
    }
    return Promise.resolve({ ok: true, json: async () => ({}) });
  });
  ctx.sandbox.Image = function MockImage() { this.src = ''; this.onload = null; this.onerror = null; createdImgs.push(this); };
  const foot = ctx.getEl('foot');
  // Dirty floor recovery clears robot-switch Map metadata refresh failed:, while clean poll preserves saveMap() error
  foot.innerText = 'Map metadata refresh failed: HTTP 500';
  ctx.sandbox.clearRecoveredPollErr(false);
  assert.equal(foot.innerText, 'Map metadata refresh failed: HTTP 500');
  ctx.sandbox.clearRecoveredPollErr(true);
  assert.notEqual(foot.innerText, 'Map metadata refresh failed: HTTP 500');
  // syncCleanedFromState aborts in-flight cleaned image request when cleaned_version resets to 0
  vm.runInContext(`lastCleanedVer = 0;`, ctx.sandbox);
  ctx.sandbox.syncCleanedFromState({ cleaned_version: 3 });
  const cImg = vm.runInContext(`activeCleanedImgReq`, ctx.sandbox);
  assert.ok(cImg && cImg.src);
  ctx.sandbox.syncCleanedFromState({ cleaned_version: 0 });
  assert.equal(vm.runInContext(`activeCleanedImgReq`, ctx.sandbox), null);
  assert.equal(cImg.src, '');
  // refreshMappingMap does not abort a newer user-triggered map load started during api/meta await
  vm.runInContext(`mapLoadInFlight = false; mapLoadStartedAt = 0; lastMapRefresh = 0;`, ctx.sandbox);
  const pMap = ctx.sandbox.refreshMappingMap(10000, vm.runInContext('pollEpoch', ctx.sandbox));
  ctx.sandbox.refreshMapImgAt('api/map.png?t=10300', 10300);
  const userImg = vm.runInContext('activeMapImgReq', ctx.sandbox);
  await pMap;
  assert.equal(vm.runInContext('activeMapImgReq', ctx.sandbox), userImg);
  assert.match(userImg.src, /t=10300/);
  // floorReloadDirty && !floorsLoaded fetches api/floors once and does not set startupLoadError or flicker #foot
  vm.runInContext(`floorReloadDirty = true; floorsLoaded = false; metaLoaded = false; zonesLoaded = false; startupLoadError = ''; pollLoadError = '';`, ctx.sandbox);
  floorCalls = 0; floorFail = true;
  await ctx.sandbox.ensureOptionalStartupLists();
  assert.equal(floorCalls, 0);
  await ctx.sandbox.loadFloors();
  assert.equal(floorCalls, 1);
  assert.equal(vm.runInContext('startupLoadError', ctx.sandbox), '');
  assert.match(vm.runInContext('pollLoadError', ctx.sandbox), /^Floor list refresh failed:/);
  floorFail = false; metaFail = true; foot.innerText = 'Floor list refresh failed: floors-down';
  await ctx.sandbox.loadFloors();
  assert.equal(foot.innerText, 'Floor list refresh failed: floors-down');
  // Dirty-floor recovery clears Floor list refresh failed: even when pollLoadError was empty or generic retry
  vm.runInContext(`floorsLoaded = true; pollLoadError = '';`, ctx.sandbox);
  foot.innerText = 'Floor list refresh failed: HTTP 500';
  ctx.sandbox.clearRecoveredPollErr(true);
  assert.notEqual(foot.innerText, 'Floor list refresh failed: HTTP 500');
  vm.runInContext(`pollLoadError = 'Floor reload failed; retrying...';`, ctx.sandbox);
  foot.innerText = 'Floor list refresh failed: HTTP 500';
  ctx.sandbox.clearRecoveredPollErr(true);
  assert.notEqual(foot.innerText, 'Floor list refresh failed: HTTP 500');
  // finishSwitchRobotOk clears stale Floor list refresh failed: after reload succeeds
  vm.runInContext(`floorReloadDirty = true; floorsLoaded = true; metaLoaded = true; zonesLoaded = true;`, ctx.sandbox);
  foot.innerText = 'Floor list refresh failed: HTTP 500';
  await ctx.sandbox.finishSwitchRobotOk({ robot: { id: 'b2', name: 'Bot2' }, robots: [{ id: 'b2', name: 'Bot2' }] }, 'b2');
  assert.notEqual(foot.innerText, 'Floor list refresh failed: HTTP 500');
  // refreshMappingMap stamps mapLoadStartedAt with fresh Date.now() instead of stale pre-await now
  metaFail = false;
  vm.runInContext(`mapLoadInFlight = false; mapLoadStartedAt = 0; lastMapRefresh = 0;`, ctx.sandbox);
  const oldNow = Date.now() - 20000;
  await ctx.sandbox.refreshMappingMap(oldNow, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.ok(vm.runInContext('mapLoadStartedAt', ctx.sandbox) >= oldNow + 19000);
  // refreshExitedMappingMap does not abort a newer user-triggered map load or rewind lastMapRefresh
  vm.runInContext(`mapLoadInFlight = false; mapLoadStartedAt = 0; lastMapRefresh = 0;`, ctx.sandbox);
  const pExit = ctx.sandbox.refreshExitedMappingMap(200000, vm.runInContext('pollEpoch', ctx.sandbox));
  ctx.sandbox.refreshMapImgAt('api/map.png?t=200300', 200300);
  const exitUserImg = vm.runInContext('activeMapImgReq', ctx.sandbox);
  await pExit;
  assert.equal(vm.runInContext('activeMapImgReq', ctx.sandbox), exitUserImg);
  assert.equal(vm.runInContext('lastMapRefresh', ctx.sandbox), 200300);
  // callApi with silentToast:true leaves #foot untouched on success, failure, and error
  foot.innerText = 'Keep active hint';
  await ctx.sandbox.callApi('api/robots/r1', {}, 'POST', { silentToast: true });
  assert.equal(foot.innerText, 'Keep active hint');
  ctx.sandbox.handleCallApiFail('api/robots/r1', { success: false, message: 'modal err' }, true);
  assert.equal(foot.innerText, 'Keep active hint');
  ctx.sandbox.handleCallApiError('api/robots/r1', new Error('net'), true);
  assert.equal(foot.innerText, 'Keep active hint');
  assert.equal(ctx.sandbox.handleStopDockError({ docking: false, dock_error: 'dock err' }, true), true);
  assert.equal(foot.innerText, 'Keep active hint');
  // saveMap preserves Map metadata refresh failed: when api/meta fails even if dock_calibration is returned
  vm.runInContext(`floorReloadDirty = false;`, ctx.sandbox);
  metaFail = true;
  await ctx.sandbox.saveMap();
  assert.match(foot.innerText, /^Map metadata refresh failed:/);
  // loadMetaSafe and refreshZonesSafe propagate false when loadMeta/refreshZones are superseded
  metaFail = false;
  const origLoadMeta = ctx.sandbox.loadMeta;
  ctx.sandbox.loadMeta = async () => false;
  assert.equal(await ctx.sandbox.loadMetaSafe(), false);
  ctx.sandbox.loadMeta = origLoadMeta;
  // execPlanRequest does not overwrite #foot when superseded before resolving
  foot.innerText = 'Active mission hint';
  const req = { ctrl: null };
  let applied = false;
  const pPlan = ctx.sandbox.execPlanRequest('api/mapping/save', req, () => { applied = true; });
  vm.runInContext(`activePlanReq = null; planOverlaySeq++;`, ctx.sandbox);
  await pPlan;
  assert.equal(applied, false);
  assert.equal(foot.innerText, 'Active mission hint');
  // refreshExitedMappingMap returns false while mapLoadInFlight defers post-exit fetch
  vm.runInContext(`mapLoadInFlight = true; mapLoadStartedAt = Date.now(); lastMapRefresh = 0; lastStackMode = 'mapping'; lastLiveEnvVer = 1; st = { stack_mode: 'standby', status: { live_env_version: 2 } };`, ctx.sandbox);
  assert.equal(await ctx.sandbox.refreshExitedMappingMap(Date.now(), vm.runInContext('pollEpoch', ctx.sandbox)), false);
  // saveMap does not abort a new-floor image when pollEpoch advances during loadMetaSafe
  const nfImg = { src: 'api/map.png?newfloor=1', onload: () => {}, onerror: () => {} };
  vm.runInContext(`activeMapImgReq = null;`, ctx.sandbox);
  ctx.sandbox.loadMeta = async () => { vm.runInContext(`pollEpoch++;`, ctx.sandbox); ctx.sandbox.activeMapImgReq = nfImg; return false; };
  await ctx.sandbox.saveMap();
  assert.equal(nfImg.src, 'api/map.png?newfloor=1');
  ctx.sandbox.loadMeta = origLoadMeta;
  // handlePlanAbort skips overwriting #foot when planOverlaySeq advanced via clearPlanOverlays
  foot.innerText = 'Zone refresh failed: 500';
  vm.runInContext(`planBusyKind = ''; planOverlaySeq = 10;`, ctx.sandbox);
  ctx.sandbox.handlePlanAbort({ timedOut: false, startMsg: 'Computing route preview...' }, 9, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(foot.innerText, 'Zone refresh failed: 500');
  // handlePlanAbort replaces startMsg with cancellation hint even after planOverlaySeq advanced
  foot.innerText = 'Computing route preview...';
  ctx.sandbox.handlePlanAbort({ timedOut: false, startMsg: 'Computing route preview...' }, 9, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(foot.innerText, 'Path planning cancelled.');
  // finishSavedMap preserves dock_calibration readout when loadMeta returns stale false on same pollEpoch
  ctx.sandbox.loadMeta = async () => false;
  foot.innerText = 'Map saved';
  await ctx.sandbox.finishSavedMap({ message: 'Map saved', dock_calibration: { dock_wall_target_m: 0.4, dock_rear_angle_deg: 180 } }, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.match(foot.innerText, /Dock cal: wall=0\.4m/);
  ctx.sandbox.loadMeta = origLoadMeta;
  // surfacePlanApiFeedback suppresses failure toast on stale:true and preserves error details
  assert.equal(ctx.sandbox.surfacePlanApiFeedback('api/preview_coverage', { success: false, stale: true, message: 'Stale' }), false);
  assert.equal(ctx.sandbox.surfacePlanApiFeedback('api/preview_coverage', { success: false, error: 'Planner crashed' }), true);
  assert.equal(foot.innerText, 'Planner crashed');
  // handlePlanAbort preserves newer preview stats when superseded while still clearing startMsg on #foot
  const pStats = ctx.getEl('preview_stats'), toast = ctx.getEl('toast_txt');
  pStats.innerText = 'Est. 12m 30s · 24.0 m²';
  foot.innerText = 'Computing route preview...';
  ctx.sandbox.handlePlanAbort({ timedOut: false, startMsg: 'Computing route preview...' }, 9, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(pStats.innerText, 'Est. 12m 30s · 24.0 m²');
  assert.equal(foot.innerText, 'Path planning cancelled.');
  // finishSavedMap surfaces dock_calibration warning without undefined numeric placeholders
  ctx.sandbox.loadMeta = async () => false;
  toast.innerText = '';
  toast.textContent = '';
  await ctx.sandbox.finishSavedMap({ message: 'Map saved', dock_calibration: { warning: 'corrupt dock_calibration.json' } }, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.match(foot.innerText, /Dock cal warning: corrupt dock_calibration\.json/);
  assert.doesNotMatch(foot.innerText, /undefinedm/);
  assert.match(toast.textContent || toast.innerText, /corrupt dock_calibration\.json/);
  ctx.sandbox.loadMeta = origLoadMeta;
  // stale-epoch errors and keepout sync warnings are suppressed after pollEpoch advances
  const oldEp = vm.runInContext('pollEpoch', ctx.sandbox);
  foot.innerText = 'New floor ready';
  toast.innerText = '';
  toast.textContent = '';
  ctx.sandbox.loadMeta = async () => { vm.runInContext('pollEpoch++;', ctx.sandbox); throw new Error('500 old floor'); };
  assert.equal(await ctx.sandbox.reloadMetaForSave(oldEp), false);
  assert.equal(foot.innerText, 'New floor ready');
  assert.equal(toast.textContent || toast.innerText, '');
  const oldRZ = ctx.sandbox.refreshZones;
  ctx.sandbox.refreshZones = async () => { throw new Error('500 old zones'); };
  assert.equal(await ctx.sandbox.refreshZonesSafe(oldEp), false);
  ctx.sandbox.refreshZones = oldRZ;
  assert.equal(foot.innerText, 'New floor ready');
  assert.equal(toast.textContent || toast.innerText, '');
  ctx.sandbox.refreshMetaWithNotice(oldEp);
  await new Promise(r => setImmediate(r));
  assert.equal(toast.textContent || toast.innerText, '');
  ctx.sandbox.warnKeepoutSync({ keepout_sync_ok: false, keepout_sync_msg: 'old floor sync fail' }, oldEp);
  assert.equal(toast.textContent || toast.innerText, '');
  ctx.sandbox.loadMeta = origLoadMeta;
  // restoreDrawSavedFoot preserves server message after switching back to select mode
  const epNow = vm.runInContext('pollEpoch', ctx.sandbox), drNow = vm.runInContext('drawEpoch', ctx.sandbox);
  ctx.sandbox.restoreDrawSavedFoot(epNow, drNow, false, 'Keep-out saved (mask updated)');
  assert.equal(foot.innerText, 'Keep-out saved (mask updated)');
  // finishSavedMap combines keep-out sync warning, dock-cal warning, and meta refresh error without clobbering
  toast.innerText = '';
  ctx.sandbox.loadMeta = async () => { throw new Error('meta-500'); };
  await ctx.sandbox.finishSavedMap({ message: 'Map saved', keepout_sync_ok: false, keepout_sync_msg: 'KO sync fail', dock_calibration: { warning: 'bad dock cal' } }, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.match(toast.innerText, /KO sync fail/);
  assert.match(toast.innerText, /bad dock cal/);
  assert.match(toast.innerText, /meta-500/);
  ctx.sandbox.loadMeta = origLoadMeta;
  // zone mutation combines keep-out sync warning with zone refresh error
  toast.innerText = '';
  const realRZ = ctx.sandbox.refreshZones;
  ctx.sandbox.refreshZones = async () => { throw new Error('zone-500'); };
  await ctx.sandbox.finishZoneMutation(vm.runInContext('pollEpoch', ctx.sandbox), 'KO warn');
  assert.match(toast.innerText, /KO warn · Zone refresh failed: zone-500/);
  ctx.sandbox.refreshZones = realRZ;
  // showPlanTimeout clears stuck startMsg when raced with planOverlaySeq advance
  foot.innerText = 'Computing route preview...';
  vm.runInContext('planBusyKind = ""; planOverlaySeq = 20;', ctx.sandbox);
  ctx.sandbox.showPlanTimeout({ startMsg: 'Computing route preview...' }, 19, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(foot.innerText, 'Path planning cancelled.');
  // callApi suppresses #foot and toast when pollEpoch advances mid-flight
  const origReq = ctx.sandbox.apiRequest;
  ctx.sandbox.apiRequest = async () => { vm.runInContext('pollEpoch++;', ctx.sandbox); return { success: true, message: 'Old floor msg' }; };
  foot.innerText = 'Active floor msg';
  await ctx.sandbox.callApi('api/test', {}, 'POST', { epoch: vm.runInContext('pollEpoch', ctx.sandbox) });
  assert.equal(foot.innerText, 'Active floor msg');
  ctx.sandbox.apiRequest = origReq;
  // finishSwitchRobotOk keeps specific metadata reload error toast instead of generic fallback
  toast.innerText = '';
  ctx.sandbox.loadMeta = async () => { throw new Error('switch-meta-down'); };
  await ctx.sandbox.finishSwitchRobotOk({ robots: [{ id: 'r1', name: 'Bot1' }], active_robot: 'r1', robot: { id: 'r1', name: 'Bot1' } }, 'r1');
  assert.match(toast.innerText, /switch-meta-down/);
  assert.doesNotMatch(toast.innerText, /failed to reload map\/zones/);
  ctx.sandbox.loadMeta = origLoadMeta;
  // handleStaleCalibActionRes skips refreshMetaWithNotice when myPollEp is stale
  const callsBefore = metaCalls;
  ctx.sandbox.handleStaleCalibActionRes({ saved: true }, vm.runInContext('pollEpoch', ctx.sandbox) - 1);
  await new Promise(r => setImmediate(r));
  assert.equal(metaCalls, callsBefore);
  // refreshMetaWithNotice skips loadMeta entirely when myEp is stale
  ctx.sandbox.refreshMetaWithNotice(vm.runInContext('pollEpoch', ctx.sandbox) - 1);
  await new Promise(r => setImmediate(r));
  assert.equal(metaCalls, callsBefore);
  // keepoutSyncWarnMsg never masks sync failure with benign r.message
  assert.equal(ctx.sandbox.keepoutSyncWarnMsg({ keepout_sync_ok: false, keepout_sync_msg: '', message: 'Map saved' }), 'Keep-out mask sync failed');
  // finishZoneMutation still toasts koWarn when refreshZones returns non-throwing false
  toast.innerText = '';
  const origRZ = ctx.sandbox.refreshZones;
  ctx.sandbox.refreshZones = async () => false;
  await ctx.sandbox.finishZoneMutation(vm.runInContext('pollEpoch', ctx.sandbox), 'KO sync still failed');
  assert.equal(toast.innerText, 'KO sync still failed');
  ctx.sandbox.refreshZones = origRZ;
  // finishSwitchRobotOk toasts fallback when loadMeta returns non-throwing false instead of silent lockout
  toast.innerText = '';
  ctx.sandbox.loadMeta = async () => false;
  await ctx.sandbox.finishSwitchRobotOk({ robots: [{ id: 'r1', name: 'Bot1' }], active_robot: 'r1', robot: { id: 'r1', name: 'Bot1' } }, 'r1');
  assert.match(toast.innerText, /failed to reload map\/zones/);
  ctx.sandbox.loadMeta = origLoadMeta;
  // finishCalibSaveRes suppresses unattributed toast when pollEpoch changed
  toast.innerText = '';
  vm.runInContext('document.getElementById("calib_modal").open = false;', ctx.sandbox);
  await ctx.sandbox.finishCalibSaveRes({ success: true }, 'Old bot saved', 'fail', 0, 0, false, null, vm.runInContext('pollEpoch', ctx.sandbox) - 1, 'bot_a');
  assert.equal(toast.innerText, '');
  // handlePlanAbort clears stuck startMsg even while isRobotBusyForPlan() is true
  foot.innerText = 'Computing route preview...';
  vm.runInContext('planBusyKind = ""; st.mission = { state: "running" };', ctx.sandbox);
  ctx.sandbox.handlePlanAbort({ timedOut: false, startMsg: 'Computing route preview...' }, 99, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(foot.innerText, 'Path planning cancelled.');
  // showPlanTimeout does not clobber live mission preview_stats or toast while running; syncRunningPreviewState bumps planOverlaySeq
  pStats.innerText = 'Live mission stats';
  toast.innerText = '';
  vm.runInContext('activeMissionStatsShown = true; planOverlaySeq = 30; activePlanReq = { ctrl: { abort() {} } };', ctx.sandbox);
  ctx.sandbox.syncRunningPreviewState({ state: 'running' }, false);
  assert.equal(vm.runInContext('planOverlaySeq', ctx.sandbox), 31);
  ctx.sandbox.showPlanTimeout({ startMsg: 'Computing route preview...' }, 31, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(pStats.innerText, 'Live mission stats');
  assert.equal(toast.innerText, '');
  vm.runInContext('activeMissionStatsShown = false; st.mission = { state: "idle" };', ctx.sandbox);
  // reloadRobotSwitchAssets preserves floor HTTP error detail and combines non-throwing loadMeta false
  toast.innerText = '';
  const origLF = ctx.sandbox.loadFloors;
  ctx.sandbox.loadFloors = async (o) => { if (o?.rethrow) throw new Error('floors-503'); return false; };
  ctx.sandbox.loadMeta = async () => false;
  const swAssets = await ctx.sandbox.reloadRobotSwitchAssets();
  assert.equal(swAssets.ok, false);
  assert.match(swAssets.toastMsg, /floors-503/);
  assert.match(swAssets.toastMsg, /failed to reload map\/zones/);
  ctx.sandbox.loadFloors = origLF;
  ctx.sandbox.loadMeta = origLoadMeta;
  // finishCalibSaveRes toasts partial robot-list failure when modal closed, skips stale-robot reload, and toasts success when reopened on same pollEpoch
  const origLR = ctx.sandbox.loadRobots;
  let lrCalls = 0;
  ctx.sandbox.loadRobots = async () => { lrCalls++; return false; };
  toast.innerText = '';
  vm.runInContext('document.getElementById("calib_modal").open = false;', ctx.sandbox);
  await ctx.sandbox.finishCalibSaveRes({ success: true }, 'Preset loaded.', 'fail', 0, 0, true, null, vm.runInContext('pollEpoch', ctx.sandbox), 'r1');
  assert.equal(lrCalls, 1);
  assert.match(toast.innerText, /Failed to refresh robot list/);
  toast.innerText = '';
  await ctx.sandbox.finishCalibSaveRes({ success: true }, 'Old bot preset.', 'fail', 0, 0, true, null, vm.runInContext('pollEpoch', ctx.sandbox), 'bot_a');
  assert.equal(lrCalls, 1);
  assert.equal(toast.innerText, '');
  toast.innerText = '';
  vm.runInContext('document.getElementById("calib_modal").open = true; calibModalEpoch = 5;', ctx.sandbox);
  await ctx.sandbox.finishCalibSaveRes({ success: true }, 'Manual saved.', 'fail', 4, 0, false, null, vm.runInContext('pollEpoch', ctx.sandbox), '');
  assert.equal(toast.innerText, 'Manual saved.');
  const tgeBefore = vm.runInContext('tuningGlobalResetEpoch', ctx.sandbox);
  ctx.sandbox.clearCalibRobotTuningIfReload(true, '', vm.runInContext('pollEpoch', ctx.sandbox) - 1);
  assert.equal(vm.runInContext('tuningGlobalResetEpoch', ctx.sandbox), tgeBefore);
  ctx.sandbox.clearCalibRobotTuningIfReload(true, '', vm.runInContext('pollEpoch', ctx.sandbox));
  assert.ok(vm.runInContext('tuningGlobalResetEpoch', ctx.sandbox) > tgeBefore);
  ctx.sandbox.loadRobots = origLR;
  // refreshZones and loadMeta clear stale same-floor refresh errors on recovery
  const origApi = ctx.sandbox.apiRequest;
  vm.runInContext('floorReloadDirty = false;', ctx.sandbox);
  foot.innerText = 'Zone refresh failed: 500';
  ctx.sandbox.apiRequest = async (url) => url === 'api/zones'
    ? { cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [], zones_version: 1 }
    : { width: 100, height: 100, resolution: 0.05, origin: [0, 0] };
  assert.equal(await ctx.sandbox.refreshZones(), true);
  assert.doesNotMatch(foot.innerText, /Zone refresh failed:/);
  foot.innerText = 'Map metadata refresh failed: 500';
  assert.equal(await ctx.sandbox.loadMeta(), true);
  assert.doesNotMatch(foot.innerText, /Map metadata refresh failed:/);
  // floor CRUD passes epoch and does not overwrite new floor #foot with false cancel text on stale-epoch success
  const seenCallOpts = [];
  const origCallApi = ctx.sandbox.callApi;
  ctx.sandbox.callApi = async (u, b, m, o) => { seenCallOpts.push([u, m, o?.epoch]); vm.runInContext('pollEpoch++;', ctx.sandbox); return { success: true }; };
  foot.innerText = 'New floor ready';
  const epCur = vm.runInContext('pollEpoch', ctx.sandbox);
  await ctx.sandbox.execDeleteFloorReq('f2', epCur);
  assert.deepEqual(seenCallOpts[0], ['api/floors/f2', 'DELETE', epCur]);
  assert.equal(foot.innerText, 'New floor ready');
  ctx.sandbox.callApi = origCallApi;
  // showPlanTimeout clears #preview_stats and stuck #foot during non-running busy state while planBusyKind is still owned
  const ownedReq = { startMsg: 'Computing route preview...' };
  pStats.innerText = 'Computing route preview... (90s)';
  foot.innerText = 'Computing route preview...';
  ctx.sandbox.__ownedReq = ownedReq;
  vm.runInContext('planBusyKind = "preview"; activePlanReq = __ownedReq; planOverlaySeq = 40; activeMissionStatsShown = false; st.docking_active = true;', ctx.sandbox);
  ctx.sandbox.showPlanTimeout(ownedReq, 40, vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(pStats.innerText, '');
  assert.equal(foot.innerText, 'Path planning cancelled.');
  delete ctx.sandbox.__ownedReq;
  vm.runInContext('planBusyKind = ""; activePlanReq = null; st.docking_active = false;', ctx.sandbox);
  // handleSwitchAssetsFail sets pollLoadError so retry does not duplicate toast
  toast.innerText = '';
  ctx.sandbox.handleSwitchAssetsFail({ ok: false, toastMsg: 'Floor list refresh failed: floors-503', primaryErr: 'Floor list refresh failed: floors-503' });
  assert.equal(vm.runInContext('pollLoadError', ctx.sandbox), 'Floor list refresh failed: floors-503');
  toast.innerText = '';
  ctx.sandbox.handleDirtyFloorListErr('floors-503');
  assert.equal(toast.innerText, '');
  // reloadRobotSwitchAssets aligns primaryErr prefix with tryLoadMissingFloorAssets for loadMeta failure deduplication
  toast.innerText = '';
  const origLF1 = ctx.sandbox.loadFloors;
  ctx.sandbox.loadFloors = async () => true;
  ctx.sandbox.loadMeta = async () => { throw new Error('meta-500'); };
  const metaFailSw = await ctx.sandbox.reloadRobotSwitchAssets();
  assert.equal(metaFailSw.primaryErr, 'Floor asset reload failed: meta-500');
  assert.match(metaFailSw.toastMsg, /meta-500/);
  ctx.sandbox.handleSwitchAssetsFail(metaFailSw);
  toast.innerText = '';
  ctx.sandbox.handleDirtyFloorListErr('meta-500', 'Floor asset reload failed');
  assert.equal(toast.innerText, '');
  ctx.sandbox.loadFloors = origLF1;
  ctx.sandbox.loadMeta = origLoadMeta;
  // refreshFloorsAfterCrud runs quiet reload across floor/robot switch and marks unloaded when quiet reload fails or dirty
  let lfQuietArgs = [];
  const origLF2 = ctx.sandbox.loadFloors;
  ctx.sandbox.loadFloors = async (o) => { lfQuietArgs.push(!!o?.quiet); return true; };
  vm.runInContext('floorReloadDirty = false; floorsLoaded = true;', ctx.sandbox);
  await ctx.sandbox.refreshFloorsAfterCrud(vm.runInContext('pollEpoch', ctx.sandbox) - 1);
  assert.deepEqual(lfQuietArgs, [true]);
  vm.runInContext('floorReloadDirty = true;', ctx.sandbox);
  await ctx.sandbox.refreshFloorsAfterCrud(vm.runInContext('pollEpoch', ctx.sandbox) - 1);
  assert.equal(vm.runInContext('floorsLoaded', ctx.sandbox), false);
  ctx.sandbox.loadFloors = async (o) => { lfQuietArgs.push(!!o?.quiet); return false; };
  vm.runInContext('floorReloadDirty = false; floorsLoaded = true;', ctx.sandbox);
  await ctx.sandbox.refreshFloorsAfterCrud(vm.runInContext('pollEpoch', ctx.sandbox) - 1);
  assert.equal(vm.runInContext('floorsLoaded', ctx.sandbox), false);
  ctx.sandbox.loadFloors = origLF2;
  // clearFloorPollLoadErr preserves Status poll error and Floor list refresh failed when includeFloorList=false
  vm.runInContext('pollLoadError = "Status poll error: 503";', ctx.sandbox);
  ctx.sandbox.clearFloorPollLoadErr();
  assert.equal(vm.runInContext('pollLoadError', ctx.sandbox), 'Status poll error: 503');
  vm.runInContext('pollLoadError = "Floor list refresh failed: 503";', ctx.sandbox);
  ctx.sandbox.clearFloorPollLoadErr(false);
  assert.equal(vm.runInContext('pollLoadError', ctx.sandbox), 'Floor list refresh failed: 503');
  ctx.sandbox.clearFloorPollLoadErr(true);
  assert.equal(vm.runInContext('pollLoadError', ctx.sandbox), '');
  // handleSwitchAssetsFail aligns #foot with pollLoadError primaryErr
  ctx.sandbox.handleSwitchAssetsFail({ ok: false, toastMsg: 'Map metadata refresh failed: meta-500', primaryErr: 'Floor asset reload failed: meta-500' });
  assert.equal(foot.innerText, 'Floor asset reload failed: meta-500');
  // cross-tab active_robot divergence on same pollEpoch protects modal/toast on both success (post-loadRobots) and failure
  toast.innerText = '';
  vm.runInContext('preview = { segments: [1] }; document.getElementById("calib_modal").open = true; calibModalEpoch = 1; calibLoadSeq = 1;', ctx.sandbox);
  ctx.sandbox.setCalibStatusText('Bot B status');
  await ctx.sandbox.finishCalibSaveRes({ success: true, status: { error: '' } }, 'Bot A preset', 'fail', 1, 1, true, null, vm.runInContext('pollEpoch', ctx.sandbox), 'bot_a');
  assert.ok(vm.runInContext('preview', ctx.sandbox));
  assert.equal(ctx.getEl('calib_status').innerText, 'Bot B status');
  assert.equal(toast.innerText, '');
  await ctx.sandbox.finishCalibSaveRes({ success: false, message: 'Bot A err' }, 'ok', 'fail', 1, 1, false, null, vm.runInContext('pollEpoch', ctx.sandbox), 'bot_a');
  assert.equal(ctx.getEl('calib_status').innerText, 'Bot B status');
  assert.equal(toast.innerText, '');
  const origLR2 = ctx.sandbox.loadRobots;
  ctx.sandbox.loadRobots = async () => { vm.runInContext('robotsData.active_robot = "bot_b";', ctx.sandbox); return true; };
  await ctx.sandbox.applyCalibSaveOk({ success: true, status: { error: '' } }, 'Bot A late', 1, 1, true, null, vm.runInContext('pollEpoch', ctx.sandbox), 'r1');
  assert.equal(ctx.getEl('calib_status').innerText, 'Bot B status');
  assert.equal(toast.innerText, '');
  ctx.sandbox.loadRobots = origLR2;
  ctx.sandbox.apiRequest = origApi;
  assert.ok(metaCalls >= 0);
});

test('floor fallback recovery, stale crud reload guard, and cross-tab modal cleanup', async () => {
  const ctx = loadAppSandbox();
  const foot = ctx.getEl('foot');
  // Non-throw floor list fallback preserved while unloaded and recovered once loaded
  vm.runInContext(`mode = 'select'; mapLoadFailed = false; floorsLoaded = false; metaLoaded = true; zonesLoaded = true; startupLoadError = '';`, ctx.sandbox);
  vm.runInContext(`pollLoadError = 'Floor list refresh failed.';`, ctx.sandbox);
  foot.innerText = 'Floor list refresh failed.';
  ctx.sandbox.clearFloorPollLoadErr(false);
  assert.equal(vm.runInContext('pollLoadError', ctx.sandbox), 'Floor list refresh failed.');
  ctx.sandbox.clearRecoveredPollErr(false);
  assert.equal(vm.runInContext('pollLoadError', ctx.sandbox), 'Floor list refresh failed.');
  assert.equal(foot.innerText, 'Floor list refresh failed.');
  vm.runInContext(`pollLoadError = 'Floor list refresh failed: 500';`, ctx.sandbox);
  foot.innerText = 'Floor list refresh failed: 500';
  ctx.sandbox.clearRecoveredPollErr(false);
  assert.equal(vm.runInContext('pollLoadError', ctx.sandbox), 'Floor list refresh failed: 500');
  assert.equal(foot.innerText, 'Floor list refresh failed: 500');
  ctx.sandbox.applyFloorsResponse(ctx.getEl('floor_select'), { active_floor: 'f1', floors: [{ id: 'f1', name: 'Main' }] });
  assert.equal(vm.runInContext('pollLoadError', ctx.sandbox), '');
  assert.equal(foot.innerText, vm.runInContext('DEFAULT_FOOT_HINT', ctx.sandbox));
  // Non-throw switch asset fallback message recovers in #foot
  foot.innerText = 'Robot switched, but failed to reload map/zones.';
  ctx.sandbox.clearRecoveredPollErr(false);
  assert.equal(foot.innerText, vm.runInContext('DEFAULT_FOOT_HINT', ctx.sandbox));
  // Superseded stale refreshFloorsAfterCrud does not clobber floorsLoaded; non-quiet real failure does
  const origLF = ctx.sandbox.loadFloors;
  vm.runInContext('floorsLoaded = true; floorReloadDirty = false;', ctx.sandbox);
  ctx.sandbox.loadFloors = async () => { vm.runInContext('floorsLoadSeq += 3;', ctx.sandbox); return false; };
  await ctx.sandbox.refreshFloorsAfterCrud(vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(vm.runInContext('floorsLoaded', ctx.sandbox), true);
  ctx.sandbox.loadFloors = async () => { vm.runInContext('floorsLoadSeq += 1;', ctx.sandbox); return false; };
  await ctx.sandbox.refreshFloorsAfterCrud(vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(vm.runInContext('floorsLoaded', ctx.sandbox), false);
  ctx.sandbox.loadFloors = origLF;
  // Cross-tab active_robot change closes stale calib modal & loaded tuning modal, keeps in-flight tuning modal
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A' }] }; document.getElementById('calib_modal').open = true; document.getElementById('tuning_modal').open = true; tuningLoaded = true; tuningRobotId = 'bot_a';`, ctx.sandbox);
  ctx.sandbox.applyRobotsPayload({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'B' }] }, 9);
  assert.equal(ctx.getEl('calib_modal').open, false);
  assert.equal(ctx.getEl('tuning_modal').open, false);
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A' }] }; document.getElementById('tuning_modal').open = true; tuningLoaded = false; tuningRobotId = 'bot_b';`, ctx.sandbox);
  ctx.sandbox.applyRobotsPayload({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'B' }] }, 10);
  assert.equal(ctx.getEl('tuning_modal').open, true);
});

test('in-flight tuning modal close with toast, floor asset recovery, and failed superseding crud refresh', async () => {
  let holdTuning;
  const ctx = loadAppSandbox((url) => {
    if (url.endsWith('/tuning')) return new Promise((r) => { holdTuning = r; });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const foot = ctx.getEl('foot'), toast = ctx.getEl('toast_txt');
  // In-flight/failed bot_a tuning modal closes on cross-tab bot_a -> bot_b with explanatory toast
  toast.innerText = '';
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A' }] }; document.getElementById('calib_modal').open = false; document.getElementById('tuning_modal').open = true; tuningLoaded = false; tuningRobotId = 'bot_a';`, ctx.sandbox);
  ctx.sandbox.applyRobotsPayload({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'B' }] }, 20);
  assert.equal(ctx.getEl('tuning_modal').open, false);
  assert.match(toast.innerText, /Active robot changed; reopen tuning/);
  // Both calib and tuning open shows combined toast
  toast.innerText = '';
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A' }] }; document.getElementById('calib_modal').open = true; document.getElementById('tuning_modal').open = true; tuningLoaded = false; tuningRobotId = 'bot_a';`, ctx.sandbox);
  ctx.sandbox.applyRobotsPayload({ active_robot: 'bot_b', robots: [{ id: 'bot_b', name: 'B' }] }, 21);
  assert.match(toast.innerText, /calibration\/tuning/);
  // fetchAndApplyTuning defense-in-depth closes and toasts if active_robot diverged mid-request
  toast.innerText = '';
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'A' }] }; document.getElementById('tuning_modal').open = true; tuningModalEpoch = 1; tuningFetchSeq = 1; tuningRobotId = 'bot_a';`, ctx.sandbox);
  const p = ctx.sandbox.fetchAndApplyTuning({ id: 'bot_a', name: 'A' }, 1, true);
  vm.runInContext(`robotsData.active_robot = 'bot_b';`, ctx.sandbox);
  holdTuning({ ok: true, json: async () => ({ success: true, tuning: {}, model_defaults: {} }) });
  await p;
  assert.equal(ctx.getEl('tuning_modal').open, false);
  assert.match(toast.innerText, /Active robot changed; reopen tuning/);
  // isFloorAssetErrTxt matches Floor asset reload failed and Switched to ... reloading map/zones failed
  for (const txt of ['Floor asset reload failed: 500', 'Switched to f2, but reloading map/zones failed: 500. Retrying.']) {
    assert.equal(ctx.sandbox.isFloorAssetErrTxt(txt), true);
  }
  vm.runInContext(`mode = 'select'; mapLoadFailed = false;`, ctx.sandbox);
  foot.innerText = 'Floor asset reload failed: 500';
  ctx.sandbox.restoreFootAfterRecovery((t) => ctx.sandbox.isFloorAssetErrTxt(t));
  assert.equal(foot.innerText, vm.runInContext('DEFAULT_FOOT_HINT', ctx.sandbox));
  // Failed superseding quiet loadFloors after CRUD clears floorsLoaded; success clears dirty flag
  const origLF = ctx.sandbox.loadFloors;
  vm.runInContext('floorsLoaded = true; floorReloadDirty = false; floorsCrudRefreshDirty = false;', ctx.sandbox);
  ctx.sandbox.loadFloors = async () => {
    vm.runInContext('floorsLoadSeq += 2;', ctx.sandbox);
    ctx.sandbox.handleLoadFloorsError(new Error('500'), true);
    return false;
  };
  await ctx.sandbox.refreshFloorsAfterCrud(vm.runInContext('pollEpoch', ctx.sandbox));
  assert.equal(vm.runInContext('floorsLoaded', ctx.sandbox), false);
  assert.equal(vm.runInContext('floorsCrudRefreshDirty', ctx.sandbox), false);
  vm.runInContext('floorsCrudRefreshDirty = true;', ctx.sandbox);
  ctx.sandbox.applyFloorsResponse(ctx.getEl('floor_select'), { active_floor: 'f1', floors: [{ id: 'f1', name: 'Main' }] });
  assert.equal(vm.runInContext('floorsLoaded', ctx.sandbox), true);
  assert.equal(vm.runInContext('floorsCrudRefreshDirty', ctx.sandbox), false);
  ctx.sandbox.loadFloors = origLF;
});

test('cross-tab resync preserves switch toast and in-tab floor switch clears dirty crud flag', async () => {
  const ctx = loadAppSandbox((url) => {
    if (url === 'api/robots') {
      return Promise.resolve({ ok: true, json: async () => ({ active_robot: 'bot_b', robots: [{ id: 'bot_a', name: 'Alpha' }, { id: 'bot_b', name: 'Beta' }], tuning_schema: [] }) });
    }
    if (url === 'api/meta') return Promise.resolve({ ok: true, json: async () => ({ width: 100, height: 100, resolution: 0.05, origin: [-2, -2, 0] }) });
    if (url === 'api/zones') return Promise.resolve({ ok: true, json: async () => ({ cleaning_zones: [], keepout_zones: [], brush_off_zones: [], room_dividers: [] }) });
    return Promise.resolve({ ok: true, json: async () => ({ success: true }) });
  });
  const toast = ctx.getEl('toast_txt');
  toast.innerText = '';
  vm.runInContext(`robotsData = { active_robot: 'bot_a', robots: [{ id: 'bot_a', name: 'Alpha' }, { id: 'bot_b', name: 'Beta' }], tuning_schema: [] }; document.getElementById('calib_modal').open = true; document.getElementById('tuning_modal').open = true; tuningLoaded = true; tuningRobotId = 'bot_a'; tuningModalEpoch = 1;`, ctx.sandbox);
  await ctx.sandbox.resyncInvalidatedTuning('bot_a', 'Tuning saved.');
  assert.equal(ctx.getEl('tuning_modal').open, false);
  assert.equal(ctx.getEl('calib_modal').open, false);
  assert.match(toast.innerText, /Alpha: Tuning saved\. Active robot changed; reopen calibration\/tuning/);
  // In-tab applyActivatedFloor clears dirty crud refresh flag so next poll retries api/floors
  vm.runInContext('floorsLoaded = true; floorsCrudRefreshDirty = true;', ctx.sandbox);
  await ctx.sandbox.applyActivatedFloor('f2', { active_floor: 'f2' });
  assert.equal(vm.runInContext('floorsLoaded', ctx.sandbox), false);
  assert.equal(vm.runInContext('floorsCrudRefreshDirty', ctx.sandbox), false);
});

test('edit room divider UI: move, add via midpoint/segment/end, remove min-2, save PATCH, cancel, 404, and prune', async () => {
  const patches = [];
  let patchMode = 'ok';
  let zonesResp = {
    cleaning_zones: [{ id: 'r1', name: 'A', polygon: [[0, 0], [4, 0], [4, 4], [0, 4]] }],
    room_dividers: [{ id: 'd1', points: [[1, 1], [3, 1]] }],
    keepout_zones: [],
    brush_off_zones: [],
  };
  const ctx = loadAppSandbox(async (url, opt) => {
    if (url.startsWith('api/zones/dividers/') && opt?.method === 'PATCH') {
      patches.push({ url, body: JSON.parse(opt.body) });
      if (patchMode === 'fail') return { ok: true, status: 200, json: async () => ({ success: false, message: 'Bad divider' }) };
      if (patchMode === '404') return { ok: false, status: 404, json: async () => ({ success: false, message: 'Not found' }) };
      return { ok: true, status: 200, json: async () => ({ success: true, divider: { id: 'd1', points: JSON.parse(opt.body).points } }) };
    }
    if (url === 'api/zones') return { ok: true, status: 200, json: async () => zonesResp };
    return { ok: true, status: 200, json: async () => ({ success: true }) };
  });
  const { sandbox, getEl } = ctx;
  const cv = getEl('cv');
  const win = sandbox.window;
  cv.width = 400; cv.height = 400;
  cv.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 400 });
  vm.runInContext(`meta = { width: 400, height: 400, resolution: 0.01, origin: [0, 0, 0] }; S = 1; zones = ${JSON.stringify(zonesResp)}; renderLists();`, sandbox);

  // Row includes Edit button with semantic focus key
  const row0 = getEl('div_list').children[0];
  const editBtn = row0.children.find(c => c.getAttribute?.('data-focus-key') === 'divider:d1:edit');
  assert.ok(editBtn);
  assert.equal(editBtn.textContent, 'Edit');

  // Entering edit_divider copies points, toggles drawbar buttons, and highlights divider
  editBtn.onclick();
  assert.equal(vm.runInContext('mode', sandbox), 'edit_divider');
  assert.equal(vm.runInContext('editDividerId', sandbox), 'd1');
  assert.deepEqual(Array.from(vm.runInContext('polyPts', sandbox), p => Array.from(p)), [[1, 1], [3, 1]]);
  assert.equal(getEl('draw_save_btn').innerText, 'Save Changes');
  assert.equal(getEl('draw_undo_btn').style.display, 'none');
  assert.equal(getEl('draw_remove_pt_btn').style.display, '');
  assert.equal(getEl('draw_remove_pt_btn').disabled, true);
  assert.equal(vm.runInContext('canHoverDraft()', sandbox), false);

  // Drawing hides original divider and renders edit draft handles
  vm.runInContext('draw();', sandbox);
  let touchPrevented = false;
  cv._emit('touchstart', { touches: [{ clientX: 200, clientY: 299 }], preventDefault() { touchPrevented = true; } });
  assert.equal(touchPrevented, true, 'touchstart prevents default on midpoint handle');
  let emptyPrevented = false;
  cv._emit('touchstart', { touches: [{ clientX: 20, clientY: 20 }], preventDefault() { emptyPrevented = true; } });
  assert.equal(emptyPrevented, false, 'touchstart allows scrolling on empty map');

  // Move vertex via pointer drag (world (1,1) -> canvas (100,299))
  cv._emit('pointerdown', { pointerId: 1, pointerType: 'mouse', button: 0, clientX: 100, clientY: 299 });
  assert.equal(vm.runInContext('selectedVertexIdx', sandbox), 0);
  cv._emit('pointermove', { pointerId: 1, pointerType: 'mouse', clientX: 100, clientY: 199 });
  win._emit('pointerup', { pointerId: 1 });
  assert.equal(vm.runInContext('polyPts[0][1]', sandbox), 2);
  // Cannot remove when only 2 points exist
  assert.equal(getEl('draw_remove_pt_btn').disabled, true);
  sandbox.removeDraftPoint(0);
  assert.equal(vm.runInContext('polyPts.length', sandbox), 2);

  // Drag midpoint handle inserts and moves a 3rd point: segment (1,2)-(3,1) midpoint is (2,1.5) -> canvas (200,249)
  cv._emit('pointerdown', { pointerId: 2, pointerType: 'mouse', button: 0, clientX: 200, clientY: 249 });
  assert.equal(vm.runInContext('polyPts.length', sandbox), 3);
  cv._emit('pointermove', { pointerId: 2, pointerType: 'mouse', clientX: 200, clientY: 199 });
  win._emit('pointerup', { pointerId: 2 });
  assert.deepEqual(Array.from(vm.runInContext('polyPts[1]', sandbox)), [2, 2]);
  assert.equal(getEl('draw_remove_pt_btn').disabled, false);

  // Clicking on segment adds another point; clicking past start prepends; clicking past end appends
  vm.runInContext('suppressClickOnce = false; suppressClickUntil = 0;', sandbox);
  await cv._emit('click', { clientX: 150, clientY: 199 });
  assert.equal(vm.runInContext('polyPts.length', sandbox), 4);
  await cv._emit('click', { clientX: 20, clientY: 199 });
  assert.equal(vm.runInContext('polyPts[0][0]', sandbox), 0.2);
  await cv._emit('click', { clientX: 380, clientY: 299 });
  assert.equal(vm.runInContext('polyPts[polyPts.length - 1][0]', sandbox), 3.8);

  // Ctrl+Z does NOT pop points in edit_divider mode; Delete removes selected point
  const countBeforeKeys = vm.runInContext('polyPts.length', sandbox);
  vm.runInContext(`handleKeydown({ key: 'z', ctrlKey: true, target: { tagName: 'BODY' }, preventDefault() {} });`, sandbox);
  assert.equal(vm.runInContext('polyPts.length', sandbox), countBeforeKeys);
  vm.runInContext(`handleKeydown({ key: 'Delete', target: { tagName: 'BODY' }, preventDefault() {} });`, sandbox);
  assert.equal(vm.runInContext('polyPts.length', sandbox), countBeforeKeys - 1);

  // Right-click (contextmenu) on vertex removes it
  const prevLen = vm.runInContext('polyPts.length', sandbox);
  let ctxPrevented = false;
  cv._emit('contextmenu', { clientX: 20, clientY: 199, preventDefault() { ctxPrevented = true; } });
  assert.equal(ctxPrevented, true);
  assert.equal(vm.runInContext('polyPts.length', sandbox), prevLen - 1);

  // Failure preserves edit_divider mode and points
  patchMode = 'fail';
  await sandbox.finishPoly();
  assert.equal(vm.runInContext('mode', sandbox), 'edit_divider');
  assert.equal(patches.length, 1);

  // Success sends PATCH and returns to select
  patchMode = 'ok';
  await sandbox.finishPoly();
  assert.equal(patches[1].url, 'api/zones/dividers/d1');
  assert.equal(vm.runInContext('mode', sandbox), 'select');

  // Escape/Cancel discards edits without PATCH
  sandbox.startEditDivider('d1');
  sandbox.handleEditDividerClick(3.9, 1.0);
  sandbox.setMode('select');
  assert.equal(patches.length, 2);

  // 404 on PATCH exits edit_divider and refreshes zones
  patchMode = '404';
  sandbox.startEditDivider('d1');
  await sandbox.finishPoly();
  assert.equal(vm.runInContext('mode', sandbox), 'select');

  // Concurrent deletion during refreshZones prunes edit_divider cleanly
  sandbox.startEditDivider('d1');
  zonesResp = { cleaning_zones: [], room_dividers: [], keepout_zones: [], brush_off_zones: [] };
  await sandbox.refreshZones();
  assert.equal(vm.runInContext('mode', sandbox), 'select');
  assert.equal(vm.runInContext('editDividerId', sandbox), null);
});
