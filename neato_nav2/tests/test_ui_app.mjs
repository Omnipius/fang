import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import vm from 'node:vm';

const appJsPath = path.resolve(path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1')), '../app/static/app.js');
const appJsSrc = fs.readFileSync(appJsPath, 'utf8');

function makeElement(tag = 'div') {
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
    addEventListener() {},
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

function loadAppSandbox() {
  const els = new Map();
  const getEl = (id) => {
    if (!els.has(id)) els.set(id, makeElement());
    return els.get(id);
  };
  const fetches = [];
  const createdImages = [];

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
    Image: FakeImage,
    performance: { now: () => 1000 },
    requestAnimationFrame: () => 1,
    setTimeout: () => 1,
    clearTimeout: () => {},
    setInterval: () => 1,
    alert: () => {},
    confirm: () => true,
    prompt: () => 'Kitchen',
    fetch: async (url, opt) => {
      fetches.push({ url, opt });
      return {
        ok: true,
        status: 200,
        json: async () => (url === 'api/meta' ? { width: 100, height: 100, resolution: 0.05, origin: [0, 0, 0] } : url === 'api/zones' ? { cleaning_zones: [], keepout_zones: [], room_dividers: [] } : { status: {}, mission: {} }),
      };
    },
    window: { addEventListener() {} },
    document: {
      getElementById: getEl,
      createElement: (tag) => makeElement(tag),
      createTextNode: (t) => ({ nodeType: 3, textContent: t }),
    },
  };
  // Strip trailing init() auto-run so tests control execution cleanly
  const patched = appJsSrc.replace(/\n(?:void\s+)?init\(\);\s*$/, '\n');
  vm.createContext(sandbox);
  vm.runInContext(patched, sandbox, { filename: 'app.js' });
  return { sandbox, getEl, fetches, createdImages };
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
