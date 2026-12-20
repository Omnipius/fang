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
  const patched = appJsSrc.replace(/\ninit\(\);\s*$/, '\n');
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
