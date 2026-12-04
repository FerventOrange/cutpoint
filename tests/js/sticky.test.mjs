// A clip's own edge settings in the trim row (#1467): an edge moved by hand sticks (sticky_start /
// sticky_end), Reset to moment clears that, and the toggle beside it turns the clip's smart tail and
// speech-aware cuts off (smart_tail and speech_aware false) and on again.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

async function page(t, { project, routes = {} } = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const asked = [];
  let saved = null;
  const p = await boot({
    project,
    routes: {
      'POST /api/projects/p1/edges': (req) => { asked.push(req.body); return { edges: {} }; },
      'PUT /api/projects/p1/review': (req) => { saved = req.body; return {}; },
      ...routes,
    },
  });
  t.after(() => p.close());
  const w = p.window;
  const m = {
    page: p, w, asked,
    saved: () => saved,
    $: (s) => p.document.querySelector(s),
    async click(sel) { m.$(sel).click(); await p.settle(); },
    async key(sel, key) {
      m.$(sel).dispatchEvent(new w.KeyboardEvent('keydown', { key, bubbles: true, cancelable: true }));
      await p.settle();
    },
    /** The row of the last /edges question, a moment after the last change. */
    async row() {
      t.mock.timers.tick(400);
      await p.settle();
      return m.asked.at(-1).segments[0];
    },
  };
  return m;
}

const oneRow = (extra = {}) => {
  const p = makeProject();
  const c = p.highlights.candidates.find((x) => x.id === 'h001'); // 10 to 18
  p.review = { segments: [{ id: 'h001', source: c.source, start: c.start, end: c.end, label: c.label, ...extra }] };
  return p;
};
const FLAGS = ['smart_tail', 'speech_aware', 'sticky_start', 'sticky_end'];
const flags = (row) => Object.fromEntries(FLAGS.filter((k) => k in row).map((k) => [k, row[k]]));

test('dragging an edge makes only that edge sticky, in the plan asked for and in Save', async (t) => {
  const m = await page(t, { project: oneRow() });
  assert.deepEqual(flags(await m.row()), {}, 'an untouched row has none');
  const rail = m.$('#rail');
  Object.defineProperty(rail, 'clientWidth', { value: 1000, configurable: true });
  rail.getBoundingClientRect = () => ({ left: 0, right: 1000, top: 0, bottom: 20, width: 1000, height: 20 });
  const handle = m.$('#endHandle');
  const ev = (type, x) => handle.dispatchEvent(Object.assign(new m.w.MouseEvent(type, { clientX: x, button: 0, bubbles: true, cancelable: true }), { pointerId: 1, pointerType: 'mouse' }));
  const secs = (text) => text.split(':').reduce((a, p) => a * 60 + Number(p), 0);
  const lo = secs(m.$('#winLo').textContent);
  const hi = secs(m.$('#winHi').textContent);
  const px = (sec) => ((sec - lo) / (hi - lo)) * 1000;
  ev('pointerdown', px(18));
  ev('pointermove', px(20));
  t.mock.timers.tick(16);
  await m.page.settle();
  ev('pointerup', px(20));
  ev('lostpointercapture', px(20));
  await m.page.settle();
  const row = await m.row();
  assert.equal(row.end, 20);
  assert.deepEqual(flags(row), { sticky_end: true });
  await m.click('#saveBtn');
  assert.deepEqual(flags(m.saved().segments[0]), { sticky_end: true });
});

test('a keyboard nudge of the start sticks the start; Reset to moment clears both edges', async (t) => {
  const m = await page(t, { project: oneRow({ sticky_end: true }) });
  assert.equal(m.$('#resetBtn').disabled, false, 'a sticky edge at the analyzed time can still be reset');
  await m.key('#startHandle', 'ArrowRight');
  assert.deepEqual(flags(await m.row()), { sticky_start: true, sticky_end: true });
  await m.click('#resetBtn');
  const row = await m.row();
  assert.deepEqual([row.start, row.end], [10, 18]);
  assert.deepEqual(flags(row), {});
  assert.equal(m.$('#resetBtn').disabled, true);
});

test('the clip toggle turns its tail and speech-aware cuts off and on, and its label says which', async (t) => {
  const m = await page(t, { project: oneRow() });
  const btn = m.$('#smartClipBtn');
  assert.equal(btn.hidden, false);
  assert.equal(btn.textContent, 'Disable Tail + Speech aware');
  assert.equal(btn.tagName, 'BUTTON', 'keyboard reachable, named by its text');
  await m.click('#smartClipBtn');
  assert.deepEqual(flags(await m.row()), { smart_tail: false, speech_aware: false });
  assert.equal(btn.textContent, 'Enable Tail + Speech aware');
  await m.click('#undoBtn');
  assert.deepEqual(flags(await m.row()), {}, 'one undo step');
  await m.click('#smartClipBtn');
  await m.click('#smartClipBtn');
  assert.deepEqual(flags(await m.row()), {});
  assert.equal(btn.textContent, 'Disable Tail + Speech aware');
});

test('the clip toggle is hidden while Smart edges is off', async (t) => {
  const m = await page(t, { project: oneRow() });
  const btn = m.$('#smartClipBtn');
  assert.equal(btn.hidden, false);
  m.$('#optSmart').checked = false;
  m.$('#optSmart').dispatchEvent(new m.w.Event('change', { bubbles: true }));
  await m.page.settle();
  assert.equal(btn.hidden, true, 'Smart edges off: every clip is cut at its trim already');
});

test('the clip toggle is hidden for an exact clip', async (t) => {
  const x = await page(t, { project: oneRow({ exact: true }) });
  assert.equal(x.$('#smartClipBtn').hidden, true, 'an exact clip is cut where it is anyway');
});

test('"exports as" is the plan of the row with its own settings', async (t) => {
  const asked = [];
  const m = await page(t, {
    project: oneRow({ sticky_end: true }),
    routes: { 'POST /api/projects/p1/edges': (req) => { asked.push(req.body); return { edges: { h001: { start: 9.5, end: 18, reason: 'speech-aware' } } }; } },
  });
  t.mock.timers.tick(400);
  await m.page.settle();
  assert.equal(asked.at(-1).segments[0].sticky_end, true);
  assert.equal(m.$('#cutOut').textContent, '8.50 s');
  assert.equal(m.$('#cutTail').textContent, '+0.50 s speech-aware');
});

test('a clip that is no analyzed moment gets "Unstick edges": it clears only the sticky flags (#1467)', async (t) => {
  const p = makeProject();
  const c = p.highlights.candidates.find((x) => x.id === 'h001');
  p.review = { segments: [{ id: 'r1', source: c.source, start: 30, end: 40, label: 'added', sticky_end: true }] };
  const m = await page(t, { project: p });
  const btn = m.$('#resetBtn');
  assert.equal(btn.textContent, 'Unstick edges');
  assert.equal(btn.disabled, false);
  await m.click('#resetBtn');
  const row = await m.row();
  assert.deepEqual([row.start, row.end], [30, 40], 'the trim stays');
  assert.deepEqual(flags(row), {});
  assert.equal(btn.disabled, true, 'nothing left to unstick');
  await m.click('#undoBtn');
  assert.deepEqual(flags(await m.row()), { sticky_end: true }, 'one undo step');
});

test('a clip the export leaves out says why on its Sequence row (#1467)', async (t) => {
  const m = await page(t, {
    project: oneRow(),
    routes: { 'POST /api/projects/p1/edges': () => ({ edges: { h001: { start: 10, end: 10, reason: 'left out: under 1 s beside a fixed edge' } } }) },
  });
  t.mock.timers.tick(400);
  await m.page.settle();
  const row = m.$('#seqList li[data-id=h001]');
  assert.match(row.textContent, /left out: under 1 s beside a fixed edge/);
});
