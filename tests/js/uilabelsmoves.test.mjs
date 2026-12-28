// The local labels' order pairs come only from the user's own moves (#1077): with ui_labels on, a
// save names the clips moved by a drag or by Alt+arrow keys since the last save (`moved`); Undo,
// a reorder by anything else and a save with the setting off send none.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

const withSegments = (...ids) => {
  const p = makeProject();
  p.review = { segments: ids.map((id) => {
    const c = p.highlights.candidates.find((x) => x.id === id);
    return { id, source: c.source, start: c.start, end: c.end, label: c.label };
  }) };
  return p;
};

async function open(t, on = true) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const page = await boot({
    project: withSegments('h001', 'h002', 'h003'),
    routes: {
      'GET /api/settings': { compress_peaks_set: false, ui_labels: on },
      'PUT /api/projects/p1/review': (req) => ({ segments: req.body.segments, updated: 'now' }),
    },
  });
  t.after(() => page.close());
  const d = page.document;
  const w = page.window;
  const fire = (el, type, types = ['application/x-cutpoint-clip']) => {
    const e = new w.Event(type, { bubbles: true, cancelable: true });
    e.dataTransfer = type === 'dragstart' ? { types: [], effectAllowed: '', setData() {} } : { types, effectAllowed: '' };
    e.clientX = e.clientY = 10;
    el.dispatchEvent(e);
  };
  const row = (id) => d.querySelector(`#seqList li[data-id=${id}]`);
  return {
    page,
    ids: () => [...d.querySelectorAll('#seqList > li')].map((li) => li.dataset.id),
    drag(id, onto) {
      fire(row(id), 'dragstart');
      fire(row(onto), 'dragover');
      fire(row(onto), 'drop');
    },
    altRight(id) {
      const block = d.querySelector(`#sbList .sb-block[data-id=${id}]`);
      block.focus();
      block.dispatchEvent(new w.KeyboardEvent('keydown', { key: 'ArrowRight', altKey: true, bubbles: true, cancelable: true }));
    },
    undo: () => d.querySelector('#undoBtn').click(),
    async save() {
      d.querySelector('#saveBtn').click();
      await page.settle();
      const puts = page.requests.filter((r) => r.method === 'PUT' && r.path.endsWith('/review'));
      return puts.at(-1)?.body;
    },
  };
}

test('a drag and an Alt+arrow move name their clips with the save, once', async (t) => {
  const m = await open(t);
  m.drag('h003', 'h001');
  assert.deepEqual(m.ids(), ['h003', 'h001', 'h002']);
  assert.deepEqual((await m.save()).moved, ['h003']);
  await m.page.settle();
  m.altRight('h001');
  assert.deepEqual(m.ids(), ['h003', 'h002', 'h001']);
  assert.deepEqual((await m.save()).moved, ['h001'], 'only the moves since the last save');
});

test('Undo of a move sends no move, and a later move starts afresh', async (t) => {
  const m = await open(t);
  m.drag('h003', 'h001');
  m.drag('h001', 'h003'); // h003 h001 h002 -> h001 h003 h002: a second move of the user's
  m.undo();
  assert.deepEqual(m.ids(), ['h003', 'h001', 'h002']);
  const body = await m.save();
  assert.deepEqual(body.segments.map((s) => s.id), ['h003', 'h001', 'h002']);
  assert.equal(body.moved, undefined, 'the order is no longer the one the last move left');
  await m.page.settle();
  m.drag('h002', 'h003');
  assert.deepEqual((await m.save()).moved, ['h002'], 'the undone moves are not sent later');
});

test('with the setting off a save sends no moves', async (t) => {
  const m = await open(t, false);
  m.drag('h003', 'h001');
  const body = await m.save();
  assert.equal(body.moved, undefined);
  assert.deepEqual(Object.keys(body).sort(), ['joins', 'segments']);
});
