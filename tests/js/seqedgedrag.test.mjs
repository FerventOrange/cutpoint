// Dragging a clip's edge while "Play sequence" runs (#1577): the sequence pauses, so the playhead
// meeting the moving edge does not move on to the next clip; on release the same clip plays on from
// a pre-roll before the new end. A key step and a rolled cut never skip either; stopped, nothing changes.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

/** h001 (10-18) and h002 (100-108) of a.mp4, playing; the rail is 1000 px wide, so a drag maps 1:1 to the view. */
async function playing(t, { play = true } = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const p = makeProject();
  p.review = { segments: p.highlights.candidates.slice(0, 2).map((c) => ({ id: c.id, source: c.source, start: c.start, end: c.end, label: c.label })) };
  const page = await boot({ project: p });
  const { document: d, window: w } = page;
  t.after(() => {
    const b = d.querySelector('#seqPlayBtn');
    if (b.textContent === 'Stop') b.click();
    page.close();
  });
  const rail = d.querySelector('#rail');
  Object.defineProperty(rail, 'clientWidth', { value: 1000, configurable: true });
  rail.getBoundingClientRect = () => ({ left: 0, right: 1000, top: 0, bottom: 20, width: 1000, height: 20 });
  w.PointerEvent ??= w.MouseEvent;
  const v = d.querySelector('#video');
  const m = {
    page, d, v, w,
    row: () => d.querySelector('#seqList li.playing')?.dataset.id,
    range: (id) => d.querySelector(`#seqList li[data-id=${id}] .seq-main`).title,
    ev(el, type, x) {
      el.dispatchEvent(Object.assign(new w.MouseEvent(type, { clientX: x, button: 0, bubbles: true, cancelable: true }), { pointerId: 1, pointerType: 'mouse' }));
    },
    px(sec) {
      const secs = (s) => s.split(':').reduce((a, q) => a * 60 + Number(q), 0);
      const lo = secs(d.querySelector('#winLo').textContent);
      const hi = secs(d.querySelector('#winHi').textContent);
      return ((sec - lo) / (hi - lo)) * 1000;
    },
    async tick(ms = 20) { t.mock.timers.tick(ms); await page.settle(); },
    /** The player reaches source time ``at``; one frame runs. */
    async at(at) { v.__media.currentTime = at; await m.tick(); },
  };
  if (play) {
    d.querySelector('#seqPlayBtn').click();
    await page.settle();
    v.__media.loaded(600);
    await page.settle();
  }
  return m;
}

test('dragging the end during sequence play pauses it: the playhead meeting the edge does not skip', async (t) => {
  const m = await playing(t);
  await m.at(17.5);
  assert.equal(m.row(), 'h001');
  const end = m.d.querySelector('#endHandle');
  m.ev(end, 'pointerdown', m.px(18));
  m.ev(end, 'pointermove', m.px(16)); // the edge moves behind the playhead
  await m.tick(200);
  assert.equal(m.v.paused, true, 'playback waits for the release');
  await m.at(17.5);
  assert.equal(m.row(), 'h001', 'no move to the next clip');
  assert.equal(m.range('h001'), '0:10.00 to 0:16.00');
  assert.equal(m.v.__media.currentTime, 17.5, 'paused where it was; the edge frame is shown by the seek');
});

test('releasing the edge plays the same clip on from a pre-roll before the new end', async (t) => {
  const m = await playing(t);
  await m.at(17.5);
  const end = m.d.querySelector('#endHandle');
  m.ev(end, 'pointerdown', m.px(18));
  m.ev(end, 'pointermove', m.px(16));
  await m.tick(200);
  m.ev(end, 'pointerup', m.px(16));
  m.ev(end, 'lostpointercapture', m.px(16));
  await m.page.settle();
  assert.equal(m.v.paused, false, 'playing again');
  assert.equal(m.row(), 'h001', 'the same clip');
  assert.equal(m.v.__media.currentTime, 14, '2 s before the new end');
  await m.at(15.9);
  assert.equal(m.row(), 'h001');
  await m.at(16);
  assert.equal(m.row(), 'h002', 'then the sequence moves on at the new end');
});

test('a drag that is only a click leaves sequence play running', async (t) => {
  const m = await playing(t);
  await m.at(12);
  const end = m.d.querySelector('#endHandle');
  m.ev(end, 'pointerdown', m.px(18));
  m.ev(end, 'pointerup', m.px(18));
  m.ev(end, 'lostpointercapture', m.px(18));
  await m.page.settle();
  assert.equal(m.v.paused, false);
  assert.equal(m.row(), 'h001');
});

test('a key step of the end during sequence play seeks before the new end and plays on, no skip', async (t) => {
  const m = await playing(t);
  await m.at(17.5);
  const end = m.d.querySelector('#endHandle');
  end.dispatchEvent(new m.w.KeyboardEvent('keydown', { key: 'ArrowLeft', shiftKey: true, bubbles: true, cancelable: true })); // 1 s back
  await m.page.settle();
  await m.tick();
  assert.equal(m.range('h001'), '0:10.00 to 0:17.00');
  assert.equal(m.row(), 'h001');
  assert.equal(m.v.paused, false);
  assert.equal(m.v.__media.currentTime, 15);
});

test('not playing: a drag moves the edge and starts nothing', async (t) => {
  const m = await playing(t, { play: false });
  m.v.__media.loaded(600);
  await m.page.settle();
  const end = m.d.querySelector('#endHandle');
  m.ev(end, 'pointerdown', m.px(18));
  m.ev(end, 'pointermove', m.px(16));
  await m.tick(200);
  m.ev(end, 'pointerup', m.px(16));
  m.ev(end, 'lostpointercapture', m.px(16));
  await m.page.settle();
  assert.equal(m.range('h001'), '0:10.00 to 0:16.00');
  assert.equal(m.v.paused, true, 'still paused');
  assert.ok(!m.v.__media.calls.includes('play'));
});
