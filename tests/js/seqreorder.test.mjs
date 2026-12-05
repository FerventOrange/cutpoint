// A reorder or removal while "Play sequence" runs (#1579): the playing clip stays, and the play
// continues with the clip that now follows it; a clip cued for the old order is not used.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

const B = '/api/projects/p1/sources/s2?t=x';

/** h001 (a.mp4 10-18), h002 (a.mp4 100-108), h003 (b.mp4 50-58), in the order ``ids``, playing from the first. */
async function playing(t, ids = ['h001', 'h002', 'h003']) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const p = makeProject();
  p.sources.push({ id: 's2', path: '/videos/b.mp4', name: 'b.mp4', status: 'ready', url: B, duration: 300 });
  Object.assign(p.highlights.candidates[2], { source: '/videos/b.mp4', start: 50, end: 58 });
  const by = Object.fromEntries(p.highlights.candidates.map((c) => [c.id, c]));
  p.review = { segments: ids.map((id) => ({ id, source: by[id].source, start: by[id].start, end: by[id].end, label: by[id].label })) };
  const page = await boot({ project: p });
  const d = page.document;
  t.after(() => {
    const b = d.querySelector('#seqPlayBtn');
    if (b.textContent === 'Stop') b.click();
    page.close();
  });
  const [one, two] = ['#video', '#video2'].map((s) => d.querySelector(s));
  const s = {
    one, two, d, page,
    active: () => d.querySelector('.screen video.active'),
    row: () => d.querySelector('#seqList li.playing')?.dataset.id,
    ids: () => [...d.querySelectorAll('#seqList > li')].map((li) => li.dataset.id),
    btn: () => d.querySelector('#seqPlayBtn').textContent,
    async at(at) {
      s.active().__media.currentTime = at;
      t.mock.timers.tick(20);
      await page.settle();
    },
    async click(sel) { d.querySelector(sel).click(); await page.settle(); },
    /** Remove a clip: the page asks first. */
    async remove(id) {
      await s.click(`#seqList li[data-id=${id}] [data-act=remove]`);
      const dlg = d.querySelector('#confirmDialog');
      dlg.returnValue = 'ok';
      dlg.removeAttribute('open');
      dlg.dispatchEvent(new page.window.Event('close'));
      await page.settle();
    },
  };
  d.querySelector('#seqPlayBtn').click();
  await page.settle();
  for (const el of [one, two]) if (el.dataset.url && !(el.__media.readyState > 0)) el.__media.loaded(600);
  await page.settle();
  return s;
}

test('moving a clip while playing: the clip that now follows the playing one plays next', async (t) => {
  const s = await playing(t);
  assert.equal(s.row(), 'h001');
  await s.click('#seqList li[data-id=h003] [data-act=up]'); // h001, h003, h002
  assert.deepEqual(s.ids(), ['h001', 'h003', 'h002']);
  assert.equal(s.row(), 'h001', 'the playing clip stays');
  assert.equal(s.two.dataset.url, B, 'b.mp4 is cued: it is next now');
  s.two.__media.loaded(300);
  await s.at(18);
  assert.equal(s.row(), 'h003', 'not h002, the old neighbour');
  await s.at(58);
  assert.equal(s.row(), 'h002');
});

test('moving the playing clip itself continues with the clip after it in the new order', async (t) => {
  const s = await playing(t);
  await s.click('#seqList li[data-id=h001] [data-act=down]'); // h002, h001, h003
  assert.equal(s.row(), 'h001');
  await s.at(18);
  assert.equal(s.row(), 'h003', 'h002 now comes before it');
});

test('a clip cued for the old order is not used once it is no longer next', async (t) => {
  const s = await playing(t, ['h001', 'h003', 'h002']);
  assert.equal(s.two.dataset.url, B, 'h003 is cued');
  await s.click('#seqList li[data-id=h002] [data-act=up]'); // h001, h002, h003
  assert.equal(s.two.dataset.url, undefined, 'the cue was dropped');
  await s.at(18);
  assert.equal(s.row(), 'h002');
  assert.equal(s.active(), s.one, 'no swap to the stale cue');
  assert.equal(s.one.__media.currentTime, 100);
});

test('removing the playing clip continues with the clip now in its place', async (t) => {
  const s = await playing(t);
  await s.at(18);
  assert.equal(s.row(), 'h002');
  await s.remove('h002');
  assert.deepEqual(s.ids(), ['h001', 'h003']);
  assert.equal(s.row(), 'h003');
  assert.equal(s.btn(), 'Stop', 'still playing');
});

test('removing the playing last clip, with nothing after it, stops the sequence', async (t) => {
  const s = await playing(t);
  await s.at(18);
  await s.remove('h002');
  await s.remove('h003');
  assert.equal(s.btn(), 'Play sequence');
});

test('a removed clip that was not playing is skipped', async (t) => {
  const s = await playing(t);
  await s.remove('h002');
  await s.at(18);
  assert.equal(s.row(), 'h003');
});
