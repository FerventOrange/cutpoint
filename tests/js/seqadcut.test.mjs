// A sequence row planned shorter to leave an ad out (#1862): the planner's answer carries `ad_cut`
// and the row shows the "Ad cut" mark with its words; the stored range and the other rows stay.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

const WHY = 'Shortened to leave an ad out; the saved sequence is unchanged';

async function sequence(t, edges) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const p = makeProject();
  p.review = { segments: p.highlights.candidates.map((c) => ({ id: c.id, source: c.source, start: c.start, end: c.end, label: c.label })) };
  const page = await boot({ project: p, routes: { 'POST /api/projects/p1/edges': () => ({ edges }) } });
  t.after(() => page.close());
  t.mock.timers.tick(400); // /edges is asked 300 ms after the project opens
  await page.settle();
  return page.document;
}

test('a row planned shorter for an ad shows the Ad cut mark with its words, and no other row does', async (t) => {
  const d = await sequence(t, { h001: { start: 10, end: 14, ad_cut: true }, h002: { start: 100, end: 108 } });
  const row = d.querySelector('#seqList li[data-id="h001"]');
  const tag = row.querySelector('.tag.ad');
  assert.equal(tag.firstChild.textContent, 'Ad cut');
  assert.equal(tag.title, WHY);
  assert.equal(tag.querySelector('.vh').textContent, `, ${WHY.toLowerCase()}`);
  assert.match(row.querySelector('.seq-dur').textContent, /^4\.0 s/, 'the length is the planned one');
  assert.match(row.querySelector('.seq-main').title, / to .*18/, 'the range shown is the stored one');
  assert.equal(d.querySelectorAll('#seqList .tag.ad').length, 1);
});

test('a row the planner did not cut for an ad has no mark', async (t) => {
  const d = await sequence(t, { h001: { start: 10, end: 14 } });
  assert.equal(d.querySelectorAll('#seqList .tag.ad').length, 0);
});
