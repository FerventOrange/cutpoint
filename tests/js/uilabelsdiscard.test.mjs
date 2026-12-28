// Local labels (#1077): a Discard in the AI Chat tells the server which proposal the user
// rejected, only while Settings' ui_labels is on; the call never holds up or changes the Discard.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, reply } from './harness.mjs';

const A = '/api/projects/p1/assistant';
const seg = (n, start) => ({ id: `h00${n}`, source: '/videos/a.mp4', start, end: start + 8, label: 'm' });
const AFTER = [seg(1, 10), seg(2, 100)];
const diff = AFTER.map((s) => ({ id: s.id, label: s.label, changes: ['added'], before: null, after: s }));
const proposal = (id, summary) => ({ kind: 'proposal', n: 1, id, summary, after: AFTER, diff, base_key: 'bk', suggestions: [] });
const DISCARDED = (id) => `${A}/proposals/${id}/discarded`;

async function page(t, { on, discarded = null } = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const events = [proposal('pr1', 'First'), { ...proposal('pr2', 'Second'), n: 2 }];
  const routes = {
    'GET /api/settings': { compress_peaks_set: false, ui_labels: on },
    [`GET ${A}`]: { provider: { name: 'ollama', label: 'Ollama', local: true }, consent: null, running: [], turns: [{ id: 't0', user: 'earlier', status: 'done', events, next: events.length }] },
    [`GET ${A}/history`]: { applied: [] },
  };
  if (discarded) for (const id of ['pr1', 'pr2']) routes[`POST ${DISCARDED(id)}`] = discarded;
  const p = await boot({ routes });
  t.after(() => p.close());
  const $ = (s) => p.document.querySelector(s);
  const click = async (s) => { $(s).click(); await p.settle(); };
  const sent = () => p.requests.filter((r) => r.method === 'POST' && r.path.endsWith('/discarded')).map((r) => [r.path, r.body]);
  return { p, $, click, sent };
}

/** Discard the previewed pr2 in the Sequence tab, then pr1 from its card (not previewed). */
async function discardBoth(m) {
  await m.click('#chatLog [data-pid="pr2"] [data-act="review"]');
  assert.equal(m.$('#propSummary').textContent, 'Second');
  await m.click('#propDiscard');
  assert.equal(m.$('#propPanel').hidden, true);
  await m.click('#chatLog [data-pid="pr1"] [data-act="discard"]');
  assert.match(m.$('#chatLog [data-pid="pr1"]').textContent, /Discarded/);
}

test('with ui_labels on, both Discards report their proposal by id, with no body', async (t) => {
  const m = await page(t, { on: true, discarded: reply(204) });
  await discardBoth(m);
  assert.deepEqual(m.sent(), [[DISCARDED('pr2'), undefined], [DISCARDED('pr1'), undefined]]);
});

test('with ui_labels off, a Discard calls nothing', async (t) => {
  const m = await page(t, { on: false, discarded: reply(204) });
  await discardBoth(m);
  assert.deepEqual(m.sent(), []);
});

test('a failing report changes nothing the Discard shows', async (t) => {
  const m = await page(t, { on: true, discarded: reply(500, { detail: 'disk full' }) });
  await discardBoth(m);
  assert.equal(m.sent().length, 2);
  assert.equal(m.$('#chatError').textContent, '', 'no error shown');
  assert.equal(m.$('#chatLive').textContent, 'Proposed change discarded');
});
