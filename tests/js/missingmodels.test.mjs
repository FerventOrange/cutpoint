// The missing-models banner (#1718): shown from GET /api/models/missing, dismissible, and a
// download only after the confirm dialog.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { answerConfirms, boot, reply } from './harness.mjs';

const WHISPER = { component: 'whisper', name: 'Whisper medium', size_bytes: 1_500_000_000, command: 'cutpoint setup --only whisper', status: 'missing', downloadable: true };
const OLLAMA = { component: 'ollama', name: 'qwen3.5:9b', size_bytes: 6_600_000_000, command: 'ollama pull qwen3.5:9b', status: 'missing', downloadable: false };

async function open(t, models, extra = {}, storage = {}) {
  if (!t.__timers) { t.mock.timers.enable({ apis: ['setTimeout'] }); t.__timers = true; }
  const page = await boot({ routes: { 'GET /api/models/missing': { models }, ...extra }, storage });
  t.after(() => page.close());
  return { page, $: (s) => page.document.querySelector(s) };
}

test('nothing missing: no banner', async (t) => {
  const m = await open(t, []);
  assert.equal(m.$('#modelsBanner').hidden, true);
});

test('missing models are listed with size and command; the check is one request', async (t) => {
  const m = await open(t, [WHISPER, OLLAMA]);
  assert.equal(m.$('#modelsBanner').hidden, false);
  const rows = [...m.page.document.querySelectorAll('#modelsMissing li')].map((li) => li.textContent);
  assert.equal(rows.length, 2);
  assert.match(rows[0], /Whisper medium.*about 1\.5 GB.*cutpoint setup --only whisper/);
  assert.match(rows[1], /ollama pull qwen3\.5:9b/);
  assert.equal(m.page.requests.filter((r) => r.path === '/api/models/missing').length, 1);
});

test('Dismiss hides the banner for that list, and a new missing model shows it again', async (t) => {
  const first = await open(t, [WHISPER]);
  first.$('#modelsDismiss').click();
  assert.equal(first.$('#modelsBanner').hidden, true);
  const kept = { 'cutpoint.modelsDismissed': first.page.window.localStorage.getItem('cutpoint.modelsDismissed') };
  assert.ok(kept['cutpoint.modelsDismissed']);
  const same = await open(t, [WHISPER], {}, kept);
  assert.equal(same.$('#modelsBanner').hidden, true);
  const more = await open(t, [WHISPER, OLLAMA], {}, kept);
  assert.equal(more.$('#modelsBanner').hidden, false);
});

test('Download starts nothing unless the dialog is confirmed', async (t) => {
  const posts = [];
  const m = await open(t, [WHISPER, OLLAMA], {
    'POST /api/models/download': (req) => { posts.push(req.body); return { id: 'j1', project_id: '', action: 'models', status: 'running', logs: [], progress: { steps: [] } }; },
  });
  const asked = answerConfirms(m.page, [false, true]);
  m.$('#modelsDownload').click();
  await m.page.settle();
  assert.equal(posts.length, 0, 'cancelled: no request');
  m.$('#modelsDownload').click();
  await m.page.settle();
  assert.deepEqual(posts, [{ components: ['whisper'] }], 'only what setup fetches');
  assert.equal(asked.length, 2);
  assert.match(asked[0], /cutpoint setup --only whisper/);
});

test('a refused download reports on the banner and keeps the button', async (t) => {
  const m = await open(t, [WHISPER], { 'POST /api/models/download': reply(409, { detail: 'another job is already running' }) });
  answerConfirms(m.page, [true]);
  m.$('#modelsDownload').click();
  await m.page.settle();
  assert.match(m.$('#banner').textContent, /another job is already running/);
  assert.equal(m.$('#modelsDownload').disabled, false);
});
