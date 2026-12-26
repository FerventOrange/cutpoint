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

test('Dismiss hides the banner for those models: a new one shows it again, a shorter list keeps it hidden', async (t) => {
  const first = await open(t, [WHISPER, OLLAMA]);
  first.$('#modelsDismiss').click();
  assert.equal(first.$('#modelsBanner').hidden, true);
  const raw = first.page.window.localStorage.getItem('cutpoint.modelsDismissed');
  assert.deepEqual(JSON.parse(raw), ['whisper:Whisper medium', 'ollama:qwen3.5:9b']);
  const kept = { 'cutpoint.modelsDismissed': raw };
  const same = await open(t, [WHISPER, OLLAMA], {}, kept);
  assert.equal(same.$('#modelsBanner').hidden, true);
  const fewer = await open(t, [WHISPER], {}, kept); // one was installed meanwhile
  assert.equal(fewer.$('#modelsBanner').hidden, true);
  const more = await open(t, [WHISPER, { ...OLLAMA, component: 'panns', name: 'PANNs audio model' }], {}, kept);
  assert.equal(more.$('#modelsBanner').hidden, false);
  const odd = await open(t, [WHISPER], {}, { 'cutpoint.modelsDismissed': 'whisper:Whisper medium' }); // not an array
  assert.equal(odd.$('#modelsBanner').hidden, false);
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

const JOB = (status) => ({ id: 'j1', project_id: '', action: 'models', status, logs: [], progress: { total: null, steps: [] }, started: '2026-12-15T12:00:00' });

test('Checking… shows while the server checks before a download, and clears when the request fails', async (t) => {
  let release;
  const held = new Promise((r) => { release = r; });
  const m = await open(t, [WHISPER], { 'POST /api/models/download': async () => { await held; return reply(409, { detail: 'nothing to download' }); } });
  const status = m.$('#modelsStatus');
  assert.equal(status.textContent, '');
  answerConfirms(m.page, [true]);
  m.$('#modelsDownload').click();
  await m.page.settle();
  assert.equal(status.textContent, 'Checking…');
  assert.equal(status.getAttribute('role'), 'status');
  assert.equal(status.classList.contains('vh'), false, 'visible, not screen-reader only');
  release();
  await m.page.settle();
  assert.equal(status.textContent, '', 'a refused request clears it');
  assert.match(m.$('#banner').textContent, /nothing to download/);
});

test('a finished download checks again: Checking… until the answer, then the banner lists what is left', async (t) => {
  let jobs = [];
  let answer = [WHISPER, OLLAMA];
  let release;
  let gate = Promise.resolve();
  const m = await open(t, [WHISPER, OLLAMA], {
    'GET /api/jobs': () => ({ jobs }),
    'GET /api/models/missing': async () => { await gate; return { models: answer }; },
    'POST /api/models/download': () => { jobs = [JOB('running')]; return JOB('running'); },
  });
  const status = m.$('#modelsStatus');
  answerConfirms(m.page, [true]);
  m.$('#modelsDownload').click();
  await m.page.settle();
  assert.match(status.textContent, /Downloading/);
  t.mock.timers.tick(5000); // the jobs poll sees it running
  await m.page.settle();

  jobs = [JOB('completed')];
  answer = [OLLAMA];
  gate = new Promise((r) => { release = r; });
  t.mock.timers.tick(1000); // the next poll sees it finished: the re-check starts
  await m.page.settle();
  assert.equal(status.textContent, 'Checking…');
  assert.equal(m.page.document.querySelectorAll('#modelsMissing li').length, 2, 'still the old list');
  release();
  await m.page.settle();
  assert.equal(status.textContent, '');
  const rows = [...m.page.document.querySelectorAll('#modelsMissing li')].map((li) => li.textContent);
  assert.equal(rows.length, 1);
  assert.match(rows[0], /qwen3\.5:9b/);
  assert.equal(m.$('#modelsDownload').hidden, true, 'nothing left that Download fetches');
});

test('a failed re-check clears Checking… and leaves the banner', async (t) => {
  let jobs = [JOB('running')];
  let fail = false;
  const m = await open(t, [WHISPER], {
    'GET /api/jobs': () => ({ jobs }),
    'GET /api/models/missing': () => (fail ? reply(500, { detail: 'x' }) : { models: [WHISPER] }),
  });
  t.mock.timers.tick(5000);
  await m.page.settle();
  jobs = [JOB('completed')];
  fail = true;
  t.mock.timers.tick(1000);
  await m.page.settle();
  assert.equal(m.$('#modelsStatus').textContent, '');
  assert.equal(m.$('#modelsBanner').hidden, false);
});

// The Ollama model (#1876): listed only when that Ollama answered without it; its own Download
// names the host and the size, then pulls it as a job whose percent shows beside Jobs.
const PULLABLE = { ...OLLAMA, host: '10.0.0.5:11434', pullable: true };

test('the Ollama row has its own Download: the dialog names the host and size, then the pull starts', async (t) => {
  const posts = [];
  const m = await open(t, [WHISPER, PULLABLE], {
    'POST /api/models/pull': (req) => { posts.push(req.body); return { ...JOB('running'), id: 'p1' }; },
  });
  const row = m.page.document.querySelectorAll('#modelsMissing li')[1];
  assert.match(row.textContent, /qwen3\.5:9b on Ollama at 10\.0\.0\.5:11434: about 6\.6 GB\. Command: ollama pull qwen3\.5:9b/);
  assert.equal(row.querySelector('button').getAttribute('aria-label'), 'Download qwen3.5:9b to Ollama at 10.0.0.5:11434');
  assert.equal(row.querySelector('button').textContent, 'Download…', 'the visible label stays');
  const asked = answerConfirms(m.page, [false, true]);
  row.querySelector('button').click();
  await m.page.settle();
  assert.equal(posts.length, 0, 'cancelled: no request');
  row.querySelector('button').click();
  await m.page.settle();
  assert.deepEqual(posts, [{ model: 'qwen3.5:9b' }]);
  assert.match(asked[1], /Ollama at 10\.0\.0\.5:11434 will download qwen3\.5:9b \(about 6\.6 GB\) onto the machine it runs on/);
  assert.match(m.$('#modelsStatus').textContent, /Downloading qwen3\.5:9b on 10\.0\.0\.5:11434/);
  assert.equal(m.page.requests.filter((r) => r.path === '/api/models/download').length, 0, 'not the setup download');
});

test('a running pull shows its percent beside Jobs; once it finished the re-check drops the row', async (t) => {
  const step = (pct) => ({ step: 'pull', index: 1, label: 'pull', state: 'running', pct, detail: null });
  let jobs = [{ ...JOB('running'), progress: { total: 1, steps: [step(42.4)] } }];
  let answer = [PULLABLE];
  const m = await open(t, [PULLABLE], { 'GET /api/jobs': () => ({ jobs }), 'GET /api/models/missing': () => ({ models: answer }) });
  t.mock.timers.tick(5000);
  await m.page.settle();
  assert.equal(m.$('#jobPct').hidden, false);
  assert.equal(m.$('#jobPct').textContent, '42%');
  jobs = [{ ...JOB('running'), progress: { total: 1, steps: [{ ...step(99), detail: 'verifying <b>sha256</b> digest' }] } }];
  t.mock.timers.tick(1000);
  await m.page.settle();
  assert.equal(m.$('#jobStatus').textContent, 'Model download running. verifying <b>sha256</b> digest', "Ollama's words, as text");
  assert.equal(m.$('#jobStatus').querySelector('b'), null);
  jobs = [JOB('completed')];
  answer = [];
  t.mock.timers.tick(1000);
  await m.page.settle();
  assert.equal(m.$('#jobPct').hidden, true);
  assert.match(m.$('#jobStatus').textContent, /Model download finished/);
  assert.equal(m.$('#modelsBanner').hidden, true, 'Ollama has it now: no row');
});

test('a refused pull says why on the banner', async (t) => {
  const m = await open(t, [PULLABLE], { 'POST /api/models/pull': reply(409, { detail: 'Ollama at 10.0.0.5:11434 does not answer' }) });
  answerConfirms(m.page, [true]);
  m.page.document.querySelector('#modelsMissing li button').click();
  await m.page.settle();
  assert.match(m.$('#banner').textContent, /does not answer/);
  assert.equal(m.$('#modelsStatus').textContent, '');
});
