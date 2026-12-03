// The status poll (#1481): while another run holds the project or a 360 director preview renders,
// the page asks GET /api/projects/<id>/status and reads the whole project again only when its
// busy state or highlights.json version changed.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

/** The page with ``project`` open; ``state`` is what the server says now (busy, version, a preview). */
async function open(t, project, state) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const now = () => {
    const p = structuredClone(project);
    p.busy = state.busy;
    p.highlights_version = state.version;
    if (state.preview !== undefined) p.highlights.candidates[0].pano.preview = state.preview;
    return p;
  };
  const page = await boot({ project: now(), routes: { 'GET /api/projects/p1': () => now() } });
  t.after(() => page.close());
  const count = (path) => page.requests.filter((r) => r.method === 'GET' && r.path === path).length;
  return {
    page,
    $: (s) => page.document.querySelector(s),
    full: () => count('/api/projects/p1'),
    status: () => count('/api/projects/p1/status'),
    async tick(ms) { t.mock.timers.tick(ms); await page.settle(); },
  };
}

test('a project another run holds is polled through its status: no whole read until the run lets it go', async (t) => {
  const state = { busy: true, version: '1-10-7' };
  const m = await open(t, makeProject(), state);
  assert.equal(m.$('#runBusy').hidden, false);
  const full = m.full();
  const status = m.status();
  for (let i = 0; i < 3; i++) await m.tick(5000);
  assert.equal(m.status(), status + 3, 'the status is polled');
  assert.equal(m.full(), full, 'an unchanged status reads no whole project');

  state.busy = false; // the other run let the project go
  await m.tick(5000);
  assert.equal(m.full(), full + 1, 'the whole project is read once');
  assert.equal(m.$('#runBusy').hidden, true);
  const after = m.status();
  await m.tick(5000);
  assert.equal(m.status(), after, 'a free project is not polled');
  m.page.assertNoUnhandled();
});

test('a highlights.json the other run rewrote reads the whole project while it still holds it', async (t) => {
  const state = { busy: true, version: '1-10-7' };
  const m = await open(t, makeProject(), state);
  const full = m.full();
  await m.tick(5000);
  assert.equal(m.full(), full);
  state.version = '2-12-7';
  await m.tick(5000);
  assert.equal(m.full(), full + 1);
  await m.tick(5000);
  assert.equal(m.full(), full + 1, 'the new version is the page\'s now');
  m.page.assertNoUnhandled();
});

test('a rendering director preview is followed through the status alone', async (t) => {
  const p = makeProject({ kind: '360' });
  for (const c of p.highlights.candidates) c.pano = { path: `/p/${c.cli_id}.json`, reasons: [] };
  const state = { busy: false, version: '1-10-7', preview: { state: 'rendering', progress: 0.25, seconds: 8 } };
  const m = await open(t, p, state);
  await m.tick(16); // the first status shows on the next frame
  assert.equal(m.$('#panoNote .pano-time').textContent, ' 25% (about 8 s of video)');
  const full = m.full();
  const list = m.page.mod.S.project.highlights.candidates;
  const redraws = [];
  new m.page.window.MutationObserver((r) => redraws.push(...r)).observe(m.$('#candList'), { childList: true });
  const polled = m.status();
  // the render goes on: its progress and elapsed time change on every poll, its state does not
  for (const [i, progress] of [0.501, 0.502, 0.75].entries()) {
    state.preview = { state: 'rendering', progress, seconds: 8, elapsed: 3 + i };
    await m.tick(1000);
    assert.equal(m.page.requests.at(-1).url, '/api/projects/p1/status?pano=h001');
    assert.equal(m.$('#panoNote .pano-time').textContent, ` ${Math.round(progress * 100)}% (about 8 s of video)`, 'the note follows');
  }
  assert.equal(m.status(), polled + 3, 'polled every second');
  assert.equal(m.full(), full, 'no whole read while only the preview changes');
  assert.equal(m.page.mod.S.project.highlights.candidates, list, 'the moments list stays');
  assert.equal(redraws.length, 0, 'and so do the tiles');

  state.version = '2-12-7'; // an analysis rewrote the moments meanwhile
  await m.tick(1000);
  assert.equal(m.full(), full + 1, 'a new version reads the whole project');
  const read = m.page.mod.S.project.highlights.candidates;

  state.preview = { state: 'ready', lo: 0, hi: 8, url: '/d/h001.mp4' }; // the render is done
  await m.tick(1000);
  assert.notEqual(m.page.mod.S.project.highlights.candidates, read, 'a new state is the list\'s');
  assert.equal(m.$('#panoNote .pano-time').textContent, '');
  const done = m.status();
  await m.tick(5000);
  assert.equal(m.status(), done, 'a ready preview is not polled');

  m.page.assertNoUnhandled();
});
