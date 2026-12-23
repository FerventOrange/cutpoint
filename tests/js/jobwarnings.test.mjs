// A finished job's warnings (its --json envelope's, as the server keeps them) show under the
// Jobs status line, not only in the log: the count in the live status line, the CLI's messages
// as text in a details list.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

const job = (over = {}) => ({ id: 'j1', project_id: 'p1', action: 'clips', status: 'completed', logs: [], progress: { total: null, steps: [] }, started: '', ...over });

async function open(t, jobs) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const page = await boot({ project: makeProject(), routes: { 'GET /api/jobs': { jobs } } });
  t.after(() => page.close());
  const $ = (sel) => page.document.querySelector(sel);
  const items = () => [...page.document.querySelectorAll('#jobWarningsList li')].map((li) => li.textContent);
  return { $, items };
}

test('a job without warnings shows no warnings and its status line as before', async (t) => {
  const { $ } = await open(t, [job()]);
  assert.equal($('#jobWarnings').hidden, true);
  assert.equal($('#jobStatus').textContent, 'Clip export finished for Project One');
});

test('a finished job counts its warnings and lists the CLI messages once each, in order, as text', async (t) => {
  const warnings = [
    { code: 'sound_unreadable', message: 'Clip 2 is silent: the sound of a.mp4 could not be read', files: ['D:/v/a.mp4'] },
    { code: 'kept_clips', message: 'Kept <b>x</b>', files: ['D:/c/005_x.mp4', 'D:/c/006_y.mp4'], files_more: 3 },
  ];
  const { $, items } = await open(t, [job({ warnings, warnings_more: 4 })]);
  assert.equal($('#jobWarnings').hidden, false);
  assert.equal($('#jobWarnings').tagName, 'DETAILS');
  assert.equal($('#jobWarningsCount').textContent, '6 warnings');
  assert.equal($('#jobStatus').textContent, 'Clip export finished for Project One (6 warnings)');
  assert.deepEqual(items(), [
    'Clip 2 is silent: the sound of a.mp4 could not be read', // the message names its file
    'Kept <b>x</b> (D:/c/005_x.mp4, D:/c/006_y.mp4, 3 more)',
    '4 more not listed here.',
  ]);
  assert.equal($('#jobWarningsList b'), null, 'a message is inserted as text');
});

const STEP = [{ code: 'step_failed', message: 'Step captions failed', files: [] }];

test('a failed job keeps its error line and shows its warnings', async (t) => {
  const { $, items } = await open(t, [job({ status: 'failed', error: 'boom', warnings: STEP })]);
  assert.equal($('#jobStatus').textContent, 'Clip export failed for Project One: boom (1 warning)');
  assert.deepEqual(items(), ['Step captions failed']);
});

test('a running job shows no warnings yet', async (t) => {
  const { $ } = await open(t, [job({ status: 'running', warnings: STEP })]);
  assert.equal($('#jobWarnings').hidden, true);
  assert.equal($('#jobStatus').textContent, 'Clip export running for Project One');
});
