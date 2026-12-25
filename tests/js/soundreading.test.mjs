// An export that first reads a recording's sound for its sound files (minutes for a long
// multi-track one) says so on the Jobs status line, from its log lines, instead of looking stuck.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, importPure, makeProject } from './harness.mjs';

// top-level await, not a before() hook: older Node 22 releases start tests before an async hook finishes
const u = await importPure('util.js');

const READ = (name, count = '') => `12:00:01 INFO    Reading the sound of ${name} for its sound files (once${count})`;
const PCT = (name, pct) => `12:00:11 INFO      sound files of ${name}: ${pct}% (10s elapsed)`;
const WAIT = (name) => `12:00:01 INFO    Waiting for another run to read the sound of ${name} for its sound files`;
const ODD = 'a (b) 50% c: d.mp4'; // spaces, parentheses, a % sign and a colon

test('soundReading: the last line decides what the export is doing', () => {
  const cases = [
    [[READ('a.mp4')], 'Reading the sound of a.mp4'],
    [[READ('a.mp4'), PCT('a.mp4', 10), PCT('a.mp4', 42)], 'Reading the sound of a.mp4 (42%)'],
    [[READ('a.mp4', '; 2 of 5'), PCT('a.mp4', 7)], 'Reading the sound of a.mp4 (2 of 5, 7%)'],
    [[WAIT('a.mp4')], 'Waiting for another run to read the sound of a.mp4'],
    [[READ(ODD), PCT(ODD, 3)], `Reading the sound of ${ODD} (3%)`],
    // the export moved on: its first line after the reading ends the status
    [[READ('a.mp4'), PCT('a.mp4', 97), '12:04:30 INFO    Exporting 12 clips at 1920x1080@60 (score order); smart tail off'], null],
    [[READ('a.mp4'), '12:00:02 WARNING a.mp4: no sound files made (OSError: full); its sound is read from the recording'], null],
    // a stalled clip and a reading line in one log: the later one counts
    [['12:00:00 WARNING 001_a: ffmpeg stopped writing while exporting from a.mp4; it was stopped and the clip is exported again (retried once)', READ('b.mp4')], 'Reading the sound of b.mp4'],
    [[READ('b.mp4'), '12:00:09 WARNING 001_a: ffmpeg stopped writing while exporting from b.mp4; it was stopped and the clip is exported again (retried once)'], null],
    [['12:00:00 INFO    Analyzing a.mp4', PCT('a.mp4', 50)], null], // the analysis's percent lines alone say nothing
    [[], null],
    [['12:00:01 INFO    Reading the sound of a.mp4 in some other words'], 'Reading the sound…'],
  ];
  for (const [lines, want] of cases) assert.equal(u.soundReading(lines), want, lines.join(' | '));
});

const job = (over = {}) => ({ id: 'j1', project_id: 'p1', action: 'clips', status: 'running', logs: [], progress: { total: null, steps: [] }, started: '', ...over });

async function statusLine(t, j) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const page = await boot({ project: makeProject(), routes: { 'GET /api/jobs': { jobs: [j] } } });
  t.after(() => page.close());
  return page.document.querySelector('#jobStatus');
}

test('a running export reading the sound shows it on the Jobs status line, the name as text', async (t) => {
  const st = await statusLine(t, job({ logs: [READ('<b>x</b>.mp4', '; 1 of 2'), PCT('<b>x</b>.mp4', 42)] }));
  assert.equal(st.textContent, 'Clip export running for Project One. Reading the sound of <b>x</b>.mp4 (1 of 2, 42%)');
  assert.equal(st.querySelector('b'), null);
});

test('a one-click edit shows it from its log too (its clips step detail is not shown in the Jobs panel)', async (t) => {
  const step = { step: 'clips', index: 3, label: 'Export clips', state: 'running', pct: null, detail: 'reading the sound of a.mp4: 42%' };
  const st = await statusLine(t, job({ action: 'edit', logs: [READ('a.mp4'), PCT('a.mp4', 42)], progress: { total: null, steps: [step] } }));
  assert.equal(st.textContent, 'One-click edit running for Project One. Reading the sound of a.mp4 (42%)');
});
