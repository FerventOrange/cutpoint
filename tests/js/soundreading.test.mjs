// An export that first reads a recording's sound for its sound files (minutes for a long
// multi-track one) says so on the Jobs status line, from its log lines, instead of looking stuck.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, importPure, makeProject, reply } from './harness.mjs';

// top-level await, not a before() hook: older Node 22 releases start tests before an async hook finishes
const u = await importPure('util.js');

const READ = (name, count = '') => `12:00:01 INFO    Reading the sound of ${name} for its sound files (once${count})`;
const PCT = (name, pct) => `12:00:11 INFO      sound files of ${name}: ${pct}% (10s elapsed)`;
const WAIT = (name) => `12:00:01 INFO    Waiting for another run to read the sound of ${name} for its sound files`;
const ODD = 'a (b) 50% c: d.mp4'; // spaces, parentheses, a % sign and a colon

// the CLI's closing lines (#2147): the reading or the wait has ended
const MADE = (name) => `12:04:20 INFO    Sound files of ${name} made (259 s)`;
const MADE_BY = (name) => `12:01:00 INFO    Sound files of ${name} made by another run`;

test('soundReading: the last line decides what the export is doing; the text has no percent', () => {
  const R = (text, pct = null) => ({ text, pct });
  const cases = [
    [[READ('a.mp4')], R('Reading the sound of a.mp4')],
    [[READ('a.mp4'), PCT('a.mp4', 10), PCT('a.mp4', 42)], R('Reading the sound of a.mp4', 42)],
    [[READ('a.mp4', '; 2 of 5'), PCT('a.mp4', 7)], R('Reading the sound of a.mp4 (2 of 5)', 7)],
    [[WAIT('a.mp4')], R('Waiting for another run to read the sound of a.mp4')],
    [[READ(ODD), PCT(ODD, 3)], R(`Reading the sound of ${ODD}`, 3)],
    // the closing line ends the status, also when the name looks like a percent line's end
    [[READ('a.mp4'), PCT('a.mp4', 97), MADE('a.mp4')], null],
    [[WAIT('a.mp4'), MADE_BY('a.mp4')], null],
    [[READ('x made (1 s).mp4'), PCT('x made (1 s).mp4', 97), MADE('x made (1 s).mp4')], null],
    [[READ('y: 50% (3s elapsed)'), MADE('y: 50% (3s elapsed)')], null],
    // the next recording: its own name and "i of n", its percent lines too
    [[READ('a.mp4', '; 1 of 2'), PCT('a.mp4', 99), MADE('a.mp4'), READ('b.mp4', '; 2 of 2')], R('Reading the sound of b.mp4 (2 of 2)')],
    [[READ('a.mp4', '; 1 of 2'), MADE('a.mp4'), READ('b.mp4', '; 2 of 2'), PCT('b.mp4', 30)], R('Reading the sound of b.mp4 (2 of 2)', 30)],
    // the export moved on: its first line after the reading ends the status
    [[READ('a.mp4'), PCT('a.mp4', 97), '12:04:30 INFO    Exporting 12 clips at 1920x1080@60 (score order); smart tail off'], null],
    [[READ('a.mp4'), '12:00:02 WARNING a.mp4: no sound files made (OSError: full); its sound is read from the recording'], null],
    // a stalled clip and a reading line in one log: the later one counts
    [['12:00:00 WARNING 001_a: ffmpeg stopped writing while exporting from a.mp4; it was stopped and the clip is exported again (retried once)', READ('b.mp4')], R('Reading the sound of b.mp4')],
    [[READ('b.mp4'), '12:00:09 WARNING 001_a: ffmpeg stopped writing while exporting from b.mp4; it was stopped and the clip is exported again (retried once)'], null],
    [['12:00:00 INFO    Analyzing a.mp4', PCT('a.mp4', 50)], null], // the analysis's percent lines alone say nothing
    [[], null],
    [['12:00:01 INFO    Reading the sound of a.mp4 in some other words'], R('Reading the sound…')],
  ];
  for (const [lines, want] of cases) assert.deepEqual(u.soundReading(lines), want, lines.join(' | '));
});

const job = (over = {}) => ({ id: 'j1', project_id: 'p1', action: 'clips', status: 'running', logs: [], progress: { total: null, steps: [] }, started: '', ...over });

/** Boot on the jobs ``s.jobs`` (changed by a test between polls); ``poll()`` runs the next poll. */
async function statusLine(t, j) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const s = { jobs: [j] };
  // ``s.fail``: the next polls' answer instead of the jobs (it may throw: a network error)
  const page = await boot({ project: makeProject(), routes: { 'GET /api/jobs': () => (s.fail ? s.fail() : { jobs: s.jobs }) } });
  t.after(() => page.close());
  const $ = (sel) => page.document.querySelector(sel);
  s.st = $('#jobStatus');
  s.pct = () => $('#jobPct');
  s.poll = async () => { t.mock.timers.tick(1000); await page.settle(); };
  s.observe = () => {
    const seen = [];
    new page.window.MutationObserver((m) => seen.push(...m)).observe(s.st, { childList: true, characterData: true, subtree: true });
    return seen;
  };
  return s;
}

test('a running export reading the sound says so in the live status line, its percent beside it hidden from screen readers', async (t) => {
  const name = '<b>x</b>.mp4';
  const s = await statusLine(t, job({ logs: [READ(name, '; 1 of 2')] }));
  const pct = s.pct();
  assert.equal(pct.getAttribute('aria-hidden'), 'true', 'the markup has it, hidden from screen readers');
  assert.equal(pct.parentElement, s.st.parentElement, 'beside the live region, in its line');
  assert.ok(!s.st.contains(pct), 'the percent is outside the live region');
  assert.equal(pct.hidden, true, 'no percent line yet');
  assert.equal(s.st.textContent, 'Clip export running for Project One. Reading the sound of <b>x</b>.mp4 (1 of 2)');
  s.jobs = [job({ logs: [READ(name, '; 1 of 2'), PCT(name, 42)] })];
  await s.poll();
  assert.equal(s.st.textContent, 'Clip export running for Project One. Reading the sound of <b>x</b>.mp4 (1 of 2)');
  assert.equal(s.st.querySelector('b'), null, 'the name is inserted as text');
  assert.equal(s.pct(), pct, 'the same element, not one made by the page');
  assert.equal(s.pct().textContent, '42%');
  assert.equal(s.pct().hidden, false);
  // a new percent: the live text is not rewritten, so nothing is announced again
  const seen = s.observe();
  s.jobs = [job({ logs: [READ(name, '; 1 of 2'), PCT(name, 42), PCT(name, 55)] })];
  await s.poll();
  assert.equal(s.pct().textContent, '55%');
  await new Promise((r) => setImmediate(r)); // MutationObserver records arrive in a microtask
  assert.deepEqual(seen, []);
  // the closing line: the status and its percent go
  s.jobs = [job({ logs: [READ(name, '; 1 of 2'), PCT(name, 55), MADE(name)] })];
  await s.poll();
  assert.equal(s.st.textContent, 'Clip export running for Project One');
  assert.equal(s.pct().hidden, true);
});

test('a failed jobs poll and an expired session take the percent away with the status they replace', async (t) => {
  const reading = job({ logs: [READ('a.mp4'), PCT('a.mp4', 42)] });
  const s = await statusLine(t, reading);
  assert.equal(s.pct().textContent, '42%');
  s.fail = () => { throw new TypeError('fetch failed'); }; // the server is gone
  await s.poll();
  assert.match(s.st.textContent, /^Can't reach the cutpoint server/);
  assert.equal(s.pct().hidden, true, 'no percent beside the error');
  assert.equal(s.pct().textContent, '');
  s.fail = null; // back: the percent with it
  await s.poll();
  assert.equal(s.pct().textContent, '42%');
  s.fail = () => reply(403, { detail: 'missing or wrong session token' }); // not this run's token (ui/app.py)
  await s.poll();
  assert.equal(s.st.textContent, '', 'the banner says why');
  assert.equal(s.pct().hidden, true, 'no lone percent once polling stops');
  assert.equal(s.pct().textContent, '');
});

test('a one-click edit shows it from its log too (its clips step detail is not shown in the Jobs panel)', async (t) => {
  const step = { step: 'clips', index: 3, label: 'Export clips', state: 'running', pct: null, detail: 'reading the sound of a.mp4: 42%' };
  const s = await statusLine(t, job({ action: 'edit', logs: [READ('a.mp4'), PCT('a.mp4', 42)], progress: { total: null, steps: [step] } }));
  assert.equal(s.st.textContent, 'One-click edit running for Project One. Reading the sound of a.mp4');
  assert.equal(s.pct().textContent, '42%');
});
