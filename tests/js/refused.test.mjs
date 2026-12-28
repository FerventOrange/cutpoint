// A recording whose clips the export refuses (#2197): the sources' `refused` becomes a notice above
// the moments, before any export.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

const SRC = { id: 's1', path: '/videos/a.ts', name: 'a.ts', status: 'ready', url: '/api/projects/p1/sources/s1?t=x', duration: 7200 };
const REFUSED = { from_s: 3725.4, all: false, repeats: false, reason: 'no_space' };

async function open(t, sources) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const page = await boot({ project: makeProject({ sources }) });
  t.after(() => page.close());
  return { page, note: page.document.querySelector('#refusedNote') };
}

test('a source with no refusal shows no notice', async (t) => {
  const { note } = await open(t, [SRC]);
  assert.equal(note.hidden, true);
  assert.equal(note.textContent, '');
});

test('clips after the first join are named with their time, the cause and the way out', async (t) => {
  const { note } = await open(t, [{ ...SRC, refused: REFUSED }]);
  assert.equal(note.hidden, false);
  assert.equal(note.getAttribute('role'), 'status');
  assert.equal(
    note.textContent,
    "Clips after 1:02:05 of this recording can't be exported yet: its timestamps jump where two recordings were joined, "
      + 'and Cutpoint could not make a repaired copy because the cache folder has too little free space. '
      + 'Free space in the cache folder, then export again: the export tries the repaired copy again.',
  );
});

test('a recording refused as a whole whose times occur again warns about the preview', async (t) => {
  const { note } = await open(t, [{ ...SRC, refused: { from_s: 0, all: true, repeats: true, reason: 'ffmpeg' } }]);
  assert.equal(
    note.textContent,
    "Clips of this recording can't be exported yet: its timestamps start over where two recordings were joined, "
      + 'and Cutpoint could not make a repaired copy because ffmpeg failed. Check ffmpeg, then export again: the export tries the repaired copy again. '
      + 'Until the copy exists the preview can show the wrong picture for this recording.',
  );
});

test('an unknown cause keeps both ways out, and a file name leads only with several sources', async (t) => {
  const other = { ...SRC, id: 's2', path: '/videos/b.mp4', name: 'b.mp4', url: '/api/projects/p1/sources/s2?t=x' };
  const { note } = await open(t, [{ ...SRC, name: '<b>a.ts', refused: { ...REFUSED, reason: 'unknown' } }, other]);
  const lines = [...note.querySelectorAll('p')].map((p) => p.textContent);
  assert.equal(lines.length, 1);
  assert.match(lines[0], /^<b>a\.ts: Clips after 1:02:05 /);
  assert.match(lines[0], /repaired copy\. Free space in the cache folder \(or check ffmpeg\), then export again/);
  assert.ok(!/restart/.test(note.textContent), 'no restart is needed: an export is a new process');
  assert.equal(note.querySelector('b'), null, 'a name is text, never markup');
});
