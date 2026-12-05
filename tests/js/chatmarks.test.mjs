// The AI Chat's proposal on the storyboard (#1578): while it is previewed, the clips it adds are ghost
// cells in place ("+ Suggested"), the ones it removes are struck through ("Removed") and the ones it
// changes have a tag; Discard returns to the sequence. After Apply the clips it added are "New" until
// the next edit of the sequence.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

const A = '/api/projects/p1/assistant';
const provider = { name: 'ollama', label: 'Ollama · qwen', local: true };
const seg = (n, start, label, end = start + 8) => ({ id: `h00${n}`, source: '/videos/a.mp4', start, end, label });
const SEQ = [seg(1, 10, 'Big laugh'), seg(2, 100, 'Fall')];
const AFTER = [seg(1, 10, 'Big laugh', 16), seg(3, 300, 'Intro joke')];
// h001 trimmed, h003 added at 2, h002 removed
const DIFF = [
  { id: 'h001', label: 'Big laugh', changes: ['trimmed'], before: { pos: 1, start: 10, end: 18, label: 'Big laugh' }, after: { pos: 1, start: 10, end: 16, label: 'Big laugh' } },
  { id: 'h003', label: 'Intro joke', changes: ['added'], before: null, after: { pos: 2, start: 300, end: 308, label: 'Intro joke' } },
  { id: 'h002', label: 'Fall', changes: ['removed'], before: { pos: 2, start: 100, end: 108, label: 'Fall' }, after: null },
];
const proposal = (over = {}) => ({ kind: 'proposal', n: 1, id: 'pr1', summary: 'Swap the fall for the intro joke', after: AFTER, diff: DIFF, base_key: 'bk', suggestions: [], ...over });
const ENTRY = { id: 'e1', proposal: 'pr1', summary: 'Swap the fall for the intro joke', after: AFTER, diff: DIFF, applied: '2026-12-04T10:00:00' };

async function page(t, { segments = SEQ, events = [proposal()], routes = {} } = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const pg = await boot({
    project: makeProject({ review: { segments } }),
    routes: {
      [`GET ${A}`]: { provider, consent: null, turns: [], running: [] },
      [`POST ${A}/turns`]: { id: 't1', status: 'running', provider },
      [`GET ${A}/turns/t1`]: () => ({ status: 'done', events, next: events.length }),
      [`POST ${A}/proposals/pr1/applied`]: ENTRY,
      ...routes,
    },
  });
  t.after(() => pg.close());
  const d = pg.document;
  const m = {
    pg, d,
    $: (s) => d.querySelector(s),
    /** The storyboard's children in order: a clip's id, or "+id" for a ghost cell. */
    board: () => [...d.querySelectorAll('#sbList > *')].map((el) => (el.classList.contains('sb-ghost') ? `+${el.dataset.id}` : el.querySelector('.sb-block').dataset.id)),
    block: (id) => d.querySelector(`#sbList .sb-block[data-id=${id}]`),
    tags: (el) => [...el.querySelectorAll('.sb-tag')].map((x) => x.textContent),
    async click(sel) { m.$(sel).click(); await pg.settle(); },
    async propose() {
      m.$('#chatInput').value = 'swap the fall';
      m.$('#chatForm').dispatchEvent(new pg.window.Event('submit', { cancelable: true }));
      await pg.settle();
      t.mock.timers.tick(1000);
      await pg.settle();
    },
  };
  return m;
}

test('a previewed proposal shows its added clip as a ghost cell in place, its removed clip struck through and a tag on a changed one', async (t) => {
  const m = await page(t);
  assert.deepEqual(m.board(), ['h001', 'h002']);
  await m.propose();
  assert.deepEqual(m.board(), ['h001', '+h003', 'h002'], 'the ghost sits at its proposed place');

  const ghost = m.$('#sbList .sb-ghost');
  assert.deepEqual(m.tags(ghost), ['+ Suggested']);
  assert.match(ghost.textContent, /Intro joke/);
  assert.equal(ghost.getAttribute('role'), 'img');
  assert.match(ghost.getAttribute('aria-label'), /^Suggested clip, position 2: Intro joke, 8\.0 s\. Not in the sequence until you apply/);
  assert.equal(ghost.querySelector('button, [tabindex]'), null, 'a ghost is no control and no tab stop');
  assert.equal(ghost.draggable, false);

  assert.ok(m.block('h002').classList.contains('sb-removed'));
  assert.deepEqual(m.tags(m.block('h002')), ['Removed']);
  assert.match(m.block('h002').getAttribute('aria-label'), /Fall, .* s\. The proposal removes it\.$/);
  assert.deepEqual(m.tags(m.block('h001')), ['Trimmed']);
  assert.match(m.block('h001').getAttribute('aria-label'), /The proposal: trimmed\.$/);

  // preview only: the sequence, its blocks and its arrow-key ring are as they were
  assert.deepEqual([...m.d.querySelectorAll('#sbList .sb-block')].map((b) => b.dataset.id), ['h001', 'h002']);
  assert.equal(m.$('#sbRuler').style.visibility, 'hidden', 'the ruler would not line up with a ghost in the row; its row stays');
});

test('Discard returns the storyboard to the sequence', async (t) => {
  const m = await page(t);
  await m.propose();
  await m.click('#propDiscard');
  assert.deepEqual(m.board(), ['h001', 'h002']);
  assert.equal(m.$('#sbRuler').style.visibility, '');
  assert.equal(m.$('#sbList .sb-tag'), null);
  assert.ok(!m.block('h002').classList.contains('sb-removed'));
  assert.equal(m.block('h001').getAttribute('aria-label'), 'Clip 1 of 2: Big laugh, 8.0 s');
});

test('a moved clip says where to, and auto rows say Auto-filled', async (t) => {
  const diff = [
    { id: 'h002', label: 'Fall', changes: ['moved'], before: { pos: 2, start: 100, end: 108, label: 'Fall' }, after: { pos: 1, start: 100, end: 108, label: 'Fall' } },
    { id: 'h001', label: 'Big laugh', changes: ['moved'], before: { pos: 1, start: 10, end: 18, label: 'Big laugh' }, after: { pos: 2, start: 10, end: 18, label: 'Big laugh' } },
    { id: 'h003', label: 'Intro joke', changes: ['added'], auto: true, before: null, after: { pos: 3, start: 300, end: 308, label: 'Intro joke' } },
  ];
  const m = await page(t, { events: [proposal({ diff })] });
  await m.propose();
  assert.deepEqual(m.board(), ['h001', '+h003', 'h002'], 'the blocks keep the sequence order; the ghost follows the clip before it in the proposed order');
  assert.deepEqual(m.tags(m.block('h002')), ['Moved']);
  assert.match(m.block('h002').getAttribute('aria-label'), /moved to position 1/);
  assert.match(m.$('#sbList .sb-ghost').getAttribute('aria-label'), /Auto-filled/);
});

test('a clip removed since the proposal is not marked, and a ghost follows the nearest clip still there', async (t) => {
  const m = await page(t, { segments: [seg(2, 100, 'Fall')] }); // h001 left the sequence since
  await m.propose();
  assert.match(m.$('#propNote').textContent, /sequence changed since this was proposed/);
  assert.deepEqual(m.board(), ['+h003', 'h002'], 'the ghost follows the nearest clip still there (none: the start)');
  assert.deepEqual(m.tags(m.block('h002')), ['Removed']);
});

test('a clip added by hand since the proposal is no ghost', async (t) => {
  const m = await page(t, { segments: [...SEQ, seg(3, 300, 'Intro joke')] });
  await m.propose();
  assert.deepEqual(m.board(), ['h001', 'h002', 'h003']);
  assert.equal(m.$('#sbList .sb-ghost'), null);
});

test('a revert that removes clips strikes them through on the storyboard', async (t) => {
  const revertDiff = SEQ.map((s, i) => ({ id: s.id, label: s.label, changes: ['removed'], before: { pos: i + 1, start: s.start, end: s.end, label: s.label }, after: null }));
  const m = await page(t, {
    events: [],
    routes: {
      [`GET ${A}/history`]: { applied: [{ ...ENTRY, after: SEQ, diff: [] }] },
      [`POST ${A}/history/e1/revert`]: { id: 'revert-e1', summary: 'Revert: Add', after: [], diff: revertDiff, base_key: 'k1' },
    },
  });
  await m.click('#historyList button[data-act=revert]');
  assert.deepEqual(m.board(), ['h001', 'h002']);
  assert.deepEqual([m.tags(m.block('h001')), m.tags(m.block('h002'))], [['Removed'], ['Removed']]);
});

test('a drag on the storyboard while a ghost is shown moves the clips of the sequence only', async (t) => {
  const m = await page(t);
  await m.propose();
  const w = m.pg.window;
  let dt = null;
  const fire = (el, type) => {
    const e = new w.Event(type, { bubbles: true, cancelable: true });
    e.dataTransfer = type === 'dragstart' ? (dt = { types: [], effectAllowed: '', setData(k) { this.types.push(k); } }) : { types: dt.types, effectAllowed: '' };
    el.dispatchEvent(e);
    return e;
  };
  const cell = (id) => m.block(id).closest('.sb-cell');
  fire(cell('h002'), 'dragstart');
  assert.equal(fire(cell('h001'), 'dragover').defaultPrevented, true);
  fire(cell('h001'), 'drop');
  await m.pg.settle();
  assert.deepEqual([...m.d.querySelectorAll('#seqList > li')].map((li) => li.dataset.id), ['h002', 'h001']);
  assert.deepEqual(m.board(), ['h002', 'h001', '+h003'], 'the ghost follows the sequence as it is now');
});

test('Apply marks the clips it added New, and the next edit clears them', async (t) => {
  const m = await page(t);
  await m.propose();
  await m.click('#propApply');
  assert.deepEqual(m.board(), ['h001', 'h003']);
  assert.equal(m.$('#sbList .sb-ghost'), null);
  assert.ok(m.block('h003').classList.contains('sb-new'));
  assert.deepEqual(m.tags(m.block('h003')), ['New']);
  assert.match(m.block('h003').getAttribute('aria-label'), /New, added by the AI Chat\.$/);
  assert.deepEqual(m.tags(m.block('h001')), [], 'a trimmed clip is not new');

  // another edit: the Sequence list's Move up on h003
  await m.click('#seqList li[data-id=h003] [data-act=up]');
  assert.deepEqual(m.board(), ['h003', 'h001']);
  assert.ok(!m.block('h003').classList.contains('sb-new'));
  assert.equal(m.$('#sbList .sb-tag'), null);
});

test('New goes with Undo and Redo too', async (t) => {
  const m = await page(t);
  await m.propose();
  await m.click('#propApply');
  assert.ok(m.block('h003').classList.contains('sb-new'));
  await m.click('#undoBtn');
  assert.deepEqual(m.board(), ['h001', 'h002']);
  await m.click('#redoBtn');
  assert.deepEqual(m.board(), ['h001', 'h003']);
  assert.equal(m.$('#sbList .sb-block.sb-new'), null, 'undo and redo are edits: nothing is New after them');
});

test('trimming a moment outside the sequence keeps New: only a change of the sequence clears it', async (t) => {
  const m = await page(t);
  await m.propose();
  await m.click('#propApply');
  assert.ok(m.block('h003').classList.contains('sb-new'));
  await m.click('#candList li[data-id=h002] [data-act=focus]'); // removed by the change: a draft, not in the sequence
  const undos = () => m.$('#undoBtn').disabled;
  const before = m.$('#cutRange').textContent;
  m.$('#startHandle').dispatchEvent(new m.pg.window.KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
  await m.pg.settle();
  assert.notEqual(m.$('#cutRange').textContent, before, 'the moment was trimmed');
  assert.equal(undos(), false);
  assert.deepEqual(m.board(), ['h001', 'h003']);
  assert.ok(m.block('h003').classList.contains('sb-new'), 'the sequence did not change');

  await m.click('#candList li[data-id=h003] [data-act=focus]'); // in the sequence: its trim changes it
  m.$('#startHandle').dispatchEvent(new m.pg.window.KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true, cancelable: true }));
  await m.pg.settle();
  assert.equal(m.$('#sbList .sb-block.sb-new'), null);
});
