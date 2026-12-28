// AI Chat: a turn is sent with the working sequence and polled; the assistant only proposes, and a
// proposal is previewed until Apply (which the server may refuse) or Discard.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { answerConfirms, boot, makeProject, reply } from './harness.mjs';

const A = '/api/projects/p1/assistant';
const seg = (n, start, label) => ({ id: `h00${n}`, source: '/videos/a.mp4', start, end: start + 8, label });
const AFTER = [seg(1, 10, 'Big laugh'), seg(2, 100, 'Fall')];
const diff = (after, before = {}) => after.map((s, i) => ({
  id: s.id, label: s.label, changes: ['added'], before: before[s.id] ?? null, after: { pos: i + 1, start: s.start, end: s.end, label: s.label },
}));
const proposal = (over = {}) => ({ kind: 'proposal', n: 1, id: 'pr1', summary: 'Add the two best moments', after: AFTER, diff: diff(AFTER), base_key: 'bk', suggestions: [], ...over });
const provider = { name: 'ollama', label: 'Ollama · qwen', local: true };
// the export settings a page with the default options plans with (planTiming)
const TIMING = { smart_tail: true, speech_aware: true, event_tails: 'auto' };
// the Export panel's set_output fields on a page with the default options (outputChoice)
const OUTPUT = { vertical: false, captions: false, loudnorm: true, smart_tail: true, speech_aware: true, transition: 'cut' };

async function chatPage(t, { assistant = {}, routes = {}, project } = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const page = await boot({
    project,
    routes: {
      [`GET ${A}`]: { provider, consent: null, turns: [], running: [], ...assistant },
      ...routes,
    },
  });
  t.after(() => page.close());
  const d = page.document;
  const m = {
    page, d,
    $: (s) => d.querySelector(s),
    posts: (suffix) => page.requests.filter((r) => r.method === 'POST' && r.path === A + suffix),
    seqIds: () => [...d.querySelectorAll('#seqList > li')].map((li) => li.dataset.id),
    log: () => [...d.querySelectorAll('#chatLog > li')].map((li) => li.textContent.trim()),
    async send(text) {
      m.$('#chatInput').value = text;
      m.$('#chatForm').dispatchEvent(new page.window.Event('submit', { cancelable: true }));
      await page.settle();
    },
    async click(sel) { m.$(sel).click(); await page.settle(); },
    async tick(ms) { t.mock.timers.tick(ms); await page.settle(); },
  };
  return m;
}

/** A server whose one turn yields ``events`` on the first poll. */
function turnRoutes(events, status = 'done', extra = {}) {
  return {
    [`POST ${A}/turns`]: { id: 't1', status: 'running', provider },
    [`GET ${A}/turns/t1`]: () => ({ status, events, next: events.length, ...extra }),
  };
}

test('a message is sent with the working sequence, the reply is polled in, and Send waits meanwhile', async (t) => {
  const m = await chatPage(t, { routes: turnRoutes([{ kind: 'reply', n: 1, text: 'Nothing funny after minute 5.' }]) });
  assert.equal(m.$('#chatSend').disabled, false);
  await m.send('  find jokes ');
  const [post] = m.posts('/turns');
  assert.deepEqual(post.body, { text: 'find jokes', segments: [], ...TIMING });
  assert.equal(m.$('#chatInput').value, '');
  assert.equal(m.$('#chatSend').disabled, true, 'one turn at a time');

  await m.send('and another'); // while it is answering
  assert.equal(m.posts('/turns').length, 1);
  assert.match(m.$('#chatError').textContent, /still answering/);

  await m.tick(1000);
  assert.ok(m.log().some((l) => l.includes('Nothing funny after minute 5.')));
  assert.equal(m.$('#chatSend').disabled, false);
  assert.equal(m.$('#chatError').textContent, '');
  m.page.assertNoUnhandled();
});

test('a turn that left earlier messages out of the model says so under the reply', async (t) => {
  const m = await chatPage(t, { routes: turnRoutes([{ kind: 'reply', n: 1, text: 'Done.' }], 'done', { earlier_left_out: 3 }) });
  await m.send('hello');
  await m.tick(1000);
  const log = m.log();
  assert.equal(log.at(-1), '3 earlier messages were not sent to the model (context size).');
  assert.ok(log.indexOf('Done.') < log.length - 1);
  m.page.assertNoUnhandled();
});

test('one earlier message left out is named in the singular', async (t) => {
  const one = await chatPage(t, { routes: turnRoutes([{ kind: 'reply', n: 1, text: 'Done.' }], 'done', { earlier_left_out: 1 }) });
  await one.send('hello');
  await one.tick(1000);
  assert.equal(one.log().at(-1), '1 earlier message was not sent to the model (context size).');
});

test('no earlier message left out shows no line', async (t) => {
  const none = await chatPage(t, { routes: turnRoutes([{ kind: 'reply', n: 1, text: 'Done.' }], 'done', { earlier_left_out: 0 }) });
  await none.send('hello');
  await none.tick(1000);
  assert.ok(none.log().some((l) => l.includes('Done.')));
  assert.ok(!none.log().some((l) => /not sent to the model/.test(l)));
});

test('an answer before a proposal is shown above its card and read out with it (#1713)', async (t) => {
  const answer = { kind: 'reply', n: 0, text: 'Yes: m2 is a jump.' };
  const m = await chatPage(t, { routes: turnRoutes([answer, proposal()]) });
  await m.send('any jumps? and reorder it');
  await m.tick(1000);
  const log = m.log();
  const at = log.findIndex((l) => l.includes('Yes: m2 is a jump.'));
  assert.ok(at >= 0 && at < log.findIndex((l) => l.includes('Add the two best moments')));
  assert.equal(m.$('#chatLive').textContent, 'Yes: m2 is a jump. Proposed: Add the two best moments. It is previewed in the Sequence tab.');
  m.page.assertNoUnhandled();
});

test('a saved turn keeps its left-out note after a reload', async (t) => {
  const saved = { id: 's1', user: 'hi', status: 'done', error: null, events: [{ kind: 'reply', n: 1, text: 'Saved.' }], earlier_left_out: 2 };
  const m = await chatPage(t, { assistant: { turns: [saved] } });
  assert.equal(m.log().at(-1), '2 earlier messages were not sent to the model (context size).');
});

test('a saved turn from an older chat.json without the count shows no line', async (t) => {
  const saved = { id: 's1', user: 'hi', status: 'done', error: null, events: [{ kind: 'reply', n: 1, text: 'Saved.' }] };
  const old = await chatPage(t, { assistant: { turns: [saved] } });
  assert.ok(old.log().some((l) => l.includes('Saved.')));
  assert.ok(!old.log().some((l) => /not sent to the model/.test(l)));
});

test('a turn the server no longer has ends as failed instead of polling forever', async (t) => {
  const m = await chatPage(t, {
    routes: { ...turnRoutes([]), [`GET ${A}/turns/t1`]: () => reply(404, { detail: 'gone' }) },
  });
  await m.send('hello');
  await m.tick(1000);
  assert.match(m.log().join('\n'), /server no longer has this reply/);
  const polls = () => m.page.requests.filter((r) => r.path === `${A}/turns/t1`).length;
  const n = polls();
  await m.tick(5000);
  assert.equal(polls(), n);
  assert.equal(m.$('#chatSend').disabled, false);
});

test('Cancel stops the running turn and frees Send', async (t) => {
  const m = await chatPage(t, {
    assistant: { running: [{ id: 't9', user: 'long question', status: 'running', events: [], next: 0 }] },
    routes: {
      [`POST ${A}/turns/t9/cancel`]: { id: 't9', user: 'long question', status: 'cancelled', events: [] },
      [`GET ${A}/turns/t9`]: { status: 'running', events: [], next: 0 },
    },
  });
  assert.equal(m.$('#chatSend').disabled, true, 'a turn already running when the page opens blocks Send');
  assert.ok(m.log().some((l) => l.includes('long question')));

  await m.click('#chatLog button[data-act=cancel]');
  assert.equal(m.posts('/turns/t9/cancel').length, 1);
  assert.equal(m.$('#chatSend').disabled, false);
  assert.equal(m.$('#chatLive').textContent, 'Reply cancelled.');
  const polls = () => m.page.requests.filter((r) => r.path === `${A}/turns/t9`).length;
  const n = polls();
  await m.tick(5000);
  assert.equal(polls(), n, 'no more polling');
});

test('hosted provider: no sending until the user agrees; a stale agreement reloads the provider in use', async (t) => {
  const consent = { needed: true, key: 'anthropic@api.anthropic.com', host: 'api.anthropic.com' };
  let n = 0;
  const m = await chatPage(t, {
    assistant: { provider: { name: 'anthropic', label: 'Anthropic', local: false }, consent },
    routes: { 'POST /api/assistant/consent': () => (++n === 1 ? reply(409, { detail: 'the provider changed' }) : { consent: { ...consent, needed: false } }) },
  });
  assert.equal(m.$('#chatConsent').hidden, false);
  assert.match(m.$('#chatConsentText').textContent, /Anthropic at api\.anthropic\.com/);
  assert.equal(m.$('#chatInput').disabled, true);
  assert.equal(m.$('#chatSend').disabled, true);

  const loads = () => m.page.requests.filter((r) => r.method === 'GET' && r.path === A).length;
  const before = loads();
  await m.click('#chatConsentOk'); // 409: the provider differs from the one shown
  assert.equal(loads(), before + 1);
  assert.equal(m.$('#chatError').textContent, 'the provider changed');

  await m.click('#chatConsentOk');
  assert.deepEqual(m.page.requests.filter((r) => r.path === '/api/assistant/consent')[1].body, { key: consent.key });
  assert.equal(m.$('#chatConsent').hidden, true);
  assert.equal(m.$('#chatInput').disabled, false);
});

test('a missing API key blocks the chat and offers no agreement', async (t) => {
  const m = await chatPage(t, {
    assistant: { provider: { name: 'openai', label: 'OpenAI', local: false }, consent: { needed: true, missing_key: 'Set an OpenAI key in the Models tab', key: 'k', host: 'h' } },
  });
  assert.equal(m.$('#chatConsent').hidden, false);
  assert.equal(m.$('#chatConsentTitle').textContent, 'API key needed');
  assert.equal(m.$('#chatConsentOk').hidden, true);
  assert.equal(m.$('#chatInput').disabled, true);
});

// ---- proposals ----

async function proposed(t, routes = {}) {
  const m = await chatPage(t, { routes: { ...turnRoutes([proposal()]), ...routes } });
  await m.send('add the best two');
  await m.tick(1000);
  return m;
}

test('a proposal is previewed without touching the sequence; Discard drops it', async (t) => {
  const m = await proposed(t);
  assert.equal(m.$('#propPanel').hidden, false);
  assert.equal(m.$('#propSummary').textContent, 'Add the two best moments');
  assert.equal(m.d.querySelectorAll('#propList > li').length, 2);
  assert.match(m.$('#propList').textContent, /Added/);
  assert.deepEqual(m.seqIds(), [], 'the working sequence is unchanged until Apply');
  assert.equal(m.$('#saveBtn').disabled, true);

  await m.click('#propDiscard');
  assert.equal(m.$('#propPanel').hidden, true);
  assert.deepEqual(m.seqIds(), []);
});

test('Apply sends the sequence and base, replaces the sequence, and is one undo step', async (t) => {
  const entry = { id: 'e1', proposal: 'pr1', summary: 'Add the two best moments', after: AFTER, diff: diff(AFTER), applied: '2026-11-01T10:00:00' };
  const m = await proposed(t, { [`POST ${A}/proposals/pr1/applied`]: entry });
  await m.click('#propApply');
  const [post] = m.posts('/proposals/pr1/applied');
  assert.deepEqual(post.body, { segments: [], base_key: 'bk', color: { mode: 'off', strength: 1 }, output: OUTPUT, ...TIMING });
  assert.deepEqual(m.seqIds(), ['h001', 'h002']);
  assert.equal(m.$('#propPanel').hidden, true);
  assert.equal(m.$('#saveBtn').disabled, false, 'the applied change is unsaved work');
  assert.equal(m.$('#undoBtn').disabled, false);
  assert.match(m.$('#chatHistory summary').textContent, /Applied changes \(1\)/);

  await m.click('#undoBtn');
  assert.deepEqual(m.seqIds(), []);
});

test('Apply refused by the server keeps the proposal and the sequence, and says why', async (t) => {
  const cases = [
    [409, 'sequence moved on', /Can't apply: sequence moved on\. Discard it, or ask the assistant again\./],
    [404, 'unknown', /no longer has this proposal/],
  ];
  for (const [status, detail, expected] of cases) {
    const m = await proposed(t, { [`POST ${A}/proposals/pr1/applied`]: reply(status, { detail }) });
    await m.click('#propApply');
    assert.match(m.$('#propMsg').textContent, expected);
    assert.equal(m.$('#propPanel').hidden, false);
    assert.deepEqual(m.seqIds(), []);
    assert.equal(m.$('#propApply').disabled, false, 'can be retried or discarded');
    m.page.close();
    t.mock.timers.reset();
  }
});

test('Revert previews the change\'s before-state; applying a stale revert previews it again on the new sequence', async (t) => {
  const entry = { id: 'e1', proposal: 'pr1', summary: 'Add', after: AFTER, diff: diff(AFTER), applied: '2026-11-01T10:00:00' };
  const revertDiff = AFTER.map((s, i) => ({ id: s.id, label: s.label, changes: ['removed'], before: { pos: i + 1, start: s.start, end: s.end, label: s.label }, after: null }));
  const rev = (key) => ({ id: 'revert-e1', summary: 'Revert: Add', after: [], diff: revertDiff, base_key: key });
  let revertCalls = 0;
  const m = await chatPage(t, {
    assistant: { },
    routes: {
      [`GET ${A}/history`]: { applied: [entry] },
      [`POST ${A}/history/e1/revert`]: () => rev(`k${++revertCalls}`),
      [`POST ${A}/proposals/revert-e1/applied`]: reply(409, { detail: 'The sequence changed; preview it again' }),
    },
  });
  await m.click('#historyList button[data-act=revert]');
  assert.equal(m.$('#propPanel').hidden, false);
  assert.match(m.$('#propList').textContent, /Removed/);
  assert.equal(m.posts('/history/e1/revert')[0].body.segments.length, 0);

  await m.click('#propApply'); // the server says the sequence changed
  assert.equal(revertCalls, 2, 'previewed again from the server');
  assert.equal(m.$('#propPanel').hidden, false);
  assert.match(m.$('#sideLive').textContent, /previewed again/);
});

// ---- color op (#529) ----

const COLOR_ENTRY = (over = {}) => ({
  id: 'e2', proposal: 'pr2', summary: 'Grade the dull footage', after: [], diff: [], applied: '2026-11-03T10:00:00',
  color: { before: { mode: 'off', strength: 1 }, after: { mode: 'auto', strength: 0.8 } }, ...over,
});
const colorProposal = (over = {}) => proposal({ id: 'pr2', summary: 'Grade the dull footage', after: [], diff: [], color: { mode: 'auto', strength: 0.8 }, ...over });
const sliders = (m) => [m.$('#optColor').value, m.$('#optColorStrength').value];

test('a color op is previewed with the Color it replaces, and the sliders stay until Apply', async (t) => {
  const m = await chatPage(t, { routes: turnRoutes([colorProposal()]) });
  await m.send('fix the dull colors');
  await m.tick(1000);
  assert.equal(m.$('#propPanel').hidden, false);
  assert.equal(m.$('#propColor').hidden, false);
  assert.equal(m.$('#propColor').textContent, 'Color: Auto, strength 80% (now Off)');
  assert.match(m.log().join('\n'), /Color auto, strength 80%/);
  assert.deepEqual(sliders(m), ['0', '100']);

  await m.click('#propDiscard');
  assert.equal(m.$('#propColor').hidden, true);
});

test('a proposal without a color op shows no Color line', async (t) => {
  const m = await proposed(t);
  assert.equal(m.$('#propColor').hidden, true);
});

test('Apply sets the Color sliders and is one undo step; redo sets them again', async (t) => {
  const m = await chatPage(t, {
    routes: { ...turnRoutes([colorProposal()]), [`POST ${A}/proposals/pr2/applied`]: COLOR_ENTRY() },
  });
  await m.send('fix the dull colors');
  await m.tick(1000);
  await m.click('#propApply');
  assert.deepEqual(m.posts('/proposals/pr2/applied')[0].body.color, { mode: 'off', strength: 1 });
  assert.deepEqual(sliders(m), ['1', '80']);
  assert.equal(m.$('#colorStrengthRow').hidden, false, 'Strength shows with a grade');
  assert.equal(m.$('#undoBtn').disabled, false);

  await m.click('#undoBtn');
  assert.deepEqual(sliders(m), ['0', '100']);
  await m.click('#redoBtn');
  assert.deepEqual(sliders(m), ['1', '80']);
  m.page.assertNoUnhandled();
});

test('undoing a change that did not set Color leaves a Color the user chose alone', async (t) => {
  const entry = { id: 'e1', proposal: 'pr1', summary: 'Add', after: AFTER, diff: diff(AFTER), applied: '2026-11-03T10:00:00' };
  const m = await proposed(t, { [`POST ${A}/proposals/pr1/applied`]: entry });
  await m.click('#propApply');
  m.$('#optColor').value = '2'; // the user picks Underwater by hand
  m.$('#optColor').dispatchEvent(new m.page.window.Event('input'));
  await m.click('#undoBtn');
  assert.deepEqual(m.seqIds(), []);
  assert.equal(m.$('#optColor').value, '2');
});

test('Revert of a color change previews the Color it puts back and applying sets it', async (t) => {
  const entry = COLOR_ENTRY();
  const rev = { id: 'revert-e2', summary: 'Revert: Grade the dull footage', after: [], diff: [], color: { mode: 'off', strength: 1 }, base_key: 'k1' };
  const m = await chatPage(t, {
    routes: {
      [`GET ${A}/history`]: { applied: [entry] },
      [`POST ${A}/history/e2/revert`]: rev,
      [`POST ${A}/proposals/revert-e2/applied`]: COLOR_ENTRY({ id: 'e3', proposal: 'revert-e2', color: { before: entry.color.after, after: { mode: 'off', strength: 1 } } }),
    },
  });
  assert.match(m.$('#historyList').textContent, /Color auto, strength 80%/);
  m.$('#optColor').value = '1';
  m.$('#optColor').dispatchEvent(new m.page.window.Event('input'));
  await m.click('#historyList button[data-act=revert]');
  assert.equal(m.$('#propColor').textContent, 'Color: Off (now Auto, strength 100%)');
  await m.click('#propApply');
  assert.equal(m.$('#optColor').value, '0');
});

test('Revert of a color change whose Color the page already has back is refused: the page sends its Color', async (t) => {
  const entry = COLOR_ENTRY();
  const m = await chatPage(t, {
    routes: {
      [`GET ${A}/history`]: { applied: [entry] },
      // as the server: nothing to revert when the rows and the Color are as before the change
      [`POST ${A}/history/e2/revert`]: (req) => (JSON.stringify(req.body.color) === JSON.stringify(entry.color.before)
        ? reply(409, { detail: 'the sequence is already as it was before this change' })
        : { id: 'revert-e2', summary: 'Revert: Grade the dull footage', after: [], diff: [], color: entry.color.before, base_key: 'k1' }),
    },
  });
  assert.deepEqual(sliders(m), ['0', '100'], 'Color is Off, as before the change');
  await m.click('#historyList button[data-act=revert]');
  assert.deepEqual(m.posts('/history/e2/revert')[0].body.color, { mode: 'off', strength: 1 });
  assert.equal(m.$('#chatError').textContent, 'the sequence is already as it was before this change');
  assert.equal(m.$('#propColor').textContent, '', 'no proposal to apply');
});

test('look_for is a step, with the new moments it made', async (t) => {
  const m = await chatPage(t, {
    routes: turnRoutes([
      { kind: 'tool', n: 0, name: 'look_for', query: 'powder spray', found: 4, new: 2, weak: 1 },
      { kind: 'tool', n: 1, name: 'look_for', query: 'sunset', error: 'not available in Cutpoint lite' },
      { kind: 'reply', n: 2, text: 'Done.' },
    ]),
  });
  await m.send('find powder spray');
  await m.tick(1000);
  const log = m.log().join('\n');
  assert.match(log, /Looked through the footage for “powder spray”: 4 found, 2 new, 1 weak/);
  assert.match(log, /Could not look through the footage for “sunset”/);
});

test('a look_for that failed with a reason shows the reason, not the generic line', async (t) => {
  const reason = "Visual search isn't available for this project: its analysis has no frame index";
  const m = await chatPage(t, {
    routes: turnRoutes([
      { kind: 'tool', n: 0, name: 'look_for', query: 'sunset', error: 'no source of this project has cached frame embeddings (long text for the model)', reason },
      { kind: 'reply', n: 1, text: 'Done.' },
    ]),
  });
  await m.send('find a sunset');
  await m.tick(1000);
  const log = m.log().join('\n');
  assert.ok(log.includes(reason), log);
  assert.doesNotMatch(log, /Could not look through the footage/);
  assert.doesNotMatch(log, /long text for the model/);
});

test('look_for guesses are offered as possible windows; the user adds one, which Ctrl+Z undoes', async (t) => {
  const possible = [
    { id: 'lf1', source: '/videos/a.mp4', start: 50, end: 55, label: 'powder spray', confidence: 'strong' },
    { id: 'lf2', source: '/videos/a.mp4', start: 70, end: 75, label: 'powder spray', confidence: 'weak' },
  ];
  const m = await chatPage(t, {
    routes: turnRoutes([
      { kind: 'tool', n: 0, name: 'look_for', query: 'powder spray', found: 2, new: 0, weak: 1, unconfirmed: 2, possible },
      { kind: 'reply', n: 1, text: 'Two possible windows, not confirmed.' },
    ]),
  });
  await m.send('find powder spray');
  await m.tick(1000);
  assert.match(m.log().join('\n'), /2 found, 1 weak, 2 unconfirmed/);
  const rows = [...m.d.querySelectorAll('#chatLog .possible li')];
  assert.equal(rows.length, 2);
  assert.match(rows[0].textContent, /a\.mp4 .*\(strong\)/);
  assert.match(rows[1].textContent, /\(weak\)/);
  assert.match(m.$('#chatLog .possible').textContent, /not confirmed/);
  assert.deepEqual(m.seqIds(), [], 'nothing is added by itself');

  rows[1].querySelector('button').click(); // the user's click is the confirmation
  await m.page.settle();
  assert.deepEqual(m.seqIds(), ['lf2']);
  assert.equal(m.page.requests.filter((r) => r.method === 'POST' && r.path === `${A}/turns`).length, 1);
  const added = [...m.d.querySelectorAll('#chatLog .possible li')][1].querySelector('button');
  assert.equal(added.disabled, true);
  assert.equal(added.textContent, 'In the sequence');
  assert.equal(m.$('#saveBtn').disabled, false);

  await m.click('#undoBtn');
  assert.deepEqual(m.seqIds(), []);
  assert.equal([...m.d.querySelectorAll('#chatLog .possible li')][1].querySelector('button').disabled, false);
});

test('adding a possible window keeps keyboard focus in the list: the next add button, else the message box', async (t) => {
  const w = (n) => ({ id: `lf${n}`, source: '/videos/a.mp4', start: 10 * n, end: 10 * n + 5, label: 'powder spray', confidence: 'weak' });
  const m = await chatPage(t, {
    routes: turnRoutes([
      { kind: 'tool', n: 0, name: 'look_for', query: 'powder spray', found: 2, new: 0, weak: 2, unconfirmed: 2, possible: [w(1), w(2)] },
      { kind: 'reply', n: 1, text: 'Two possible windows.' },
    ]),
  });
  await m.send('find powder spray');
  await m.tick(1000);
  const buttons = () => [...m.d.querySelectorAll('#chatLog .possible-list button')];
  buttons()[0].focus();
  buttons()[0].click();
  await m.page.settle();
  assert.deepEqual(m.seqIds(), ['lf1']);
  assert.equal(m.d.activeElement, buttons()[1], 'the next window to add');
  buttons()[1].click();
  await m.page.settle();
  assert.deepEqual(m.seqIds(), ['lf1', 'lf2']);
  assert.equal(m.d.activeElement, m.$('#chatInput'), 'none left: the message box');
});

// ---- view_moment (#640) ----

test('the consent text says frames go out only once allowed for a project', async (t) => {
  const consent = { needed: true, key: 'assistant-v3:anthropic@api.anthropic.com', host: 'api.anthropic.com' };
  const m = await chatPage(t, { assistant: { provider: { name: 'anthropic', label: 'Anthropic', local: false }, consent } });
  assert.match(m.$('#chatConsentText').textContent, /never video frames unless you allow them for a project, and never audio/);
});

test('a watched moment is a step; one the limit stopped says so', async (t) => {
  const m = await chatPage(t, {
    routes: turnRoutes([
      { kind: 'tool', n: 0, name: 'view_moment', id: 'h001', frames: 6, cached: false },
      { kind: 'tool', n: 1, name: 'view_moment', id: 'h002', error: 'limit' },
      { kind: 'reply', n: 2, text: 'A fish in the first one.' },
    ]),
  });
  await m.send('show me the fish');
  await m.tick(1000);
  const log = m.log().join('\n');
  assert.match(log, /Watched Big laugh \(6 frames\)/);
  assert.match(log, /Did not watch Fall: the limit of moments watched per message was reached/);
});

test('view_moment without frame consent: Allow and ask again allows this project and sends the message again', async (t) => {
  const prov = { name: 'anthropic', label: 'Anthropic', local: false };
  const key = 'frames-v1:anthropic@api.anthropic.com';
  const frames = { needed: true, key, host: 'api.anthropic.com' };
  let turnsPosted = 0;
  let consentCalls = 0;
  let gets = 0;
  const askEvents = [{ kind: 'frames_consent', n: 0, id: 'h001', key, host: 'api.anthropic.com' }, { kind: 'reply', n: 1, text: 'Allow frames to let me look.' }];
  const m = await chatPage(t, {
    routes: {
      // after the first load, the server has the finished turn in chat.json
      [`GET ${A}`]: () => ({
        provider: prov, consent: { needed: false, key: 'a', host: 'api.anthropic.com' }, frames, running: [],
        turns: ++gets === 1 ? [] : [{ id: 't1', user: 'show me the fish', status: 'done', events: askEvents }],
      }),
      [`POST ${A}/turns`]: () => ({ id: `t${++turnsPosted}`, status: 'running', provider: prov }),
      [`GET ${A}/turns/t1`]: {
        status: 'done', next: 2, events: askEvents,
      },
      [`GET ${A}/turns/t2`]: { status: 'done', next: 1, events: [{ kind: 'reply', n: 0, text: 'A fish.' }] },
      [`POST ${A}/frames-consent`]: () => (++consentCalls === 1 ? reply(409, { detail: 'the provider changed' }) : { frames: { ...frames, needed: false } }),
    },
  });
  await m.send('show me the fish');
  await m.tick(1000);
  const box = m.$('#chatLog li.frames-consent');
  assert.ok(box, 'an allow box in the turn');
  assert.match(box.textContent, /Let the assistant watch Big laugh\?/);
  assert.match(box.textContent, /sends api\.anthropic\.com one image of 6 to 9 frames/);
  assert.match(box.textContent, /Nothing was sent/);

  const loads = () => m.page.requests.filter((r) => r.method === 'GET' && r.path === A).length;
  const before = loads();
  await m.click('#chatLog button[data-act=frames-ask]'); // 409: reloads, sends nothing
  assert.equal(loads(), before + 1);
  assert.equal(m.$('#chatError').textContent, 'the provider changed');
  assert.equal(turnsPosted, 1);

  await m.click('#chatLog button[data-act=frames-ask]');
  assert.deepEqual(m.posts('/frames-consent')[1].body, { key });
  assert.equal(turnsPosted, 2);
  assert.equal(m.posts('/turns')[1].body.text, 'show me the fish');
  await m.tick(1000);
  assert.match(m.log().join('\n'), /A fish\./);
  const done = m.$('#chatLog li.frames-consent');
  assert.match(done.textContent, /allowed for api\.anthropic\.com/);
  assert.equal(done.querySelector('button[data-act=frames-allow]'), null);
  m.page.assertNoUnhandled();
});

test('Allow for this project allows without sending again', async (t) => {
  const key = 'frames-v1:anthropic@api.anthropic.com';
  const prov = { name: 'anthropic', label: 'Anthropic', local: false };
  const m = await chatPage(t, {
    assistant: {
      provider: prov,
      frames: { needed: true, key, host: 'api.anthropic.com' },
      turns: [{ id: 't0', user: 'which has the best view?', status: 'done', events: [{ kind: 'frames_consent', n: 0, id: 'h002', key, host: 'api.anthropic.com' }] }],
    },
    routes: { [`POST ${A}/frames-consent`]: { frames: { needed: false, key, host: 'api.anthropic.com' } } },
  });
  await m.click('#chatLog button[data-act=frames-allow]');
  assert.equal(m.posts('/frames-consent').length, 1);
  assert.equal(m.posts('/turns').length, 0);
  assert.equal(m.$('#chatLive').textContent, 'Video frames allowed for this project.');
  assert.equal(m.$('#chatLog button[data-act=frames-ask]').textContent, 'Ask again');
});

test('a rejected attempt is a muted step; lengthened and shortened clips are counted and named', async (t) => {
  const rows = [
    { id: 'h001', label: 'A', changes: ['lengthened'], before: { pos: 1, start: 10, end: 18, label: 'A' }, after: { pos: 1, start: 10, end: 24, label: 'A' } },
    { id: 'h002', label: 'B', changes: ['shortened'], before: { pos: 2, start: 100, end: 108, label: 'B' }, after: { pos: 2, start: 100, end: 104, label: 'B' } },
  ];
  const m = await chatPage(t, {
    routes: turnRoutes([
      { kind: 'rejected', n: 0, text: 'This proposal makes 96 s of the 240 s asked' },
      proposal({ n: 1, diff: rows, after: AFTER }),
    ]),
  });
  await m.send('make it 4 min');
  await m.tick(1000);
  assert.match(m.log().join('\n'), /Not accepted, asked again: This proposal makes 96 s of the 240 s asked/);
  assert.ok(m.$('#chatLog li.msg.step.rejected'));
  assert.match(m.$('#propList').textContent, /Lengthened/);
  assert.match(m.$('#propList').textContent, /Shortened/);
  assert.match(m.log().join('\n'), /1 lengthened, 1 shortened/);
});

test('the sequence asks the server for its exported edges and totals and lists them', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const segs = [seg(1, 10, 'Big laugh'), seg(2, 100, 'Fall')];
  const asked = [];
  const page = await boot({
    project: makeProject({ review: { segments: segs } }),
    routes: {
      'POST /api/projects/p1/edges': (req) => {
        asked.push(req.body);
        return { edges: { h001: { start: 10, end: 20.5 }, h002: { start: 99, end: 108 } } };
      },
    },
  });
  t.after(() => page.close());
  assert.match(page.document.querySelector('#seqTotal').textContent, /^\d+:\d\d$/); // the footer: the total alone, no target set
  t.mock.timers.tick(400);
  await page.settle();
  assert.equal(asked.length, 1);
  assert.deepEqual(asked[0].segments.map((x) => x.id), ['h001', 'h002']);
  assert.equal(asked[0].smart_tail, true);
  assert.equal(asked[0].speech_aware, true);
  const lens = [...page.document.querySelectorAll('#seqList .seq-dur')].map((e) => e.firstChild.textContent);
  assert.deepEqual(lens, ['10.5 s', '9.0 s'], 'lengths as the export cuts them, not the raw 8 s');
});

test('rows the code filled in to reach the asked length are marked Auto-filled', async (t) => {
  const rows = diff(AFTER).map((r, i) => ({ ...r, auto: i === 1 }));
  const m = await chatPage(t, { routes: turnRoutes([proposal({ n: 0, diff: rows, summary: 'Add two. Auto-filled to reach ~4:00: added 1 from your searches; now 236 s.' })]) });
  await m.send('make it 4 min');
  await m.tick(1000);
  const marks = [...m.d.querySelectorAll('#propList .prop-mark.auto')].map((e) => e.textContent);
  assert.deepEqual(marks, ['Auto-filled']);
  assert.match(m.$('#propSummary').textContent, /Auto-filled to reach ~4:00/);
});

test('a proposal row of a moment in an ad has the moments list\'s badge; others have none (#1862)', async (t) => {
  const project = makeProject();
  project.highlights.candidates[0] = { ...project.highlights.candidates[0], ad_status: 'dropped', ad_share: 0.8 };
  const rows = diff(AFTER).map((r, i) => (i === 0 ? { ...r, ad: 'dropped' } : r));
  const m = await chatPage(t, { project, routes: turnRoutes([proposal({ n: 0, diff: rows })]) });
  await m.send('add the best two');
  await m.tick(1000);
  const [ad, plain] = m.d.querySelectorAll('#propList > li');
  const badge = ad.querySelector('.tag.ad');
  assert.equal(badge.firstChild.textContent, 'Ad');
  assert.equal(badge.title, 'Mostly an ad: not picked automatically');
  assert.equal(badge.querySelector('.vh').textContent, ', mostly an ad: not picked automatically');
  assert.equal(plain.querySelector('.tag.ad'), null);
  m.page.assertNoUnhandled();
});

test('rows the code moved or added to spread the kinds are marked Auto-spread', async (t) => {
  const rows = diff(AFTER).map((r, i) => ({ ...r, auto: i === 0 ? 'spread' : i === 1 }));
  const m = await chatPage(t, { routes: turnRoutes([proposal({ n: 0, diff: rows, summary: 'Add two. Spread 2 funny clips between the action clips.' })]) });
  await m.send('mix in some funny moments');
  await m.tick(1000);
  const marks = [...m.d.querySelectorAll('#propList .prop-mark.auto')].map((e) => e.textContent);
  assert.deepEqual(marks, ['Auto-spread', 'Auto-filled']);
});

// ---- the restyled panel: grouped tool summary and proposal cards ----

const summary = (m) => [...m.d.querySelectorAll('#chatLog .tools .tool-lines > li')].map((li) => li.textContent.trim());

test('tool steps are grouped into counted lines; a failed tool keeps its own named line; attempts retried are counted', async (t) => {
  const tool = (n, name, extra) => ({ kind: 'tool', n, name, ...extra });
  const m = await chatPage(t, {
    routes: turnRoutes([
      tool(0, 'find_moments', { query: 'a', found: 10 }),
      tool(1, 'find_moments', { query: 'b', found: 10 }),
      tool(2, 'find_moments', { query: 'c', found: 10 }),
      tool(3, 'view_moment', { id: 'h001', frames: 6 }),
      tool(4, 'view_moment', { id: 'h002', frames: 6 }),
      tool(5, 'view_moment', { id: 'h003', frames: 6 }),
      tool(6, 'view_moment', { id: 'h001', frames: 6 }),
      tool(7, 'look_for', { query: 'sunset', error: 'not available in Cutpoint lite' }),
      { kind: 'rejected', n: 8, text: 'too short' },
      { kind: 'rejected', n: 9, text: 'too long' },
      { kind: 'reply', n: 10, text: 'Done.' },
    ]),
  });
  await m.send('go');
  await m.tick(1000);
  assert.deepEqual(summary(m), [
    'Searched 3 times · 30 moments found',
    'Watched 4 moments',
    'Could not look through the footage for “sunset”',
    '2 attempts retried',
  ]);
  assert.ok(m.$('#chatLog .tool-lines li.bad'), 'the failed tool is marked');
  assert.ok(m.$('#chatLog li.tools.rejected'));
  const full = [...m.d.querySelectorAll('#chatLog .tool-details li')].map((li) => li.textContent);
  assert.equal(full.length, 10, 'the folded details keep one line per step');
  assert.ok(full.includes('Searched for “b”: 10 found'));
  assert.ok(full.includes('Not accepted, asked again: too long'));
  assert.ok(full.some((l) => /Watched Big laugh \(6 frames\)/.test(l)));
});

test('find_words steps read as word searches with the places found', async (t) => {
  const m = await chatPage(t, {
    routes: turnRoutes([
      { kind: 'tool', n: 0, name: 'find_words', query: 'I am', found: 1 },
      { kind: 'tool', n: 1, name: 'find_words', query: 'shit', found: 2 },
      { kind: 'reply', n: 2, text: 'Done.' },
    ]),
  });
  await m.send('make her say I am shit');
  await m.tick(1000);
  assert.deepEqual(summary(m), ['Looked for words 2 times · 3 places found']);
  const full = [...m.d.querySelectorAll('#chatLog .tool-details li')].map((li) => li.textContent);
  assert.deepEqual(full, ['Looked for the words “I am”: said once', 'Looked for the words “shit”: said 2 times']);
});

test('a single search reads "once"; look_for possible matches keep their Add buttons and open details survive the redraw', async (t) => {
  const possible = [
    { id: 'lf1', source: '/videos/a.mp4', start: 50, end: 55, label: 'powder spray', confidence: 'strong' },
    { id: 'lf2', source: '/videos/a.mp4', start: 70, end: 75, label: 'powder spray', confidence: 'weak' },
  ];
  const m = await chatPage(t, {
    routes: turnRoutes([
      { kind: 'tool', n: 0, name: 'find_moments', query: 'x', found: 1 },
      { kind: 'tool', n: 1, name: 'look_for', query: 'powder spray', found: 2, possible },
      { kind: 'reply', n: 2, text: 'Two possible windows.' },
    ]),
  });
  await m.send('find powder spray');
  await m.tick(1000);
  assert.equal(summary(m)[0], 'Searched once · 1 moment found');
  assert.equal(m.d.querySelectorAll('#chatLog .possible button[data-act="add-possible"]').length, 2);

  const details = m.$('#chatLog details.tool-details');
  assert.equal(details.open, false);
  details.open = true;
  details.dispatchEvent(new m.page.window.Event('toggle'));
  m.$('#chatLog .possible button').click(); // redraws the chat
  await m.page.settle();
  assert.equal(m.$('#chatLog details.tool-details').open, true, 'still open after the redraw');
  assert.deepEqual(m.seqIds(), ['lf1']);
  assert.equal(m.d.querySelectorAll('#chatLog .possible button[data-act="add-possible"]:not(:disabled)').length, 1);
});

const mixedDiff = diff(AFTER).map((r, i) => (i ? { ...r, auto: 'spread' } : r));
const cardPage = (t, { routes = {}, events = [proposal()], assistant = {}, history = [] } = {}) => chatPage(t, {
  assistant: { turns: [{ id: 't0', user: 'earlier', status: 'done', events, next: events.length }], ...assistant },
  routes: { [`GET ${A}/history`]: { applied: history }, ...routes },
});
const card = (m, id = 'pr1') => m.$(`#chatLog [data-pid="${id}"]`);
const acts = (m, id) => [...card(m, id).querySelectorAll('.prop-acts button')].map((b) => b.dataset.act);
const ENTRY = { id: 'e1', proposal: 'pr1', summary: 'Add', after: AFTER, diff: diff(AFTER), applied: '2026-11-01T10:00:00' };

test('the proposal card shows a chip per change (dashed only for auto rows) and a strip of the sequence after it', async (t) => {
  const m = await cardPage(t, { events: [proposal({ diff: mixedDiff })] });
  const chips = [...card(m).querySelectorAll('.chip')];
  assert.deepEqual(chips.map((c) => c.textContent), ['2 added', '1 auto-spread']);
  assert.deepEqual(chips.map((c) => c.classList.contains('auto')), [false, true]);
  assert.equal(card(m).querySelectorAll('.prop-strip .prop-block').length, 2);
  assert.match(card(m).querySelector('.prop-strip').getAttribute('aria-label'), /2 clips/);
  assert.deepEqual(acts(m), ['apply', 'review', 'discard']);
  m.page.close();
  t.mock.timers.reset();

  const plain = await cardPage(t, { events: [proposal()] });
  assert.equal(card(plain).querySelectorAll('.chip.auto').length, 0);
});

test('card Apply on a proposal that is not previewed previews it and applies it; the card then has no Apply or Discard', async (t) => {
  const m = await cardPage(t, { routes: { [`POST ${A}/proposals/pr1/applied`]: ENTRY } });
  assert.equal(m.$('#propPanel').hidden, true, 'loaded from the saved chat: nothing previewed');
  await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
  assert.equal(m.posts('/proposals/pr1/applied').length, 1);
  assert.deepEqual(m.seqIds(), ['h001', 'h002']);
  assert.deepEqual(acts(m), ['review']);
  assert.equal(card(m).querySelector('[data-act="review"]').textContent, 'Review again');
  assert.match(card(m).textContent, /Applied/);
});

test('card Apply on the previewed proposal applies it', async (t) => {
  const m = await proposed(t, { [`POST ${A}/proposals/pr1/applied`]: ENTRY });
  assert.equal(m.$('#propPanel').hidden, false);
  await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
  assert.equal(m.posts('/proposals/pr1/applied').length, 1);
  assert.deepEqual(m.seqIds(), ['h001', 'h002']);
  assert.equal(m.$('#propPanel').hidden, true);
});

test('a card that changes nothing has no Apply or Discard; Preview and its suggestions stay (#2007)', async (t) => {
  const same = AFTER.map((s, i) => ({ id: s.id, label: s.label, changes: [], before: { pos: i + 1, start: s.start, end: s.end, label: s.label }, after: { pos: i + 1, start: s.start, end: s.end, label: s.label } }));
  const asProposed = proposal({ id: 's1', summary: 'As the assistant proposed', ops: [{ op: 'set_output', vertical: true }], diff: same, output: { vertical: true } });
  const none = proposal({ ops: [], diff: same, summary: "Left out vertical 9:16: you didn't ask to change it.", suggestions: [asProposed] });
  const m = await cardPage(t, { events: [none] });
  assert.deepEqual(acts(m), ['review']);
  assert.equal(card(m).querySelector('[data-act="review"]').textContent, 'Preview');
  assert.match(card(m).querySelector('.chips').textContent, /no change/);
  await m.click('#chatLog [data-pid="pr1"] [data-act="review"]');
  assert.equal(m.$('#propPanel').hidden, false, 'previewed');
  assert.equal(m.$('#propApply').disabled, true, 'the panel has nothing to apply either');
  await m.click('#propApply');
  assert.equal(m.posts('/proposals/pr1/applied').length, 0, 'no empty undo step');
  const sug = card(m).querySelector('[data-act="suggest0"]');
  assert.equal(sug.textContent, 'As the assistant proposed');
  sug.click();
  await m.page.settle();
  assert.equal(m.$('#propSummary').textContent, 'As the assistant proposed');
  assert.equal(m.$('#propApply').disabled, false, 'the suggestion changes the export: it applies');
});

test('Apply failures from the card show in the chat tab', async (t) => {
  const cases = [
    [409, 'sequence moved on', /Can't apply: sequence moved on/],
    [404, 'unknown', /no longer has this proposal/],
  ];
  for (const [status, detail, expected] of cases) {
    const m = await cardPage(t, { routes: { [`POST ${A}/proposals/pr1/applied`]: reply(status, { detail }) } });
    m.$('#tabAssistant').click();
    await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
    assert.equal(m.$('#panelAssistant').hidden, false);
    assert.match(m.$('#chatError').textContent, expected);
    assert.deepEqual(m.seqIds(), []);
    assert.ok(card(m).querySelector('[data-act="apply"]'), 'can be retried');
    m.page.close();
    t.mock.timers.reset();
  }
});

test('card Discard drops the previewed proposal; on another it only marks the card, and a new preview undoes that', async (t) => {
  const m = await proposed(t);
  await m.click('#chatLog [data-pid="pr1"] [data-act="discard"]');
  assert.equal(m.$('#propPanel').hidden, true);
  assert.deepEqual(acts(m), ['review'], 'a discarded card is dismissed whether or not it was previewed');
  m.page.close();
  t.mock.timers.reset();

  const o = await cardPage(t, { events: [proposal(), proposal({ n: 2, id: 'pr2', summary: 'Other' })] });
  await o.click('#chatLog [data-pid="pr2"] [data-act="review"]'); // previews pr2
  assert.equal(o.$('#propSummary').textContent, 'Other');
  await o.click('#chatLog [data-pid="pr1"] [data-act="discard"]');
  assert.equal(o.$('#propSummary').textContent, 'Other', 'the previewed one is untouched');
  assert.equal(o.$('#propPanel').hidden, false);
  assert.deepEqual(acts(o, 'pr1'), ['review'], 'dismissed card: Preview stays, no Apply or Discard');
  assert.match(card(o, 'pr1').textContent, /Discarded/);
  assert.equal(o.posts('/proposals/pr1/applied').length, 0);

  await o.click('#chatLog [data-pid="pr1"] [data-act="review"]'); // a new preview un-dismisses
  assert.deepEqual(acts(o, 'pr1'), ['apply', 'review', 'discard']);
  assert.doesNotMatch(card(o, 'pr1').textContent, /Discarded/);
});

test('a discarded card comes back when the chat is loaded again (project load)', async (t) => {
  const consent = { needed: true, key: 'k', host: 'h' };
  const m = await cardPage(t, {
    assistant: { provider: { name: 'anthropic', label: 'Anthropic', local: false }, consent },
    routes: { 'POST /api/assistant/consent': reply(409, { detail: 'changed' }) },
  });
  m.$('#chatLog [data-pid="pr1"] [data-act="discard"]').click();
  await m.page.settle();
  assert.deepEqual(acts(m), ['review']);
  await m.click('#chatConsentOk'); // 409: the assistant is loaded again, as on opening a project
  assert.deepEqual(acts(m), ['apply', 'review', 'discard']);
});

test('an applied proposal has no Apply or Discard and keeps Review again', async (t) => {
  const m = await cardPage(t, { history: [ENTRY] });
  assert.deepEqual(acts(m), ['review']);
  assert.equal(card(m).querySelector('[data-act="review"]').textContent, 'Review again');
});

test('card buttons are disabled while an Apply is in flight', async (t) => {
  let release;
  const gate = new Promise((r) => { release = r; });
  const m = await cardPage(t, { routes: { [`POST ${A}/proposals/pr1/applied`]: async () => { await gate; return ENTRY; } } });
  m.$('#chatLog [data-pid="pr1"] [data-act="apply"]').click();
  await m.page.settle();
  const btn = (a) => card(m).querySelector(`[data-act="${a}"]`);
  assert.equal(btn('apply').disabled, true);
  assert.equal(btn('apply').textContent, 'Applying…');
  assert.equal(btn('discard').disabled, true);
  btn('discard').click();
  await m.page.settle();
  assert.equal(m.$('#propPanel').hidden, false, 'Discard does nothing while applying');
  release();
  await m.page.settle();
  assert.deepEqual(m.seqIds(), ['h001', 'h002']);
});

test('card Apply on a stale base previews it again instead of applying (F1)', async (t) => {
  const m = await cardPage(t, {
    events: [proposal(), proposal({ n: 2, id: 'pr2', summary: 'Other' })],
    routes: { [`POST ${A}/proposals/pr1/applied`]: ENTRY },
  });
  m.$('#tabAssistant').click();
  await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
  assert.deepEqual(m.seqIds(), ['h001', 'h002']);
  await m.click('#chatLog [data-pid="pr2"] [data-act="apply"]');
  assert.equal(m.posts('/proposals/pr2/applied').length, 0, 'nothing is sent');
  assert.equal(m.$('#propPanel').hidden, false);
  assert.equal(m.$('#propSummary').textContent, 'Other');
});

test('the turn, Apply and the sequence\'s edges send the same export settings (#1385)', async (t) => {
  const segs = [seg(1, 10, 'Big laugh')];
  const m = await chatPage(t, {
    project: makeProject({ review: { segments: segs } }),
    routes: {
      ...turnRoutes([proposal()]),
      'POST /api/projects/p1/edges': { edges: {} },
      [`POST ${A}/proposals/pr1/applied`]: ENTRY,
    },
  });
  m.$('#optSmart').checked = false;
  m.$('#optSmart').dispatchEvent(new m.page.window.Event('change'));
  m.$('#optExtendEnd').value = '2';
  m.$('#optExtendEnd').dispatchEvent(new m.page.window.Event('change'));
  m.$('#optSmart').dispatchEvent(new m.page.window.Event('input'));
  await m.tick(400);
  const edges = m.page.requests.filter((r) => r.method === 'POST' && r.path === '/api/projects/p1/edges');
  const { segments: _s, ...timing } = edges.at(-1).body;
  assert.deepEqual(timing, { smart_tail: false, speech_aware: false, extend_end: 2 }); // one Smart edges box
  await m.send('add the best two');
  await m.tick(1000);
  const { text: _t, segments: _ts, ...sent } = m.posts('/turns')[0].body;
  assert.deepEqual(sent, timing);
  await m.click('#propApply');
  const { segments: _as, base_key: _b, color: _c, output: _o, ...applied } = m.posts('/proposals/pr1/applied')[0].body;
  assert.deepEqual(applied, timing);
});

test('a timing change after a proposal is noted, and card Apply previews it instead of applying (#1385)', async (t) => {
  const planned = { smart_tail: true, speech_aware: true, event_tails: 'auto' };
  const m = await cardPage(t, { events: [proposal({ timing: planned })], routes: { [`POST ${A}/proposals/pr1/applied`]: ENTRY } });
  await m.click('#chatLog [data-pid="pr1"] [data-act="review"]');
  assert.equal(m.$('#propNote').hidden, true, 'planned with the settings in use');
  m.$('#optSmart').checked = false;
  m.$('#optSmart').dispatchEvent(new m.page.window.Event('change'));
  await m.page.settle();
  assert.equal(m.$('#propNote').hidden, false);
  assert.equal(m.$('#propNote').textContent, 'The timing settings (Smart edges or Cut Timing) changed since this was proposed: Apply plans it again with them.');
  await m.click('#propDiscard');
  m.$('#tabAssistant').click();
  await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
  assert.equal(m.posts('/proposals/pr1/applied').length, 0, 'nothing is sent');
  assert.equal(m.$('#propPanel').hidden, false, 'previewed with its note instead');
  assert.equal(m.$('#propNote').hidden, false);
  m.$('#optSmart').checked = true;
  m.$('#optSmart').dispatchEvent(new m.page.window.Event('change'));
  await m.page.settle();
  assert.equal(m.$('#propNote').hidden, true, 'back as it was planned');
});

for (const op of [{ op: 'shorten', seconds: 3 }, { op: 'fit_to', seconds: 60 }]) test(`a cut (${op.op}) proposed before a timing change says to ask again, and neither Apply sends it (#1385, #1370)`, async (t) => {
  const planned = { smart_tail: true, speech_aware: true, event_tails: 'auto' };
  const cut = proposal({ timing: planned, ops: [op] });
  const m = await cardPage(t, { events: [cut], routes: { [`POST ${A}/proposals/pr1/applied`]: ENTRY } });
  m.$('#optSmart').checked = false;
  m.$('#optSmart').dispatchEvent(new m.page.window.Event('change'));
  m.$('#tabAssistant').click();
  await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
  assert.equal(m.$('#propPanel').hidden, false, 'previewed with its note instead');
  assert.equal(m.$('#propNote').textContent, 'The timing settings (Smart edges or Cut Timing) changed since this cut was proposed: ask the assistant again.');
  assert.equal(m.$('#propApply').disabled, true);
  await m.click('#propApply');
  assert.equal(m.posts('/proposals/pr1/applied').length, 0, 'nothing is sent');
});

test('a cut proposed before both the sequence and the timing changed shows only the ask-again note (#1385)', async (t) => {
  const planned = { smart_tail: true, speech_aware: true, event_tails: 'auto' };
  const cut = proposal({ timing: planned, ops: [{ op: 'cut_range', edit_from: 0, edit_to: 3 }] });
  const m = await chatPage(t, {
    project: makeProject({ review: { segments: [seg(3, 50, 'Other')] } }), // not the empty sequence it was made on
    assistant: { turns: [{ id: 't0', user: 'earlier', status: 'done', events: [cut], next: 1 }] },
    routes: { [`GET ${A}/history`]: { applied: [] }, 'POST /api/projects/p1/edges': { edges: {} } },
  });
  m.$('#optSmart').checked = false;
  m.$('#optSmart').dispatchEvent(new m.page.window.Event('change'));
  await m.click('#chatLog [data-pid="pr1"] [data-act="review"]');
  assert.deepEqual(m.seqIds(), ['h003'], 'the sequence changed too');
  assert.equal(m.$('#propNote').textContent, 'The timing settings (Smart edges or Cut Timing) changed since this cut was proposed: ask the assistant again.');
  assert.equal(m.$('#propApply').disabled, true);
});

test('a proposal saved without its settings counts as the defaults (#1385)', async (t) => {
  const m = await cardPage(t, { routes: { [`POST ${A}/proposals/pr1/applied`]: ENTRY } });
  await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
  assert.equal(m.posts('/proposals/pr1/applied').length, 1, 'not stale: applied straight away');
});

test('a refused card Apply on a proposal that was not previewed leaves the cards right, and the focus on Apply (F2, F9)', async (t) => {
  const m = await cardPage(t, {
    events: [proposal(), proposal({ n: 2, id: 'pr2', summary: 'Other' })],
    routes: { [`POST ${A}/proposals/pr1/applied`]: reply(409, { detail: 'nope' }) },
  });
  await m.click('#chatLog [data-pid="pr2"] [data-act="review"]');
  m.$('#tabAssistant').click();
  await m.page.settle();
  m.$('#chatLog [data-pid="pr1"] [data-act="apply"]').focus(); // as a real click does
  m.$('#chatLog [data-pid="pr1"] [data-act="apply"]').click();
  await m.page.settle();
  assert.equal(card(m, 'pr1').classList.contains('previewing'), true);
  assert.equal(card(m, 'pr2').classList.contains('previewing'), false);
  assert.match(m.$('#chatError').textContent, /Can't apply: nope/);
  assert.equal(m.d.activeElement, card(m, 'pr1').querySelector('[data-act="apply"]'));
});

test('Discard clears the failure alert (F3)', async (t) => {
  const m = await cardPage(t, { routes: { [`POST ${A}/proposals/pr1/applied`]: reply(409, { detail: 'nope' }) } });
  m.$('#tabAssistant').click();
  await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
  assert.match(m.$('#chatError').textContent, /nope/);
  await m.click('#chatLog [data-pid="pr1"] [data-act="discard"]');
  assert.equal(m.$('#chatError').textContent, '');
});

test('a tool group that grows across polls keeps one stable item (F5)', async (t) => {
  let call = 0;
  const batches = [
    [{ kind: 'tool', n: 0, name: 'find_moments', query: 'a', found: 2 }],
    [{ kind: 'tool', n: 1, name: 'get_moment', id: 'h001' }],
  ];
  const m = await chatPage(t, { routes: {
    [`POST ${A}/turns`]: { id: 't1', status: 'running', provider },
    [`GET ${A}/turns/t1`]: () => ({ status: 'running', events: batches[call++] ?? [], next: call }),
  } });
  await m.send('go');
  await m.tick(1000);
  const ids = () => [...m.d.querySelectorAll('#chatLog > li.tools')].map((li) => li.dataset.id);
  const first = ids();
  const lines = () => m.d.querySelectorAll('#chatLog .tool-lines > li').length;
  assert.equal(lines(), 1);
  await m.tick(1000);
  assert.deepEqual(ids(), first);
  assert.equal(lines(), 2);
});

test('the status dot is not green when the provider cannot be used (F6)', async (t) => {
  const prov = { name: 'anthropic', label: 'Anthropic', local: false };
  const m = await chatPage(t, { assistant: { provider: prov, consent: { needed: false, missing_key: 'Add the key' } } });
  assert.equal(m.$('#chatDot').dataset.state, 'bad');
  m.page.close();
  t.mock.timers.reset();
  const o = await chatPage(t, { assistant: { provider: prov, consent: { needed: true, key: 'k', host: 'h' } } });
  assert.equal(o.$('#chatDot').dataset.state, 'wait');
});

test('Apply clears an earlier failure alert', async (t) => {
  let calls = 0;
  const m = await cardPage(t, {
    events: [proposal(), proposal({ n: 2, id: 'pr2', summary: 'Other' })],
    routes: { [`POST ${A}/proposals/pr1/applied`]: () => (calls++ ? ENTRY : reply(409, { detail: 'nope' })) },
  });
  m.$('#tabAssistant').click();
  await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
  assert.match(m.$('#chatError').textContent, /nope/);
  await m.click('#propApply'); // the retry from the Sequence tab's button works
  assert.equal(m.$('#chatError').textContent, '');
  m.$('#chatError').textContent = 'an earlier failure';
  await m.click('#chatLog [data-pid="pr2"] [data-act="apply"]'); // stale now: previewed, not sent
  assert.equal(m.posts('/proposals/pr2/applied').length, 0);
  assert.equal(m.$('#chatError').textContent, '');
});

test('card Apply of a color-only proposal on a non-empty sequence posts directly (F15)', async (t) => {
  const rows = AFTER.map((s, i) => ({
    id: s.id, label: s.label, changes: [], before: { pos: i + 1, start: s.start, end: s.end, label: s.label }, after: { pos: i + 1, start: s.start, end: s.end, label: s.label },
  }));
  const events = [proposal({ diff: rows, color: { mode: 'auto', strength: 0.8 } })];
  const m = await chatPage(t, {
    project: makeProject({ review: { segments: AFTER } }),
    assistant: { turns: [{ id: 't0', user: 'grade it', status: 'done', events, next: 1 }] },
    routes: {
      [`GET ${A}/history`]: { applied: [] },
      [`POST ${A}/proposals/pr1/applied`]: { id: 'e1', proposal: 'pr1', summary: 'Grade', after: AFTER, diff: rows, applied: '2026-11-01T10:00:00', color: { before: { mode: 'off', strength: 1 }, after: { mode: 'auto', strength: 0.8 } } },
    },
  });
  await m.click('#chatLog [data-pid="pr1"] [data-act="apply"]');
  assert.equal(m.posts('/proposals/pr1/applied').length, 1);
});

test('a reply naming a project file gets Open folder buttons that open the folder the server resolves', async (t) => {
  const files = [{ name: 'transcript.txt', target: 'project' }, { name: 'clips/', target: 'clips' }];
  const text = 'The transcript is transcript.txt, and the clips are in the clips folder. myfinal.mp4.bak is not listed.';
  const m = await chatPage(t, {
    assistant: { files },
    routes: {
      'GET /api/session': { styles: ['funny'], can_reveal: true, can_pick: false },
      'POST /api/projects/p1/reveal': { path: 'x' },
      ...turnRoutes([{ kind: 'reply', n: 0, text }], 'done', { files }),
    },
  });
  await m.send('where is the transcript?');
  await m.tick(1000);
  const buttons = [...m.d.querySelectorAll('#chatLog [data-act="open-folder"]')];
  assert.deepEqual(buttons.map((b) => [b.dataset.target, b.textContent.trim()]), [['project', 'Open project folder'], ['clips', 'Open clips folder']]);
  buttons[0].click();
  await m.page.settle();
  const post = m.page.requests.find((r) => r.method === 'POST' && r.path === '/api/projects/p1/reveal');
  assert.equal(post.query, '?target=project');
  assert.equal(post.body, undefined, 'the request names only the target');
});

const SAVED = { id: 't0', user: 'where is the final?', status: 'done', events: [{ kind: 'reply', n: 0, text: 'It is final.mp4.' }], reply: 'It is final.mp4.' };

test('a saved reply gets its button from the files the chat loads', async (t) => {
  const m = await chatPage(t, {
    assistant: { turns: [SAVED], files: [{ name: 'final.mp4', target: 'project' }] },
    routes: { 'GET /api/session': { styles: ['funny'], can_reveal: true, can_pick: false } },
  });
  assert.deepEqual([...m.d.querySelectorAll('#chatLog [data-act="open-folder"]')].map((b) => b.dataset.target), ['project']);
});

test('no Open folder button where folders cannot be opened, as Show folder', async (t) => {
  const m = await chatPage(t, { assistant: { turns: [SAVED], files: [{ name: 'final.mp4', target: 'project' }] } }); // can_reveal false
  assert.equal(m.d.querySelector('#chatLog [data-act="open-folder"]'), null);
  assert.match(m.log().join(' '), /final\.mp4/);
});

// ---------- the one-line note when the visual search cannot run (#989) ----------

const NO_INDEX = { ok: false, why: 'Visual search isn\'t available for this project: its analysis has no frame index', fix: 'analyze the project again with --visual-index' };

test('the chat says why its visual search is unavailable and what adds it', async (t) => {
  const m = await chatPage(t, { assistant: { frame_index: NO_INDEX } });
  assert.equal(m.$('#chatIndexNote').hidden, false);
  assert.equal(m.$('#chatIndexNote').textContent, `${NO_INDEX.why}. To add it: ${NO_INDEX.fix}.`);
});

test('the chat shows no frame-index note when the visual search can run', async (t) => {
  const m = await chatPage(t, { assistant: { frame_index: { ok: true, why: null, fix: null } } });
  assert.equal(m.$('#chatIndexNote').hidden, true);
  assert.equal(m.$('#chatIndexNote').textContent, '');
});

test('the frame-index note is asked for again when an analysis changes the events, not otherwise', async (t) => {
  let sig = 'v1';
  let idx = NO_INDEX;
  let jobs = [];
  const job = { id: 'j1', project_id: 'p1', action: 'analyze', status: 'running', logs: [], progress: { total: null, steps: [] }, started: '' };
  const m = await chatPage(t, {
    routes: {
      'GET /api/projects/p1': () => makeProject({ events_sig: sig }),
      'GET /api/jobs': () => ({ jobs }),
      [`GET ${A}`]: () => ({ provider, consent: null, turns: [], running: [], frame_index: idx }),
    },
  });
  const asked = () => m.page.requests.filter((r) => r.method === 'GET' && r.path === A).length;
  assert.equal(m.$('#chatIndexNote').hidden, false);
  const before = asked();
  jobs = [job]; // an analysis runs ...
  await m.tick(5000);
  jobs = [{ ...job, status: 'done' }]; // ... and finishes: the project is read again
  idx = { ok: true, why: null, fix: null };
  await m.tick(1000);
  assert.equal(asked(), before, 'the events did not change: the chat is not asked');
  assert.equal(m.$('#chatIndexNote').hidden, false);

  jobs = [{ ...job, id: 'j2' }];
  await m.tick(5000); // idle polls come every 5 s
  sig = 'v2'; // this analysis wrote events.json / the frame index
  jobs = [{ ...job, id: 'j2', status: 'done' }];
  await m.tick(1000);
  assert.equal(asked(), before + 1);
  assert.equal(m.$('#chatIndexNote').hidden, true);
  m.page.assertNoUnhandled();
});

// ---------- moved from source-text pins in tests/test_ui.py (#1085 A594) ----------

test('the hosted chat consent names what each message sends, never audio, and that analysis sends whole transcripts', async (t) => {
  const consent = { needed: true, key: 'assistant-v3:anthropic@api.anthropic.com', host: 'api.anthropic.com' };
  const m = await chatPage(t, { assistant: { provider: { name: 'anthropic', label: 'Anthropic', local: false }, consent } });
  const text = m.$('#chatConsentText').textContent;
  for (const part of ['labels', 'scores', 'signals', 'vision descriptions', 'transcript snippets', 'file names', 'times', 'your messages', 'never audio', 'whole transcripts', 'when you ask the chat to choose by what is said']) {
    assert.ok(text.includes(part), part);
  }
});

test('"Filter list by" is offered only when the list\'s own filter finds a shown moment by the searched words', async (t) => {
  const show = (query) => turnRoutes([
    { kind: 'tool', n: 0, name: 'find_moments', query },
    { kind: 'show', n: 1, ids: ['h001', 'h002'] },
  ]);
  const m = await chatPage(t, { routes: show('laugh') });
  await m.send('the laughs');
  await m.tick(1000);
  const btn = m.d.querySelector('#chatLog [data-act=filter]');
  assert.equal(btn.textContent, 'Filter list by “laugh”');
  btn.click();
  await m.page.settle();
  assert.equal(m.$('#filter').value, 'laugh');
  assert.deepEqual([...m.d.querySelectorAll('#candList li.cand')].map((li) => li.dataset.id), ['h001']);
  assert.equal(m.$('#chatLive').textContent, 'Moments filtered by laugh: 1 shown');

  m.page.close();
  t.mock.timers.reset();
  const n = await chatPage(t, { routes: show('zebra') });
  await n.send('zebras');
  await n.tick(1000);
  assert.ok(n.d.querySelector('#chatLog [data-act=show]'), 'Highlight in list is still offered');
  assert.equal(n.d.querySelector('#chatLog [data-act=filter]'), null, 'a filter that would show 0 moments is not offered');
});

test('a credited find_moments reads as the credited kills and offers no list filter by its query', async (t) => {
  const m = await chatPage(t, {
    routes: turnRoutes([
      { kind: 'tool', n: 0, name: 'find_moments', query: 'laugh', found: 2, credited: true },
      { kind: 'show', n: 1, ids: ['h001', 'h002'] },
    ]),
  });
  await m.send('my kills');
  await m.tick(1000);
  const full = [...m.d.querySelectorAll('#chatLog .tool-details li')].map((li) => li.textContent);
  assert.deepEqual(full, ['Listed the moments with your credited kills: 2 found']);
  assert.ok(m.d.querySelector('#chatLog [data-act=show]'), 'Highlight in list is still offered');
  assert.equal(m.d.querySelector('#chatLog [data-act=filter]'), null, 'no filter by a query that only ordered them');
});

test('a proposal row names a moment as the Moments list does: its display_label while the row keeps the analysis label', async (t) => {
  const project = makeProject();
  project.highlights.candidates[0].display_label = 'Smooth run';
  const renamed = { ...AFTER[1], label: 'My fall' };
  const p = proposal({ after: [AFTER[0], renamed], diff: diff([AFTER[0], renamed]) });
  const m = await chatPage(t, { project, routes: turnRoutes([p]) });
  await m.send('add');
  await m.tick(1000);
  const titles = [...m.d.querySelectorAll('.prop-title')].map((el) => el.textContent);
  assert.ok(titles.includes('Smooth run'), titles.join('|'));
  assert.ok(titles.includes('My fall'), 'a row renamed in the proposal keeps its own label');
  assert.ok(!titles.includes('Big laugh'));
});

// ---------- review F1 (#1085 A594): behaviours the deleted proposal pin held ----------

/** A promise and the function that settles it, to hold a route's answer. */
function held() {
  let release;
  const promise = new Promise((r) => { release = r; });
  return { promise, release };
}

test('a proposal that arrives while Apply waits is previewed once Apply ends', async (t) => {
  const entry = { id: 'e1', proposal: 'pr1', summary: 'Add the two best moments', after: AFTER, diff: diff(AFTER), applied: '2026-11-01T10:00:00' };
  const answer = held();
  const second = proposal({ n: 2, id: 'pr2', summary: 'Only the fall', after: [AFTER[1]], diff: diff([AFTER[1]]) });
  let polls = 0;
  const m = await chatPage(t, {
    routes: {
      [`POST ${A}/turns`]: { id: 't1', status: 'running', provider },
      [`GET ${A}/turns/t1`]: () => (++polls === 1 ? { status: 'running', events: [proposal()], next: 1 } : { status: 'done', events: polls === 2 ? [second] : [], next: 2 }),
      [`POST ${A}/proposals/pr1/applied`]: () => answer.promise.then(() => entry),
    },
  });
  await m.send('add the best two');
  await m.tick(1000);
  assert.equal(m.$('#propSummary').textContent, 'Add the two best moments');
  await m.click('#propApply'); // waits for the server
  await m.tick(1000); // the second proposal comes in meanwhile
  assert.equal(m.$('#propSummary').textContent, 'Add the two best moments', 'not replaced while Apply waits');
  answer.release();
  await m.page.settle();
  assert.deepEqual(m.seqIds(), ['h001', 'h002'], 'the first one was applied');
  assert.equal(m.$('#propPanel').hidden, false);
  assert.equal(m.$('#propSummary').textContent, 'Only the fall');
});

test('Send waits until the saved chat has loaded, which would otherwise replace a turn sent meanwhile', async (t) => {
  const saved = held();
  const m = await chatPage(t, { routes: { [`GET ${A}`]: () => saved.promise.then(() => ({ provider, consent: null, turns: [], running: [] })), ...turnRoutes([]) } });
  assert.equal(m.$('#chatSend').disabled, true);
  await m.send('hello');
  assert.equal(m.posts('/turns').length, 0);
  saved.release();
  await m.page.settle();
  assert.equal(m.$('#chatSend').disabled, false);
  await m.send('hello');
  assert.equal(m.posts('/turns').length, 1);
});

test('Clear chat never undoes an applied change', async (t) => {
  const entry = { id: 'e1', proposal: 'pr1', summary: 'Add the two best moments', after: AFTER, diff: diff(AFTER), applied: '2026-11-01T10:00:00' };
  const m = await proposed(t, { [`POST ${A}/proposals/pr1/applied`]: entry, [`DELETE ${A}/chat`]: {} });
  await m.click('#propApply');
  assert.deepEqual(m.seqIds(), ['h001', 'h002']);
  answerConfirms(m.page, [true]);
  await m.click('#chatClear');
  assert.equal(m.page.requests.filter((r) => r.method === 'DELETE').length, 1, 'the chat was cleared');
  assert.deepEqual(m.seqIds(), ['h001', 'h002']);
  assert.equal(m.$('#undoBtn').disabled, false, 'the change is still one undo step away');
});

test('a proposal offers at most three suggestions; one previews like a proposal', async (t) => {
  const sug = (i) => proposal({ id: `s${i}`, summary: `Suggestion ${i}`, after: [AFTER[0]], diff: diff([AFTER[0]]) });
  const m = await chatPage(t, { routes: turnRoutes([proposal({ suggestions: [1, 2, 3, 4].map(sug) })]) });
  await m.send('ideas');
  await m.tick(1000);
  const buttons = [...m.d.querySelectorAll('#chatLog [data-act^=suggest]')];
  assert.deepEqual(buttons.map((b) => b.textContent), ['Suggestion 1', 'Suggestion 2', 'Suggestion 3']);
  buttons[1].click();
  await m.page.settle();
  assert.equal(m.$('#propSummary').textContent, 'Suggestion 2');
  assert.deepEqual(m.seqIds(), [], 'previewed, not applied');
});

// set_output (#1385): a proposal's export settings are previewed against the Export panel and set there by Apply
const OUT_ROWS = AFTER.map((s, i) => ({
  id: s.id, label: s.label, changes: [], before: { pos: i + 1, start: s.start, end: s.end, label: s.label }, after: { pos: i + 1, start: s.start, end: s.end, label: s.label },
}));
const outProposal = (output, over = {}) => proposal({ diff: OUT_ROWS, output, summary: 'Make it vertical', ...over });

async function outputPage(t, output, entry, over = {}) {
  const m = await chatPage(t, {
    project: makeProject({ review: { segments: AFTER } }),
    assistant: { turns: [{ id: 't0', user: 'make it vertical', status: 'done', events: [outProposal(output, over)], next: 1 }] },
    routes: { [`GET ${A}/history`]: { applied: [] }, [`POST ${A}/proposals/pr1/applied`]: entry, [`POST ${A}/history/e1/revert`]: outProposal({ vertical: false }, { id: 'pr2', summary: 'Undo' }) },
  });
  await m.click('#chatLog [data-pid="pr1"] [data-act="review"]');
  return m;
}

test('a set_output preview names each setting before and after, the exported length and the timeline note (#1385)', async (t) => {
  const m = await outputPage(t, { vertical: true, captions: false, smart_tail: false }, ENTRY, { length_before: 62.4, length: 55.1 });
  assert.equal(m.$('#propOutput').hidden, false);
  assert.equal(m.$('#propOutput').textContent, 'Output: Vertical 9:16 off → on; Burn in captions (already off); Smart edges on → off; 62 s → 55 s as exported. Applies to the next export.');
  m.$('#optFormat').value = 'fcpxml';
  m.$('#optFormat').dispatchEvent(new m.page.window.Event('change'));
  await m.page.settle();
  await m.click('#chatLog [data-pid="pr1"] [data-act="review"]');
  assert.match(m.$('#propOutput').textContent, /Burn in captions \(already off\) \(off with the fcpxml Output format\)/);
});

for (const [output, shown] of [[{ speech_aware: false }, 'Smart edges on → off'], [{ smart_tail: true, speech_aware: false }, 'Smart edges on → off'], [{ smart_tail: true, speech_aware: true }, 'Smart edges (already on)']]) {
  test(`a set_output of ${JSON.stringify(output)} previews one Smart edges entry: ${shown} (#1467)`, async (t) => {
    const m = await outputPage(t, output, ENTRY);
    assert.equal(m.$('#propOutput').textContent, `Output: ${shown}. Applies to the next export.`);
  });
}

test('Apply of a set_output proposal sets the Export panel, saves it, links the audio transition and undoes as one step (#1385)', async (t) => {
  const after = { ...OUTPUT, vertical: true, captions: true, transition: 'fade' };
  const entry = { ...ENTRY, diff: OUT_ROWS, output: { before: OUTPUT, after } };
  const m = await outputPage(t, { vertical: true, captions: true, transition: 'fade' }, entry);
  await m.click('#propApply');
  assert.deepEqual(m.posts('/proposals/pr1/applied')[0].body.output, OUTPUT, 'the panel as it was');
  assert.equal(m.$('#optVertical').checked, true);
  assert.equal(m.$('#optCaptions').checked, true);
  assert.equal(m.$('#optTransition').value, 'fade');
  assert.equal(m.$('#optAudioTransition').value, 'crossfade', 'Link Transitions moves the audio one');
  const saved = JSON.parse(m.page.window.localStorage.getItem('cutpoint.exportOptions'));
  assert.equal(saved.vertical, true);
  assert.match(m.$('#chatHistory').textContent, /Vertical 9:16 on, Burn in captions on, Video transition Fade/);
  await m.click('#undoBtn');
  assert.equal(m.$('#optVertical').checked, false);
  assert.equal(m.$('#optCaptions').checked, false);
  assert.equal(m.$('#optTransition').value, 'cut');
  await m.click('#redoBtn');
  assert.equal(m.$('#optVertical').checked, true);
  assert.equal(m.$('#optTransition').value, 'fade');
});

test('Revert of an applied change sends the Export panel as it is (#1385)', async (t) => {
  const after = { ...OUTPUT, vertical: true };
  const entry = { ...ENTRY, diff: OUT_ROWS, output: { before: OUTPUT, after } };
  const m = await outputPage(t, { vertical: true }, entry);
  await m.click('#propApply');
  m.$('#chatHistory').open = true;
  await m.click('#chatHistory [data-act="revert"]');
  assert.deepEqual(m.posts('/history/e1/revert')[0].body.output, after);
});

test('a toggle the user already set as the proposal\'s set_output sets is no timing change: no note, Apply on (#1385)', async (t) => {
  const planned = { smart_tail: true, speech_aware: true, event_tails: 'auto' };
  const ops = [{ op: 'set_output', smart_tail: false }, { op: 'shorten', seconds: 2 }];
  const m = await cardPage(t, { events: [proposal({ timing: planned, output: { smart_tail: false }, ops })] });
  await m.click('#chatLog [data-pid="pr1"] [data-act="review"]');
  m.$('#optSmart').checked = false;
  m.$('#optSmart').dispatchEvent(new m.page.window.Event('change'));
  await m.page.settle();
  assert.equal(m.$('#propNote').hidden, true, 'the timing after the op is the one it was planned with');
  assert.equal(m.$('#propApply').disabled, false);
  m.$('#optExtendEnd').value = '2'; // a Cut Timing field the op does not set
  m.$('#optExtendEnd').dispatchEvent(new m.page.window.Event('change'));
  await m.page.settle();
  assert.equal(m.$('#propNote').hidden, false);
  assert.equal(m.$('#propApply').disabled, true, 'a cut of the old timing: ask again');
});

// ---------- best_talk: an edit chosen by what is said (#1870) ----------

test('a best_talk proposal shows the theme and why each conversation was picked, as text only', async (t) => {
  const bad = '<img src=x onerror=alert(1)>';
  const talk = { theme: `money ${bad}`, themes: [], picks: [
    { id: 'h001', title: `The bet ${bad}`, reason: `He backs down ${bad}`, seconds: 95 },
    { id: 'h002', title: '', reason: '', seconds: 61 },
  ] };
  const m = await chatPage(t, { routes: turnRoutes([
    { kind: 'tool', n: 0, name: 'best_talk', theme: `money ${bad}`, found: 4, compared: true }, proposal({ talk }),
  ]) });
  await m.send('make a video about money');
  await m.tick(1000);
  const card = m.$('#chatLog .talk-picks');
  assert.equal(card.querySelector('p').textContent, `Theme: money ${bad}`);
  assert.deepEqual([...card.querySelectorAll('li')].map((li) => li.textContent), [
    `The bet ${bad} (1:35): He backs down ${bad}`, 'Untitled (1:01)',
  ]);
  assert.equal(m.d.querySelector('#chatLog img'), null);
  assert.ok(m.log().some((l) => l.includes('4 conversations found')));
  m.page.assertNoUnhandled();
});

test('without a theme the card names the themes found in the talk; other proposals have no such card', async (t) => {
  const talk = { theme: null, themes: ['family', 'work'], picks: [{ id: 'h001', title: 'One', reason: 'why', seconds: 60 }] };
  const m = await chatPage(t, { routes: turnRoutes([proposal({ talk }), proposal({ n: 2, id: 'pr2' })]) });
  await m.send('the best conversations');
  await m.tick(1000);
  const cards = m.d.querySelectorAll('#chatLog .talk-picks');
  assert.equal(cards.length, 1);
  assert.equal(cards[0].querySelector('p').textContent, 'Themes in the talk: family, work');
});

test('the pending line says how far the talk is read, and Cancel stays there', async (t) => {
  let progress = null;
  const m = await chatPage(t, { routes: {
    ...turnRoutes([]),
    [`GET ${A}/turns/t1`]: () => ({ status: 'running', events: [], next: 0, progress }),
  } });
  await m.send('the best conversations');
  const pending = () => m.$('#chatLog .msg.pending').textContent;
  const said = [];
  await m.tick(1000);
  assert.match(pending(), /Thinking…/);
  for (const [p, want] of [
    [{ step: 'read', done: 1, total: 6, found: 0 }, /Reading the talk: 1 of 6 parts/],
    [{ step: 'read', done: 2, total: 6, found: 3 }, /Reading the talk: 2 of 6 parts · 3 conversations found/],
    [{ step: 'themes', done: 0, total: 1, found: 9 }, /Finding what the talk is about…/],
    [{ step: 'compare', done: 0, total: 1, found: 9 }, /Weighing 9 conversations against each other…/],
    [{ step: 'edges', done: 0, total: 1, found: 9 }, /Checking where they start and end…/],
    [{ step: 'inside', done: 0, total: 1, found: 9 }, /Looking for a shorter part that is whole…/],
  ]) {
    progress = { tool: 'best_talk', ...p };
    await m.tick(5000);
    assert.match(pending(), want);
    assert.ok(m.$('#chatLog .msg.pending button'), 'Cancel');
    said.push(m.$('#chatLive').textContent);
  }
  // a screen reader hears each step once, not every part
  assert.equal(said[0], 'Reading the talk: 1 of 6 parts');
  assert.equal(said[1], said[0]);
  assert.equal(said[2], 'Finding what the talk is about…');
  assert.equal(new Set(said).size, 5);
  m.page.assertNoUnhandled();
});
