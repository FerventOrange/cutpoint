// "Describe the footage" and "Look closer with vision" in the Analyze dialog: what the next analysis
// gets (#1068), and the buttons that refine the one there is (#486; crashes --context, events).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject, reply } from './harness.mjs';

const REFINE = { crash_step: true, context: null, vision: null, vision_detect: true, unavailable: null };

async function open(t, over = {}, routes = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const jobs = [];
  const page = await boot({
    project: makeProject({ style: 'action', refine: REFINE, ...over }),
    routes: {
      'GET /api/session': { styles: ['funny', 'action'], can_reveal: false, can_pick: false },
      'POST /api/projects/p1/jobs': (req) => { jobs.push(req.body); return { id: `j${jobs.length}`, status: 'running' }; },
      ...routes,
    },
  });
  t.after(() => page.close());
  const $ = (sel) => page.document.querySelector(sel);
  const dialog = () => {
    $('#projectBtn').click();
    $('#analyzeAgainItem').click();
    return $('#analyzeDialog');
  };
  // the harness's dialog has no close(value): do what the browser does, set the return value and fire close
  const press = async (id) => {
    const d = $('#analyzeDialog');
    d.close = (value) => {
      d.returnValue = value ?? d.returnValue;
      d.removeAttribute('open');
      d.dispatchEvent(new page.window.Event('close'));
    };
    assert.equal($(id).disabled, false, `${id} is enabled`);
    if ($(id).type === 'submit') d.close($(id).value); // Analyze is a submit button of the dialog's form
    else $(id).click();
    await page.settle();
  };
  return { page, $, dialog, press, jobs };
}

test('Describe the footage and Look closer are real labelled controls with the agreed hints', async (t) => {
  const { $, dialog } = await open(t);
  dialog();
  assert.equal($('label[for=anDescribe]').textContent, 'Describe the footage');
  assert.equal($('#anDescribe').tagName, 'TEXTAREA');
  for (const id of $('#anDescribe').getAttribute('aria-describedby').split(' ')) assert.ok($(`#${id}`), id);
  assert.equal($('#anVision').type, 'checkbox');
  assert.match($('label:has(#anVision)').textContent, /Look closer with vision during the analysis/);
  assert.match($('#dAnVisionRun').textContent, /needs your consent/);
  assert.equal($('#anDescribeBtn').tagName, 'BUTTON');
  assert.equal($('#anDescribeBtn').textContent, 'Apply description');
  assert.equal($('#anVisionBtn').tagName, 'BUTTON');
  assert.equal($('#anVisionBtn').textContent, 'Look closer with vision');
  assert.equal($('#dAnVision').textContent, 'A vision model watches the top moments, adds what it sees and re-ranks.');
  assert.ok($('#anVisionBtn').getAttribute('aria-describedby').split(' ').includes('dAnVision'));
});

test('after an analysis of crash-step footage both are on; Apply waits for text and the saved description is prefilled', async (t) => {
  const { $, dialog } = await open(t, { refine: { ...REFINE, context: 'enduro race' } });
  dialog();
  assert.equal($('#applyBox').hidden, false);
  assert.equal($('#anDescribe').value, 'enduro race');
  assert.equal($('#anDescribe').disabled, false);
  assert.equal($('#anDescribeBtn').disabled, false);
  assert.equal($('#anVisionBtn').disabled, false);
  assert.equal($('#anDescribeWhy').textContent, '');
  $('#anDescribe').value = '  ';
  $('#anDescribe').dispatchEvent(new ($('#anDescribe').ownerDocument.defaultView.Event)('input'));
  assert.equal($('#anDescribeBtn').disabled, true, 'empty text keeps the profile: nothing to apply');
});

test('Apply starts one crashes job with the trimmed text; the dialog does not start an analysis', async (t) => {
  const { $, dialog, press, jobs } = await open(t);
  dialog();
  $('#anDescribe').value = ' enduro race, mud on the lens ';
  $('#anDescribe').dispatchEvent(new ($('#anDescribe').ownerDocument.defaultView.Event)('input'));
  await press('#anDescribeBtn');
  assert.deepEqual(jobs, [{ action: 'crashes', context: 'enduro race, mud on the lens' }]);
});

test('Look closer with vision starts one events job and nothing else', async (t) => {
  const { dialog, press, jobs } = await open(t);
  dialog();
  await press('#anVisionBtn');
  assert.deepEqual(jobs, [{ action: 'events' }]);
});

test('Enter in an option field starts no refining job: both buttons are type=button, Analyze is the default submit', async (t) => {
  const { $, page, dialog, jobs } = await open(t, { refine: { ...REFINE, context: 'mud' } });
  dialog();
  for (const id of ['#anDescribeBtn', '#anVisionBtn']) assert.equal($(id).type, 'button', id);
  const form = $('#analyzeDialog form');
  const submitters = [];
  form.addEventListener('submit', (e) => { e.preventDefault(); submitters.push(e.submitter?.id ?? null); });
  $('#anLanguage').focus();
  form.requestSubmit(); // what Enter in a field does: no submitter named, the form's first submit button
  assert.equal(submitters.length, 1);
  assert.ok(!['anDescribeBtn', 'anVisionBtn'].includes(submitters[0]));
  await page.settle();
  assert.deepEqual(jobs, []);
  assert.equal([...form.querySelectorAll('button')].find((b) => b.type === 'submit').id, 'againCancel');
});

for (const fresh of [true, false]) {
  for (const crash_step of [true, false]) {
    test(`${fresh ? 'the first analysis' : 'Analyze again'} gets the description and vision (crash step: ${crash_step})`, async (t) => {
      const none = fresh ? { highlights: null, analysis: null } : {};
      const { $, dialog, press, jobs } = await open(t, { style: crash_step ? 'action' : 'funny', refine: { ...REFINE, crash_step }, ...none });
      if (fresh) $('#analyzeOptsBtn').click(); else dialog();
      assert.equal($('#describeBox').closest('[hidden]'), null);
      assert.equal($('#anDescribe').disabled, false);
      assert.equal($('#anVision').checked, false, 'off unless Settings turned it on');
      assert.equal($('#anDescribeWhen').textContent, fresh ? '' : 'A changed description takes effect when you analyze again.');
      assert.equal($('#applyBox').hidden, !crash_step);
      $('#anDescribe').value = ' -"mud"\nsnow ';
      $('#anVision').checked = true;
      await press('#againOk');
      assert.equal(jobs.length, 1);
      assert.equal(jobs[0].action, 'analyze');
      assert.equal(jobs[0].context, '-"mud"\nsnow');
      assert.equal(jobs[0].vision, true);
    });
  }
}

test('the vision box starts as Settings says each time, and what it shows is what is sent', async (t) => {
  const { $, dialog, press, jobs } = await open(t, { refine: { ...REFINE, vision: true } });
  dialog();
  assert.equal($('#anVision').checked, true);
  $('#anVision').checked = false;
  await press('#againOk');
  assert.equal(jobs[0].vision, false);
  assert.equal(jobs[0].context, '', 'an empty description clears it');
  dialog();
  assert.equal($('#anVision').checked, true);
});

// The vision box is the rating only; "Recognize footage with vision model" (vision_detect) decides the detect-all box
const RATED_ONLY = /^No moment is rated .* can still ask one to recognize unsure footage/;
for (const [vision, vision_detect, unticked] of [
  [true, true, RATED_ONLY],
  [false, true, RATED_ONLY],
  [null, false, /^No moment is rated by a vision model, and "Recognize footage with vision model" is off .*Show every video.* is off in this run too; your choice for it is kept\. Only crash detection can still ask/],
]) {
  test(`vision ${vision}, vision_detect ${vision_detect} in config.json: the note says what the run does, and the detect-all box follows the detection`, async (t) => {
    const opts = { vision_detect_all: true, skip: [] };
    const { page, $, dialog, press, jobs } = await open(t, { style: 'auto', analyze_options: opts, refine: { ...REFINE, vision, vision_detect } });
    const set = (on) => { $('#anVision').checked = on; $('#anVision').dispatchEvent(new page.window.Event('change')); };
    const all = $('#anVisionDetectAll');
    dialog();
    assert.ok($('#anVision').getAttribute('aria-describedby').split(' ').includes('anVisionRun'));
    set(true);
    assert.match($('#anVisionRun').textContent, /^A vision model rates frames/);
    assert.equal(all.disabled, !vision_detect);
    set(false);
    assert.match($('#anVisionRun').textContent, unticked);
    assert.equal(all.disabled, !vision_detect);
    assert.equal(all.checked, true);
    await press('#againOk');
    assert.equal(jobs[0].vision, false);
    assert.equal(jobs[0].vision_detect_all, true, 'sent while disabled too: the server keeps the choice');
    dialog();
    assert.equal(all.checked, true, 'the next dialog starts with it');
    assert.equal(all.disabled, !vision_detect);
    all.checked = false;
    await press('#againOk');
    assert.equal(jobs[1].vision_detect_all, false);
  });
}

test('a description whose job did not start is shown again, for its project only, until one starts', async (t) => {
  let refuse = true;
  const sent = [];
  const { page, $, dialog, press } = await open(t, { refine: { ...REFINE, context: 'mud' } }, {
    'GET /api/projects': { projects: [{ id: 'p1', name: 'One' }, { id: 'p2', name: 'Two' }] },
    'GET /api/projects/p2': makeProject({ id: 'p2', refine: { ...REFINE, context: 'other' } }),
    'GET /api/projects/p2/assistant': { provider: null, consent: null, turns: [], running: [] },
    'GET /api/projects/p2/assistant/history': { applied: [] },
    'GET /api/projects/p2/events': { events: [] },
    'POST /api/projects/p1/jobs': (req) => { sent.push(req.body); return refuse ? reply(409, { detail: 'another job is already running' }) : { id: 'j1', status: 'running' }; },
  });
  const switchTo = async (n) => {
    $('#projectBtn').click();
    [...page.document.querySelectorAll('#projectMenu [role^=menuitem]')].find((el) => el.textContent.includes(n)).click();
    await page.settle();
  };
  const shown = () => { dialog(); return $('#anDescribe').value; };
  const cancel = () => { $('#analyzeDialog').returnValue = ''; $('#analyzeDialog').removeAttribute('open'); $('#analyzeDialog').dispatchEvent(new page.window.Event('close')); };
  dialog();
  $('#anDescribe').value = 'snow';
  await press('#againOk');
  await switchTo('Two');
  assert.equal(shown(), 'other');
  cancel();
  await switchTo('One');
  assert.equal(shown(), 'snow');
  await press('#againOk');
  assert.equal(shown(), 'snow', 'refused again');
  refuse = false;
  await press('#againOk');
  assert.equal(sent.at(-1).context, 'snow');
  assert.equal(shown(), 'mud', 'started: the server\'s from now on');
  $('#anDescribe').value = 'rain';
  refuse = true;
  await press('#againOk');
  assert.equal(shown(), 'rain');
  cancel();
  assert.equal(shown(), 'mud', 'Cancel drops it');
});

for (const [typed, recorded, want] of [
  ['mud', 'fog', 'fog'], // sent as it was
  ['snow', 'mud', 'snow'],
  ['snow', 'fog', 'fog'], // recorded on the command line since
  ['', 'mud', ''],
  ['', 'fog', 'fog'],
]) {
  test(`"${typed}" over "mud" for a refused start, then "${recorded}" recorded: the dialog shows "${want}"`, async (t) => {
    let context = 'mud';
    const project = () => makeProject({ style: 'action', refine: { ...REFINE, context } });
    const { page, $, dialog, press } = await open(t, {}, {
      'GET /api/projects': { projects: [{ id: 'p1', name: 'One' }, { id: 'p2', name: 'Two' }] },
      'GET /api/projects/p1': project,
      'GET /api/projects/p2': makeProject({ id: 'p2' }),
      'GET /api/projects/p2/assistant': { provider: null, consent: null, turns: [], running: [] },
      'GET /api/projects/p2/assistant/history': { applied: [] },
      'GET /api/projects/p2/events': { events: [] },
      'POST /api/projects/p1/jobs': () => reply(409, { detail: 'busy' }),
    });
    dialog();
    $('#anDescribe').value = typed;
    await press('#againOk');
    context = recorded;
    for (const n of ['Two', 'One']) { // opened again, as a finished job reloads it
      $('#projectBtn').click();
      [...page.document.querySelectorAll('#projectMenu [role^=menuitem]')].find((el) => el.textContent.includes(n)).click();
      await page.settle();
    }
    dialog();
    assert.equal($('#anDescribe').value, want);
  });
}

test('Analyze footage sends a description whose first analysis did not start', async (t) => {
  let refuse = true;
  const sent = [];
  const { $, press, page } = await open(t, { highlights: null, analysis: null }, {
    'POST /api/projects/p1/jobs': (req) => { sent.push(req.body); return refuse ? reply(409, { detail: 'busy' }) : { id: 'j1', status: 'running' }; },
  });
  $('#analyzeOptsBtn').click();
  $('#anDescribe').value = 'snow';
  await press('#againOk');
  refuse = false;
  $('#analyzeBig').click();
  await page.settle();
  assert.deepEqual(sent.at(-1), { action: 'analyze', context: 'snow' });
});

test('the saved description is text in the page, never markup', async (t) => {
  const context = '</textarea><img src=x onerror=alert(1)>';
  const { $, dialog } = await open(t, { refine: { ...REFINE, context } });
  dialog();
  assert.equal($('#anDescribe').value, context);
  assert.equal($('#analyzeDialog img'), null);
});

for (const [command, label] of [['crashes', 'Resume crash detection'], ['events', 'Resume closer look']]) {
  test(`a stopped ${command} run is resumed as "${label}"`, async (t) => {
    const { $ } = await open(t, { highlights: null, analysis: null, run: { command, status: 'interrupted', resumable: true } });
    assert.equal($('#resumeBig').textContent, label);
  });
}

test('before the first analysis both refining buttons are off with "Available after the first analysis"', async (t) => {
  const { $ } = await open(t, { highlights: null, analysis: null, refine: REFINE });
  $('#analyzeOptsBtn').click();
  assert.equal($('#analyzeDialog').open, true);
  const why = 'Available after the first analysis';
  $('#anDescribe').value = 'mud';
  $('#anDescribe').dispatchEvent(new ($('#anDescribe').ownerDocument.defaultView.Event)('input'));
  assert.equal($('#anDescribeBtn').disabled, true);
  assert.equal($('#anDescribeWhy').textContent, why);
  assert.equal($('#anVisionBtn').disabled, true);
  assert.equal($('#anVisionWhy').textContent, why);
});

test('footage whose analysis ran no crash step has no Apply description; Look closer stays', async (t) => {
  const { $, dialog } = await open(t, { style: 'funny', refine: { ...REFINE, crash_step: false } });
  dialog();
  assert.equal($('#applyBox').hidden, true);
  assert.equal($('#anVisionBtn').disabled, false);
});

test('360 projects get a note instead of the description field, and no vision look', async (t) => {
  const { $, dialog } = await open(t, { kind: '360', refine: { crash_step: false, context: null, unavailable: null } });
  dialog();
  assert.equal($('#describeBox').hidden, false);
  assert.equal($('#anDescribe').hidden, true);
  assert.equal($('#applyBox').hidden, true);
  assert.equal($('#visionBox').hidden, true);
  assert.equal($('#describeBox label').hidden, true);
  assert.equal($('#anDescribeWhen').textContent, "Describe the footage doesn't apply to 360 footage.");
  assert.equal($('#anVisionBtn').disabled, true);
});

test('in Cutpoint lite both refining buttons are off with the server\'s message; the analysis still takes the text', async (t) => {
  const unavailable = "torch is not installed: this feature is not available in Cutpoint lite (it needs the 'events' extra).";
  const { $, dialog } = await open(t, { refine: { ...REFINE, context: 'mud', unavailable } });
  dialog();
  assert.equal($('#anDescribe').disabled, false);
  assert.equal($('#anDescribeBtn').disabled, true);
  assert.equal($('#anDescribeWhy').textContent, unavailable);
  assert.equal($('#anVisionBtn').disabled, true);
  assert.equal($('#anVisionWhy').textContent, unavailable);
});

test('a project payload without refine (an older server) does not fail; the server refuses what cannot run', async (t) => {
  const { $, dialog } = await open(t, { refine: undefined });
  dialog();
  assert.equal($('#anVisionBtn').disabled, false, 'the server decides: it refuses what cannot run');
  assert.equal($('#applyBox').hidden, true);
});

test('the jobs are named on the page', async (t) => {
  const jobs = { jobs: [{ id: 'j1', project_id: 'p1', action: 'crashes', status: 'running', logs: [], progress: { total: null, steps: [] }, started: '' }] };
  const { page } = await open(t, {}, { 'GET /api/jobs': jobs });
  assert.match(page.document.querySelector('#jobStatus').textContent, /^Crash detection running for/);
});
