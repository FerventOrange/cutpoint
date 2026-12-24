// A partly deleted project (#2067): its entry in the project menu (marked, what is left, Delete as
// its one item, nothing opens) and what the page says after a delete that leaves one.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject, reply } from './harness.mjs';

const KEPT = Array.from({ length: 12 }, (_, i) => `final${i}.mp4 (used as a source by project Other)`);
const PARTLY = { id: 'p2', name: 'Old Trip', kind: 'video', partly_deleted: { at: '2026-12-23T10:00:00+00:00', kept: KEPT, kept_total: 30 } };
const PLAN = { name: 'Project One', size: 1024, files: 3, deleted: [], deleted_count: 0, deleted_clips: 0, kept: ['final.mp4 (used as a source by project Other)'], kept_count: 1, partly_deleted: true };

async function open(t, { project = makeProject(), routes = {}, listed = null } = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const page = await boot({
    project,
    routes: {
      'GET /api/settings': { projects_dir: '/projects', projects_dir_locked: false, config_file: '/c.json', compress_peaks_set: false },
      'GET /api/projects': () => ({ projects: listed ? listed() : [...(project ? [{ id: project.id, name: project.name }] : []), PARTLY] }),
      'GET /api/projects/p1/delete-plan': PLAN,
      'GET /api/projects/p2/delete-plan': { ...PLAN, name: 'Old Trip' },
      ...routes,
    },
  });
  t.after(() => page.close());
  const $ = (sel) => page.document.querySelector(sel);
  const answer = async (value) => {
    const dlg = $('#confirmDialog');
    dlg.returnValue = value;
    dlg.removeAttribute('open');
    dlg.dispatchEvent(new page.window.Event('close'));
    await page.settle();
  };
  const menu = async () => {
    $('#projectBtn').click();
    await page.settle();
    return $('[data-partly="p2"]');
  };
  return { page, $, answer, menu };
}

test('the entry is marked, lists what is left cut as the dialog cuts it, and has Delete as its one item', async (t) => {
  const { page, menu } = await open(t);
  const card = await menu();
  assert.ok(card, 'the partly deleted project is listed');
  const text = [...card.querySelectorAll('.proj-card-head span')].map((s) => s.textContent);
  assert.deepEqual(text, ['Old Trip', 'Partly deleted', '30 files left'], 'a text label, not colour alone');
  const lines = [...card.querySelectorAll('.proj-card-kept div')].map((d) => d.textContent);
  assert.deepEqual(lines, [...KEPT.slice(0, 8), 'and 22 more']);
  const items = [...card.querySelectorAll('[role=menuitem], [role=menuitemradio], button')];
  assert.equal(items.length, 1, 'one action');
  assert.equal(items[0].textContent, 'Delete…');
  assert.equal(items[0].getAttribute('aria-label'), 'Delete Old Trip, partly deleted');
  const described = items[0].getAttribute('aria-describedby').split(' ').map((id) => page.document.getElementById(id).textContent);
  assert.match(described.join(' '), /Partly deleted.*30 files left.*and 22 more/);
  assert.ok(items[0].classList.contains('proj-item'), 'reached by the arrow keys as the other items');
  for (const word of ['Open', 'Analyze', 'Export']) assert.ok(!card.textContent.includes(word), `no ${word}`);
});

test('a click on the entry opens nothing; the page never opens a partly deleted project by itself', async (t) => {
  const { page, $, menu } = await open(t, { project: null, listed: () => [PARTLY] });
  const opens = () => page.requests.filter((r) => r.method === 'GET' && r.path === '/api/projects/p2').length;
  assert.equal(opens(), 0, 'not opened at start, though it is the only project');
  const card = await menu();
  card.querySelector('.proj-card-head').click();
  await page.settle();
  assert.equal(opens(), 0);
  assert.equal($('#projectName').textContent, 'Choose project');
});

test('Delete on the entry reads a fresh plan, keeps the open project open and says what stayed', async (t) => {
  let gone = false;
  const { page, $, answer, menu } = await open(t, {
    routes: { 'DELETE /api/projects/p2': () => { gone = true; return { deleted: 'p2', kept: 0, kept_names: [], partly_deleted: false }; } },
    listed: () => [{ id: 'p1', name: 'Project One' }, ...(gone ? [] : [PARTLY])],
  });
  const card = await menu();
  card.querySelector('button').click();
  await page.settle();
  assert.equal(page.requests.filter((r) => r.path === '/api/projects/p2/delete-plan').length, 1);
  assert.equal($('#confirmTitle').textContent, 'Delete project Old Trip (1 KB)?');
  await answer('ok');
  assert.equal($('#banner').textContent, 'Deleted project Old Trip.');
  assert.equal($('#projectName').textContent, 'Project One', 'the open project stays open');
  assert.equal((await menu()), null, 'it left the list');
});

const ROWS = [
  ['partly deleted', { deleted: 'p1', kept: 2, kept_names: [], partly_deleted: true },
    'Deleted most of Project One. 2 files stayed and the project is still listed: delete it again once nothing holds them.'],
  ['partly deleted, one file', { deleted: 'p1', kept: 1, kept_names: [], partly_deleted: true },
    'Deleted most of Project One. 1 file stayed and the project is still listed: delete it again once nothing holds it.'],
  ['the marker failed, short reason', { deleted: 'p1', kept: 2, kept_names: [], partly_deleted: false, marker: 'failed', marker_reason: 'Cannot replace C:\\p\\ui\\meta.json (Access is denied): long, re-run.', marker_reason_short: 'ui/meta.json is in use or read-only' },
    'Could not finish deleting Project One: 2 files stayed and Cutpoint could not mark the project (ui/meta.json is in use or read-only). It is still listed: delete it again to remove the rest.'],
  ['the marker failed', { deleted: 'p1', kept: 1, kept_names: [], partly_deleted: false, marker: 'failed', marker_reason: 'a folder named .ui.cutpoint-tmp is in the way' },
    'Could not finish deleting Project One: 1 file stayed and Cutpoint could not mark the project (a folder named .ui.cutpoint-tmp is in the way). It is still listed: delete it again to remove the rest.'],
  ['a file in use', reply(409, { detail: 'A file is in use (a.jpg); close it and try again.', kept: 3, partly_deleted: true }),
    'A file is in use (a.jpg); close it and try again. Most of Project One was deleted; it stays in the project list as partly deleted.'],
];

for (const [name, out, said] of ROWS) {
  test(`after a delete from Settings, ${name}: the page says so and closes the project`, async (t) => {
    const { page, $, answer } = await open(t, { routes: { 'DELETE /api/projects/p1': out } });
    $('#settingsBtn').click();
    await page.settle();
    $('#setDelete').click();
    await page.settle();
    await answer('ok');
    assert.equal($('#banner').textContent, said);
    assert.ok(!$('#settingsDialog').hasAttribute('open'), 'Settings is closed');
    assert.equal($('#settingsError').textContent, '');
    assert.notEqual($('#projectName').textContent, 'Project One', 'the project is closed');
  });
}

test('the open project, partly deleted elsewhere: the guard\'s 409 closes it, says so in the banner and lists it with only Delete', async (t) => {
  let partly = false;
  const guard = { detail: 'This project is partly deleted: only Delete is available', code: 'partly_deleted' };
  const project = makeProject();
  const { page, $, menu } = await open(t, {
    project,
    routes: { 'GET /api/projects/p1': () => (partly ? reply(409, guard) : project) },
    listed: () => [partly ? { ...PARTLY, id: 'p1', name: 'Project One' } : { id: 'p1', name: 'Project One' }],
  });
  assert.equal($('#projectName').textContent, 'Project One');
  partly = true;
  await page.mod.refreshProject();
  await page.settle();
  assert.equal($('#banner').textContent, guard.detail);
  assert.equal($('#projectName').textContent, 'Choose project', 'the workspace is closed');
  assert.ok(await menu() === null && $('[data-partly="p1"]'), 'listed again as partly deleted');
});

test('a refusal for another project (p1-2, a stale entry) keeps the open p1 open and reads the list again', async (t) => {
  let partly = false;
  const guard = { detail: 'This project is partly deleted: only Delete is available', code: 'partly_deleted' };
  const { page, $ } = await open(t, {
    routes: { 'GET /api/projects/p1-2': () => { partly = true; return reply(409, guard); } },
    listed: () => [{ id: 'p1', name: 'Project One' }, partly ? { ...PARTLY, id: 'p1-2', name: 'Trip 2' } : { id: 'p1-2', name: 'Trip 2' }],
  });
  const lists = () => page.requests.filter((r) => r.method === 'GET' && r.path === '/api/projects').length;
  const before = lists();
  $('#projectBtn').click();
  await page.settle();
  $('[data-id="p1-2"]').click();
  await page.settle();
  assert.equal($('#banner').textContent, guard.detail);
  assert.equal($('#projectName').textContent, 'Project One', 'the open project stays open');
  assert.ok(lists() > before, 'the list is read again');
  $('#projectBtn').click();
  await page.settle();
  assert.ok($('[data-partly="p1-2"]'), 'the stale entry is now the partly deleted one');
});

test('a change of the projects folder never opens a partly deleted project', async (t) => {
  const { page, $ } = await open(t, { project: null, listed: () => [PARTLY] });
  $('#settingsBtn').click();
  await page.settle();
  $('#setProjects').value = '/other';
  page.routes['PUT /api/settings'] = { projects_dir: '/other', projects_dir_locked: false, config_file: '/c.json', compress_peaks_set: false };
  $('#settingsSave').click();
  await page.settle();
  assert.ok(page.requests.some((r) => r.method === 'PUT' && r.path === '/api/settings'), 'the folder was saved');
  assert.equal(page.requests.filter((r) => r.path === '/api/projects/p2').length, 0);
});

test('a refusal from the entry shows in the banner', async (t) => {
  const { page, $, answer, menu } = await open(t, {
    routes: { 'DELETE /api/projects/p2': reply(409, { detail: 'A job is running on this project; wait for it to finish or cancel it' }) },
  });
  const card = await menu();
  card.querySelector('button').click();
  await page.settle();
  await answer('ok');
  assert.match($('#banner').textContent, /A job is running/);
  assert.equal($('#projectName').textContent, 'Project One');
});
