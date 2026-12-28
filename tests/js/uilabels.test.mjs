// Settings > Labels (#1077): the box shows config.json's ui_labels (off by default), says that
// nothing leaves the computer, and a change is saved with PUT /api/settings; an unchanged one sends nothing.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

const settings = (over = {}) => ({ projects_dir: '/projects', projects_dir_locked: false, config_file: '/c.json', compress_peaks_set: false, visual_index: false, ui_labels: false, ...over });

async function open(t, over = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const page = await boot({
    project: makeProject(),
    routes: { 'GET /api/settings': settings(over), 'PUT /api/settings': (req) => settings({ ...over, ...req.body }) },
  });
  t.after(() => page.close());
  const d = page.document;
  d.querySelector('#settingsBtn').click();
  await page.settle();
  return { page, d, box: d.querySelector('#setUiLabels'), puts: () => page.requests.filter((r) => r.method === 'PUT') };
}

test('off by default, labelled, with the plain sentence as its description', async (t) => {
  const m = await open(t);
  assert.equal(m.box.checked, false);
  assert.equal(m.box.type, 'checkbox');
  assert.equal(m.box.tabIndex, 0, 'reachable with Tab like its neighbours');
  assert.match(m.box.closest('label').textContent, /Save my keep and skip choices as labels/);
  const hint = m.d.getElementById(m.box.getAttribute('aria-describedby')).textContent;
  assert.match(hint, /Save my keep and skip choices on this computer as labels for Cutpoint's own ranking tests\. Nothing is uploaded or sent to a model\./);
});

test('the box shows the saved ui_labels', async (t) => {
  const m = await open(t, { ui_labels: true });
  assert.equal(m.box.checked, true);
});

test('Save sends ui_labels only when it changed', async (t) => {
  const m = await open(t);
  m.d.querySelector('#settingsSave').click();
  await m.page.settle();
  assert.equal(m.puts().length, 0, 'unchanged: nothing sent');

  m.d.querySelector('#settingsBtn').click();
  await m.page.settle();
  m.box.checked = true;
  m.d.querySelector('#settingsSave').click();
  await m.page.settle();
  assert.deepEqual(m.puts().map((r) => r.body), [{ ui_labels: true }]);
});
