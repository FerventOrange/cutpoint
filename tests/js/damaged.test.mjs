// A damaged project (#1951): its project menu entry reads "Name (damaged)", the file and what to do
// are its description, shown as a line under the open project and to screen readers for the others.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

const OPEN_TEXT = 'Its highlights.json cannot be read. Analyze the videos again, or delete the project.';
const OTHER_TEXT = 'Its ui/meta.json cannot be read. Delete the project, or analyze the videos again in a new project.';

async function open(t) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const project = makeProject({ highlights: null, analysis: null });
  const page = await boot({
    project,
    routes: {
      'GET /api/projects': {
        projects: [
          { id: project.id, name: project.name, damaged: { files: ['highlights.json'], text: OPEN_TEXT } },
          { id: 'p2', name: 'Old Trip', damaged: { files: ['ui/meta.json'], text: OTHER_TEXT } },
          { id: 'p3', name: 'Fine' },
        ],
      },
    },
  });
  t.after(() => page.close());
  const $ = (sel) => page.document.querySelector(sel);
  $('#projectBtn').click();
  await page.settle();
  return { page, $ };
}

test('a damaged project is marked in text and its description names the file and the choices', async (t) => {
  const { page, $ } = await open(t);
  const described = (id) => page.document.getElementById($(`#projectMenu [data-id=${id}]`).getAttribute('aria-describedby'));
  assert.equal($('#projectMenu [data-id=p1]').textContent, 'Project One (damaged)', 'a text label, not colour alone');
  assert.equal($('#projectMenu [data-id=p2]').textContent, 'Old Trip (damaged)');
  assert.equal($('#projectMenu [data-id=p3]').textContent, 'Fine');
  assert.equal($('#projectMenu [data-id=p3]').getAttribute('aria-describedby'), null);
  const line = described('p1');
  assert.equal(line.textContent, OPEN_TEXT);
  assert.ok(line.classList.contains('proj-damaged'), 'a visible line under the open project');
  assert.equal(line.previousElementSibling, $('#projectMenu [data-id=p1]'), 'right under its entry');
  assert.equal(described('p2').textContent, OTHER_TEXT);
  assert.ok(described('p2').classList.contains('vh'), 'another project: for screen readers only');
  assert.ok(!line.classList.contains('proj-item'), 'the arrow keys skip the line');
});
