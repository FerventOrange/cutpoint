// The moments list shows what analysis saw (#634): the label the server picked for a generic
// one (display_label) and a badge on visual-pool moments (#635).
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject } from './harness.mjs';

function project() {
  const p = makeProject();
  const [a, b, c] = p.highlights.candidates;
  p.highlights.candidates = [
    { ...a, label: 'action-moment', display_label: 'smooth skiing run' },
    { ...b, id: 'v001', cli_id: 'v001', label: 'view', pool: 'visual', kind: 'view' },
    { ...c, pool: 'visual' }, // no kind: the badge says "visual" alone
  ];
  return p;
}

async function open(t, p = project()) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const page = await boot({ project: p });
  t.after(() => page.close());
  return page;
}

test('a card shows display_label for its title and Add button, and the filter finds both labels', async (t) => {
  const page = await open(t);
  const d = page.document;
  const card = d.querySelector('#candList li.cand[data-id="h001"]');
  assert.equal(card.querySelector('.cand-title').textContent, 'smooth skiing run');
  assert.equal(card.querySelector('[data-act=toggle]').getAttribute('aria-label'), 'Add smooth skiing run to sequence');
  const filter = d.querySelector('#filter');
  for (const [text, want] of [['smooth skiing', ['h001']], ['action-moment', ['h001']]]) {
    filter.value = text;
    filter.dispatchEvent(new page.window.Event('input', { bubbles: true }));
    await page.settle();
    assert.deepEqual([...d.querySelectorAll('#candList li.cand')].map((li) => li.dataset.id), want, text);
  }
  page.assertNoUnhandled();
});

test('a visual-pool moment gets a "visual · kind" badge with screen-reader text; others none', async (t) => {
  const page = await open(t);
  const d = page.document;
  const badge = (id) => d.querySelector(`#candList li.cand[data-id="${id}"] .tag.pool`);
  assert.equal(badge('h001'), null);
  const view = badge('v001');
  assert.equal(view.textContent, 'visual · , view'); // the dot is hidden, ", " is read instead
  assert.equal(view.querySelector('[aria-hidden=true]').textContent, ' · ');
  assert.equal(view.querySelector('.vh').textContent, ', ');
  assert.equal(badge('h003').textContent, 'visual');
  page.assertNoUnhandled();
});

test('the preview title uses display_label; a renamed sequence row keeps its own name', async (t) => {
  const p = project();
  p.review = { segments: [{ id: 'h003', source: '/videos/a.mp4', start: 300, end: 308, label: 'my pick' }] };
  const page = await open(t, p);
  const d = page.document;
  const focus = async (id) => {
    d.querySelector(`#candList li.cand[data-id="${id}"] .cand-main`).click();
    await page.settle();
    return d.querySelector('#stageTitle').textContent;
  };
  assert.equal(await focus('h001'), 'smooth skiing run');
  assert.equal(await focus('h003'), 'Clip 1 · my pick');
  page.assertNoUnhandled();
});

// The ads rule's marks (#1862): an old row (no ad_* fields), a shortened one, one mostly in an ad
// (the file lists it last; its start is the earliest, so Position order moves it first).
function adProject() {
  const p = makeProject();
  const [a, b, c] = p.highlights.candidates;
  p.highlights.candidates = [
    a,
    { ...b, end: 131, ad_status: 'trimmed', ad_share: 0.26, ad_trimmed_from: { start: 89, end: 131 } },
    { ...c, start: 5, end: 13, ad_status: 'dropped', ad_share: 0.8 },
  ];
  return p;
}

test('an ad moment says "Ad" without a rank, a shortened one "Ad cut" and from what; old rows say nothing', async (t) => {
  const page = await open(t, adProject());
  const d = page.document;
  const card = (id) => d.querySelector(`#candList li.cand[data-id="${id}"]`);
  const rank = (id) => card(id).querySelector('.rank')?.textContent ?? null;
  assert.deepEqual([rank('h001'), rank('h002'), rank('h003')], ['#1', '#2', null]);
  assert.equal(card('h001').querySelector('.tag.ad'), null, 'an old row has no ad element');
  const cut = card('h002').querySelector('.tag.ad');
  assert.equal(cut.title, 'Shortened from 0:42 to 0:31: an ad was cut');
  assert.equal(cut.textContent, 'Ad cut, shortened from 0:42 to 0:31: an ad was cut');
  assert.equal(cut.querySelector('.vh').textContent, ', shortened from 0:42 to 0:31: an ad was cut');
  const ad = card('h003').querySelector('.tag.ad');
  assert.equal(ad.firstChild.textContent, 'Ad');
  assert.equal(ad.title, 'Mostly an ad: not picked automatically');
  assert.equal(ad.querySelector('.vh').textContent, ', mostly an ad: not picked automatically');
  page.assertNoUnhandled();
});

test('Position order keeps the ad badge and no rank; an ad moment is added to the sequence as any', async (t) => {
  const page = await open(t, adProject());
  const d = page.document;
  const cards = () => [...d.querySelectorAll('#candList li.cand')];
  assert.deepEqual(cards().map((li) => li.dataset.id), ['h001', 'h002', 'h003'], 'listed last, as the file');
  const order = d.querySelector('input[name=momentOrder][value=position]');
  order.checked = true;
  order.dispatchEvent(new page.window.Event('change', { bubbles: true }));
  await page.settle();
  assert.deepEqual(cards().map((li) => li.dataset.id), ['h003', 'h001', 'h002']);
  assert.deepEqual(cards().map((li) => li.querySelector('.rank')?.textContent ?? null), [null, '#1', '#2']);
  assert.equal(cards()[0].querySelector('.tag.ad').title, 'Mostly an ad: not picked automatically');
  cards()[0].querySelector('[data-act=toggle]').click();
  await page.settle();
  const added = d.querySelector('#candList li.cand[data-id="h003"]');
  assert.ok(added.classList.contains('picked'));
  assert.equal(added.querySelector('[data-act=toggle]').getAttribute('aria-label'), 'Remove Intro joke from sequence');
  page.assertNoUnhandled();
});

test('the filter finds a vision label; Add on the preview announces the display_label', async (t) => {
  const p = project();
  p.highlights.candidates[2] = { ...p.highlights.candidates[2], vision_label: 'static group shot' };
  const page = await open(t, p);
  const d = page.document;
  const filter = d.querySelector('#filter');
  filter.value = 'group shot';
  filter.dispatchEvent(new page.window.Event('input', { bubbles: true }));
  await page.settle();
  assert.deepEqual([...d.querySelectorAll('#candList li.cand')].map((li) => li.dataset.id), ['h003']);
  filter.value = '';
  filter.dispatchEvent(new page.window.Event('input', { bubbles: true }));
  await page.settle();
  d.querySelector('#candList li.cand[data-id="h001"] .cand-main').click();
  await page.settle();
  d.querySelector('#toggleBtn').click();
  await page.settle();
  assert.equal(d.querySelector('#seqLive').textContent, 'smooth skiing run added to the sequence');
  page.assertNoUnhandled();
});
