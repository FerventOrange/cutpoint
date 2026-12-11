// The stage player with window proxies (#323): which file loads, where playback resumes after a
// wait, one retry then a failed state, and moving on at a window's end.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { boot, makeProject, reply } from './harness.mjs';

const prepareRoute = 'POST /api/projects/p1/sources/s1/prepare';

/** A project whose only source still builds its proxy; ``src`` overrides the source's listing. */
function proxyProject(src = {}) {
  const p = makeProject();
  p.sources[0] = { ...p.sources[0], status: 'needs-proxy', windows: [], pending: [], failed: [], ...src };
  return p;
}
const win = (lo, hi) => ({ lo, hi, url: `/api/projects/p1/sources/s1/window/${lo}-${hi}.mp4?t=x` });

/**
 * Boot with mock timers (setTimeout only, which also drives requestAnimationFrame). ``listing`` is
 * the source the project route returns now; assign ``player.listing = {...}`` to change it.
 * ``prepares`` records the window requests (``{lo, hi}``).
 */
async function player(t, src = {}, extra = {}) {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const state = { src };
  const project = () => ({ ...proxyProject(state.src), ...extra.project });
  const prepares = [];
  const page = await boot({
    ...extra.boot,
    project: project(),
    routes: {
      'GET /api/projects/p1': () => project(),
      [prepareRoute]: (req) => {
        if (!req.body) return {};
        prepares.push(req.body);
        // like the server: the whole proxy is queued too, and the requested window is listed as
        // encoding (unless the test says it vanished)
        state.src = { ...state.src, status: state.src.status === 'ready' ? 'ready' : 'preparing' };
        if (!state.vanish) state.src.pending = [{ ...req.body, state: 'encoding' }];
        return extra.prepare ? extra.prepare(req) : {};
      },
    },
  });
  t.after(() => page.close());
  const d = page.document;
  const v = d.querySelector('#video');
  const api = {
    page, d, v, prepares, state,
    msg: () => d.querySelector('#screenMsg').textContent,
    playLabel: () => d.querySelector('#playBtn').getAttribute('aria-label'),
    retryShown: () => !d.querySelector('#retryBtn').hidden,
    /** Advance mock time, letting promise chains finish before and after. */
    async wait(ms = 0) { await page.settle(); t.mock.timers.tick(ms); await page.settle(); },
    /** The server lists ``src`` now; the page's poll (every 2 s) picks it up. */
    async list(src) { state.src = src; await api.wait(2000); },
    /** Load the window file the stage was given: metadata arrives. */
    loadWindow(duration = 600) { v.__media.loaded(duration); },
    async scrub(to) {
      const seek = d.querySelector('#seek');
      // the rail shows a window around the moment; a drag outside it needs a pan, which jsdom
      // cannot lay out, so widen the slider to the whole source instead
      Object.assign(seek, { min: '0', max: '600', step: 'any' });
      seek.value = String(to);
      seek.dispatchEvent(new page.window.Event('change'));
      await api.wait();
    },
    async play() { d.querySelector('#playBtn').click(); await api.wait(); },
    /** Playback reaches source time ``t`` (video time is ``t`` minus the file's offset), a frame passes. */
    async playTo(t) {
      v.__media.tick(t - Number(v.dataset.offset || 0));
      await api.wait(16);
    },
  };
  await api.wait();
  return api;
}

test('a moment with no ready file asks for a window around it, then plays the window at the moment start', async (t) => {
  const p = await player(t);
  assert.deepEqual(p.prepares, [{ lo: 10, hi: 18 }]);
  assert.equal(p.v.dataset.url, undefined, 'nothing to play yet');
  assert.match(p.msg(), /Preparing this moment/);

  await p.list({ status: 'preparing', windows: [win(4, 40)] });
  assert.equal(p.v.dataset.url, win(4, 40).url);
  assert.equal(p.v.dataset.offset, '4');
  assert.equal(p.v.dataset.hi, '40');
  p.loadWindow(36);
  await p.wait();
  assert.equal(p.v.__media.currentTime, 6, 'source 10 s is 6 s into a file that starts at 4 s');
  assert.equal(p.msg(), '');
});

test('the whole proxy replaces the window at the next pause, keeping the position', async (t) => {
  const p = await player(t, { windows: [win(4, 40)] });
  p.loadWindow(36);
  await p.wait();
  await p.list({ status: 'ready' });
  const src = '/api/projects/p1/sources/s1?t=x';
  // a window of a ready source is not replaced while it plays; at the pause the whole file loads
  p.v.__media.paused = true;
  p.v.__media.fire('pause');
  await p.wait();
  assert.equal(p.v.dataset.url, src);
  assert.equal(p.v.dataset.hi, undefined);
  assert.equal(p.v.dataset.offset, '0');
});

test('scrubbing: inside the loaded window seeks it, into another ready window loads that one, outside any asks for a window', async (t) => {
  const p = await player(t, { windows: [win(0, 60), win(100, 160)] });
  p.loadWindow(60);
  await p.wait();
  const first = p.v.dataset.url;

  await p.scrub(30);
  assert.equal(p.v.dataset.url, first);
  assert.equal(p.v.__media.currentTime, 30);

  await p.scrub(120);
  assert.equal(p.v.dataset.url, win(100, 160).url);
  assert.equal(p.v.dataset.offset, '100');
  p.loadWindow(60);
  await p.wait();
  assert.equal(p.v.__media.currentTime, 20);

  p.prepares.length = 0;
  await p.scrub(300);
  assert.deepEqual(p.prepares, [], 'a scrub is debounced');
  await p.wait(300);
  assert.deepEqual(p.prepares, [{ lo: 300, hi: 300 }]);
  assert.match(p.msg(), /Preparing this part/);
  assert.ok(p.v.__media.paused);
});

test('at the end of a window proxy playback waits, asks for the next window, and plays on once it loads', async (t) => {
  const p = await player(t, { windows: [win(0, 60)] });
  p.loadWindow(60);
  await p.wait();
  await p.play();
  assert.equal(p.playLabel(), 'Pause');
  p.prepares.length = 0;

  await p.playTo(59.99);
  assert.ok(p.v.__media.paused, 'stops at the window end');
  assert.equal(p.playLabel(), 'Pause', 'still "playing": a click pauses the wait');
  assert.deepEqual(p.prepares, [{ lo: 59.99, hi: 59.99 }]);

  await p.list({ status: 'preparing', windows: [win(0, 60), win(55, 120)] });
  assert.equal(p.v.dataset.url, win(55, 120).url);
  p.v.__media.calls.length = 0;
  p.loadWindow(65);
  await p.wait();
  assert.equal(p.v.__media.currentTime, 59.99 - 55, 'resumes where it stopped');
  assert.deepEqual(p.v.__media.calls.filter((c) => c === 'play'), ['play']);
  assert.ok(!p.v.__media.paused);
});

test('pausing during that wait cancels the resume: the next window loads but does not play', async (t) => {
  const p = await player(t, { windows: [win(0, 60)] });
  p.loadWindow(60);
  await p.wait();
  await p.play();
  await p.playTo(59.99);
  await p.play(); // click: Pause
  assert.equal(p.playLabel(), 'Play');

  await p.list({ status: 'preparing', windows: [win(0, 60), win(55, 120)] });
  p.v.__media.calls.length = 0;
  p.loadWindow(65);
  await p.wait();
  assert.equal(p.v.dataset.url, win(55, 120).url);
  assert.ok(!p.v.__media.calls.includes('play'));
  assert.ok(p.v.__media.paused);
});

test('entering Cut mode during that wait cancels the resume: the next window does not start the hidden player', async (t) => {
  const segment = (id, start) => ({ id, source: '/videos/a.mp4', start, end: start + 8, label: id });
  const p = await player(t, { windows: [win(0, 60)] }, { project: { review: { segments: [segment('h001', 10), segment('h002', 100)] } } });
  p.loadWindow(60);
  await p.wait();
  await p.play();
  await p.playTo(59.99);
  assert.equal(p.playLabel(), 'Pause', 'waiting to play on');
  p.d.querySelector('#stageMode [data-mode=cut]').click();
  await p.wait();
  assert.equal(p.playLabel(), 'Play');

  await p.list({ status: 'preparing', windows: [win(0, 60), win(55, 120)] });
  p.v.__media.calls.length = 0;
  p.loadWindow(65);
  await p.wait();
  assert.ok(!p.v.__media.calls.includes('play'));
  assert.ok(p.v.__media.paused);
});

test('a ready next window takes over at the end without waiting', async (t) => {
  const p = await player(t, { windows: [win(0, 60), win(55, 120)] });
  p.loadWindow(60);
  await p.wait();
  await p.play();
  p.prepares.length = 0;
  await p.playTo(59.99);
  assert.equal(p.v.dataset.url, win(55, 120).url);
  assert.deepEqual(p.prepares, []);
  assert.ok(p.v.__media.calls.includes('play'));
});

test('the next window is asked for once, within 20 s of the end of a playing window', async (t) => {
  const p = await player(t, { windows: [win(0, 100)] });
  p.loadWindow(100);
  await p.wait();
  await p.play();
  p.prepares.length = 0;
  await p.playTo(70); // 30 s left
  assert.deepEqual(p.prepares, []);
  await p.playTo(85); // 15 s left
  assert.deepEqual(p.prepares, [{ lo: 100, hi: 100 }]);
  await p.playTo(90);
  assert.equal(p.prepares.length, 1);
});

test('a window the server never lists is asked for once more, then fails with Retry; Retry asks again', async (t) => {
  const p = await player(t, { windows: [win(0, 60)] });
  p.loadWindow(60);
  await p.wait();
  p.state.vanish = true; // the server accepts the request but never lists a window for it
  const asks = () => p.prepares.filter((r) => r.lo === 300).length;
  await p.scrub(300);
  await p.wait(300);
  // the ack's refresh lists no window for [300, 300]: asked once more
  assert.equal(asks(), 2);
  for (let i = 0; i < 3; i++) await p.wait(2000);
  assert.equal(asks(), 2, 'once per wait, so a failing encode is not retried forever');
  assert.equal(p.retryShown(), false);

  // the server reports the failure
  await p.list({ windows: [win(0, 60)], failed: [{ lo: 300, hi: 300, reason: 'encoder died' }] });
  assert.equal(p.retryShown(), true);
  assert.match(p.msg(), /could not be prepared.*encoder died/);

  // the server now accepts the encode again (a new request replaces the failure)
  p.state.vanish = false;
  p.state.src = { windows: [win(0, 60)] };
  p.prepares.length = 0;
  p.d.querySelector('#retryBtn').click();
  await p.wait();
  assert.deepEqual(p.prepares.slice(0, 1), [{ lo: 300, hi: 300 }]);
  assert.equal(p.retryShown(), false);
  assert.match(p.msg(), /Preparing this part/);
});

test('a listing fetched before the re-ask was taken still shows the old failure: it is not reported as the re-ask failing', async (t) => {
  let release;
  const gate = new Promise((r) => { release = r; });
  let asked = 0;
  const p = await player(t, { windows: [win(0, 60)] }, { prepare: () => (++asked === 2 ? gate.then(() => ({})) : {}) });
  p.state.vanish = true;
  p.state.src = { windows: [win(0, 60)], failed: [{ lo: 300, hi: 300, reason: 'old failure' }] };
  p.loadWindow(60);
  await p.wait();
  await p.scrub(300);
  await p.wait(300);
  assert.equal(asked, 2, 'asked, then asked once more; the server has not taken the second yet');

  await p.wait(2000); // a poll lists the old failure
  assert.equal(p.retryShown(), false);

  release();
  await p.wait();
  assert.equal(p.retryShown(), true);
  assert.match(p.msg(), /old failure/);
});

test('the stage and the Export tab\'s final video never sound together; leaving the Export tab pauses its video', async (t) => {
  const p = await player(t, { windows: [win(0, 60)] });
  p.loadWindow(60);
  await p.wait();
  const fin = p.d.querySelector('#finalVideo');
  const ev = (el, type) => el.dispatchEvent(new p.page.window.Event(type));

  await p.play();
  assert.ok(!p.v.__media.paused);
  fin.__media.paused = false; // the user starts the final video
  ev(fin, 'play');
  assert.ok(p.v.__media.paused, 'the stage pauses when the final video plays');

  await p.play(); // the stage again
  assert.ok(fin.__media.calls.includes('pause'), 'the final video pauses when the stage plays');

  fin.__media.paused = false;
  fin.__media.calls.length = 0;
  p.d.querySelector('#tabSequence').click(); // leave the Export panel for a tab
  p.d.querySelector('#exportBtn').click();
  p.d.querySelector('#tabSequence').click();
  await p.wait();
  assert.ok(fin.__media.calls.includes('pause'));
});

// "Play sequence" keeps the stage's window proxy for the next clip of its source only when that
// window plays all of the clip (fileFor, holdsClip): a window holding the clip's start alone would
// cut it short at its end.

/** h001 (10-18) then h002 (50-58) of a.mp4 in the sequence. */
function seqOf() {
  const cands = makeProject().highlights.candidates.map((c) => (c.id === 'h002' ? { ...c, start: 50, end: 58 } : c));
  return {
    highlights: { style: 'funny', candidates: cands },
    review: { segments: cands.slice(0, 2).map(({ id, source, start, end, label }) => ({ id, source, start, end, label })) },
  };
}

/** Windows 0-55 and 45-120 of a.mp4 ready, the whole proxy building; Play sequence, h001 plays from 0-55. */
async function seqPlayer(t) {
  const p = await player(t, { windows: [win(0, 55), win(45, 120)] }, { project: seqOf() });
  p.d.querySelector('#seqPlayBtn').click();
  await p.wait();
  if (!(p.v.__media.readyState > 0)) p.loadWindow(55);
  await p.wait();
  const two = p.d.querySelector('#video2');
  return {
    ...p, two,
    active: () => p.d.querySelector('.screen video.active'),
    row: () => p.d.querySelector('#seqList li.playing')?.dataset.id,
  };
}

test('Play sequence: a clip only partly in the playing window plays from a window covering all of it, by a swap', async (t) => {
  const s = await seqPlayer(t);
  assert.equal(s.row(), 'h001');
  assert.equal(s.v.dataset.url, win(0, 55).url);
  assert.equal(s.v.__media.currentTime, 10);
  assert.equal(s.v.paused, false);
  assert.equal(s.two.dataset.url, win(45, 120).url, '0-55 holds only the start of 50-58: the spare cues 45-120');
  s.two.__media.loaded(75);
  assert.equal(s.two.__media.currentTime, 5, 'at the clip start (source 50, window time 5)');

  await s.playTo(18); // the end of h001
  assert.equal(s.row(), 'h002');
  assert.equal(s.active(), s.two, 'a hard cut to the spare player');
  assert.equal(s.two.dataset.offset, '45');
  assert.equal(s.two.paused, false);
  // #video stays on 0-55 at 18, paused: the stage is #video2 now (read the active player, not #video)
  assert.equal(s.v.paused, true, 'the old player, still on 0-55, stops');

  s.two.__media.tick(55 - 45); // past the end of 0-55: the clip plays on
  await s.wait(16);
  assert.equal(s.row(), 'h002');
  s.two.__media.tick(58 - 45);
  await s.wait(16);
  assert.equal(s.d.querySelector('#seqPlayBtn').textContent, 'Play sequence', 'the whole clip played, then the sequence ended');
});

test('Play sequence: the swap to the spare player sets the player box to that clip\'s aspect', async (t) => {
  const s = await seqPlayer(t);
  const size = (el, w, h) => {
    Object.defineProperty(el, 'videoWidth', { configurable: true, value: w });
    Object.defineProperty(el, 'videoHeight', { configurable: true, value: h });
  };
  const screen = s.d.querySelector('.screen');
  size(s.v, 1080, 1920); // h001 is portrait
  s.v.__media.fire('loadedmetadata');
  assert.equal(screen.style.getPropertyValue('--player-aspect'), '0.5625');
  assert.ok(screen.hasAttribute('data-portrait'));
  size(s.two, 1920, 1080); // h002, in the spare, is landscape; no loadedmetadata follows the swap
  s.two.__media.loaded(75);
  assert.equal(screen.style.getPropertyValue('--player-aspect'), '0.5625', 'the spare\'s metadata changes nothing');
  await s.playTo(18);
  assert.equal(s.active(), s.two);
  assert.equal(screen.style.getPropertyValue('--player-aspect'), '');
  assert.ok(!screen.hasAttribute('data-portrait'));
});

test('Play sequence: with the spare player unusable the stage loads the covering window, not a seek in the playing one', async (t) => {
  const s = await seqPlayer(t);
  s.two.__media.loaded(75);
  Object.defineProperty(s.two, 'error', { configurable: true, value: { code: 4 } }); // its file failed

  await s.playTo(18);
  assert.equal(s.row(), 'h002');
  assert.equal(s.active(), s.v, 'no swap to the failed spare');
  assert.equal(s.v.dataset.url, win(45, 120).url, 'the stage switches to the window holding all of 50-58');
  s.v.__media.loaded(75);
  await s.wait();
  assert.equal(s.v.__media.currentTime, 5, 'sought to source 50 in that window');
  assert.equal(s.v.paused, false, 'and plays');
});

test('Play sequence: once the whole proxy is ready, a playing window that holds only part of the next clip gives way to it', async (t) => {
  const s = await seqPlayer(t);
  s.two.__media.loaded(75);
  Object.defineProperty(s.two, 'error', { configurable: true, value: { code: 4 } });
  s.state.src = { ...s.state.src, status: 'ready', duration: 600 }; // the whole proxy is built
  await s.wait(2000); // the stage's poll lists it; h001 plays on from 0-55, which holds it
  assert.equal(s.v.dataset.url, win(0, 55).url);
  assert.equal(s.v.paused, false);

  await s.playTo(18);
  assert.equal(s.row(), 'h002');
  assert.equal(s.v.dataset.url, '/api/projects/p1/sources/s1?t=x', 'the whole proxy, not 0-55 sought to 50');
  s.v.__media.loaded(600);
  await s.wait();
  assert.equal(s.v.__media.currentTime, 50);
  assert.equal(s.v.paused, false);
});

// #498 (c12e589): a window of one source must not stay on stage for the next clip of ANOTHER source
// whose times it happens to hold (ofSource in holdsClip and playingOn; the two guard the same path,
// so the test fails only when both go).
test('Play sequence: a clip of another file inside the playing window\'s times plays from its own file (#498)', async (t) => {
  const base = makeProject();
  const [a, b, c] = base.highlights.candidates;
  const other = { ...b, source: '/videos/b.mp4', start: 12, end: 20 };
  const bUrl = '/api/projects/p1/sources/s2?t=x';
  const seg = ({ id, source, start, end, label }) => ({ id, source, start, end, label });
  const s = await player(t, { windows: [win(0, 55)] }, {
    project: {
      highlights: { style: 'funny', candidates: [a, other, c] },
      review: { segments: [seg(a), seg(other)] },
      sources: [
        { ...base.sources[0], status: 'needs-proxy', windows: [win(0, 55)], pending: [], failed: [] },
        { id: 's2', path: '/videos/b.mp4', name: 'b.mp4', status: 'ready', url: bUrl, duration: 600 },
      ],
    },
  });
  s.d.querySelector('#seqPlayBtn').click();
  await s.wait();
  if (!(s.v.__media.readyState > 0)) s.loadWindow(55);
  await s.wait();
  assert.equal(s.v.dataset.url, win(0, 55).url, 'h001 plays from a.mp4\'s window');
  // the spare player cued b.mp4 but its file failed: the stage itself must switch files
  const two = s.d.querySelector('#video2');
  assert.equal(two.dataset.url, bUrl);
  two.__media.loaded(600);
  Object.defineProperty(two, 'error', { configurable: true, value: { code: 4 } });

  await s.playTo(18); // the end of h001
  assert.equal(s.d.querySelector('#seqList li.playing')?.dataset.id, 'h002');
  const active = s.d.querySelector('.screen video.active');
  assert.equal(active, s.v, 'no swap to the failed spare');
  assert.notEqual(active.dataset.url, win(0, 55).url, 'not a.mp4 sought to 12 s');
  assert.equal(active.dataset.url, bUrl);
  active.__media.loaded(600); // b.mp4's metadata arrives
  await s.wait();
  assert.equal(active.__media.currentTime, 12);
});

test('preview volume and mute apply to every preview video and are remembered per browser; the default stores nothing', async (t) => {
  t.mock.timers.enable({ apis: ['setTimeout'] });
  const open = async (storage = {}) => {
    const page = await boot({ storage });
    t.after(() => page.close());
    const d = page.document;
    const vids = [...d.querySelectorAll('video')];
    return { page, d, vids, range: d.querySelector('.vol input[type=range]'), mute: d.querySelector('.vol button'), stored: () => page.window.localStorage.getItem('cutpoint.volume') };
  };
  let p = await open();
  assert.equal(p.d.querySelector('.vol').tagName, 'FIELDSET');
  assert.ok(p.vids.length >= 2 && p.vids.some((v) => v.id === 'finalVideo'), 'the stage and the final video');
  assert.equal(p.range.value, '100');
  p.range.value = '40';
  p.range.dispatchEvent(new p.page.window.Event('input'));
  assert.deepEqual(JSON.parse(p.stored()), { volume: 0.4, muted: false });
  p.mute.click();
  assert.deepEqual(JSON.parse(p.stored()), { volume: 0.4, muted: true });
  assert.equal(p.mute.getAttribute('aria-pressed'), 'true');
  assert.ok(p.vids.every((v) => v.volume === 0.4 && v.muted), 'every preview video follows');
  p.page.close();

  p = await open({ 'cutpoint.volume': JSON.stringify({ volume: 0.25, muted: true }) });
  assert.equal(p.range.value, '25', 'a reload keeps the setting');
  assert.ok(p.vids.every((v) => v.volume === 0.25 && v.muted));
  p.mute.click();
  p.range.value = '100';
  p.range.dispatchEvent(new p.page.window.Event('input'));
  assert.equal(p.stored(), null, 'back at the default: nothing stored');
  p.page.close();

  for (const bad of ['not json', JSON.stringify({ volume: 7, muted: 'yes' })]) {
    p = await open({ 'cutpoint.volume': bad });
    assert.equal(p.range.value, '100', `unreadable setting ${bad}: the default`);
    assert.ok(p.vids.every((v) => v.volume === 1 && !v.muted));
    p.page.close();
  }
});

/** jsdom has no text tracks: give each <track> a TextTrack-like ``track`` whose mode the page sets. */
const textTracks = (window) => Object.defineProperty(window.HTMLTrackElement.prototype, 'track', {
  configurable: true,
  get() { return (this.__track ??= { mode: 'disabled' }); },
});

test('the CC button shows the transcript on both stage players, in file time, and is remembered per browser', async (t) => {
  const p = await player(t, { windows: [win(4, 40)] }, { boot: { setup: textTracks } });
  const cc = p.d.querySelector('.transport-end .cc-btn');
  const tracks = [...p.d.querySelectorAll('#video track, #video2 track')];
  assert.equal(tracks.length, 2);
  assert.equal(cc.getAttribute('aria-label'), 'Captions');
  assert.equal(cc.getAttribute('aria-pressed'), 'false', 'off by default');
  assert.equal(cc.tagName, 'BUTTON', 'a native button: Enter and Space press it once');
  p.loadWindow(36);
  await p.wait();
  // a window proxy starts at source time 4 s and ends at 40 s: the server shifts the words by that
  const stage = tracks[0];
  assert.equal(stage.getAttribute('src'), '/api/projects/p1/sources/s1/captions.vtt?t=x&offset=4&until=40');
  assert.equal(stage.track.mode, 'disabled');
  cc.click();
  assert.equal(cc.getAttribute('aria-pressed'), 'true');
  assert.equal(p.page.window.localStorage.getItem('cutpoint.captions'), '1');
  assert.ok(tracks.every((el) => el.track.mode === 'showing'), 'both players show them');
  // the whole proxy plays from 0 and has no end to give
  await p.list({ status: 'ready' });
  p.v.__media.paused = true;
  p.v.__media.fire('pause');
  await p.wait();
  assert.equal(stage.getAttribute('src'), '/api/projects/p1/sources/s1/captions.vtt?t=x&offset=0');
  assert.equal(stage.track.mode, 'showing', 'a new file keeps the choice');
  cc.click();
  assert.equal(cc.getAttribute('aria-pressed'), 'false');
  assert.equal(p.page.window.localStorage.getItem('cutpoint.captions'), null, 'back at the default: nothing stored');
  assert.ok(tracks.every((el) => el.track.mode === 'disabled'));
});

test('a reload with the captions on shows them on the first file', async (t) => {
  const p = await player(t, { windows: [win(4, 40)] }, { boot: { setup: textTracks, storage: { 'cutpoint.captions': '1' } } });
  assert.equal(p.d.querySelector('.cc-btn').getAttribute('aria-pressed'), 'true', 'a reload keeps it on');
  p.loadWindow(36);
  await p.wait();
  assert.equal(p.d.querySelector('#video track').track.mode, 'showing');
});
