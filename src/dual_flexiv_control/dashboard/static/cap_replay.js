// The Sim tab's replay player: a measured real rollout's video beside the simulator showing the same
// moment of its simulated replay, and a timeline of the rollout's chunks to scrub and play.
//
// The page's server puts what to play in `.cap-replay-data` (JSON text). The video is the clock;
// without one a timer is. Each moment shown is told to the server (`sim_replay`), which passes it
// to the simulator's viewer. Telling stops when the tab is hidden, and the viewer then goes back
// to its own scene.
(() => {
  'use strict';
  const S = {overlap: null, drawn: '', data: null, key: '', span: -1, t: 0, playing: false, stopAt: null, last: null, sentAt: 0, sentT: null, frames: 0};
  const $ = (selector) => document.querySelector(selector);
  const clamp = (t) => Math.min(Math.max(t, 0), S.data ? S.data.seconds : 0);
  const clock = (t) => {
    const s = Math.max(0, Math.floor(t));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  };

  function video() {
    const v = $('.cap-replay-real video');
    return S.data && S.data.video && v && !v.error && v.readyState > 0 ? v : null;
  }

  const free = () => { try { return localStorage.getItem('cap-replay-view') === 'free'; } catch { return false; } };

  // The left side: the simulated camera's film of the replay, or the simulator's own viewer.
  function drawView() {
    const pane = $('.cap-sim-studio');
    if (!pane) return;
    pane.classList.toggle('has-film', !!(S.data && S.data.film));
    pane.classList.toggle('shows-film', !free());
    pane.querySelectorAll('.cap-replay-switch button').forEach((button) =>
      button.setAttribute('aria-pressed', String((button.dataset.view === 'free') === free())));
  }

  // The film has a frame for each of the video's: it follows the video, and is put right where it strays.
  function follow() {
    const film = $('.cap-replay-film'), v = video();
    if (!film || !v || !S.data.film || free()) { if (film && !film.paused) film.pause(); return; }
    if (film.readyState < 1) return;
    const want = Math.min(Math.max(v.currentTime - S.data.film.behind, 0), film.duration || 0), off = Math.abs(film.currentTime - want);
    if (S.playing && !v.paused && want < film.duration) {
      film.playbackRate = v.playbackRate;
      if (film.paused) film.play().catch(() => {});
      if (off > 0.12 && !film.seeking) film.currentTime = want;
    } else {
      if (!film.paused) film.pause();
      if (off > 0.01 && !film.seeking) film.currentTime = want;
    }
  }

  // The video's seconds are ahead of the rollout's by an offset that steps where the recorder stalled:
  // `offsets` is [from this second of the video, by this much], in order.
  function rolloutTime(videoTime) {
    let by = S.data.video.offsets[0][1];
    for (const [from, offset] of S.data.video.offsets) { if (videoTime >= from) by = offset; else break; }
    return videoTime - by;
  }

  function videoTime(t) {
    const offsets = S.data.video.offsets;
    for (let i = offsets.length - 1; i > 0; i--) if (t + offsets[i][1] >= offsets[i][0]) return t + offsets[i][1];
    return t + offsets[0][1];
  }

  function now() {
    const v = video();
    return v ? clamp(rolloutTime(v.currentTime)) : S.t;
  }

  function spanAt(t) {
    const spans = S.data.spans;
    for (let i = spans.length - 1; i >= 0; i--) if (t >= spans[i].t0 - 1e-6) return i;
    return spans.length ? 0 : -1;
  }

  function rate() {
    const select = $('.cap-replay-transport select');
    return select ? Number(select.value) || 1 : 1;
  }

  function pause() {
    S.playing = false;
    S.stopAt = null;
    const v = video();
    if (v) v.pause();
    drawPlay();
  }

  function seek(t) {
    S.t = clamp(t);
    const v = video();
    if (v) v.currentTime = videoTime(S.t);
    S.sentT = null;  // tell the simulator at once
  }

  function play() {
    if (!S.data) return;
    let t = now();
    if (t >= S.data.seconds - 0.05) { seek(0); t = 0; }
    const chunk = $('.cap-replay-transport input[type=checkbox]');
    S.stopAt = null;
    if (chunk && chunk.checked && S.data.spans.length) {
      // To the end of the chunk this moment is in; from a chunk's very end, the next one.
      let i = spanAt(t);
      if (t >= S.data.spans[i].t1 - 0.05 && i + 1 < S.data.spans.length) i += 1;
      S.stopAt = S.data.spans[i].t1;
    }
    S.playing = true;
    S.last = null;
    const v = video();
    if (v) {
      v.playbackRate = rate();
      v.play().catch(() => pause());
    }
    drawPlay();
  }

  function step(by) {
    if (!S.data || !S.data.spans.length) return;
    const t = now();
    let i = spanAt(t);
    // Back goes to the start of this chunk first, and to the one before from there.
    if (by < 0 && t - S.data.spans[i].t0 > 0.5) by = 0;
    i = Math.min(Math.max(i + by, 0), S.data.spans.length - 1);
    const playing = S.playing;
    pause();
    seek(S.data.spans[i].t0);
    if (playing) play();
  }

  function drawPlay() {
    const button = $('.cap-replay-transport [data-act=play]');
    if (!button) return;
    button.setAttribute('aria-label', S.playing ? 'Pause' : 'Play');
    button.title = S.playing ? 'Pause' : 'Play';
    button.querySelector('.material-icons').textContent = S.playing ? 'pause' : 'play_arrow';
  }

  function load(text) {
    S.key = text;
    pause();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = null; }
    S.data = data && data.launch ? data : null;
    S.span = -1;
    S.t = 0;
    S.sentT = null;
    const track = $('.cap-replay-track');
    const v = $('.cap-replay-real video');
    if (!track || !v) return;
    track.querySelectorAll('button').forEach((button) => button.remove());
    $('.cap-replay-real').classList.toggle('is-missing', !(S.data && S.data.video));
    S.overlap = null;
    const film = $('.cap-replay-film'), source = S.data && S.data.film ? S.data.film.src : null;
    if (film && film.getAttribute('src') !== source) {
      if (source) film.src = source; else film.removeAttribute('src');
      film.load();
    }
    drawView();
    if (!S.data) { v.removeAttribute('src'); v.load(); return; }
    if (S.data.overlap) {
      fetch(S.data.overlap).then((reply) => (reply.ok ? reply.json() : null))
        .then((overlap) => { if (S.key === text) S.overlap = overlap; }).catch(() => {});
    }
    S.data.spans.forEach((span, i) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = span.kind;
      button.dataset.i = String(i);
      button.title = span.label;
      button.setAttribute('aria-label', span.label);
      button.style.left = `${100 * span.t0 / S.data.seconds}%`;
      button.style.width = `${100 * Math.max(span.t1 - span.t0, 0) / S.data.seconds}%`;
      track.insertBefore(button, track.querySelector('canvas'));
    });
    if (S.data.video) {
      if (v.getAttribute('src') !== S.data.video.src) { v.src = S.data.video.src; v.load(); }
      else seek(0);
    } else { v.removeAttribute('src'); v.load(); }
  }

  // The scores over the rollout, both on one scale of 0 to 1: per pixel column, the range of the frames in it and their mean.
  function curve() {
    const canvas = $('.cap-replay-track canvas');
    if (!canvas) return;
    const width = Math.round(canvas.clientWidth * devicePixelRatio), height = Math.round(canvas.clientHeight * devicePixelRatio);
    const state = `${S.key.length}:${S.data.launch}:${S.overlap ? S.overlap.t.length : 0}:${width}:${height}`;
    if (state === S.drawn || !width) return;
    S.drawn = state;
    canvas.width = width;
    canvas.height = height;
    if (!S.overlap) return;
    const pen = canvas.getContext('2d'), pad = 3 * devicePixelRatio;
    const y = (e) => pad + (height - 2 * pad) * (1 - e);  // 1 at the top: every object in place, or pictures nothing alike
    const line = (values, ink, shade) => {
      const columns = [];
      S.overlap.t.forEach((t, i) => {
        const x = Math.min(width - 1, Math.floor(width * t / S.data.seconds)), e = values[i];
        const c = columns[x] || (columns[x] = {low: e, high: e, sum: 0, n: 0});
        c.low = Math.min(c.low, e); c.high = Math.max(c.high, e); c.sum += e; c.n += 1;
      });
      pen.fillStyle = shade;
      columns.forEach((c, x) => pen.fillRect(x, y(c.high), 1, Math.max(1, y(c.low) - y(c.high))));
      pen.strokeStyle = ink;
      pen.lineWidth = 1.5 * devicePixelRatio;
      pen.beginPath();
      columns.forEach((c, x) => pen.lineTo(x + 0.5, y(c.sum / c.n)));
      pen.stroke();
    };
    if (S.overlap.dists) line(S.overlap.dists, '#7fe0c3', 'rgba(127, 224, 195, 0.3)');
    line(S.overlap.iou, '#ffbe5c', 'rgba(255, 190, 92, 0.35)');
  }

  // Which scored frame shows a moment, or -1.
  function scoredAt(t) {
    // Scored to the end of the skill: nothing after it (two scored frames' grace for the last one).
    const T = S.overlap && S.overlap.t, end = T && T[T.length - 1];
    if (!T || t > end + (T.length > 1 ? 2 * (end - T[T.length - 2]) : 0)) return -1;
    let low = 0, high = S.overlap.t.length - 1;
    while (low < high) { const mid = (low + high + 1) >> 1; if (S.overlap.t[mid] <= t + 1e-3) low = mid; else high = mid - 1; }
    return low;
  }

  function draw(t) {
    curve();
    const scored = scoredAt(t);
    for (const [where, name, values] of [['.cap-replay-overlap', 'IoU', S.overlap && S.overlap.iou], ['.cap-replay-dists', 'DISTS', S.overlap && S.overlap.dists]]) {
      const shown = $(where);
      if (shown) shown.textContent = scored < 0 || !values ? '' : `${name} ${values[scored].toFixed(2)}`;
    }
    const head = $('.cap-replay-head');
    if (head) head.style.left = `${100 * t / (S.data.seconds || 1)}%`;
    const time = $('.cap-replay-time');
    if (time) time.textContent = `${clock(t)} / ${clock(S.data.seconds)}`;
    const i = S.data.spans.length ? spanAt(t) : -1;
    if (i === S.span) return;
    S.span = i;
    document.querySelectorAll('.cap-replay-track button').forEach((button) =>
      button.classList.toggle('is-current', Number(button.dataset.i) === i));
    const caption = $('.cap-replay-caption');
    if (caption) caption.textContent = i < 0 ? '' : `${S.data.spans[i].label}. ${S.data.spans[i].note}`;
  }

  function tell(t, stamp) {
    const moved = S.sentT === null || Math.abs(t - S.sentT) > 0.004;
    if ((moved && stamp - S.sentAt >= 50) || stamp - S.sentAt >= 1000) {
      S.sentAt = stamp;
      S.sentT = t;
      emitEvent('sim_replay', {launch: S.data.launch, t});
    }
  }

  function frame(stamp) {
    requestAnimationFrame(frame);
    const holder = $('.cap-replay-data');
    if (!holder) return;
    if (S.frames++ % 10 === 0 && holder.textContent !== S.key) load(holder.textContent);
    const root = $('.cap-replay');
    if (!S.data || !root || root.offsetParent === null) { if (S.playing) pause(); return; }
    if (S.playing && !video()) {
      if (S.last !== null) S.t = clamp(S.t + rate() * (stamp - S.last) / 1000);
      S.last = stamp;
    }
    let t = now();
    // Stop just inside the chunk that was played, so its caption stays; Play then goes on with the next one.
    if (S.playing && S.stopAt !== null && t >= S.stopAt - 0.02) { const end = S.stopAt - 0.02; pause(); seek(end); t = end; }
    else if (S.playing && t >= S.data.seconds) pause();
    draw(t);
    follow();
    tell(t, stamp);
  }

  document.addEventListener('click', (event) => {
    const act = event.target.closest('.cap-replay-transport [data-act]');
    if (act && act.tagName === 'BUTTON') {
      if (act.dataset.act === 'play') { if (S.playing) pause(); else play(); }
      else step(act.dataset.act === 'next' ? 1 : -1);
      return;
    }
    const view = event.target.closest('.cap-replay-switch button');
    if (view) { try { localStorage.setItem('cap-replay-view', view.dataset.view); } catch { /* not kept */ } drawView(); return; }
    if (event.target.closest('.cap-replay-real video, .cap-replay-film')) { if (S.playing) pause(); else play(); return; }
    const track = event.target.closest('.cap-replay-track');
    if (!track || !S.data) return;
    const region = event.target.closest('button');
    const box = track.getBoundingClientRect();
    // A pointer scrubs to where it clicked; the keyboard goes to the start of the region it is on.
    const t = event.detail === 0 && region ? S.data.spans[Number(region.dataset.i)].t0
      : S.data.seconds * (event.clientX - box.left) / box.width;
    const playing = S.playing;
    pause();
    seek(t);
    if (playing) play();
  });
  // A finding of the agent's goes to its moment.
  document.addEventListener('click', (event) => {
    const finding = event.target.closest && event.target.closest('[data-seek]');
    if (!finding || !S.data) return;
    pause();
    seek(Number(finding.dataset.seek));
    const views = $('.cap-replay-views');
    if (views) views.scrollIntoView({block: 'nearest'});
  });
  document.addEventListener('change', (event) => {
    if (!event.target.closest('.cap-replay-transport')) return;
    const v = video();
    if (v) v.playbackRate = rate();
    if (S.playing && event.target.type === 'checkbox') { pause(); play(); }
  });
  document.addEventListener('loadedmetadata', (event) => {
    if (event.target.closest && event.target.closest('.cap-replay-real')) seek(S.t);
  }, true);
  document.addEventListener('ended', (event) => {
    if (event.target.closest && event.target.closest('.cap-replay-real')) pause();
  }, true);
  document.addEventListener('error', (event) => {
    if (event.target.tagName === 'VIDEO' && event.target.closest('.cap-replay-real') && event.target.getAttribute('src')) {
      event.target.closest('.cap-replay-real').classList.add('is-missing');
    }
  }, true);
  requestAnimationFrame(frame);
})();
