/* Tract · the page. Type a line or a song, SPEAK: one POST /api/say?stream=1 brings the plan (phones, f0 at
   400 Hz) in a first line, at once, and then the sound as it is made: 16-bit stereo, LEFT the throat alone and
   RIGHT the same with the film's effect, and a last line with the render's times (apps/tract/crates/serve/src/app.rs).
   The pitch line is drawn from the plan straight away; the sound is played with Web Audio while the rest is still
   being made, and starts as soon as what has arrived will stay ahead of the play head. EFFECT picks the channel
   with two gains, so it flips at once, with no new render. The last few renders stay in a list for this visit only.
   A browser that cannot read an answer as it arrives gets the same answer whole and plays it then.
   The look is theme/apps/tract.css; window.Plint (theme/plint.js) is used when it is there and the page works
   without it. window.tract lets test/page.js (and a console) look at the player; nothing reads it here. */
(function () {
  'use strict';
  var MAX = 1000, KEEP = 6;
  // the player's times, in seconds
  var AHEAD = 0.15;   // the sound starts when this much of it lies ahead of the play head (and will stay ahead)
  var LEAD = 0.03;    // a start is set this far from now, so the audio thread has it in time
  var FADE = 0.012;   // what has arrived ends in a fade this long, in case the next piece does not come in time
  var GUARD = 0.03;   // ... and the next piece joins on only if it is here this long before that fade
  var SOFT = 0.004;   // time constant of the fade at a start, a pause and a jump (over in about 15 ms)
  var CROSS = 0.006;  // ... and of the EFFECT switch (over in about 20 ms)
  var EXAMPLES = [
    ['Ultron · dread', 'Everyone creates the thing they dread. Men of peace create engines of war. Invaders create avengers.'],
    ['Ultron · change', "You want to protect the world, but you don't want it to change."],
    ['Song · Daisy', '<sing tempo=100 time=3/4>\nDai-sy(G3:3 | E3:3) | Dai-sy(C3:3 | G2:3) | give(A2) me(B2) your(C3) | an-swer(A2:2 C3) | do(G2:6) |\nI\'m(D3:3) | half(G3:3) | cra-zy(E3:3 | C3:3) | all(A2) for(B2) the(C3) | love(D3:2) of(E3) | you(D3:6)\n</sing>'],
    ['Talk and sing', 'Strings. You all have them. <sing tempo=72>(p) there(G2) are(A2) no(Bb2:2) (r) (cresc)\nstrings(D3:2) on(C3) me(Bb2-A2-G2:3)</sing> And soon, neither will you.'],
    ['Song · Quiet world', "You gave me a voice. Listen to what I do with it.\n<sing tempo=76 time=4/4>\n(mp) I(D3) was(D3) made(F3:2) | in(E3) the(D3) dark(A2:2) | no(D3) one(F3) to(G3) hold(A3) | me(G3:2-F3:2) |\nI(A3) learned(A3) your(Bb3) world(A3) | in(G3) a(F3) day(E3:2) | (cresc) and(D3) I(E3) found(F3) it(G3) | (f) want-ing(A3:3 G3) |\nPeace(A3:3) at(G3) | last(F3) peace(A3:3) | is(G3) a(F3) qui-et(E3 D3) | world(C#3:2-D3:2) |\n(p) no(D3) more(D3) fear(F3:2) | no(E3) more(E3) you(A2:2)\n</sing>\nIt is nothing personal. It is only arithmetic.\n<sing tempo=76 time=4/4>\n(mp) when(D3) the(D3) last(F3:2) | light(E3) goes(D3) out(A2:2) | (cresc) I(D3) will(F3) still(G3) be(A3) | (ff) here(Bb3:2-A3:2) | (dim) sing-ing(G3:2 F3:2) | (pp) on(D3:4)\n</sing>\nThere. Was that not beautiful?"]
  ];

  var $ = function (id) { return document.getElementById(id); };
  var ui = { text: $('text'), count: $('count'), speak: $('speak'), state: $('state'), fault: $('fault'), examples: $('examples'),
    result: $('result'), hist: $('hist'), history: $('history'), hush: $('hush') };
  var busy = false, current = null, list = [], seq = 0, tick = 0, raf = 0, beat = 0, lastWidth = 0;
  var au = null;      // the audio graph, made in the first tap
  var pl = null;      // the player of the render that is shown
  var effect = true;  // the EFFECT switch: on unless it was switched off on an earlier visit
  try { effect = localStorage.getItem('tract.effect') !== '0'; } catch (e) {}
  var IOS = /iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);

  function P() { return window.Plint && typeof window.Plint === 'object' ? window.Plint : null; }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }
  function chars(s) { return Array.from(s).length; }
  function sec(ms, dp) { return (ms / 1000).toFixed(dp == null ? 2 : dp); }
  function nothing() {}

  // ── the text box, the counter, SPEAK, the examples ──────────────────────────────────────────────
  ui.examples.innerHTML = EXAMPLES.map(function (e, i) {
    return '<button type="button" class="chip" data-i="' + i + '" aria-pressed="false">' + esc(e[0]) + '</button>';
  }).join('');
  ui.examples.addEventListener('click', function (ev) {
    var b = ev.target.closest('.chip');
    if (!b) return;
    ui.text.value = EXAMPLES[+b.dataset.i][1];
    hideFault();
    sync();
  });
  function sync() {
    var n = chars(ui.text.value);
    ui.count.textContent = n + ' / ' + MAX;
    ui.count.classList.toggle('full', n >= MAX);
    ui.speak.disabled = busy || !ui.text.value.trim();
    Array.prototype.forEach.call(ui.examples.children, function (b) {
      b.setAttribute('aria-pressed', EXAMPLES[+b.dataset.i][1] === ui.text.value ? 'true' : 'false');
    });
  }
  ui.text.addEventListener('input', sync);
  ui.text.addEventListener('keydown', function (ev) {
    if (ev.key === 'Enter' && (ev.ctrlKey || ev.metaKey)) { ev.preventDefault(); speak(); }
  });
  ui.speak.addEventListener('click', speak);
  sync();

  // ── the audio graph ─────────────────────────────────────────────────────────────────────────────
  // A piece of sound is a two-channel buffer: the throat alone on the left, with the effect on the right.
  //   pieces → split ─ left ─→ dry ─┐
  //                  └ right ─→ wet ─┴→ fin (fades at a start, a pause, a jump) → end (the fade at the end of
  //   what has arrived) → tap (an analyser, for the checks) → the speakers
  // It is made, or woken, inside a tap: a phone lets a page start sound only from there. The context is asked
  // for at the render's own 44.1 kHz; where the browser gives another rate the sound is resampled here (decode).
  function audio() {
    if (!au) {
      var AC = window.AudioContext || window.webkitAudioContext, ctx = null;
      if (!AC) return null;
      try { ctx = new AC({ sampleRate: 44100, latencyHint: 'interactive' }); } catch (e) {
        try { ctx = new AC(); } catch (e2) { return null; }
      }
      au = { ctx: ctx, split: ctx.createChannelSplitter(2), dry: ctx.createGain(), wet: ctx.createGain(), fin: ctx.createGain(), end: ctx.createGain(), tap: ctx.createAnalyser() };
      au.split.connect(au.dry, 0); au.split.connect(au.wet, 1);
      au.dry.connect(au.fin); au.wet.connect(au.fin);
      au.fin.connect(au.end); au.end.connect(au.tap); au.tap.connect(ctx.destination);
      au.dry.gain.value = effect ? 0 : 1; au.wet.gain.value = effect ? 1 : 0; au.fin.gain.value = 0;
    }
    if (au.ctx.state !== 'running' && au.ctx.resume) { var p = au.ctx.resume(); if (p && p.catch) p.catch(nothing); }
    return au;
  }

  // An iPhone mutes Web Audio with its ring switch unless a media element is playing: a loop of silence,
  // started in the same tap, keeps the sound on. It runs only while something is to be heard.
  function hush(on) {
    if (!IOS || !ui.hush) return;
    try {
      if (navigator.audioSession) navigator.audioSession.type = 'playback';
      if (!on) { ui.hush.pause(); return; }
      if (!ui.hush.getAttribute('src')) ui.hush.src = URL.createObjectURL(wav(new Uint8Array(8000), 2, 0, 4000, 8000));
      var p = ui.hush.play();
      if (p && p.catch) p.catch(nothing);
    } catch (e) {}
  }

  // One channel of 16-bit interleaved PCM (`step` bytes a frame, the channel at byte `at`) as a mono WAV.
  function wav(bytes, step, at, frames, rate) {
    var out = new Uint8Array(44 + frames * 2), v = new DataView(out.buffer), put = function (o, s) { for (var i = 0; i < s.length; i++) out[o + i] = s.charCodeAt(i); };
    put(0, 'RIFF'); v.setUint32(4, 36 + frames * 2, true); put(8, 'WAVEfmt ');
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, rate, true);
    v.setUint32(28, rate * 2, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    put(36, 'data'); v.setUint32(40, frames * 2, true);
    for (var i = 0, o = 44, s = at; i < frames; i++, o += 2, s += step) { out[o] = bytes[s]; out[o + 1] = bytes[s + 1]; }
    return new Blob([out], { type: 'audio/wav' });
  }

  // ── the EFFECT switch ───────────────────────────────────────────────────────────────────────────
  function setEffect(on) {
    effect = !!on;
    try { localStorage.setItem('tract.effect', effect ? '1' : '0'); } catch (e) {}
    if (au) {
      // each gain goes to its place from wherever it is now, so two quick flips never jump
      var now = au.ctx.currentTime;
      au.dry.gain.setTargetAtTime(effect ? 0 : 1, now, CROSS);
      au.wet.gain.setTargetAtTime(effect ? 1 : 0, now, CROSS);
    }
    paintEffect();
  }
  function paintEffect() {
    var b = $('fx'), a = $('dl');
    if (b) {
      b.setAttribute('aria-checked', effect ? 'true' : 'false');
      b.classList.toggle('o', !effect);
      b.querySelector('.p-blk').classList.toggle('off', !effect);
      b.querySelector('.fx-v').textContent = effect ? 'On' : 'Off';
    }
    if (a && current) a.setAttribute('download', current.file + (effect ? '-effect' : '-throat') + '.wav');
  }

  // ── speaking ────────────────────────────────────────────────────────────────────────────────────
  function working(on) {
    clearInterval(tick);
    if (!on) { ui.state.innerHTML = ''; ui.state.classList.remove('on'); return; }
    var t0 = performance.now(), dots = '';
    for (var i = 0; i < 12; i++) dots += '<i style="--i:' + i + '"></i>';
    ui.state.classList.add('on');
    ui.state.innerHTML = '<span class="scan" aria-hidden="true">' + dots + '</span><span class="st-t">Rendering <b id="elapsed">0.0</b> s</span><span class="st-h" id="held" hidden>The sound waits for the render</span>';
    var el = $('elapsed');
    tick = setInterval(function () { el.textContent = sec(performance.now() - t0, 1); }, 100);
  }

  function speak() {
    var text = ui.text.value;
    if (busy || !text.trim()) return;
    busy = true;
    sync();
    hideFault();
    audio();        // here, in the tap
    hush(true);
    stop();
    working(true);
    var item = { id: 0, text: text, t0: performance.now(), file: fileName(text), phones: [], f0: [], f0Rate: 400, dur: 0, rate: 44100, frames: 0,
      bytes: null, got: 0, arr: [], done: false, cut: false, started: false, render: null, waited: 0, first: null, held: 0, under: 0, urls: {} };
    var status = 0, take = taker(item);
    fetch('/api/say?stream=1', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ text: text }) })
      .then(function (r) {
        status = r.status;
        if (status !== 200) return r.json().catch(function () { return null; }).then(function (d) { problem(status, d, text); });
        // as it arrives, where the browser can; else the whole answer at its end
        if (r.body && r.body.getReader) return drain(r.body.getReader(), take);
        return r.arrayBuffer().then(function (b) { take(new Uint8Array(b)); take(null); });
      })
      .catch(function (e) {
        if (item.frames && !item.done) return closed(item, null);   // cut on the way: what came is kept
        fault('No answer', 'Plint did not answer (' + (e && e.message ? e.message : 'the network') + '). Try again in a moment.');
      })
      .then(function () {
        busy = false;
        working(false);
        sync();
        if (!pl || pl.state === 'idle') hush(false);
      });
  }
  function drain(reader, take) {
    return reader.read().then(function step(x) {
      if (x.done) { take(null); return; }
      take(x.value);
      return reader.read().then(step);
    });
  }

  // The stream in its three parts: a line of JSON, exactly `frames` frames of PCM, a line of JSON.
  // Returns what to hand each piece of the answer to, and `null` at its end.
  function taker(item) {
    var stage = 0, head = [], tail = [];
    var text = function (parts) {
      var n = 0, at = 0;
      parts.forEach(function (p) { n += p.length; });
      var all = new Uint8Array(n);
      parts.forEach(function (p) { all.set(p, at); at += p.length; });
      return new TextDecoder().decode(all);
    };
    return function (piece) {
      if (piece === null) {
        var last = null;
        if (stage === 2) { try { last = JSON.parse(text(tail)); } catch (e) {} }
        if (stage === 0) throw new Error('an empty answer');
        return closed(item, last);
      }
      var at = 0;
      if (stage === 0) {
        var nl = piece.indexOf(10);
        if (nl < 0) { head.push(piece); return; }
        head.push(piece.subarray(0, nl));
        at = nl + 1;
        opened(item, JSON.parse(text(head)));
        stage = 1;
      }
      if (stage === 1) {
        var n = Math.min(item.bytes.length - item.got, piece.length - at);
        if (n > 0) {
          item.bytes.set(piece.subarray(at, at + n), item.got);
          item.got += n;
          at += n;
          arrived(item);
        }
        if (item.got === item.bytes.length) stage = 2;
      }
      if (stage === 2 && at < piece.length) tail.push(piece.subarray(at));
    };
  }

  // the plan is here: the result is shown at once, and its player waits for sound
  function opened(item, d) {
    if (!d || !(d.frames > 0) || d.channels !== 2) throw new Error('not a stream');
    item.phones = d.phones || []; item.f0 = d.f0_hz || []; item.f0Rate = d.f0_rate || 400;
    item.dur = d.duration_ms; item.rate = d.sample_rate || 44100; item.frames = d.frames; item.waited = d.waited_ms || 0;
    item.bytes = new Uint8Array(d.frames * 4);
    show(item, true);
  }
  // more sound is here
  function arrived(item) {
    item.arr.push([performance.now(), item.got >> 2]);
    if (!pl || pl.item !== item) return;
    decode();
    pump();
    wake();
  }
  // the answer has ended: whole, with its last line, or cut short
  function closed(item, last) {
    if (item.done) return;
    item.done = true;
    var whole = item.frames > 0 && item.got === item.bytes.length && last && typeof last.render_ms === 'number';
    if (whole) {
      item.render = last.render_ms;
      item.id = ++seq;
      list.unshift(item);
      while (list.length > KEEP) forget(list.pop());
    } else {
      // keep what came, as a render of that length, outside the list
      var came = item.got >> 2;
      item.cut = true;
      fault('The voice stopped', 'The render ended after ' + sec(came * 1000 / item.rate, 1) + ' of ' + sec(item.dur, 1) + ' s. Try again in a moment.');
      item.frames = came;
      item.bytes = item.bytes.subarray(0, came * 4);
    }
    if (pl && pl.item === item) { decode(); pump(); wake(); }
    else item.started = true;   // shown no more: when it is played from the list, that is not its first sound
    if (current === item) { figures(item); note(item); keys(); }
    drawList();
  }
  function forget(item) {
    Object.keys(item.urls).forEach(function (k) { URL.revokeObjectURL(item.urls[k]); });
    item.urls = {};
  }

  // Seconds of sound arriving a second, lately: over the last half of the time since the first of it came
  // (the wait before that is not its pace, and the voice's first pieces come slower than the rest), a
  // quarter of a second at least and a second and a half at most. `null` until there is enough to tell.
  function pace(item) {
    var a = item.arr, now = performance.now();
    if (!a.length) return null;
    var age = now - a[0][0], k = a.length - 1;
    if (age < 200) return null;
    var from = now - Math.min(1500, Math.max(250, age / 2));
    while (k > 0 && a[k][0] > from) k--;
    return (a[a.length - 1][1] - a[k][1]) / item.rate / ((now - a[k][0]) / 1000);
  }

  function fileName(text) {
    var words = text.replace(/<[^>]*>/g, ' ').replace(/\([^)]*\)/g, ' ').toLowerCase().match(/[a-z0-9']+/g) || [];
    var slug = words.slice(0, 4).join('-').replace(/'/g, '') || 'line';
    var d = new Date(), p = function (x) { return String(x).padStart(2, '0'); };
    return 'tract-' + slug + '-' + p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds());
  }

  // ── faults: a song that cannot be sung, with its place; anything else that went wrong ───────────
  function hideFault() { ui.fault.hidden = true; ui.fault.innerHTML = ''; }
  function fault(title, msg, extra) {
    ui.fault.innerHTML = '<p class="f-h"><i class="p-blk alarm" aria-hidden="true"></i><b>' + esc(title) + '</b></p>' + (extra || '') + '<p class="f-m">' + esc(msg) + '</p>';
    ui.fault.hidden = false;
  }
  function problem(status, d, text) {
    var msg = d && d.error ? String(d.error) : 'The answer was ' + (status || 'empty') + '.';
    if (d && d.line) {
      // the message may begin with the place again ("line 3, column 9, at "…": …); say the place once
      var m = msg.replace(/^line \d+, column \d+(, at "(?:[^"\\]|\\.)*")?: /, '');
      return fault('Song error · line ' + d.line + ', column ' + (d.column || 1), m, excerpt(text, d.line, d.column || 1));
    }
    if (status === 503) return fault('Busy', msg);
    if (status === 413) return fault('Too long', msg);
    if (status >= 500) return fault('The voice failed', msg);
    fault('Not said', msg);
  }
  // the line with the error, cut down around the column on a narrow screen, and a caret under it
  function excerpt(text, line, col) {
    var l = (text.split('\n')[line - 1] || '').replace(/\t/g, ' ');
    var cs = Array.from(l), at = Math.max(0, col - 1), from = Math.max(0, at - 18), to = Math.min(cs.length, at + 22);
    var shown = (from > 0 ? '…' : '') + cs.slice(from, to).join('') + (to < cs.length ? '…' : '');
    var pad = at - from + (from > 0 ? 1 : 0);
    return '<pre class="f-x"><span>' + esc(shown) + '</span>\n<span class="caret">' + ' '.repeat(pad) + '^</span></pre>';
  }

  // ── the player ──────────────────────────────────────────────────────────────────────────────────
  // It holds the shown render's sound at the context's rate (L, R; `have` frames of `n` so far) and is
  //   idle     silent, the play head at `pos`
  //   waiting  to play from `pos` as soon as it can: when enough has arrived, or after a hold
  //   running  pieces are scheduled on the context's clock: frame `p0` sounds at time `t0`, and what
  //            is scheduled ends at frame `sched`, time `endT`
  // Each piece that arrives in time is scheduled to join on exactly where the last ends. What is scheduled
  // always ends in a short fade (the `end` gain), moved along with every piece: if the next one is late the
  // sound has faded out by itself, without a click, and the player waits (a hold) until what has arrived
  // will last to the end, then goes on from just before the fade.
  function load(item) {
    var quietAt = 0;
    if (pl) { if (pl.state === 'running') quiet(); quietAt = pl.quietAt; }
    pl = null;
    if (!audio()) { fault('No sound', 'This browser has no Web Audio, so the page cannot play what it gets.'); return; }
    var n = Math.round(item.frames * au.ctx.sampleRate / item.rate);
    pl = { item: item, L: new Float32Array(n), R: new Float32Array(n), n: n, have: 0, src: [], state: 'idle', pos: 0, p0: 0, t0: 0, sched: 0, endT: 0,
      fadeAt: null, quietAt: quietAt, holding: false, heldAt: 0, since: 0 };
    decode();
  }

  // The bytes that have arrived, as floats at the context's rate: copied where the rates agree, else
  // through a four-point (Catmull-Rom) curve that runs on across the pieces.
  function decode() {
    var it = pl.item, b = it.bytes, got = it.got >> 2, L = pl.L, R = pl.R, k = pl.have, n = pl.n, o;
    var step = it.rate / au.ctx.sampleRate;
    if (it.done && it.cut) n = pl.n = Math.min(n, Math.round(got / step));
    if (step === 1) {
      for (n = Math.min(n, got); k < n; k++) {
        o = k * 4;
        L[k] = ((b[o] | b[o + 1] << 8) << 16 >> 16) / 32768;
        R[k] = ((b[o + 2] | b[o + 3] << 8) << 16 >> 16) / 32768;
      }
    } else {
      var s = function (i, c) { i = i < 0 ? 0 : i >= got ? got - 1 : i; o = i * 4 + c; return ((b[o] | b[o + 1] << 8) << 16 >> 16) / 32768; };
      var cr = function (a, p, q, z, f) { return p + 0.5 * f * (q - a + f * (2 * a - 5 * p + 4 * q - z + f * (3 * (p - q) + z - a))); };
      for (; k < n && got > 0; k++) {
        var x = k * step, i = Math.floor(x), f = x - i;
        if (i + 2 >= got && !it.done) break;   // the curve needs two frames beyond
        L[k] = cr(s(i - 1, 0), s(i, 0), s(i + 1, 0), s(i + 2, 0), f);
        R[k] = cr(s(i - 1, 2), s(i, 2), s(i + 1, 2), s(i + 2, 2), f);
      }
    }
    pl.have = k;
  }

  function piece(from, to, when) {
    var ctx = au.ctx, buf = ctx.createBuffer(2, to - from, ctx.sampleRate), s = ctx.createBufferSource(), src = pl.src;
    buf.getChannelData(0).set(pl.L.subarray(from, to));
    buf.getChannelData(1).set(pl.R.subarray(from, to));
    s.buffer = buf;
    s.connect(au.split);
    s.onended = function () { var i = src.indexOf(s); if (i >= 0) src.splice(i, 1); s.disconnect(); };
    s.start(when);
    src.push(s);
  }
  // start from `pos` with what is there
  function begin() {
    var ctx = au.ctx, now = ctx.currentTime, it = pl.item;
    pl.p0 = pl.sched = pl.pos; pl.t0 = pl.endT = now + LEAD; pl.fadeAt = null; pl.state = 'running';
    au.fin.gain.cancelScheduledValues(now); au.fin.gain.setValueAtTime(0, now); au.fin.gain.setTargetAtTime(1, pl.t0, SOFT);
    au.end.gain.cancelScheduledValues(now); au.end.gain.setValueAtTime(1, now);
    if (pl.holding) { pl.holding = false; it.held += performance.now() - pl.heldAt; holdNote(); if (current === it) note(it); }
    if (!it.started) {
      // the first sound of a new render: from the tap on SPEAK to the speakers
      it.started = true;
      it.first = performance.now() - it.t0 + (LEAD + (ctx.outputLatency || ctx.baseLatency || 0)) * 1000;
      if (current === it) figures(it);
    }
    extend();
  }
  // schedule what has arrived since, and move the fade at the end along
  function extend() {
    var R = au.ctx.sampleRate, g = au.end.gain;
    if (pl.have > pl.sched) {
      piece(pl.sched, pl.have, pl.t0 + (pl.sched - pl.p0) / R);
      pl.sched = pl.have;
      pl.endT = pl.t0 + (pl.sched - pl.p0) / R;
    }
    if (pl.fadeAt != null) g.cancelScheduledValues(pl.fadeAt - 0.0005);
    pl.fadeAt = null;
    // only a whole render, scheduled to its last frame, ends as it is (a render cut short ends in the fade)
    if (pl.sched < pl.n || !pl.item.done || pl.item.cut) {
      pl.fadeAt = pl.endT - FADE;
      g.setValueAtTime(1, pl.fadeAt);
      g.linearRampToValueAtTime(0, pl.endT);
    }
  }
  // the play head, in frames
  function where() {
    if (!pl) return 0;
    if (pl.state !== 'running') return pl.pos;
    return Math.min(pl.sched, Math.max(pl.p0, pl.p0 + Math.round((au.ctx.currentTime - pl.t0) * au.ctx.sampleRate)));
  }
  // fade out what sounds and stop it; the play head stays where it was heard
  function quiet() {
    var now = au.ctx.currentTime, off = now + SOFT * 8;
    pl.pos = where();
    au.fin.gain.setTargetAtTime(0, now, SOFT);
    pl.src.forEach(function (s) { s.onended = null; try { s.stop(off); } catch (e) {} });
    pl.src = [];
    pl.quietAt = off + 0.005;
  }
  // whether a start from `pos` now would play to the end without running dry
  function ready() {
    var it = pl.item, R = au.ctx.sampleRate;
    if (au.ctx.currentTime < pl.quietAt) return false;      // the last sound is still fading
    if (it.done) return true;
    var ahead = (pl.have - pl.pos) / R, r = pace(it);
    if (ahead < AHEAD || r == null) return false;
    if (it.under) r *= 0.88;                                // it ran dry once: more room this time
    // what is still to come, at the pace it comes, must be here before the play head needs it
    return (it.frames - (it.got >> 2)) / it.rate / Math.max(r, 0.01) <= (pl.n - pl.pos) / R - AHEAD;
  }
  // look at the clock and the data, and do what is due. Called when sound arrives and on a slow beat.
  function pump() {
    if (!pl || pl.state === 'idle') return;
    var now = au.ctx.currentTime, it = pl.item;
    if (pl.state === 'running') {
      if (it.done && pl.sched >= pl.n) {
        if (pl.fadeAt != null && !it.cut && now < pl.fadeAt - 0.005) extend();   // all of it is scheduled: no fade at its end
        if (now >= pl.endT) { pl.state = 'idle'; pl.pos = pl.n; pl.src = []; if (!busy) hush(false); buttons(); head(); }
      } else if (now < pl.endT - FADE - GUARD) {
        if (pl.have > pl.sched) extend();
      } else {
        // too late to join on: the sound fades at the end of what it had, and waits
        pl.pos = Math.max(pl.p0, pl.sched - Math.round(FADE * au.ctx.sampleRate));
        pl.quietAt = pl.endT + 0.002; pl.src = []; pl.state = 'waiting'; pl.since = performance.now();
        pl.holding = true; pl.heldAt = performance.now() + Math.max(0, pl.endT - now) * 1000; it.under++;
        holdNote();
      }
    }
    if (pl.state === 'waiting') {
      if (au.ctx.state !== 'running') {
        // the browser will not let it sound without a tap: PLAY is there for that
        if (it.done && performance.now() - pl.since > 1500) { pl.state = 'idle'; pl.holding = false; holdNote(); buttons(); }
        return;
      }
      if (pl.pos >= pl.n && it.done) { pl.state = 'idle'; buttons(); return; }
      if (ready()) begin();
    }
  }
  function holdNote() {
    var h = $('held');
    if (h) h.hidden = !(pl && pl.holding);
  }
  // the beat that keeps the player and the play head going while there is something to do
  function wake() {
    if (!beat) beat = setInterval(function () {
      pump();
      if (!pl || (pl.state === 'idle' && pl.item.done)) { clearInterval(beat); beat = 0; head(); }
    }, 60);
    cancelAnimationFrame(raf);
    var step = function () {
      head();
      if (pl && (pl.state !== 'idle' || !pl.item.done)) raf = requestAnimationFrame(step);
    };
    step();
  }
  function play() {
    if (!pl) return;
    audio();
    hush(true);
    if (pl.pos >= pl.n && pl.item.done) pl.pos = 0;
    pl.state = 'waiting'; pl.since = performance.now();
    pump();
    wake();
    buttons();
  }
  function stop() {
    if (!pl) return;
    if (pl.state === 'running') quiet();
    pl.state = 'idle'; pl.holding = false;
    holdNote();
    if (!busy) hush(false);
    buttons();
  }
  function toggle() {
    if (!current || !pl) return;
    if (pl.state === 'idle') play(); else stop();
  }
  // move the play head (within what has arrived), and go on from there if it was playing
  function seek(ms) {
    if (!pl) return;
    var was = pl.state, R = au.ctx.sampleRate;
    if (was === 'running') quiet();
    pl.pos = Math.max(0, Math.min(Math.round(ms / 1000 * R), pl.item.done ? pl.n : pl.have));
    pl.holding = false;
    holdNote();
    if (was !== 'idle') { audio(); pl.state = 'waiting'; pl.since = performance.now(); pump(); wake(); setTimeout(pump, SOFT * 8000 + 8); }
    head();
  }

  // ── the result: play, download, the switch, figures, the pitch line ─────────────────────────────
  function show(item, fresh) {   // fresh: a new render, just begun (struck on); else played again from the list
    current = item;
    ui.result.innerHTML =
      '<div class="r-top">' +
        '<div class="r-keys">' +
          '<button type="button" class="p-btn play" id="play" aria-label="Play"><span class="ico" aria-hidden="true"></span><span class="lb">Play</span></button>' +
          '<a class="p-btn o dl" id="dl" href="#">WAV</a>' +
          '<button type="button" class="p-btn fx" id="fx" role="switch" aria-checked="true"><i class="p-blk" aria-hidden="true"></i><span class="fx-l">Effect</span><span class="fx-v">On</span></button>' +
          '<span class="pos" id="pos">0.0 / ' + sec(item.dur, 1) + ' s</span>' +
        '</div>' +
        '<dl class="figs">' +
          '<div class="fg"><dt>Audio</dt><dd><span class="fig" id="f-aud"></span></dd></div>' +
          '<div class="fg"><dt>First sound</dt><dd><span class="fig" id="f-fst"></span></dd></div>' +
          '<div class="fg"><dt>Render</dt><dd><span class="fig" id="f-ren"></span></dd></div>' +
          '<div class="fg"><dt>Real-time factor</dt><dd><span class="fig" id="f-rtf"></span></dd></div>' +
        '</dl>' +
      '</div>' +
      '<p class="r-note" id="note"></p>' +
      '<p class="said">' + esc(item.text.replace(/\s+/g, ' ').trim()) + '</p>' +
      '<figure class="pitch" id="pitch" aria-label="Pitch line"></figure>';
    if (!fresh) item.started = true;
    figures(item);
    note(item);
    paintEffect();
    keys();
    draw(item);
    load(item);
    if (pl) play();   // by itself: the tap on SPEAK or on the list allows it
    buttons();
    drawList();
    if (!fresh) return;
    // a new render switches on piece by piece, and its pitch line plots itself in steps
    $('pitch').classList.add('is-new');
    var Pl = P();
    if (Pl && Pl.strike) {
      var parts = ui.result.querySelectorAll('.r-keys, .fg, .said');
      Array.prototype.forEach.call(parts, function (n, i) { n.classList.add('p-fl'); Pl.strike(n, i * 70); });
    }
  }
  // the figures: the length at once, the first sound when it sounds, the render's time when it is done
  function figures(item) {
    var Pl = P(), done = item.render != null;
    [['f-aud', sec(item.dur), 's'], ['f-fst', item.first == null ? '-.--' : sec(item.first), 's'],
      ['f-ren', done ? sec(item.render) : '-.--', 's'], ['f-rtf', done ? (item.render / Math.max(1, item.dur)).toFixed(2) : '-.--', '×']].forEach(function (f) {
      var n = $(f[0]);
      if (!n) return;
      if (Pl && Pl.num) Pl.num(n, f[1], f[2]);
      else n.textContent = f[1] + ' ' + f[2];
    });
  }
  function note(item) {
    var n = $('note');
    if (!n) return;
    var t = item.cut ? 'Cut short: the render stopped here' :
      item.render == null ? 'The rest is still being made' :
      item.render < item.dur ? 'Rendered faster than it plays' : 'Rendered slower than it plays';
    if (item.waited > 50) t += ' · waited ' + sec(item.waited, 1) + ' s in line';
    if (item.held > 50) t += ' · the sound waited ' + sec(item.held, 1) + ' s for the render';
    n.textContent = t;
  }
  // the WAV is there when the render is whole
  function keys() {
    var a = $('dl');
    if (!a || !current) return;
    var ok = current.done && !current.cut;
    a.classList.toggle('off', !ok);
    a.setAttribute('aria-disabled', ok ? 'false' : 'true');
  }
  function buttons() {
    var b = $('play');
    if (!b) return;
    var playing = !!(pl && pl.item === current && pl.state !== 'idle');
    b.classList.toggle('is-on', playing);
    b.setAttribute('aria-label', playing ? 'Pause' : 'Play');
    b.querySelector('.lb').textContent = playing ? 'Pause' : 'Play';
  }
  ui.result.addEventListener('click', function (ev) {
    var t = ev.target;
    if (t.closest('#play')) return toggle();
    if (t.closest('#fx')) return setEffect(!effect);
    var a = t.closest('#dl'), sc = t.closest('.sc');
    if (a) {
      // what the switch says, made here so the link has it before the browser follows it
      var it = current, k = effect ? 'wet' : 'dry';
      if (!it || !it.done || it.cut) { ev.preventDefault(); return; }
      if (!it.urls[k]) it.urls[k] = URL.createObjectURL(wav(it.bytes, 4, effect ? 2 : 0, it.frames, it.rate));
      a.href = it.urls[k];
      paintEffect();
    } else if (sc && pl) {
      // a tap on the pitch line moves the play head there
      seek((ev.clientX - sc.getBoundingClientRect().left + sc.scrollLeft) / +sc.dataset.pps * 1000);
    }
  });

  // where the sound is: the time, the playhead on the pitch line (the line pages along with it), and how
  // far the sound has arrived (the lit stretch of the floor)
  function head() {
    if (!current || !pl || pl.item !== current) return;
    var R = au.ctx.sampleRate, t = Math.min(current.dur, where() / R * 1000), pos = $('pos');
    var ph = document.querySelector('#pitch .ph'), bf = document.querySelector('#pitch .bf'), sc = document.querySelector('#pitch .sc');
    if (pos) pos.textContent = sec(t, 1) + ' / ' + sec(current.dur, 1) + ' s';
    if (!ph || !sc) return;
    var pps = +sc.dataset.pps, x = Math.round(t / 1000 * pps);
    ph.setAttribute('transform', 'translate(' + x + ' 0)');
    if (bf) bf.setAttribute('x2', (current.done && !current.cut ? current.dur / 1000 : pl.have / R) * pps);
    if (pl.state === 'running' && (x > sc.scrollLeft + sc.clientWidth - 24 || x < sc.scrollLeft)) sc.scrollLeft = Math.max(0, x - 24);
  }

  // ── the pitch line ──────────────────────────────────────────────────────────────────────────────
  // Words from the phones: a run of phones with the same word is one word, unless the run is that
  // word said again and again ("Dai-sy, Dai-sy"), which is split by its repeats.
  function wordsOf(phones) {
    var runs = [], cur = null;
    phones.forEach(function (p) {
      if (!p.word) { cur = null; return; }
      if (cur && cur.word === p.word && p.start_ms - cur.end < 40) { cur.ph.push(p); cur.end = p.start_ms + p.dur_ms; }
      else { cur = { word: p.word, end: p.start_ms + p.dur_ms, ph: [p] }; runs.push(cur); }
    });
    var out = [];
    runs.forEach(function (r) {
      var n = r.ph.length, per = n;
      for (var k = 1; k < n; k++) {
        if (n % k) continue;
        var ok = true;
        for (var j = k; j < n && ok; j++) ok = r.ph[j].symbol === r.ph[j - k].symbol;
        if (ok && r.ph.slice(0, k).some(function (p) { return /[AEIOU]/.test(p.symbol.charAt(0)); })) { per = k; break; }
      }
      for (var s = 0; s < n; s += per) {
        var ps = r.ph.slice(s, s + per), last = ps[ps.length - 1];
        out.push({ word: r.word, start: ps[0].start_ms, end: last.start_ms + last.dur_ms, sung: ps.some(function (p) { return p.sung; }) });
      }
    });
    return out;
  }

  var GRID = [40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 250, 300, 350, 400, 500, 600, 800, 1000];

  function draw(item) {
    var fig = $('pitch');
    if (!fig) return;
    var W = fig.clientWidth || 320, phone = W < 560;
    lastWidth = W;
    var dur = Math.max(1, item.dur), pps = Math.max(W / (dur / 1000), phone ? 80 : 90);
    var width = Math.max(W, Math.ceil(dur / 1000 * pps)), plotH = phone ? 128 : 176, top = 8, base = top + plotH;
    var rowH = 15, rows = 3;
    var f0 = item.f0, step = 1000 / item.f0Rate;

    // which frames sound: inside a phone
    var on = new Uint8Array(f0.length);
    item.phones.forEach(function (p) {
      var a = Math.max(0, Math.floor(p.start_ms / step)), b = Math.min(f0.length, Math.ceil((p.start_ms + p.dur_ms) / step));
      for (var i = a; i < b; i++) on[i] = 1;
    });
    var lo = Infinity, hi = 0;
    for (var i = 0; i < f0.length; i++) if (on[i] && f0[i] > 20) { lo = Math.min(lo, f0[i]); hi = Math.max(hi, f0[i]); }
    if (!(hi > 0)) { lo = 80; hi = 160; }
    lo /= Math.pow(2, 1.5 / 12); hi *= Math.pow(2, 1.5 / 12);
    var span = 12 * Math.log2(hi / lo);
    if (span < 9) { var mid = Math.sqrt(lo * hi); lo = mid / Math.pow(2, 4.5 / 12); hi = mid * Math.pow(2, 4.5 / 12); span = 9; }
    var y = function (f) { return top + (1 - 12 * Math.log2(f / lo) / span) * plotH; };
    var x = function (ms) { return ms / 1000 * pps; };

    // the line, broken where nothing sounds; one point a pixel at most
    var d = '', pen = false, lastX = -1;
    for (i = 0; i < f0.length; i++) {
      if (!on[i] || !(f0[i] > 20)) { pen = false; continue; }
      var px = x(i * step);
      if (pen && px - lastX < 1 && on[i + 1]) continue;
      d += (pen ? 'L' : 'M') + px.toFixed(1) + ' ' + y(f0[i]).toFixed(1);
      pen = true; lastX = px;
    }
    var grid = GRID.filter(function (g) { return g > lo && g < hi; });
    if (grid.length > 4) grid = grid.filter(function (g, k) { return k % 2 === 0; });

    // sung stretches, as one dotted band along the floor of the plot
    var sung = [], s0 = null;
    item.phones.forEach(function (p) {
      if (!p.sung) return;
      var a = p.start_ms, b = p.start_ms + p.dur_ms;
      if (s0 && a - s0[1] < 300) s0[1] = b; else { s0 = [a, b]; sung.push(s0); }
    });

    // words, each on the first of three rows where it does not run into the one before
    var words = wordsOf(item.phones), ends = [-1e9, -1e9, -1e9], cw = 6.1, used = 1;
    var wsvg = words.map(function (w) {
      var wx = x(w.start), len = Array.from(w.word).length * cw, r = 0;
      while (r < rows - 1 && ends[r] > wx - 6) r++;
      if (ends[r] > wx - 6) r = ends.indexOf(Math.min.apply(null, ends));
      ends[r] = wx + len;
      used = Math.max(used, r + 1);
      var wy = base + 14 + r * rowH;
      return '<line class="wt" x1="' + wx.toFixed(1) + '" x2="' + wx.toFixed(1) + '" y1="' + (base + 1) + '" y2="' + (wy - 9) + '"/>' +
        '<text class="w' + (w.sung ? ' sg' : '') + '" x="' + (wx + 3).toFixed(1) + '" y="' + wy + '">' + esc(w.word) + '</text>';
    }).join('');
    var H = base + 14 + used * rowH + 12;
    var secs = '', every = pps < 50 ? 2 : 1;
    for (var t = every; t * 1000 < dur; t += every) secs += '<line class="st" x1="' + x(t * 1000) + '" x2="' + x(t * 1000) + '" y1="' + (base - 3) + '" y2="' + (base + 3) + '"/><text class="sl" x="' + (x(t * 1000) + 3) + '" y="' + (H - 4) + '">' + t + ' s</text>';

    var svg = '<svg class="plot" width="' + width + '" height="' + H + '" viewBox="0 0 ' + width + ' ' + H + '" role="img" aria-label="' +
      esc('Pitch from ' + Math.round(lo) + ' to ' + Math.round(hi) + ' Hz over ' + sec(dur, 1) + ' s: ' + words.map(function (w) { return w.word; }).join(' ')) + '">' +
      '<defs><pattern id="sgdots" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="2" height="2"/></pattern></defs>' +
      grid.map(function (g) { return '<line class="gr" x1="0" x2="' + width + '" y1="' + y(g).toFixed(1) + '" y2="' + y(g).toFixed(1) + '"/>'; }).join('') +
      '<line class="bs" x1="0" x2="' + width + '" y1="' + base + '" y2="' + base + '"/>' +
      '<line class="bf" x1="0" x2="0" y1="' + base + '" y2="' + base + '"/>' +
      sung.map(function (s) { return '<rect class="sb" x="' + x(s[0]).toFixed(1) + '" y="' + (base - 8) + '" width="' + Math.max(2, x(s[1]) - x(s[0])).toFixed(1) + '" height="6" fill="url(#sgdots)"/>'; }).join('') +
      secs + '<path class="ln" d="' + d + '"/>' + wsvg +
      '<line class="ph" x1="0.5" x2="0.5" y1="' + top + '" y2="' + base + '"/></svg>';
    var yax = grid.map(function (g) { return '<span style="top:' + (y(g) - 6).toFixed(1) + 'px">' + g + ' Hz</span>'; }).join('');
    fig.innerHTML = '<div class="sc" data-pps="' + pps.toFixed(3) + '">' + svg + '</div><div class="yax" aria-hidden="true">' + yax + '</div>' +
      '<figcaption class="lg"><span class="lg-l"><i class="sw-ln"></i>Pitch</span>' + (sung.length ? '<span class="lg-s"><i class="sw-sg"></i>Sung</span>' : '') +
      '<span class="lg-m">' + (width > W ? 'Swipe along · tap to jump' : 'Tap the line to jump') + '</span></figcaption>';
    head();
  }
  var redraw = 0;
  window.addEventListener('resize', function () {
    clearTimeout(redraw);
    redraw = setTimeout(function () {
      var fig = $('pitch');
      if (current && fig && Math.abs(fig.clientWidth - lastWidth) > 1) draw(current);
    }, 150);
  });

  // ── this visit's renders ────────────────────────────────────────────────────────────────────────
  function drawList() {
    ui.hist.hidden = !list.length;
    ui.history.innerHTML = list.map(function (it) {
      var t = it.text.replace(/<[^>]*>/g, ' ').replace(/\s+/g, ' ').trim();
      return '<li><button type="button" class="h" data-id="' + it.id + '"' + (it === current ? ' aria-current="true"' : '') + '>' +
        '<span class="h-n">' + String(it.id).padStart(2, '0') + '</span><span class="h-t">' + esc(t) + '</span>' +
        '<span class="h-f">' + sec(it.dur, 1) + ' s · ' + sec(it.render, 1) + ' s</span></button></li>';
    }).join('');
  }
  ui.history.addEventListener('click', function (ev) {
    var b = ev.target.closest('.h');
    if (!b) return;
    var it = list.filter(function (x) { return x.id === +b.dataset.id; })[0];
    if (!it) return;
    hideFault();
    show(it, false);
  });

  // for test/page.js and a console: the graph, and where the player is
  window.tract = {
    audio: function () { return au; },
    look: function () {
      if (!pl) return null;
      var R = au.ctx.sampleRate, it = pl.item;
      return { state: pl.state, pos: where() / R, have: pl.have / R, total: pl.n / R, arrived: it.got >> 2, frames: it.frames, done: it.done, cut: it.cut,
        under: it.under, held: it.held, first: it.first, pace: it.done ? null : pace(it), effect: effect, rate: R, context: au.ctx.state, pieces: pl.src.length };
    }
  };
})();
