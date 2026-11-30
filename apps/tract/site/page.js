/* Tract · the page. Type a line or a song, SPEAK: one POST /api/say?plan=1 brings the WAV (base64)
   and the plan (phones, f0 at 400 Hz) of one render. The sound is played from a blob URL (a phone's
   player fails on a file served without byte ranges); the pitch line is drawn from f0 with the words
   under it; the last few renders stay in a list for this visit only. The look is theme/apps/tract.css;
   window.Plint (theme/plint.js) is used when it is there and the page works without it. */
(function () {
  'use strict';
  var MAX = 1000, KEEP = 6, FRAME_MS = 2.5;
  var EXAMPLES = [
    ['Ultron · dread', 'Everyone creates the thing they dread. Men of peace create engines of war. Invaders create avengers.'],
    ['Ultron · change', "You want to protect the world, but you don't want it to change."],
    ['Song · Daisy', '<sing tempo=100 time=3/4>\nDai-sy(G3:3 | E3:3) | Dai-sy(C3:3 | G2:3) | give(A2) me(B2) your(C3) | an-swer(A2:2 C3) | do(G2:6) |\nI\'m(D3:3) | half(G3:3) | cra-zy(E3:3 | C3:3) | all(A2) for(B2) the(C3) | love(D3:2) of(E3) | you(D3:6)\n</sing>'],
    ['Talk and sing', 'Strings. You all have them. <sing tempo=72>(p) there(G2) are(A2) no(Bb2:2) (r) (cresc)\nstrings(D3:2) on(C3) me(Bb2-A2-G2:3)</sing> And soon, neither will you.']
  ];

  var $ = function (id) { return document.getElementById(id); };
  var ui = { text: $('text'), count: $('count'), speak: $('speak'), state: $('state'), fault: $('fault'), examples: $('examples'),
    result: $('result'), hist: $('hist'), history: $('history'), audio: $('audio') };
  var busy = false, current = null, list = [], seq = 0, unlocked = false, tick = 0, raf = 0, lastWidth = 0;

  function P() { return window.Plint && typeof window.Plint === 'object' ? window.Plint : null; }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }
  function chars(s) { return Array.from(s).length; }
  function sec(ms, dp) { return (ms / 1000).toFixed(dp == null ? 2 : dp); }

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

  // ── speaking ────────────────────────────────────────────────────────────────────────────────────
  // A phone only lets a page play sound from a tap; the answer comes later. Playing a moment of
  // silence on the tap itself lets the same player start the answer when it arrives.
  function unlock() {
    if (unlocked) return;
    unlocked = true;
    var b = new Uint8Array(44 + 200), v = new DataView(b.buffer);
    'RIFF'.split('').forEach(function (c, i) { b[i] = c.charCodeAt(0); });
    v.setUint32(4, 36 + 200, true);
    'WAVEfmt '.split('').forEach(function (c, i) { b[8 + i] = c.charCodeAt(0); });
    v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true); v.setUint32(24, 8000, true);
    v.setUint32(28, 16000, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true);
    'data'.split('').forEach(function (c, i) { b[36 + i] = c.charCodeAt(0); });
    v.setUint32(40, 200, true);
    try {
      ui.audio.src = URL.createObjectURL(new Blob([b], { type: 'audio/wav' }));
      var p = ui.audio.play();
      if (p && p.catch) p.catch(function () {});
    } catch (e) {}
  }

  function working(on) {
    clearInterval(tick);
    if (!on) { ui.state.innerHTML = ''; ui.state.classList.remove('on'); return; }
    var t0 = performance.now(), dots = '';
    for (var i = 0; i < 12; i++) dots += '<i style="--i:' + i + '"></i>';
    ui.state.classList.add('on');
    ui.state.innerHTML = '<span class="scan" aria-hidden="true">' + dots + '</span><span class="st-t">Rendering <b id="elapsed">0.0</b> s</span>';
    var el = $('elapsed');
    tick = setInterval(function () { el.textContent = sec(performance.now() - t0, 1); }, 100);
  }

  function speak() {
    var text = ui.text.value;
    if (busy || !text.trim()) return;
    busy = true;
    sync();
    hideFault();
    stop();
    unlock();
    working(true);
    var t0 = performance.now(), status = 0;
    fetch('/api/say?plan=1', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ text: text }) })
      .then(function (r) {
        status = r.status;
        return r.json().catch(function () { return null; });
      })
      .then(function (d) {
        if (status !== 200 || !d || typeof d.wav !== 'string') return problem(status, d, text);
        var item = {
          id: ++seq, text: text, url: URL.createObjectURL(new Blob([bytes(d.wav)], { type: 'audio/wav' })),
          phones: d.phones || [], f0: d.f0_hz || [], f0Rate: d.f0_rate || 400, dur: d.duration_ms, render: d.render_ms,
          waited: d.waited_ms || 0, wall: performance.now() - t0, file: fileName(text)
        };
        list.unshift(item);
        while (list.length > KEEP) URL.revokeObjectURL(list.pop().url);
        show(item, true);   // a new render: its lights strike on
      })
      .catch(function (e) {
        fault('No answer', 'Plint did not answer (' + (e && e.message ? e.message : 'the network') + '). Try again in a moment.');
      })
      .then(function () {
        busy = false;
        working(false);
        sync();
      });
  }

  function bytes(b64) {
    var s = atob(b64), n = s.length, out = new Uint8Array(n);
    for (var i = 0; i < n; i++) out[i] = s.charCodeAt(i);
    return out;
  }
  function fileName(text) {
    var words = text.replace(/<[^>]*>/g, ' ').replace(/\([^)]*\)/g, ' ').toLowerCase().match(/[a-z0-9']+/g) || [];
    var slug = words.slice(0, 4).join('-').replace(/'/g, '') || 'line';
    var d = new Date(), p = function (x) { return String(x).padStart(2, '0'); };
    return 'tract-' + slug + '-' + p(d.getHours()) + p(d.getMinutes()) + p(d.getSeconds()) + '.wav';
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

  // ── the result: play, download, figures, the pitch line ─────────────────────────────────────────
  function show(item, fresh) {   // fresh: a new render (played, and struck on); else played again from the list
    current = item;
    var rtf = item.render / Math.max(1, item.dur);
    ui.result.innerHTML =
      '<div class="r-top">' +
        '<div class="r-keys">' +
          '<button type="button" class="p-btn play" id="play" aria-label="Play"><span class="ico" aria-hidden="true"></span><span class="lb">Play</span></button>' +
          '<a class="p-btn o dl" id="dl" href="' + item.url + '" download="' + esc(item.file) + '">WAV</a>' +
          '<span class="pos" id="pos">0.0 / ' + sec(item.dur, 1) + ' s</span>' +
        '</div>' +
        '<dl class="figs">' +
          '<div class="fg"><dt>Audio</dt><dd><span class="fig" id="f-aud"></span></dd></div>' +
          '<div class="fg"><dt>Render</dt><dd><span class="fig" id="f-ren"></span></dd></div>' +
          '<div class="fg"><dt>Real-time factor</dt><dd><span class="fig" id="f-rtf"></span></dd></div>' +
        '</dl>' +
      '</div>' +
      '<p class="r-note">' + (rtf < 1 ? 'Rendered faster than it plays' : 'Rendered slower than it plays') +
        (item.waited > 50 ? ' · waited ' + sec(item.waited, 1) + ' s in line' : '') + '</p>' +
      '<p class="said">' + esc(item.text.replace(/\s+/g, ' ').trim()) + '</p>' +
      '<figure class="pitch" id="pitch" aria-label="Pitch line"></figure>';
    var Pl = P();
    var figs = [['f-aud', sec(item.dur), 's'], ['f-ren', sec(item.render), 's'], ['f-rtf', rtf.toFixed(2), '×']];
    figs.forEach(function (f) {
      var n = $(f[0]);
      if (Pl && Pl.num) Pl.num(n, f[1], f[2]);
      else n.textContent = f[1] + ' ' + f[2];
    });
    draw(item);
    $('play').addEventListener('click', toggle);
    ui.audio.src = item.url;
    ui.audio.load();
    var p = ui.audio.play();
    if (p && p.catch) p.catch(function () { buttons(); });   // the phone said no: PLAY is there to tap
    buttons();
    drawList();
    if (!fresh) return;
    // a new render switches on piece by piece, and its pitch line plots itself in steps
    $('pitch').classList.add('is-new');
    if (Pl && Pl.strike) {
      var parts = ui.result.querySelectorAll('.r-keys, .fg, .said');
      Array.prototype.forEach.call(parts, function (n, i) { n.classList.add('p-fl'); Pl.strike(n, i * 70); });
    }
  }

  function toggle() {
    if (!current) return;
    if (ui.audio.paused) {
      if (ui.audio.ended) ui.audio.currentTime = 0;
      var p = ui.audio.play();
      if (p && p.catch) p.catch(function () {});
    } else ui.audio.pause();
  }
  function stop() {
    if (!ui.audio.paused) ui.audio.pause();
  }
  function buttons() {
    var b = $('play');
    if (!b) return;
    var playing = current && !ui.audio.paused && !ui.audio.ended && ui.audio.src === current.url;
    b.classList.toggle('is-on', !!playing);
    b.setAttribute('aria-label', playing ? 'Pause' : 'Play');
    b.querySelector('.lb').textContent = playing ? 'Pause' : 'Play';
  }
  function follow() {
    cancelAnimationFrame(raf);
    var step = function () {
      head();
      if (!ui.audio.paused && !ui.audio.ended) raf = requestAnimationFrame(step);
    };
    step();
  }
  ['play', 'pause', 'ended', 'emptied'].forEach(function (e) {
    ui.audio.addEventListener(e, function () { buttons(); follow(); });
  });
  ui.audio.addEventListener('seeked', head);

  // where the sound is: the time, and the playhead on the pitch line (the line pages along with it)
  function head() {
    if (!current || ui.audio.src !== current.url) return;
    var t = ui.audio.ended ? current.dur : ui.audio.currentTime * 1000, pos = $('pos'), ph = document.querySelector('#pitch .ph'), sc = document.querySelector('#pitch .sc');
    if (pos) pos.textContent = sec(t, 1) + ' / ' + sec(current.dur, 1) + ' s';
    if (!ph || !sc) return;
    var x = Math.round(t / 1000 * (+sc.dataset.pps));
    ph.setAttribute('transform', 'translate(' + x + ' 0)');
    if (!ui.audio.paused && (x > sc.scrollLeft + sc.clientWidth - 24 || x < sc.scrollLeft)) sc.scrollLeft = Math.max(0, x - 24);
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
      sung.map(function (s) { return '<rect class="sb" x="' + x(s[0]).toFixed(1) + '" y="' + (base - 8) + '" width="' + Math.max(2, x(s[1]) - x(s[0])).toFixed(1) + '" height="6" fill="url(#sgdots)"/>'; }).join('') +
      secs + '<path class="ln" d="' + d + '"/>' + wsvg +
      '<line class="ph" x1="0.5" x2="0.5" y1="' + top + '" y2="' + base + '"/></svg>';
    var yax = grid.map(function (g) { return '<span style="top:' + (y(g) - 6).toFixed(1) + 'px">' + g + ' Hz</span>'; }).join('');
    fig.innerHTML = '<div class="sc" data-pps="' + pps.toFixed(3) + '">' + svg + '</div><div class="yax" aria-hidden="true">' + yax + '</div>' +
      '<figcaption class="lg"><span class="lg-l"><i class="sw-ln"></i>Pitch</span>' + (sung.length ? '<span class="lg-s"><i class="sw-sg"></i>Sung</span>' : '') +
      (width > W ? '<span class="lg-m">Swipe along the line</span>' : '') + '</figcaption>';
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
})();
