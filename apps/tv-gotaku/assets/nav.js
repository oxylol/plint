// Gotaku on the TV: the remote's keys, handed over by Main.java as __plint.key(name, repeat).
// On gotaku's pages the arrows move a focus ring between links and buttons (nearest one that way) and OK
// clicks. An episode's player is opened as the whole page: OK pauses, the side arrows seek, up skips an
// intro when the player offers it. Injected into every page the app shows; a second run does nothing.
(function () {
  if (window.__plint) return;
  var bridge = window.PlintTV || { mode: function () {}, playing: function () {}, get: function () { return ''; }, put: function () {} };
  // the site empties sessionStorage as it loads, so what must outlive a page is kept by the app
  var store = {
    get: function (k) { return bridge.get(k) || null; },
    set: function (k, v) { bridge.put(k, String(v)); },
    del: function (k) { bridge.put(k, ''); }
  };
  var player = /(^|\.)gotakuplay\.nl$/.test(location.hostname);
  window.__plint = player ? playerMode() : pageMode();

  // ---------------------------------------------------------------- gotaku's own pages
  function pageMode() {
    var RING = 'plint-ring';
    var css = document.createElement('style');
    css.textContent = '.plint-box{position:fixed;z-index:2147483646;pointer-events:none;display:none;' +
      'border:3px solid #e4f8ea;box-shadow:0 0 0 4px rgba(15,14,17,.9),inset 0 0 0 2px rgba(15,14,17,.6)}' +
      '.plint-play{position:absolute;z-index:5;display:flex;align-items:center;justify-content:center;' +
      'background:#000;color:#e4f8ea;font:600 22px/1 monospace;letter-spacing:.2em;pointer-events:none}' +
      '.plint-play{position:fixed;z-index:2147483645}.plint-play span{padding:12px 18px}' +
      '.plint-play.on span{background:#e4f8ea;color:#0f0e11}';
    (document.head || document.documentElement).appendChild(css);
    // the ring is a box of its own laid over what has focus, so the site's styles are left alone
    var box = document.createElement('div');
    box.className = 'plint-box';
    function place() {
      if (!box.isConnected && document.body) document.body.appendChild(box);
      if (!current || !document.contains(current)) { box.style.display = 'none'; return; }
      var r = current.getBoundingClientRect(), pad = current.tagName === 'IFRAME' ? -3 : 4;
      box.style.display = 'block';
      box.style.left = (r.left - pad) + 'px'; box.style.top = (r.top - pad) + 'px';
      box.style.width = (r.width + 2 * pad) + 'px'; box.style.height = (r.height + 2 * pad) + 'px';
    }
    addEventListener('scroll', place, true);
    addEventListener('resize', place);
    setInterval(place, 300);

    var STD = 'a[href],button,input,select,textarea,iframe[data-plint-src],[tabindex]:not([tabindex="-1"]),[role=button],[role=link],[role=tab],[role=option]';
    var cache = null, current = null, lastRect = null;
    new MutationObserver(function () { cache = null; }).observe(document.documentElement, { childList: true, subtree: true });

    function pointer(e) { return getComputedStyle(e).cursor === 'pointer'; }
    function fixed(e) {
      for (var a = e; a && a.nodeType === 1; a = a.parentElement) { var p = getComputedStyle(a).position; if (p === 'fixed' || p === 'sticky') return true; }
      return false;
    }

    function candidates() {
      if (!cache) {
        var std = Array.prototype.slice.call(document.querySelectorAll(STD));
        // a card (a clickable box around a picture and one title link) is one stop, not two: its link is
        // reached through it, and the small buttons on it (Save) are left out
        var cards = new Set();
        std.forEach(function (e) {
          if (e.tagName !== 'A') return;
          var href = e.getAttribute('href');
          // the pointer is inherited, so the card is the outermost box that still shows it
          var top = null;
          for (var a = e.parentElement, i = 0; a && a !== document.body && i < 5; a = a.parentElement, i++) {
            if (pointer(a)) top = a; else if (top) break;
          }
          for (a = top; a; a = null) {
            var links = a.querySelectorAll('a[href]'), same = true;
            for (var j = 0; j < links.length; j++) if (links[j].getAttribute('href') !== href) same = false;
            if (same) { a.__plintGo = e; cards.add(a); }
            break;
          }
        });
        std = std.filter(function (e) {
          for (var a = e; a; a = a.parentElement) if (cards.has(a)) return false;
          return true;
        });
        var seen = new Set(std.concat(Array.from(cards)));
        // other clickable boxes with no link in them: the outermost of each
        var extra = [];
        var all = document.body ? document.body.querySelectorAll('div,li,img,span,article') : [];
        for (var i = 0; i < all.length; i++) {
          var e = all[i];
          if (cards.has(e) || !pointer(e)) continue;
          var p = e.parentElement, inside = false;
          while (p && p !== document.body) { if (seen.has(p) || pointer(p)) { inside = true; break; } p = p.parentElement; }
          if (inside || e.querySelector(STD)) continue;
          extra.push(e);
        }
        cache = std.concat(Array.from(cards), extra).filter(function (e) { return !e.disabled && !e.closest('[aria-hidden=true],[inert]'); });
        cache.forEach(function (e) { e.__plintFixed = fixed(e); });
      }
      return cache.filter(shown);
    }

    function shown(e) {
      var r = e.getBoundingClientRect();
      if (r.width < 4 || r.height < 4) return false;
      if (r.right < 0 || r.left > innerWidth) return false;   // off to the side: a slide not in view
      for (var a = e; a && a.nodeType === 1; a = a.parentElement) {
        var s = getComputedStyle(a);
        if (s.display === 'none' || s.visibility === 'hidden' || +s.opacity < 0.05 || (a === e && s.pointerEvents === 'none')) return false;
        if (a !== e && (s.overflowX === 'hidden' || s.overflowX === 'clip') && a.scrollWidth <= a.clientWidth + 1) {
          var ar = a.getBoundingClientRect();
          if (r.right <= ar.left + 2 || r.left >= ar.right - 2) return false;   // pushed out of a carousel
        }
      }
      return true;
    }

    function score(a, b, dir) {
      var acx = (a.left + a.right) / 2, acy = (a.top + a.bottom) / 2, bcx = (b.left + b.right) / 2, bcy = (b.top + b.bottom) / 2;
      var main, side, drift;
      if (dir === 'down' || dir === 'up') {
        if (dir === 'down' ? !(bcy > acy + 1 && b.top > a.top) : !(bcy < acy - 1 && b.bottom < a.bottom)) return -1;
        main = dir === 'down' ? b.top - a.bottom : a.top - b.bottom;
        side = Math.max(0, b.left - a.right, a.left - b.right);
        drift = Math.abs(bcx - acx);
      } else {
        if (dir === 'right' ? !(bcx > acx + 1 && b.left > a.left) : !(bcx < acx - 1 && b.right < a.right)) return -1;
        main = dir === 'right' ? b.left - a.right : a.left - b.right;
        side = Math.max(0, b.top - a.bottom, a.top - b.bottom);
        drift = Math.abs(bcy - acy);
      }
      return Math.max(0, main) + side * 3 + drift * 0.1;
    }

    function focus(e) {
      if (current) current.classList.remove(RING);
      current = e;
      e.classList.add(RING);
      if (e.tabIndex < 0 && !/^(A|BUTTON|INPUT|SELECT|TEXTAREA|IFRAME)$/.test(e.tagName)) e.setAttribute('tabindex', '-1');
      if (e.tagName === 'IFRAME') { if (document.activeElement && document.activeElement.blur) document.activeElement.blur(); }
      else e.focus({ preventScroll: true });
      var r = e.getBoundingClientRect();
      if (r.top < 70 || r.bottom > innerHeight - 10 || r.left < 0 || r.right > innerWidth)
        e.scrollIntoView({ block: r.height > innerHeight * 0.7 ? 'start' : 'center', inline: 'nearest', behavior: 'instant' });
      lastRect = e.getBoundingClientRect();
      place();
      placeSign();
      report();
    }

    function report() {
      var t = current && current.tagName;
      var typing = (t === 'INPUT' && !/^(button|submit|checkbox|radio|range)$/i.test(current.type)) || t === 'TEXTAREA';
      bridge.mode(typing ? 'input' : 'page');
    }

    function first() {
      var list = candidates();
      var frame = list.filter(function (e) { return e.tagName === 'IFRAME'; })[0];
      if (frame) return frame;
      var below = list.filter(function (e) { var r = e.getBoundingClientRect(); return r.top >= 70 && r.top < innerHeight; });
      return below[0] || list[0];
    }

    function move(dir) {
      // what had focus may have gone (a slide that turned): go on from where it was
      var gone = !current || !document.contains(current) || !shown(current);
      if (gone && !lastRect) { var f = first(); if (f) focus(f); return; }
      var a = gone ? lastRect : current.getBoundingClientRect(), best = null, bestScore = Infinity, list = candidates();
      // the bar pinned to the top of the screen is reached only from the top of the page, or across within it
      var pinnedOk = (!gone && current.__plintFixed) || scrollY < 40;
      [false, true].forEach(function (pinnedPass) {
        if (best || (pinnedPass && !pinnedOk && dir !== 'up')) return;
        list.forEach(function (e) {
          if (current && (e === current || current.contains(e) || e.contains(current))) return;
          if (!!e.__plintFixed !== pinnedPass && !pinnedOk) return;
          var s = score(a, e.getBoundingClientRect(), dir);
          if (s >= 0 && s < bestScore) { best = e; bestScore = s; }
        });
      });
      // nothing near that way: scroll, so a page of text can still be read
      if (best && bestScore < innerHeight * 1.5) focus(best);
      else if (dir === 'down' || dir === 'up') scrollBy({ top: (dir === 'down' ? 1 : -1) * innerHeight * 0.6, behavior: 'instant' });
      else if (best) focus(best);
    }

    // choosing an episode (or a title's watch button) opens its player as the whole page
    var OPENED = 'plint-opened', OK = 'plint-ok';
    var back = store.get(OPENED) === location.pathname;   // here again with Back from the player
    store.del(OPENED);
    if (back) store.del(OK);
    var shownAt = '', stale = false;
    // the page's own copy of the player would play behind the menus: it is kept blank, with a PLAY sign
    // laid over it (outside the page's own tree, which the site redraws as it likes)
    var sign = document.createElement('div');
    sign.className = 'plint-play';
    sign.innerHTML = '<span>OK \u25b6 PLAY</span>';
    function frame() { return document.querySelector('iframe[data-plint-src]'); }
    function placeSign() {
      var f = frame();
      if (!f || !document.contains(f)) { sign.style.display = 'none'; return; }
      if (!sign.isConnected) document.body.appendChild(sign);
      var r = f.getBoundingClientRect();
      sign.style.display = 'flex';
      sign.style.left = r.left + 'px'; sign.style.top = r.top + 'px'; sign.style.width = r.width + 'px'; sign.style.height = r.height + 'px';
      sign.classList.toggle('on', f === current);
    }
    addEventListener('scroll', placeSign, true);
    setInterval(function () {
      placeSign();
      var f = document.querySelector('iframe[src*="gotakuplay.nl"]');
      if (!f) return;
      var src = f.src;
      // another episode on the same page: the site tells its player by message, not by a new address, and
      // the blank copy cannot hear it; a reload hands out the new episode's player
      if (shownAt && shownAt !== location.href) {
        shownAt = location.href;
        if (Date.now() - +(store.get(OK) || 0) < 12000) { location.reload(); return; }
        stale = true;
      }
      if (f.getAttribute('data-plint-src') !== src) {
        f.setAttribute('data-plint-src', src);
        shownAt = location.href; stale = false;
        try { f.contentWindow.location.replace('about:blank'); } catch (e) {}   // replace: no step in Back's history
        cache = null;
        var asked = +(store.get(OK) || 0);
        if (Date.now() - asked < 12000) { open(f); return; }
      }
      if (current == null || !document.contains(current)) {
        var next = back && document.querySelector('[aria-label="Next episode"]');
        back = false;
        focus(next && shown(next) ? next : f);
      }
    }, 400);

    function open(f) {
      if (stale) { store.set(OK, String(Date.now())); location.reload(); return; }
      store.del(OK);
      store.set(OPENED, location.pathname);
      location.href = f.getAttribute('data-plint-src').replace('autoplay=false', 'autoplay=true');
    }

    function ok() {
      if (!current || !document.contains(current)) { var f = first(); if (f) focus(f); return; }
      if (current.tagName === 'IFRAME') { open(current); return; }
      store.set(OK, String(Date.now()));
      (current.__plintGo || current).click();
      setTimeout(report, 300);
    }

    document.addEventListener('focusin', function (e) {
      if (e.target !== current && e.target.nodeType === 1 && e.target !== document.body) {
        if (current) current.classList.remove(RING);
        current = e.target; current.classList.add(RING);
      }
      report();
    });

    return {
      key: function (k) {
        if (k === 'ok') ok();
        else if (k === 'playpause') { if (current && current.tagName === 'IFRAME') open(current); }
        else move(k);
      },
      pause: function () {}
    };
  }

  // ---------------------------------------------------------------- the player, as the whole page
  function playerMode() {
    bridge.mode('player');
    var bar = document.createElement('div');
    bar.style.cssText = 'position:fixed;left:40px;right:40px;bottom:64px;z-index:2147483647;display:none;white-space:nowrap;' +
      'font:600 15px/1 monospace;color:#e4f8ea;background:rgba(15,14,17,.88);padding:14px 18px;letter-spacing:.06em;' +
      'clip-path:polygon(10px 0,100% 0,100% calc(100% - 10px),calc(100% - 10px) 100%,0 100%,0 10px)';
    bar.innerHTML = '<div style="display:flex;justify-content:space-between"><span></span><span></span></div>' +
      '<div style="margin-top:12px;height:6px;background:rgba(228,248,234,.2)"><div style="height:100%;width:0;background:#e4f8ea"></div></div>';
    var hideAt = 0, userPaused = false, kicked = false, ending = false;
    function attach() { if (!bar.isConnected && document.body) document.body.appendChild(bar); }
    function video() { return document.querySelector('video'); }
    function mp() { return document.querySelector('media-player'); }
    function clock(s) {
      s = Math.max(0, Math.floor(s || 0));
      var h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60, x = s % 60;
      return (h ? h + ':' + (m < 10 ? '0' : '') : '') + m + ':' + (x < 10 ? '0' : '') + x;
    }
    function show(ms) { hideAt = Date.now() + (ms || 3500); draw(); }
    function draw() {
      attach();
      var v = video();
      var on = v && (v.paused || Date.now() < hideAt);
      bar.style.display = on ? 'block' : 'none';
      if (!v) return;
      var spans = bar.querySelectorAll('span');
      spans[0].textContent = (v.paused ? 'PAUSED' : 'PLAYING') + '  ' + clock(v.currentTime) + ' / ' + clock(v.duration);
      spans[1].textContent = 'OK pause · ◀▶ 10 s · ▲ skip intro · BACK episodes';
      bar.lastChild.firstChild.style.width = (v.duration ? 100 * v.currentTime / v.duration : 0) + '%';
    }
    function toggle() {
      var v = video(); if (!v) return;
      if (v.paused) { userPaused = false; v.play(); } else { userPaused = true; v.pause(); }
      show();
    }
    function seek(by) {
      var v = video(); if (!v || !v.duration) return;
      v.currentTime = Math.max(0, Math.min(v.duration - 1, v.currentTime + by));
      show();
    }
    function skip() {
      var b = Array.prototype.filter.call(document.querySelectorAll('button,[role=button]'), function (e) {
        return /^\s*skip/i.test(e.textContent) && e.getBoundingClientRect().width > 0;
      })[0];
      if (b) b.click();
      show();
    }
    setInterval(function () {
      var v = video();
      draw();
      if (!v) return;
      bridge.playing(!v.paused);
      // the page asks to play on its own; if the stick held it back, ask once more
      if (!kicked && v.paused && !userPaused && v.readyState >= 2) { kicked = true; v.play(); }
      if (v.ended && !ending) { ending = true; bridge.playing(false); history.back(); }
    }, 500);
    return {
      key: function (k, repeat) {
        if (k === 'ok' || k === 'playpause') { if (!repeat) toggle(); }
        else if (k === 'left' || k === 'right') seek((k === 'left' ? -1 : 1) * (repeat > 8 ? 30 : 10));
        else if (k === 'up') skip();
        else show();
      },
      pause: function () { var v = video(); if (v && !v.paused) { userPaused = true; v.pause(); } }
    };
  }
})();
