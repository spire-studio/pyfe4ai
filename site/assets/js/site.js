/* PyFE4AI project page: the theme, the key and the wall of ciphertext, the programs, the diagram of a round, the finder and the
   scheme matrix. No dependencies, no network.
   Everything that plays by itself shares one clock and one Pause button, and stands still under prefers-reduced-motion. */
(function () {
  "use strict";
  /* ---------- shared: the theme, the clock, copy buttons ---------- */
  var C = (function () {
    var root = document.documentElement, reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches, KEY = "pyfe4ai-theme";
    var $ = function (s, e) { return (e || document).querySelector(s); },
        $$ = function (s, e) { return Array.prototype.slice.call((e || document).querySelectorAll(s)); };
    var C = { root: root, $: $, $$: $$, reduce: reduce, paused: reduce };
    C.esc = function (t) {
      return String(t).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; });
    };
    C.clamp = function (x, a, b) { return Math.max(a === undefined ? 0 : a, Math.min(b === undefined ? 1 : b, x)); };
    C.ease = function (x) { x = C.clamp(x); return x < .5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2; };
    C.mix = function (a, b, t) { return a + (b - a) * t; };
    C.sys = function () { return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"; };
    C.dark = function () { return (root.getAttribute("data-theme") || C.sys()) === "dark"; };
    /* the texts below are English; a translated page brings its own in window.PYFE4AI_TEXT, and tr() replaces them wherever they stand */
    var TEXT = window.PYFE4AI_TEXT || {};
    C.tr = function tr(v) {
      if (typeof v === "string") return Object.prototype.hasOwnProperty.call(TEXT, v) ? TEXT[v] : v;
      if (Array.isArray(v)) return v.map(tr);
      if (v && typeof v === "object") { var o = {}; for (var k in v) o[k] = k === "st" ? v[k] : tr(v[k]); return o; } // st: a review status, which also picks a colour
      return v;
    };
    C.fill = function (s, d) { return C.tr(s).replace(/\{(\w+)\}/g, function (_, k) { return d[k]; }); };
    var themed = []; C.ontheme = function (f) { themed.push(f); };
    /* the theme: follow the system, or keep what the visitor chose */
    function themeUI() {
      var v = root.getAttribute("data-theme") || "system", sm = $(".th summary"); if (!sm) return;
      $("use", sm).setAttribute("href", { system: "#i-auto", light: "#i-sun", dark: "#i-moon" }[v]); sm.setAttribute("aria-label", C.fill("Theme: {v}", { v: C.tr(v) }));
      $$("[data-theme-set]").forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-theme-set") === v); });
      $$('meta[name="theme-color"]').forEach(function (m) { m.content = C.dark() ? "#0e1522" : "#ffffff"; });
    }
    function themeSet(v) {
      if (v === "system") root.removeAttribute("data-theme"); else root.setAttribute("data-theme", v);
      try { if (v === "system") localStorage.removeItem(KEY); else localStorage.setItem(KEY, v); } catch (e) {}
      themeNew();
    }
    function themeNew() { themeUI(); themed.forEach(function (f) { f(); }); }
    $$("[data-theme-set]").forEach(function (b) {
      b.addEventListener("click", function () {
        themeSet(b.getAttribute("data-theme-set"));
        var d = $(".th");
        d.open = false;
        $("summary", d).focus({ preventScroll: true });
      });
    });
    document.addEventListener("click", function (ev) { var d = $(".th"); if (d && d.open && !ev.target.closest(".th")) d.open = false; });
    document.addEventListener("keydown", function (ev) {
      var d = $(".th");
      if (ev.key === "Escape" && d && d.open) { d.open = false; $("summary", d).focus(); }
    });
    window.matchMedia("(prefers-color-scheme: light)").addEventListener("change", themeNew); themeUI();
    C.seen = function (el, fn, margin) {
      new IntersectionObserver(function (es) { fn(es[es.length - 1].isIntersecting); }, { rootMargin: margin || "0px" }).observe(el);
    };
    /* scenes: {el, n, dur(i), show(i, live), bar(i)}; a click calls pick(i) and the scene stays there */
    var S = [], F = [], last = 0, raf = 0;
    C.scene = function (o) {
      o.i = o.i || 0; o.t = 0; o.vis = false; o.solo = false;
      o.go = function (i, live) {
        if (o.bar && o.bar(o.i)) o.bar(o.i).style.setProperty("--p", 0);
        o.i = i;
        o.t = 0;
        o.d = typeof o.dur === "function" ? o.dur(i) : o.dur;
        o.show(i, live);
      };
      o.pick = function (i) { o.solo = true; o.go(i, !C.paused); labels(); };
      C.seen(o.el, function (v) {
        o.vis = v;
        if (v && !o.started && !o.solo && !C.paused) { o.started = true; o.go(o.i, true); }
        wake();
      }, o.margin || "-22% 0px -22% 0px");
      o.go(o.i, false); S.push(o); return o;
    };
    /* per-frame drawing: fn(dt) returns true while it needs another frame; el decides whether it runs */
    C.frame = function (el, fn) {
      var o = { fn: fn, vis: false, dirty: true };
      C.seen(el, function (v) { o.vis = v; o.dirty = true; wake(); }, "80px");
      F.push(o);
      o.kick = function () { o.dirty = true; wake(); };
      C.ontheme(o.kick);
      return o;
    };
    function tick(ts) {
      raf = 0; var dt = last ? Math.min(.06, (ts - last) / 1000) : .016, more = false; last = ts;
      if (!C.paused) S.forEach(function (o) {
        if (!o.vis || o.solo) return;
        more = true;
        o.t += dt * 1000;
        if (o.bar && o.bar(o.i)) o.bar(o.i).style.setProperty("--p", C.clamp(o.t / o.d).toFixed(3));
        if (o.t >= o.d) o.go((o.i + 1) % o.n, true);
      });
      F.forEach(function (o) { if (!o.vis) return; if (o.dirty || o.run) { o.dirty = false; o.run = o.fn(dt); } if (o.run) more = true; });
      if (more) wake(); else last = 0;
    }
    function wake() { if (!raf) raf = requestAnimationFrame(tick); } C.wake = wake;
    function labels() {
      $$("[data-motion]").forEach(function (b) {
        b.lastElementChild.textContent = C.tr(C.paused ? "Play" : "Pause");
        $("use", b).setAttribute("href", C.paused ? "#i-play" : "#i-pause");
      });
    }
    document.addEventListener("click", function (ev) {
      var b = ev.target.closest("[data-motion]");
      if (!b) return;
      C.paused = !C.paused;
      root.classList.toggle("still", C.paused);
      if (!C.paused) S.forEach(function (o) { o.solo = false; if (!o.started && o.vis) { o.started = true; o.go(o.i, true); } });
      F.forEach(function (o) { o.dirty = true; });
      labels();
      wake();
    });
    root.classList.toggle("still", C.paused); labels();
    window.addEventListener("resize", function () { F.forEach(function (o) { o.dirty = true; }); wake(); });
    /* fonts change what fits on a line: fn runs again each time some have arrived */
    C.onfonts = function (fn) { if (document.fonts) { document.fonts.ready.then(fn); document.fonts.addEventListener("loadingdone", fn); } };
    C.onfonts(function () { F.forEach(function (o) { o.dirty = true; }); wake(); });
    /* the schemes, read from the generated matrix, so that the page lists exactly the registry; f, w, c: the answers to the three questions */
    var FAMILY = { sife: "ip", mife: "sum", mcfe: "sum", quadratic: "quad", bcfe: "circ" }, SCHEMES = [];
    $$(".matrix .cell").forEach(function (cell) {
      cell.getAttribute("data-schemes").split(";").forEach(function (t) {
        var s = t.split("|"), id = s[0];
        SCHEMES.push({ id: id, st: s[1], ref: !!s[2], kind: cell.getAttribute("data-cell").split(" × ")[1], f: FAMILY[id.split("/")[0]],
          w: /[\/_]ab_/.test(id) ? "pol" : id.indexOf("/ib_") > 0 ? "id" : "any",
          c: id.indexOf("ma_ab") > 0 ? "many" : /_threshold$/.test(id) ? "srv" : /_decentralized$/.test(id) ? "cli" : "auth" });
      });
    });
    C.match = function (q) {
      return SCHEMES.filter(function (s) { return ["f", "w", "c"].every(function (k) { return !q[k] || s[k] === q[k]; }); });
    };
    C.ORDER = ["reviewed", "unreviewed", "experimental", "known-insecure"];
    C.ST = { reviewed: "rev", unreviewed: "unr", experimental: "exp", "known-insecure": "ins" };
    C.copy = function (b, text) {
      if (navigator.clipboard) navigator.clipboard.writeText(text).then(function () {
        var t = b.textContent;
        b.textContent = C.tr("Copied");
        setTimeout(function () { b.textContent = t; }, 1400);
      }, function () {});
    };
    document.addEventListener("click", function (ev) { var b = ev.target.closest("[data-copy]"); if (b) C.copy(b, b.getAttribute("data-copy")); });
    /* small helpers for keys drawn with the page's SVG parts */
    C.use = function (n) { return '<use href="#k-' + n + '" width="640" height="220"/>'; };
    var HEX = "0123456789abcdef"; C.hex = function (n) { var s = ""; for (var i = 0; i < n; i++) s += HEX[Math.random() * 16 | 0]; return s; };
    return C;
  })();

  /* ---------- the key, drawn flat on a canvas: a handle (who can read it), a blade (who must take part), teeth (what it opens) ----------
     Shapes use the coordinates of the page's SVG key (640 x 220, y down). A part is {k: shape, m: how it is moved, a: opacity, open: draw
     it as a dashed outline}. Moves are canvas matrices [a, b, c, d, e, f]. Colours come from the style sheet (--k-*). */
  var K = (function () {
    var TAU = 2 * Math.PI, colour = {}, seen = "";
    function mul(p, q) {
      return [p[0] * q[0] + p[2] * q[1], p[1] * q[0] + p[3] * q[1], p[0] * q[2] + p[2] * q[3], p[1] * q[2] + p[3] * q[3],
        p[0] * q[4] + p[2] * q[5] + p[4], p[1] * q[4] + p[3] * q[5] + p[5]];
    }
    function move(x, y) { return [1, 0, 0, 1, x, y]; }
    function scale(x, y) { return [x, 0, 0, y, 0, 0]; }
    function disc(x, y, r) { return function (c) { c.moveTo(x + r, y); c.arc(x, y, r, 0, TAU); c.closePath(); }; }
    function box(x, y, w, h, r) { return function (c) { if (c.roundRect) c.roundRect(x, y, w, h, r); else c.rect(x, y, w, h); }; }
    function line(p, closed) {
      return function (c) { p.forEach(function (q, i) { if (i) c.lineTo(q[0], q[1]); else c.moveTo(q[0], q[1]); }); if (closed) c.closePath(); };
    }
    /* a shape: a list of [colour, how, path...]; how: "fill", "stroke", or "face" for a surface that turns into an outline when it is open */
    function tree(bad) { // a policy; a condition that is not met is drawn hollow
      return [["w", "face", disc(112, 110, 78)], ["wi", "stroke", line([[112, 88], [112, 104]]), line([[82, 120], [82, 104], [142, 104], [142, 120]])],
        ["wi", bad ? "stroke" : "fill", disc(112, 74, 14), box(66, 120, 32, 28, 6)], ["wi", "fill", box(126, 120, 32, 28, 6)]];
    }
    function bar(a, b, l, r) { return ["c", "face", box(a, 97, b - a, 26, [l, r, r, l])]; }
    function hole(x) { return ["f", "fill", disc(x, 110, 6.5)]; }
    function teeth() { return ["f", "face"].concat([].slice.call(arguments)); }
    var S = {
      any: [["w", "face", disc(112, 110, 78), disc(112, 110, 42)]], pol: tree(), polx: tree(true),
      id: [["w", "face", disc(112, 110, 78)], ["wi", "fill", disc(112, 88, 19), function (c) {
        c.moveTo(74, 150); c.ellipse(112, 150, 38, 34, 0, Math.PI, TAU); c.closePath();
      }]],
      auth: [bar(184, 600, 0, 6)], s0: [bar(184, 316, 0, 3)], s1: [bar(326, 456, 3, 3)], s2: [bar(466, 600, 3, 6)],
      ip: [teeth(box(492, 122, 30, 42, [0, 0, 4, 4]), box(548, 122, 30, 62, [0, 0, 4, 4]))],
      sum: [teeth(line([[452, 122], [578, 122], [578, 186], [552, 186], [552, 152], [528, 152], [528, 186], [502, 186], [502, 152], [478, 152],
        [478, 186], [452, 186]], true))],
      quad: [teeth(box(500, 122, 36, 34, 3), box(542, 122, 36, 34, 3), box(500, 162, 36, 32, 3), box(542, 162, 36, 32, 3))],
      circ: [teeth(function (c) { c.moveTo(494, 134); c.lineTo(576, 134); c.lineTo(576, 148); c.arc(535, 148, 41, 0, Math.PI); c.closePath(); }),
        ["f", "stroke", line([[514, 122], [514, 134]]), line([[556, 122], [556, 134]]), line([[535, 189], [535, 200]])], teeth(disc(535, 206, 6))]
    };
    [0, 1, 2].forEach(function (i) {
      S["c" + i] = [["c", "face", box(184, 79 + 18 * i, 416, 13, 3)]];
      S["m" + i] = S["s" + i].concat([hole(251 + 140 * i)]);
    });
    function colours() {
      var css = getComputedStyle(C.root);
      ["w", "wi", "c", "f", "bad"].forEach(function (n) { colour[n] = css.getPropertyValue("--k-" + n).trim(); });
      colour.bg = css.getPropertyValue("--bg").trim();
      colour.wall = css.getPropertyValue("--wall").trim();
    }
    /* view: {s: pixels per unit, x, y: the middle of the key from the middle of the canvas, down: the key hangs with its teeth below} */
    function draw(cv, w, h, dpr, view, parts) {
      var now = JSON.stringify([w, h, dpr, view, C.dark(), parts], function (k, v) { return typeof v === "number" ? Math.round(v * 1e3) / 1e3 : v; });
      if (cv.drawn === now) return; // nothing moved
      cv.drawn = now;
      if (seen !== C.dark()) { seen = C.dark(); colours(); }
      var W = Math.round(w * dpr), H = Math.round(h * dpr), c = cv.getContext("2d"), s = view.s, thin = Math.max(1.4, Math.min(2.4, 2.6 * s));
      if (cv.width !== W) cv.width = W;
      if (cv.height !== H) cv.height = H;
      c.setTransform(1, 0, 0, 1, 0, 0);
      c.clearRect(0, 0, W, H);
      parts.forEach(function (t) {
        if (t.a <= .01) return;
        S[t.k].forEach(function (p) {
          var col = colour[t.k === "polx" && p[0] === "w" ? "bad" : p[0]];
          function base() { c.setTransform(dpr, 0, 0, dpr, dpr * (w / 2 + view.x), dpr * (h / 2 - view.y)); }
          base();
          if (view.down) c.rotate(Math.PI / 2);
          c.scale(s, s);
          c.translate(-320, -110);
          c.transform.apply(c, t.m);
          c.beginPath();
          for (var i = 2; i < p.length; i++) p[i](c);
          base(); // lines keep their width when a part is scaled
          c.globalAlpha = t.a;
          c.fillStyle = c.strokeStyle = col;
          c.lineCap = c.lineJoin = "round";
          if (p[1] === "face" && t.open) {
            c.fillStyle = view.down ? colour.wall : colour.bg; // hides what lies behind it
            c.fill("evenodd");
            c.fillStyle = col;
            c.globalAlpha = t.a * .1;
            c.fill("evenodd");
            c.globalAlpha = t.a;
            c.lineWidth = thin;
            c.setLineDash([Math.max(3, 9 * s), Math.max(3, 7 * s)]);
            c.stroke();
            c.setLineDash([]);
          } else if (p[1] === "stroke") {
            if (t.open && p[0] === "wi") c.strokeStyle = colour.w;
            c.lineWidth = Math.max(1.4, 5 * s);
            c.stroke();
          } else {
            if (t.open && p[0] === "wi") c.fillStyle = colour.w;
            c.fill("evenodd");
          }
        });
      });
      c.globalAlpha = 1;
    }
    return { mul: mul, move: move, scale: scale, draw: draw, about: function (x, y, m) { return mul(mul(move(x, y), m), move(-x, -y)); } };
  })();

  /* ---------- the page ---------- */
  var $ = C.$, $$ = C.$$, film = $("#film"), cv = $("#cv"), PI = Math.PI, shots = $$(".shot"), bar = $(".bar");
  function Spring(k, c, x) { this.x = x || 0; this.v = 0; this.k = k || 95; this.c = c || 15; }
  Spring.prototype.to = function (t, dt) { if (C.paused) { this.x = t; this.v = 0; return t; } var n = Math.max(1, Math.ceil(dt / .012)),
      h = dt / n; for (var i = 0; i < n; i++) { this.v += ((t - this.x) * this.k - this.v * this.c) * h; this.x += this.v * h; } return this.x; };
  var TAKE = { auth: [[1], [1]], srv: [[1, 0, 0], [1, 0, 1]], cli: [[1, 1, 0], [1, 1, 1]],
    many: [[1, 0, 0], [1, 0, 1]] }; // who takes part in the first and in the second try
  /* the key on stage: what each part is, and how far the change to it has come */
  function Key() {
    this.on = { w: "any", c: "auth", f: "sum" };
    this.fr = { w: 1, c: 1, f: 1 };
    this.sp = { w: new Spring(80, 14, 1), c: new Spring(80, 14, 1), f: new Spring(80, 14, 1) };
    this.hid = {};
    this.j = [new Spring(90, 14, 1), new Spring(90, 14, 1), new Spring(90, 14, 1)];
    this.away = 0;
    this.gone = new Spring(80, 18); // t of s servers: no key travels, so none is drawn
  }
  Key.prototype.set = function (d, v) { if (this.on[d] === v) return; this.on[d] = v; this.sp[d].x = C.paused ? 1 : 0; this.sp[d].v = 0; };
  Key.prototype.clear = function (d) {
    return !C.match((function (q, k) { q[k] = v(this, k); return q; }).call(this, {}, d)).some(function (s) { return s.st === "reviewed"; });
    function v(t, k) { return t.on[k]; }
  };
  Key.prototype.parts = function (dt, turn, openAll) { // turn: how the whole key is turned; open: no reviewed scheme makes this key
    var P = [], me = this;
    ["c", "f", "w"].forEach(function (d) {
      if (me.hid[d]) { P.push({ k: d === "c" ? "auth" : me.on[d], a: .6, open: true, m: turn || K.move(0, 0) }); return; }
      var x = me.sp[d].to(1, dt), e = 1 - x, n = me.on[d], a = C.clamp(x * 2.6), open = openAll === undefined ? me.clear(d) : openAll;
      function add(k, m, o) { var p = { k: k, a: a, open: open, m: turn ? K.mul(turn, m) : m }; for (var i in o || {}) p[i] = o[i]; P.push(p); }
      if (d === "w") { var m = K.mul(K.move(-70 * e, -30 * e), K.about(112, 110, K.scale(Math.cos(3.1 * e), 1))); add(n === "pol" && !me.fr.w ? "polx" : n, m); }
      else if (d === "f") add(n, K.mul(K.move(0, 90 * e), K.about(515, 150, K.scale(Math.cos(3.1 * e), 1))));
      else if (me.from) { // the blade is still in several hands: each part starts at the party that holds it and flies into place
        var nm = { auth: ["auth"], srv: ["s0", "s1", "s2"], cli: ["c0", "c1", "c2"], many: ["m0", "m1", "m2"] }[n],
            tk = TAKE[n][me.fr.c] || [0, 0, 0], both = 1;
        nm.forEach(function (s, i) { var J = me.j[i]; J.k = 26; J.c = 9.6; var y = J.to(tk[i], dt), o = 1 - y, z = 1 - .74 * C.clamp(o),
            cx = nm.length === 1 || n === "cli" ? 391 : 248 + 143 * i, f = me.from[i] || [cx, 110]; if (tk[i]) both *= C.clamp(y);
            add(s, K.mul(K.move((f[0] - cx) * o, (f[1] - 110) * o - 90 * Math.sin(PI * C.clamp(y))), K.about(cx, 110, K.scale(z, z))), { a: C.clamp(y * 5) });
          });
        if (n === "many" && me.fr.c > 0) add("m1", K.move(0, 0), { a: .9 * both, open: true }); // the part that the policy does not need
      }
      else if (n === "auth") add(n, K.mul(K.move(0, -60 * e), K.about(390, 110, K.scale(1, Math.cos(3 * e)))));
      else {
        me.j.forEach(function (J) { J.k = 90; J.c = 14; });
        var names = { srv: ["s0", "s1", "s2"], cli: ["c0", "c1", "c2"], many: ["m0", "m1", "m2"] }[n], fr = me.fr.c,
            tar = n === "srv" ? [[1, 0, 0], [1, 0, 1], [0, 1, 1]][fr] || [1, 0, 1] : fr ? [1, 1, 1] : [1, 1, 0];
        names.forEach(function (s, i) { var y = me.j[i].to(tar[i], dt), o = 1 - y,
            q = 1 - x; add(s, K.mul(n === "srv" ? K.move(0, 26 * o) : n === "cli" ? K.move(120 * o, 0) : K.move(80 * o, -40 * o), K.move(0, -70 * q * (i + 1))), { a: a * (n === "srv" ? .9 + .1 * C.clamp(y) : C.clamp(y)),
              open: open || (n === "srv" && y < .5) }); });
      }
    });
    var here = 1 - C.clamp(me.gone.to(me.away, dt));
    if (here < 1) P.forEach(function (p) { p.a *= here; });
    return P;
  };

  /* t of s servers: every server keeps its part of the key. What leaves it is a partial result, and t of these give the result */
  var PART = ["c1 7e 40", "", "2b 96 d5"];
  function Joint(box, cards) { // cards: the servers are drawn here too
    var el = this.el = document.createElement("div");
    el.className = "jt";
    el.setAttribute("aria-hidden", "true");
    el.innerHTML = '<svg><path class="l0"/><path class="l2"/><path class="le"/></svg><span class="cb"><small>' + C.tr("combine") + "</small><b></b></span><i class=\"dr\"></i>" +
      [0, 2].map(function (k) { return '<span class="pr p' + k + '"><b>' + C.tr("Partial result") + "</b><code>" + PART[k] + "</code></span>"; }).join("") +
      (cards ? cards.map(function (n, k) { return '<span class="sv s' + k + '"><b>' + n + "</b><i></i></span>"; }).join("") : "");
    box.appendChild(el);
    this.count(0);
  }
  Joint.prototype.count = function (n) { $(".cb b", this.el).textContent = n + " / 2"; $(".cb", this.el).className = "cb" + (n > 1 ? " all" : n ? " one" : ""); };
  Joint.prototype.show = function (v) { this.el.classList.toggle("on", !!v); if (!v) this.stop(); };
  Joint.prototype.stop = function () { this.count(0); $$(".pr, .dr", this.el).forEach(function (e) { if (e.getAnimations) e.getAnimations().forEach(function (a) { a.cancel(); }); }); };
  Joint.prototype.place = function (g) { // from: where the line of each server starts, bend: where it turns, c: the middle of the circle, r: its radius, end: the hatch
    this.g = g;
    var d = g.down, c = g.c, e = g.end;
    [0, 2].forEach(function (k) {
      $(".l" + k, this.el).setAttribute("d", "M" + g.from[k] + "L" + g.bend[k] + "L" + c);
      var p = $(".p" + k, this.el);
      p.style.left = g.from[k][0] + "px";
      p.style.top = g.from[k][1] + "px";
    }, this);
    $(".le", this.el).setAttribute("d", "M" + (d ? [c[0], c[1] + g.r] : [c[0] + g.r, c[1]]) + "L" + e);
    var o = $(".cb", this.el), t = $(".dr", this.el);
    o.style.cssText = "left:" + c[0] + "px;top:" + c[1] + "px;--r:" + g.r + "px";
    t.style.cssText = "left:" + c[0] + "px;top:" + c[1] + "px";
    if (g.cards) g.cards.forEach(function (q, k) { $(".s" + k, this.el).style.cssText = "left:" + q[0] + "px;top:" + q[1] + "px;width:" + q[2] + "px"; }, this);
  };
  function at2(p, q, z) { return "translate(" + (p[0] - q[0]) + "px," + (p[1] - q[1]) + "px) translate(-50%,-50%) scale(" + z + ")"; }
  Joint.prototype.send = function (k) { // the partial result of server k comes out, stands beside it for a moment and goes to the circle
    var g = this.g, p = $(".p" + k, this.el), f = g.from[k], o = g.out[k];
    if (!p.animate) return;
    p.animate([{ transform: at2(f, f, .5), opacity: 0 }, { transform: at2(o, f, 1), opacity: 1, offset: .2 }, { transform: at2(o, f, 1), opacity: 1, offset: .5, easing: "ease-in" },
      { transform: at2(g.bend[k], f, 1), opacity: 1, offset: .76 }, { transform: at2(g.c, f, .6), opacity: 0 }], { duration: 1500, easing: "ease-out" });
  };
  Joint.prototype.drop = function () { // from the circle to the hatch: the result
    var g = this.g, d = $(".dr", this.el);
    if (d.animate) d.animate([{ transform: at2(g.c, g.c, 1), opacity: 1 }, { transform: at2(g.end, g.c, 1), opacity: 1 }], { duration: 620, easing: "cubic-bezier(.5,0,.3,1)" });
  };

  var key = new Key(), cfg = new Key(), tops = [], exs = [], vh = 0, W = 0, H = 0, small = false, wallX = 0, V = [], cam = null,
      go = new Spring(52, 13), turn = new Spring(42, 12), shk = 0;
  var stageEl = $(".stage"), wall = $(".stage .wall"), rowsEl = $(".stage .rows"), flyl = $(".flyl"), noEl = $(".no", wall), own = $(".own"),
      owns = shots.map(function (s) { return $(".own", s); }), askEl = $(".ask", wall);
  var phone = window.matchMedia("(max-width: 860px), (max-width: 1000px) and (max-height: 540px)"); // as in site.css
  function measure() {
    vh = window.innerHeight;
    W = film.clientWidth;
    H = stageEl.clientHeight;
    small = phone.matches;
    exs = shots.map(function (s) { // how much taller than the display a screen is: it scrolls that far before the next one comes
      var n = $(".in", s), e = Math.max(0, n.offsetHeight - (parseFloat(getComputedStyle(n).minHeight) || vh));
      s.style.setProperty("--ex", e + "px");
      return e;
    });
    tops = shots.map(function (s) { return s.offsetTop; });
    wallX = wall.offsetLeft;
    V = shots.map(function (s, i) {
      var m = $(".mc", s), top = m.offsetTop, h = m.offsetHeight, l = m.offsetLeft + (small || !owns[i] ? 0 : owns[i].offsetWidth + 26);
      var w = wallX - (small ? 12 : 34) - l,
          k = small ? Math.min(w / 575, h * .62 / 226, Math.max(.36, (h - 128) / 208)) : Math.min(w / 575, h * .98 / (i ? 226 : 214)),
          hs = Math.max(92, 208 * k + 16), cy = small ? top + h - hs / 2 - 7 : top + h / 2; // small screens: the hatch is as high as the teeth need
      return { s: k, x: wallX - (small ? 12 : 34) - 262 * k - W / 2, y: H / 2 - cy, wt: top, wh: h, hs: hs };
    });
    var pl = $(".pl"), v = V[0];
    pl.style.setProperty("--x", (small ? 0 : W / 2 + v.x - 290 * v.s - pl.parentNode.clientLeft) + "px");
    pl.style.setProperty("--w", 566 * v.s + "px");
  }
  function pos(y) {
    var i = 0;
    while (i + 1 < shots.length && y >= tops[i + 1] - vh) i++;
    return i === 0 ? 0 : i - 1 + C.ease(C.clamp((y - (tops[i] - vh)) / vh));
  }

  /* ---- what the machine does. One act: data is encrypted, a key is made, it is turned, one result comes out ---- */
  var RND = [["Hospital A", "0.5, −1.2", "9f 3a c7 e1"], ["Hospital B", "1.0, 0.3", "04 7b 5d b2"], ["Hospital C", "−0.4, 2.1", "f8 61 0c 9e"]],
      REC = [["Patient record", "3.5, 1.2, 0.8", "5e 11 a8 d3 70"]], FEA = [["Features", "1.5, −0.25, 0.5", "c2 70 1f 8b 46"]];
  var SUM = ["A + B + C", "(1.1, 1.2)"], IP = ["⟨x, y⟩", "2.15"], CIR = ["argmax(W x + b)", "class 1"],
      POL = ["Who can read it", "a doctor<br>in oncology or imaging"],
      SRV = ["Server 1", "Server 2", "Server 3"], HOS = ["Hospital A", "Hospital B", "Hospital C"], PARTS = ["holds a part", "uses its part"],
      MORE = "one more needed";
  /* t: the tries, [who or what is there, does the key go in, does it open, what to say] */
  var ACT = C.tr([
    [ { w: "any", c: "auth", f: "sum", in: RND, out: SUM, enc: "Every hospital encrypts its own gradient.",
      mk: "The authority issues a key for one function, the sum.", t: [[1, 1, 1, "The key opens the sum. No single hospital's gradient is opened."]],
      tw: "Any key holder", tc: "One key authority", tf: "The sum of three gradients", id: "mcfe/ring_lwe", st: "reviewed" },
      { w: "any", c: "srv", f: "sum", in: RND, out: SUM, enc: "Every hospital encrypts its own gradient.", mk: "Three servers each hold a part of the key.",
        srv: SRV, say: PARTS, more: MORE,
        t: [[0, 0, 0, "One partial result is not enough."], [1, 1, 1, "Two partial results give the sum. The parts of the key stay on the servers."]],
        tw: "Whoever combines the results", tc: "Any two of three servers", tf: "The sum of three gradients", id: "mcfe/ring_lwe_threshold", st: "experimental" },
      { w: "pol", c: "auth", f: "ip", in: REC, out: IP, asks: POL, enc: "The record is encrypted, together with who can read the result.",
        mk: "The key of a doctor in orthopaedics tries first.",
        t: [[0, 1, 0, "The wrong department: no match, and nothing opens."], [1, 1, 1, "A doctor in imaging: the key matches, and one score opens."]],
        tw: "A doctor in oncology or imaging", tc: "One key authority", tf: "The score of one model", id: "sife/cp_ab_pairing", st: "reviewed" },
      { w: "any", c: "auth", f: "circ", in: FEA, out: CIR, enc: "The owner encrypts the features.",
        mk: "The authority issues a key for a small circuit.", t: [[1, 1, 1, "The key opens the class. The scores and the features stay closed."]],
        tw: "Any key holder", tc: "One key authority", tf: "The output of a small circuit", id: "bcfe/gc_ristretto255", st: "experimental" } ],
    [ { w: "any", c: "auth", f: "sum", in: RND, out: SUM, t: [[1, 1, 1, "Opens the sum. Each hospital's gradient stays closed."]] },
      { w: "any", c: "auth", f: "ip", in: REC, out: IP, t: [[1, 1, 1, "Opens the score. The record stays closed."]] },
      { w: "any", c: "auth", f: "quad", in: [["Features", "", "c4 0e 92 7d 31"]], out: ["xᵀF y", "7"],
        t: [[1, 1, 1, "Opens one score from pairs of features. The features stay closed."]] },
      { w: "any", c: "auth", f: "circ", in: FEA, out: CIR, t: [[1, 1, 1, "Opens the class. The scores and the features stay closed."]] } ],
    [ { w: "any", c: "auth", f: "ip", in: REC, out: IP, asks: ["Who can read it", "any key holder"],
      has: ["The key carries", [], ["no attributes", "no name"]], t: [[1, 1, 1, "No condition: whoever holds the key can read the result."]] },
      { w: "pol", c: "auth", f: "ip", in: REC, out: IP, asks: POL, has: ["The key carries", ["doctor", "orthopaedics"], ["doctor", "imaging"]],
        t: [[0, 1, 0, "A doctor, but in orthopaedics: no match, and nothing opens."],
          [1, 1, 1, "A doctor in imaging satisfies the policy: the score opens."]] },
      { w: "id", c: "auth", f: "ip", in: REC, out: IP, asks: ["Who can read it", "hospital-a"],
        has: ["The key is for", ["hospital-b"], ["hospital-a"]],
        t: [[0, 1, 0, "The two names differ: no match, and nothing opens."], [1, 1, 1, "The two names match: the score opens."]] } ],
    [ { w: "any", c: "auth", f: "sum", in: RND, out: SUM, who: ["Key authority"], say: ["", "issues the key"],
      t: [[1, 1, 1, "One party is enough: the authority issued this key, and could issue any other."]] },
      { w: "any", c: "srv", f: "sum", in: RND, out: SUM, who: SRV, say: PARTS, more: MORE,
        t: [[0, 0, 0, "Server 1 alone gives one partial result: not enough."],
          [1, 1, 1, "Any two partial results give the sum. Server 2 can stay offline."]] },
      { w: "any", c: "cli", f: "sum", in: RND, out: SUM, who: HOS, say: ["has not agreed", "adds its share"],
        t: [[0, 0, 0, "Hospital C has not agreed: there is no key."], [1, 1, 1, "All three hospitals added a share: the key opens the sum."]] },
      { w: "pol", c: "many", f: "ip", in: REC, out: IP, asks: POL, who: ["Authority A", "Authority B", "Authority C"], is: ["doctor", "oncology", "imaging"],
        say: ["for “{a}”", "issues “{a}”"],
        t: [[0, 0, 0, "“Doctor” alone does not satisfy the policy."],
          [1, 1, 1, "“Doctor” and “imaging” satisfy the policy: the score opens."]] } ] ]);
  var clock = 0, cues = [], at = 0, G = 0, U = 0, on = -1, says = shots.map(function (s) { return $(".say", s); }), scenes = [],
      joint = {}, jnow = null; // joint: the servers of the first screen and of the last question
  function say(i, t, c) { says[i].className = "say " + (c || ""); says[i].textContent = t; }
  function rows(a, inside) {
    rowsEl.innerHTML = a.in.map(function (r) {
      return '<li class="' + (inside ? "in" : "") + '"><b>' + r[0] + "</b><code>" + r[2] + "</code><i>" + C.tr("stays closed") + "</i></li>";
    }).join("");
  }
  function scramble(c, to) { var n = 0,
      id = setInterval(function () {
        n++;
        if (n > 9 || !c.isConnected) { clearInterval(id); c.textContent = to; return; }
        c.textContent = to.split("").map(function (h, k) { return h === " " ? " " : k < n * to.length / 9 ? h : C.hex(1); }).join("");
      }, 55); }
  function fly(k, now) { // a ciphertext travels from its owner into the wall
    var li = $$("li", own)[k], r = $$("li", rowsEl)[k]; if (!li || !r) return; if (now || !li.animate) { r.className = "in"; return; }
    var a = $("code", li).getBoundingClientRect(), b = $("code", r).getBoundingClientRect(), o = stageEl.getBoundingClientRect(),
        e = document.createElement("code");
    e.textContent = $("code", r).textContent;
    e.style.left = a.left - o.left + "px";
    e.style.top = a.top - o.top + "px";
    flyl.appendChild(e);
    var dx = b.left - a.left, dy = b.top - a.top, z = parseFloat(getComputedStyle($("code", r)).fontSize) / parseFloat(getComputedStyle(e).fontSize);
    e.animate([{ transform: "none" }, { transform: "translate(" + dx * .5 + "px," + (dy * .5 - 40) + "px) scale(" + (1 + z) / 2 + ")", offset: .5 },
      { transform: "translate(" + dx + "px," + dy + "px) scale(" + z + ")" }], { duration: 1050, easing: "cubic-bezier(.5,.05,.25,1)" }).onfinish = function () {
      e.remove();
      r.className = "in";
    };
  }
  function parties(i, a, names) { // the ones who take part, as cards; each holds its part until it joins
    owns[i].className = "own pty" + (a.c === "srv" ? " keep" : "");
    owns[i].innerHTML = names.map(function (n) { return '<li class="wait"><i></i><b>' + n + "</b><span>" + (a.is ? "" : a.say[0]) + "</span></li>"; }).join("");
  }
  function seat() { // where the servers' lines run on this display
    if (!jnow) return;
    var i = jnow.i, v = V[i], li = $$("li", owns[i]);
    if (li.length < 3) return;
    var y = H / 2 - v.y, R = li[0].offsetLeft + li[0].offsetWidth, gap = wallX - R, r = small ? 29 : Math.max(38, Math.min(58, gap * .085)),
        c = small ? [Math.round(wallX * .42), y] : [Math.round(R + gap * .66), y],
        from = li.map(function (l) { return [small ? l.offsetLeft + l.offsetWidth * .6 : R, l.offsetTop + l.offsetHeight / 2]; });
    jnow.place({ from: from, c: c, r: r, end: [wallX, y], bend: from.map(function (f) { return small ? [(f[0] + c[0]) / 2, (f[1] + c[1]) / 2] : [R + gap * .4, f[1]]; }),
      out: from.map(function (f) { return small ? f : [R + 76, f[1]]; }) });
  }
  function serve(i, a) { // the key steps aside, the servers' lines come up
    jnow = joint[i] = joint[i] || new Joint($(".mc", shots[i]));
    jnow.i = i;
    seat();
    jnow.show(true);
    key.away = 1;
  }
  function act(i, k, live) {
    var a = ACT[i][k], T = 0, hero = i === 0, srv = a.c === "srv", got = 0; cues = []; at = 0; clock = live ? 0 : 1e3; G = U = 0; wall.className = "wall"; flyl.innerHTML = "";
    function cue(t, fn) { cues.push([t, fn]); }
    function frame(x) { // who or what is there in this try
      key.fr.w = a.who ? 1 : x; key.fr.c = x;
      if (a.has) owns[i].innerHTML = '<li class="tag"><b>' + a.has[0] + "</b>" + a.has[1 + x].map(function (h, n) {
        return "<code>" + h + "</code>";
      }).join("") + "</li>";
      if (a.who || srv && jnow) $$("li", owns[i]).forEach(function (l, n) {
        var on = x >= 0 && TAKE[a.c][x][n];
        l.className = on ? "give" : "wait";
        $("span", l).textContent = C.fill(a.say[on ? 1 : 0], { a: a.is && a.is[n] });
      });
    }
    function part(t0, n) { // server 1 gives its partial result in the first try, server 3 in the second
      cue(t0, function () { askEl.innerHTML = ""; if (live) jnow.send(n ? 2 : 0); });
      cue(t0 + 1.3, function () { jnow.count(n + 1); });
    }
    key.away = 0;
    if (jnow) { jnow.show(false); jnow = null; }
    rows(a, !hero || !live);
    $(".ol", wall).textContent = a.out[0];
    $(".ov", wall).textContent = a.out[1];
    $(".amb", wall).classList.toggle("lng", a.out[0].length > 9);
    askEl.innerHTML = a.asks ? "<span>" + a.asks[0] + "</span><b>" + a.asks[1] + "</b>" : "";
    noEl.innerHTML = (a.asks ? "<small>" + a.asks[1] + "</small>" : "") + C.tr("no match");
    if (a.who) {
      parties(i, a, a.who);
      var V3 = V[i] || {};
      key.j.forEach(function (J) { J.x = J.v = 0; });
      key.from = $$("li", owns[i]).map(function (l) {
        return [(l.offsetLeft + l.offsetWidth * .8 - W / 2 - V3.x) / V3.s + 320, (l.offsetTop + l.offsetHeight / 2 - H / 2 + V3.y) / V3.s + 110];
      });
    } else key.from = null;
    if (srv && !hero) serve(i, a);
    if (hero) {
      own.className = "own";
      $$(".tb button").forEach(function (b, n) { b.setAttribute("aria-pressed", n === k); });
      own.innerHTML = a.in.map(function (r) {
        return '<li class="' + (live ? "clear" : "") + '"><b>' + r[0] + "</b><code>" + (live ? r[1] : r[2]) + "</code></li>";
      }).join("");
      $(".pw dd").textContent = a.tw;
      $(".pc dd").textContent = a.tc;
      $(".pf dd").textContent = a.tf;
      $(".sid").innerHTML = "<code>" + a.id + '</code><span class="bd ' + C.ST[a.st] + '">' + C.tr(a.st) + "</span>";
      $(".pl").className = "pl";
      key.hid = { w: true, c: true, f: true }; ["w", "c", "f"].forEach(function (d) { key.on[d] = a[d]; }); frame(a.t[0][0]); say(0, a.enc);
      a.in.forEach(function (r, n) {
        cue(.7 + n * .16, function () { var li = $$("li", own)[n]; li.className = ""; if (live) scramble($("code", li), r[2]); });
        cue(1.5 + n * .2, function () { fly(n, !live); });
      });
      ["w", "c", "f"].forEach(function (d, n) {
        cue(3 + n * .5, function () {
          if (!n) { say(0, a.mk); if (srv) { parties(0, a, a.srv); serve(0, a); } }
          key.hid[d] = false;
          key.on[d] = a[d];
          key.sp[d].x = live ? 0 : 1;
          key.sp[d].v = 0;
          $(".pl").classList.add(d);
        });
      });
    } else {
      key.hid = {};
      say(i, "");
      if (a.who) frame(-1);
      cue(a.who ? .7 : 0, function () { frame(a.t[0][0]); });
      cue(0, function () { key.set("w", a.w); key.set("c", a.c); key.set("f", a.f); });
    }
    var P = plan(i, a);
    a.t.forEach(function (t, n) {
      T = P.at[n]; if (n || hero && srv) cue(T - (srv ? 1.6 : a.who ? 1.15 : .45), function () { say(i, ""); frame(t[0]); });
      if (srv) part(T - 1.5, n);
      if (!t[1]) { cue(T, function () { say(i, t[3], "bad"); if (a.more) askEl.innerHTML = '<em class="one">' + a.more + "</em>"; }); return; }
      if (srv) cue(T + .55, function () { if (live) jnow.drop(); }); else cue(T, function () { G = 1; });
      if (t[2]) { if (!srv) cue(T + .75, function () { U = 1; }); cue(T + 1.35, function () { wall.className = "wall open"; say(i, t[3], "ok"); }); }
      else {
        cue(T + .8, function () {
          shk = live ? 1 : 0;
          wall.className = "wall bad";
          if (owns[i] && a.has) $("li", owns[i]).classList.add("off");
          say(i, t[3], "bad");
        });
        cue(T + 2.8, function () { G = 0; wall.className = "wall"; });
      }
    });
    cues.sort(function (x, y) { return x[0] - y[0]; });
    if (!live) { cues.forEach(function (c) { c[1](); }); at = cues.length; if (stage) stage.kick(); }
  }
  function plan(i, a) { // when each try starts, and when the act ends
    var srv = a.c === "srv", T = !i ? srv ? 6.2 : 5.6 : a.who ? 2.3 : a.has ? 1.6 : 1, L = [];
    a.t.forEach(function (t) { L.push(T); T += t[2] ? 1.35 : t[1] ? 3.9 : a.who || srv ? 3.7 : 3; });
    return { at: L, end: T + (i ? 3 : 4.4) };
  }
  function len(i, k) { return plan(i, ACT[i][k]).end * 1000; }
  shots.forEach(function (s, i) {
    var bs = i ? $$(".op li", s) : $$(".tb button", s),
        sc = C.scene({ el: s, n: ACT[i].length, dur: function (k) {
          return len(i, k);
        }, bar: function (k) { return bs[k]; }, margin: "-49.5% 0px -49.5% 0px", show: function (k, live) {
          bs.forEach(function (b, n) { b.classList.toggle("on", n === k); });
          if (on === i) act(i, k, live && !C.paused);
        } });
    scenes.push(sc); bs.forEach(function (b, k) { (i ? $("button", b) : b).addEventListener("click", function () { sc.pick(k); }); });
  });

  var stage = C.frame(film, function (dt) {
    if (!vh) measure();
    var y = window.scrollY - film.offsetTop, p = pos(y), i = Math.min(shots.length - 1, Math.floor(p)), t = p - i, A = V[i],
        B = V[Math.min(V.length - 1, i + 1)], v = {}, k, cur = Math.round(p),
        d = exs[i] ? C.clamp((y - tops[i]) / exs[i]) * exs[i] * (1 - t) : 0; // the part of a tall screen that has scrolled past
    for (k in A) v[k] = C.mix(A[k], B[k], t);
    if (!cam || C.paused) cam = v; else for (k in v) cam[k] = C.mix(cam[k], v[k], 1 - Math.pow(.0012, dt));
    if (cur !== on) { on = cur; scenes[on].go(scenes[on].i, !C.paused); }
    if (!C.paused) { clock += dt; while (at < cues.length && cues[at][0] <= clock) cues[at++][1](); }
    var g = go.to(G, dt), u = turn.to(U, dt); shk = Math.max(0, shk - dt * 1.6);
    stageEl.style.setProperty("--ky", (H / 2 - cam.y - (small ? cam.wt : d)).toFixed(1) + "px");
    stageEl.style.setProperty("--kh", (24 * cam.s + 20).toFixed(1) + "px");
    if (small) {
      stageEl.style.setProperty("--wt", (cam.wt - d).toFixed(1) + "px");
      stageEl.style.setProperty("--wh", cam.wh.toFixed(1) + "px");
      stageEl.style.setProperty("--hs", cam.hs.toFixed(1) + "px");
    } else rowsEl.style.opacity = d ? C.clamp(1 - d / 80) : ""; // on a low display the hatch scrolls up to where the rows are
    K.draw(cv, W, H, Math.min(2, window.devicePixelRatio || 1), {
      s: cam.s, x: cam.x + g * ((small ? 12 : 34) + 128 * cam.s) + Math.sin(shk * 34) * 7 * shk, y: cam.y + d
    }, key.parts(dt, K.about(330, 110, K.scale(1, Math.cos(u * 2 * PI)))));
    return !C.paused;
  });
  window.addEventListener("resize", function () { measure(); seat(); cam = null; });
  C.onfonts(function () { vh = 0; measure(); seat(); stage.kick(); });
  window.addEventListener("scroll", function () {
    bar.classList.toggle("solid", window.scrollY > film.offsetTop + film.offsetHeight + $(".run").offsetHeight - 70);
    stage.kick();
  }, { passive: true });
  var dimt = "";
  for (var r = 0; r < 40; r++) { for (var c = 0; c < 12; c++) dimt += C.hex(2) + " "; dimt += "\n"; }
  $(".stage .dim").textContent = dimt;

  /* ---- one training round, message by message ---- */
  var all$ = C.$$, reduce = C.reduce, paused = C.paused, hasIO = true, SVGNS = "http://www.w3.org/2000/svg", players = [];
  document.addEventListener("click", function (ev) { if (ev.target.closest("[data-motion]")) players.forEach(function (p) { p.play(!C.paused); }); });
  function Player(el, scenarios) {
    var svg = el.querySelector("svg.dg");
    var pk = svg.querySelector(".packets");
    var tabs = all$(".tab", el);
    var lists = el.querySelectorAll(".steps");
    var playBtn = el.querySelector(".play");
    var scn = tabs.length ? tabs[0].getAttribute("data-scn") : Object.keys(scenarios)[0];
    var idx = 0, playing = !paused, inView = !hasIO, timer = null, token = 0, own = false;

    function steps() { return scenarios[scn]; }
    function list() {
      var l = null;
      lists.forEach(function (o) { if (o.getAttribute("data-scn") === scn) l = o; });
      return l;
    }
    function setVariant() {
      svg.querySelectorAll("[data-v]").forEach(function (n) {
        n.classList.toggle("off", n.getAttribute("data-v").split(" ").indexOf(scn) < 0);
      });
      lists.forEach(function (o) { o.hidden = o.getAttribute("data-scn") !== scn; });
    }
    function clear() {
      svg.querySelectorAll(".is-on").forEach(function (n) { n.classList.remove("is-on"); });
      while (pk.firstChild) pk.removeChild(pk.firstChild);
    }
    function on(ids) {
      (ids || []).forEach(function (id) {
        var n = svg.querySelector('[data-id="' + id + '"]');
        if (n) n.classList.add("is-on");
      });
    }
    function follow(ids) {
      // a diagram wider than its box scrolls inside it: bring the step's nodes into view
      var box = svg.parentNode;
      if (!box || el.hasAttribute("data-nofollow") || box.scrollWidth <= box.clientWidth + 2 || !ids || !ids.length) return;
      var n = svg.querySelector('[data-id="' + ids[ids.length - 1] + '"]');
      if (!n) return;
      var r = n.getBoundingClientRect(), b = box.getBoundingClientRect();
      var left = box.scrollLeft + (r.left + r.width / 2) - (b.left + b.width / 2);
      try { box.scrollTo({ left: left, behavior: reduce ? "auto" : "smooth" }); } catch (e) { box.scrollLeft = left; }
    }
    function packet(edge, my) {
      return new Promise(function (resolve) {
        var path = svg.querySelector('[data-edge="' + edge.id + '"]');
        if (!path) { resolve(); return; }
        path.classList.add("is-on");
        var len = path.getTotalLength();
        var up = path.classList.contains("up") ? " up" : "";
        if (edge.solo) while (pk.firstChild) pk.removeChild(pk.firstChild);
        var g = document.createElementNS(SVGNS, "g");
        // what travels: keys as keys, ciphertexts as blocks nobody can read, the result as f(x) in the clear
        var kind = edge.id === "agg-res" ? "res" : edge.id.indexOf("a-") === 0 ? "key" : "ct";
        g.setAttribute("class", "pk " + kind);
        g.innerHTML = kind === "key" ? '<g transform="translate(-34,-12)"><use href="#k-auth" width="70" height="24"/><use href="#k-sum" width="70" height="24"/><use href="#k-any" width="70" height="24"/></g>' : kind === "ct" ? '<rect x="-27" y="-11" width="54" height="22" rx="6"/><text class="hxt" y="4" text-anchor="middle">' + C.hex(2) + " " + C.hex(2) + "</text>" : '<circle r="11"/>';
        var tx = null;
        if (edge.label) {
          tx = document.createElementNS(SVGNS, "text");
          tx.setAttribute("class", "pkt-label"); tx.setAttribute("x", "-14"); tx.setAttribute("y", "-17");
          tx.textContent = edge.label; g.appendChild(tx);
        }
        pk.appendChild(g);
        function place(f) {
          var p = path.getPointAtLength(edge.rev ? len * (1 - f) : len * f);
          g.setAttribute("transform", "translate(" + p.x.toFixed(1) + "," + p.y.toFixed(1) + ")");
          // the label fades before the packet reaches its node, so that it never covers the node's title
          if (tx) tx.style.opacity = f < 0.75 ? "1" : String(Math.max(0, (1 - f) / 0.25));
        }
        if (reduce) { place(1); resolve(); return; }
        var dur = edge.solo ? Math.max(260, len * 4.2) : Math.max(600, Math.min(1500, len * 3)), start = null;
        function tick(now) {
          if (my !== token) { resolve(); return; }
          if (start === null) start = now;
          var f = Math.min(1, (now - start) / dur);
          var e = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
          place(e);
          if (f < 1) requestAnimationFrame(tick); else resolve();
        }
        requestAnimationFrame(tick);
      });
    }
    function show(k, announce) {
      token++; var my = token;
      clearTimeout(timer);
      clear();
      var s = steps()[k];
      on(s.nodes);
      follow(s.after && s.after.length ? s.after : s.nodes);
      var l = list();
      if (l) {
        l.setAttribute("aria-live", announce ? "polite" : "off");
        l.querySelectorAll("li").forEach(function (li, i) {
          li.classList.toggle("is-on", i === k);
          if (i === k) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
        });
      }
      // a step's label goes on its first packet only
      var edges = (s.edges || []).map(function (e, i) {
        var o = typeof e === "string" ? { id: e, label: i === 0 ? s.label : "" } : e;
        if (s.seq) { o.solo = true; if (!o.label) o.label = s.label; }
        return o;
      });
      var run = s.seq
        ? edges.reduce(function (p, e) { return p.then(function () { return my === token ? packet(e, my) : null; }); }, Promise.resolve())
        : Promise.all(edges.map(function (e) { return packet(e, my); }));
      run.then(function () {
        if (my !== token) return;
        on(s.after);
        schedule(k === steps().length - 1 ? 2800 : 1700);
      });
    }
    function schedule(ms) {
      clearTimeout(timer);
      if (!playing || !inView || document.hidden) return;
      timer = setTimeout(function () {
        idx = (idx + 1) % steps().length;
        if (!idx && !own) variant(tabs[(tabs.map(function (b) { return b.getAttribute("data-scn"); }).indexOf(scn) + 1) % tabs.length]);
        show(idx, false);
      }, ms);
    }
    function setPlaying(p) {
      playing = p;
      if (playBtn) {
        playBtn.setAttribute("aria-label", C.tr(p ? "Pause" : "Play"));
        playBtn.querySelector("use").setAttribute("href", p ? "#i-pause" : "#i-play");
      }
      if (p) schedule(400); else clearTimeout(timer);
      rest();
    }
    function rest() { el.classList.toggle("rest", !playing || !inView); } // the dashes of the lit edges stop too
    function go(k) { setPlaying(false); idx = (k + steps().length) % steps().length; show(idx, true); }
    function variant(b) {
      tabs.forEach(function (o) { o.setAttribute("aria-pressed", o === b ? "true" : "false"); });
      scn = b.getAttribute("data-scn"); idx = 0; setVariant();
    }
    tabs.forEach(function (b) { b.addEventListener("click", function () { own = true; variant(b); show(0, true); }); }); // a chosen variant stays
    lists.forEach(function (l) {
      l.querySelectorAll("li").forEach(function (li, i) {
        li.addEventListener("click", function () { if (l.getAttribute("data-scn") === scn) go(i); });
      });
    });
    var prev = el.querySelector(".prev"), next = el.querySelector(".next");
    if (prev) prev.addEventListener("click", function () { go(idx - 1); });
    if (next) next.addEventListener("click", function () { go(idx + 1); });
    if (playBtn) playBtn.addEventListener("click", function () { own = false; setPlaying(!playing); });
    document.addEventListener("visibilitychange", function () { if (!document.hidden) schedule(600); });
    if (hasIO) new IntersectionObserver(function (es) {
      es.forEach(function (e) { inView = e.isIntersecting; if (inView) schedule(500); else clearTimeout(timer); });
      rest();
    }, { threshold: 0.15 }).observe(el);
    players.push({ play: function (p) { if (p !== playing) setPlaying(p); } });
    var stage = el.querySelector(".pstage"), width = 0;
    function reserve() { // the longest list of steps sets the height, so that nothing below moves
      if (window.innerWidth === width) return;
      width = window.innerWidth; stage.style.minHeight = "";
      var m = 0;
      lists.forEach(function (l) { lists.forEach(function (o) { o.hidden = o !== l; }); m = Math.max(m, stage.offsetHeight); });
      stage.style.minHeight = m + "px"; setVariant();
    }
    window.addEventListener("resize", reserve);
    reserve(); rest();
    setPlaying(playing);
    show(0, false);
  }

  var cAll = ["c1", "c2", "c3"];
  var ROUND_STEPS = {
    mcfe: [
      { nodes: ["auth"], edges: ["a-c1", "a-c2", "a-c3"], label: "skᵢ", after: cAll },
      { nodes: cAll, edges: ["c1-agg", "c2-agg", "c3-agg"], label: "ct", after: ["agg"] },
      { nodes: ["auth"], edges: [{ id: "a-agg", label: "dk_y" }], after: ["agg"] },
      { nodes: ["agg"], edges: [{ id: "agg-res", label: "Σ" }], after: ["res"] }
    ],
    thr: [
      { nodes: ["auth"],
      edges: [{ id: "a-c1", label: "skᵢ" }, { id: "a-c2" }, { id: "a-c3" }, { id: "a-s1", label: "share" }, { id: "a-s2" }, { id: "a-s3" }],
        after: ["c1", "c2", "c3", "s1", "s2", "s3"] },
      { nodes: cAll, edges: ["c1-s1", "c1-s2", "c1-s3", "c2-s1", "c2-s2", "c2-s3", "c3-s1", "c3-s2", "c3-s3"], after: ["s1", "s2", "s3"] },
      { nodes: ["s1", "s2"], edges: [{ id: "s1-comb", label: "partial" }, { id: "s2-comb" }], after: ["comb"] },
      { nodes: ["comb"], edges: [{ id: "agg-res", label: "Σ" }], after: ["res"] }
    ],
    dec: [
      { nodes: ["joint"], edges: ["a-c1", "a-c2", "a-c3"], label: "keys", after: cAll },
      { nodes: cAll, edges: [{ id: "c1-agg", label: "ct + dkᵢ" }, { id: "c2-agg" }, { id: "c3-agg" }], after: ["aggd"] },
      { nodes: ["aggd"], edges: [{ id: "agg-res", label: "Σ" }], after: ["res"] }
    ]
  };
  all$("[data-player]").forEach(function (el) { Player(el, C.tr(ROUND_STEPS)); });

  /* ---- the programs: while the code runs, the wall beside it shows what each line does ---- */
  (function () {
    var sec = $(".run"), w2 = $(".w2"), cv2 = $("canvas", w2), rEl = $(".rows", w2), tabs = $$('[role="tab"]', sec), pns = $$(".pn", sec),
        pk = new Key(), go2 = new Spring(52, 13), tu2 = new Spring(42, 12), G2 = 0, U2 = 0, clk = 0, q = [], qi = 0, sc, fr;
    var F3 = [["Features", "3.5, 1.2, 0.8", "5e 11 a8 d3 70"]], jt = null;
    var PR = C.tr({ // rows of the wall; the lines (from 0) that encrypt, that make the key, that open; what comes out
      sum: { r: RND, e: [10, 11], o: 15, p: 16, f: "sum", w: "any", c: "auth", v: "[1.1 1.2]" },
      servers: { r: RND, e: [9, 10], o: 14, p: 15, f: "sum", w: "any", c: "srv", v: "[1.1 1.2]" },
      clients: { r: RND, e: [9, 10], o: 14, p: 15, f: "sum", w: "any", c: "cli", v: "[1.1 1.2]" },
      score: { r: F3, e: [7, 7], o: 10, p: 10, f: "ip", w: "any", c: "auth", v: "2.15" },
      split: { r: [["bank", "3.5, 1.2, 0.8", "c4 0e 92 7d 31"], ["clinic", "0.3, −2.1", "6b f2 18 a5 0d"]], e: [12, 13], o: 17, p: 17, f: "sum",
        w: "any", c: "auth", v: "[1.4 0. ]" },
      policy: { r: F3, e: [12, 13], o: 15, p: 15, f: "ip", w: "pol", c: "auth", v: "2.15", no: 17, np: 19 },
      identity: { r: F3, e: [9, 9], o: 11, p: 11, f: "ip", w: "id", c: "auth", v: "2.15", no: 13, np: 15 },
      circuit: { r: [["Features", "1.5, −0.25, 0.5", "c2 70 1f 8b 46"]], k: 11, e: [15, 16], o: 18, p: 18, f: "circ", w: "any", c: "auth",
        v: "1" } }), IDS = tabs.map(function (t) {
        return t.id.slice(2);
      });
    $(".dim", w2).textContent = dimt + dimt;
    function sel(i) {
      tabs.forEach(function (t, k) {
        t.setAttribute("aria-selected", k === i);
        t.tabIndex = k === i ? 0 : -1;
        t.classList.toggle("on", k === i);
        pns[k].hidden = k !== i;
      });
    }
    function shut(c) { w2.className = "wall w2" + (c || ""); }
    function plan(i, live) { // [seconds, what happens]
      var a = PR[IDS[i]], p = pns[i], pre = $("pre", p), L = $("code", pre).textContent.split("\n"), out = $(".out code", p),
          O = out.getAttribute("data-o") || out.textContent, t = .5, C9 = [];
      out.setAttribute("data-o", O); var outs = O.split("\n");
      function cue(s, fn) { C9.push([s, fn]); }
      function key3(s) {
        ["w", "c", "f"].forEach(function (d, n) {
          cue(s + n * .22, function () { pk.hid[d] = false; pk.on[d] = a[d]; pk.sp[d].x = live ? 0 : 1; pk.sp[d].v = 0; });
        });
      }
      L.forEach(function (l, n) {
        if (!l.trim()) return; cue(t, function () { pre.style.setProperty("--l", n); });
        if (n === a.e[1]) {
          a.r.forEach(function (r, k) {
            cue(t + .1 + k * .18, function () { var li = $$("li", rEl)[k]; li.className = "in"; if (live) scramble($("code", li), r[2]); });
          });
          t += .75;
        }
        if (n === (a.k || a.o - (a.o === a.e[1] ? 0 : 1)) || (n === a.o && !a.k && a.o - 1 !== n && !L[a.o - 1].trim())) {
          if (!a.did) { a.did = 1; key3(t + .1); t += .7; }
        }
        if (n === a.o) {
          if (!a.did) { a.did = 1; key3(t + .1); t += .7; }
          if (a.c === "srv") {
            cue(t, function () { if (live) { jt.send(0); jt.send(2); } });
            cue(t + 1.3, function () { jt.count(2); });
            cue(t + 1.6, function () { if (live) jt.drop(); });
            t += .8;
          } else {
            cue(t + .25, function () { G2 = 1; });
            cue(t + .85, function () { U2 = 1; });
          }
          cue(t + 1.45, function () { shut(" open"); });
          t += 1.7;
        }
        if (n === a.p) cue(t + .1, function () { out.textContent = outs[0]; });
        if (n === a.no) {
          t += .5;
          cue(t, function () { if (live) { G2 = U2 = 0; shut(); } });
          cue(t + .75, function () { if (live) { pk.fr.w = 0; pk.sp.w.x = 0; } });
          cue(t + 1.5, function () { if (live) G2 = 1; });
          cue(t + 2.15, function () { if (live) shut(" bad"); });
          t += 2.5;
        }
        if (n === a.np) cue(t + .1, function () { out.textContent = O; });
        t += /^\s*#/.test(l) ? .34 : .17;
      });
      delete a.did; C9.sort(function (x, y) { return x[0] - y[0]; }); C9.end = t + (a.no ? 2.8 : 3.8); return C9;
    }
    function play(i, live) {
      var a = PR[IDS[i]], p = pns[i];
      sel(i);
      q = plan(i, live);
      qi = 0;
      clk = 0;
      G2 = U2 = 0;
      pk.away = a.c === "srv" ? 1 : 0;
      if (pk.away) { // the servers stand under the ciphertexts, the hatch is 592 px down (site.css)
        jt = jt || new Joint(w2, C.tr(SRV));
        var w = w2.clientWidth, cw = Math.min(120, (w - 48) / 3), x = [w / 2 - cw - 10, w / 2, w / 2 + cw + 10], f3 = x.map(function (q) { return [q, 338]; });
        jt.place({ down: true, from: f3, c: [w / 2, 478], r: 44, end: [w / 2, 592], bend: f3.map(function (q) { return [q[0], 388]; }), out: f3.map(function (q) { return [q[0], 372]; }),
          cards: x.map(function (q) { return [q, 308, cw]; }) });
      }
      if (jt) { jt.show(false); jt.show(pk.away); }
      pk.fr = { w: 1, c: 1, f: 1 };
      pk.hid = { w: 1, c: 1, f: 1 };
      ["w", "c", "f"].forEach(function (d) { pk.on[d] = a[d]; });
      shut();
      rEl.innerHTML = a.r.map(function (r) {
        return '<li class="' + (live ? "clear in" : "") + '"><b>' + r[0] + "</b><code>" + (live ? r[1] : r[2]) + "</code><i>" + C.tr("stays closed") + "</i></li>";
      }).join("");
      $(".ov", w2).textContent = a.v;
      p.classList.toggle("busy", !!live);
      $(".out code", p).setAttribute("data-o", $(".out code", p).getAttribute("data-o") || $(".out code", p).textContent);
      if (live) $(".out code", p).textContent = "\u00a0"; else { q.forEach(function (c) { c[1](); }); qi = q.length; } if (fr) fr.kick();
    }
    var LEN = PR && tabs.map(function (_, i) { return plan(i, false).end * 1000; });
    sc = C.scene({ el: sec, n: tabs.length, dur: function (i) { return LEN[i]; }, bar: function (i) {
      return tabs[i];
    }, margin: "-40% 0px -40% 0px", show: function (i, live) {
      play(i, live && !C.paused);
    } });
    fr = C.frame(w2, function (dt) {
      if (!C.paused && sc.vis) { clk += dt; while (qi < q.length && q[qi][0] <= clk) q[qi++][1](); }
      if (!cv2.offsetWidth) return !C.paused;
      var w = cv2.clientWidth, h = cv2.clientHeight, s = Math.min(.56, w / 300), g = go2.to(G2, dt), u = tu2.to(U2, dt);
      // the key hangs with its tip above the hatch; it goes down behind the hatch, which starts 170 px above the end of the canvas
      var tip = h - 172, y = tip - 268 * s + g * (12 + 126 * s);
      K.draw(cv2, w, h, Math.min(2, window.devicePixelRatio || 1), { s: s, x: 0, y: h / 2 - y, down: true },
        pk.parts(dt, K.about(330, 110, K.scale(1, Math.cos(u * 2 * PI)))));
      return !C.paused;
    });
    tabs.forEach(function (t, i) {
      t.addEventListener("click", function () { sc.pick(i); });
      t.addEventListener("keydown", function (e) {
        var j = { ArrowDown: i + 1, ArrowRight: i + 1, ArrowUp: i - 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
        if (j === undefined) return;
        e.preventDefault();
        j = (j + tabs.length) % tabs.length;
        sc.pick(j);
        tabs[j].focus();
      });
    });
    $(".pns", sec).addEventListener("focusin", function () { sc.solo = true; });
    function reserve() { var m = 0,
        b = $(".pns", sec); b.style.minHeight = "";
        pns.forEach(function (p) { var h = p.hidden; p.hidden = false; m = Math.max(m, p.offsetHeight); p.hidden = h; });
        b.style.minHeight = m + "px";
      }
    reserve(); window.addEventListener("resize", reserve); C.onfonts(reserve);
  })();

  /* ---- the finder: pick the parts of a key, get the ids ---- */
  var st = { f: "sum", w: "any", c: "auth" }, box = $(".cfk"), cc = $("canvas", box), res = $("#schemes .res"), fs, more = false, SHOWN = 12,
      FIRST = { f: "ip", w: "any", c: "auth" }, DIMS = ["f", "w", "c"];
  var cfr = C.frame(box, function (dt) {
    var w = box.clientWidth, h = box.clientHeight;
    K.draw(cc, w, h, Math.min(2, window.devicePixelRatio || 1), { s: Math.min(w / 640, h / 226), x: 0, y: 4 }, cfg.parts(dt, null, !C.match(st).some(function (s) {
      return s.st === "reviewed";
    })));
    return !C.paused;
  });
  function draw() {
    DIMS.forEach(function (d) {
      cfg.hid[d] = !st[d];
      if (!st[d]) cfg.on[d] = FIRST[d]; else if (cfg.on[d] !== st[d] || cfg.was && !cfg.was[d]) { cfg.on[d] = ""; cfg.set(d, st[d]); }
    });
    cfg.was = { f: st.f, w: st.w, c: st.c };
    cfg.fr.c = cfg.fr.w = 1;
    cfr.kick();
    $$("fieldset button").forEach(function (b) { var d = b.getAttribute("data-d"), v = b.getAttribute("data-v"),
        q = { f: st.f, w: st.w, c: st.c }; b.setAttribute("aria-pressed", st[d] === v); q[d] = v; b.classList.toggle("none", !C.match(q).length); });
    var here = C.match(st),
        l = here.filter(function (s) {
          return (!$("#fd-rev").checked || s.st === "reviewed") && (!$("#fd-lat").checked || /LWE/.test(s.kind));
        }).sort(function (a, b) { return C.ORDER.indexOf(a.st) - C.ORDER.indexOf(b.st); }),
        all = more || l.length <= SHOWN + 1;
    $(".resn").textContent = l.length ? C.fill(l.length === 1 ? "{n} scheme fits" : "{n} schemes fit", { n: l.length }) : C.fill("None of the {n} schemes here passes the filter", { n: here.length });
    $("ul", res).innerHTML = (all ? l : l.slice(0, SHOWN - 1)).map(function (s) {
      return "<li><code>" + s.id + "</code>" + (s.ref ? "<small>" + C.tr("refused under standard") + "</small>" : "") + "<span>" + C.tr(s.kind) + '</span><span class="bd ' + C.ST[s.st] + '">' + C.tr(s.st) + '</span><button type="button" class="cp" data-copy="' + s.id + '" aria-label="' + C.fill("Copy the id {id}", s) + '">' + C.tr("Copy") + "</button></li>";
    }).join("") + (all ? "" : '<li class="all"><button type="button">' + C.fill("Show all {n}", { n: l.length }) + "</button></li>");
    var n = [];
    if (st.f === "sum" && st.c === "auth" && st.w === "any") n.push("mcfe schemes take one label per round; mife schemes have no labels and are for one-shot inputs.");
    if ((!st.f || st.f === "ip") && st.w === "pol" && (!st.c || st.c === "auth")) n.push("For sife/cp_ab_pairing and sife/kp_ab_pairing_adaptive, t of s key servers can issue the key instead of one authority (experimental).");
    if (st.f === "circ") n.push("For small models: about a megabyte per key slot for a logistic regression over 100 features with bcfe/gc_ristretto255.");
    if (l.some(function (s) { return s.st === "known-insecure"; })) n.push("Known-insecure schemes are for experiments only.");
    $(".resx").textContent = C.tr(n).join(" ");
  }
  var TRY = [["sum", "any", "auth"], ["sum", "any", "srv"], ["ip", "pol", "auth"], ["quad", "any", "auth"], ["ip", "id", "auth"],
    ["circ", "any", "auth"], ["sum", "any", "cli"], ["ip", "pol", "many"]];
  fs = C.scene({ el: $(".cfg"), n: TRY.length, dur: 3600, show: function (i) {
    st = { f: TRY[i][0], w: TRY[i][1], c: TRY[i][2] };
    more = false;
    draw();
  } });
  function hand() { fs.solo = true; }
  $(".cfq").addEventListener("click", function (e) { // no scheme answers all three this way: open the other questions, one if that is enough
    var b = e.target.closest("button");
    if (!b) return;
    hand();
    var d = b.getAttribute("data-d"), q = { f: st.f, w: st.w, c: st.c };
    q[d] = b.getAttribute("data-v");
    if (!C.match(q).length) { var o = DIMS.filter(function (k) { return k !== d; }),
        one = o.filter(function (k) {
          var t = { f: q.f, w: q.w, c: q.c };
          t[k] = "";
          return C.match(t).length;
        })[0]; if (one) q[one] = ""; else o.forEach(function (k) { q[k] = ""; }); }
    st = q; more = false; draw();
  });
  res.addEventListener("click", function (e) { if (e.target.closest(".all")) { hand(); more = true; draw(); } });
  ["#fd-rev", "#fd-lat"].forEach(function (s) { $(s).addEventListener("change", function () { hand(); draw(); }); });
  $$("a[data-find]").forEach(function (a) {
    a.addEventListener("click", function () {
      var v = a.getAttribute("data-find").split(":");
      hand();
      st = { f: "", w: "", c: "" };
      st[v[0]] = v[1];
      draw();
    });
  });

  /* ---- the table of all schemes ---- */
  $$(".matrix-card").forEach(function (card) {
    var detail = $(".cell-detail", card), cells = $$(".cell", card);
    cells.forEach(function (c) { c.setAttribute("aria-pressed", "false"); c.addEventListener("click", function () {
      cells.forEach(function (o) { o.setAttribute("aria-pressed", o === c ? "true" : "false"); });
      detail.innerHTML = "<h4>" + C.esc(c.getAttribute("data-cell")) + "</h4><ul>" + c.getAttribute("data-schemes").split(";").map(function (t) {
        var f = t.split("|");
        return "<li><code>" + C.esc(f[0]) + '</code><span class="bd ' + C.ST[f[1]] + '">' + C.tr(f[1]) + "</span>" + (f[3] ? "<span>" + C.esc(C.tr(f[3] + " tier")) + "</span>" : "") + (f[2] ? "<small>" + C.tr("refused under standard") + "</small>" : "") + "</li>";
      }).join("") + "</ul>";
    }); });
  });
  /* ---- the comparison walks from the input to the result ---- */
  var lanes = $(".lanes");
  if (lanes) C.scene({ el: lanes, n: 3, dur: function (i) { return i === 2 ? 3200 : 1900; }, show: function (i, live) {
    if (live) lanes.setAttribute("data-at", i + 1); else lanes.removeAttribute("data-at");
  } });
  /* ---- things that happen once, when they come into view ---- */
  $$(".hooks li").forEach(function (l, i) { l.style.setProperty("--n", i); });
  [".hooks", ".sbar", ".pgs"].forEach(function (s) { var e = $(s); C.seen(e, function (v) { if (v) e.classList.add("in"); }, "-18% 0px"); });
  document.addEventListener("click", function (ev) {
    var b = ev.target.closest("[data-copy-el]");
    if (b) C.copy(b, $(b.getAttribute("data-copy-el")).textContent);
    var m = $(".mn");
    if (m && m.open && (!ev.target.closest(".mn") || ev.target.closest(".mn a"))) m.open = false;
  });
  /* ---- the film: a play button on its poster, the browser's own controls once it runs ---- */
  $$("[data-play]").forEach(function (b) {
    var v = b.parentNode.querySelector("video");
    v.controls = false;
    b.addEventListener("click", function () { v.controls = true; b.hidden = true; v.play(); v.focus(); });
  });
  /* ---- the navigation marks the section in view ---- */
  var links = $$('.bar > a.l[href^="#"]'), secs = links.map(function (a) { return $(a.getAttribute("href")); }).concat($("#performance"));
  function spy() { var y = window.innerHeight * .4,
      on = -1; secs.forEach(function (s, i) { if (s.getBoundingClientRect().top <= y) on = i; });
      links.forEach(function (a, i) { if (i === on) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current"); });
    }
  window.addEventListener("scroll", spy, { passive: true }); spy();
})();
