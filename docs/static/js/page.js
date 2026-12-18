/* SurF project page: theme switch, navigation, BibTeX copy and two interactive explainers.
 * The explainers simulate point processes with their exact intensities (no learned model),
 * to show what the time-rescaling map does; SurF learns that map from data. */
(function () {
  "use strict";

  var REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var SVGNS = "http://www.w3.org/2000/svg";
  var renderers = [];

  // ---------------------------------------------------------------- utilities
  function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
  function palette() {
    return {
      ink: css("--ink"), soft: css("--ink-soft"), faint: css("--ink-faint"), rule: css("--rule"),
      bgSoft: css("--bg-soft"), card: css("--bg-card"), accent: css("--accent"), gold: css("--gold"),
      grey: css("--grey-mark"), types: [css("--type-a"), css("--type-b"), css("--type-c")]
    };
  }
  function mulberry32(a) {
    return function () {
      a |= 0; a = a + 0x6D2B79F5 | 0;
      var t = Math.imul(a ^ a >>> 15, 1 | a);
      t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
      return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
  }
  function ease(u) { u = Math.max(0, Math.min(1, u)); return 0.5 - 0.5 * Math.cos(Math.PI * u); }
  function animate(ms, step) {
    return new Promise(function (resolve) {
      if (REDUCED || ms <= 0) { step(1); resolve(); return; }
      var t0 = performance.now();
      function frame(now) {
        var u = Math.min(1, (now - t0) / ms);
        step(u);
        if (u < 1) requestAnimationFrame(frame); else resolve();
      }
      requestAnimationFrame(frame);
    });
  }
  function wait(ms) { return new Promise(function (r) { setTimeout(r, REDUCED ? 0 : ms); }); }
  function f(x, d) { return (+x).toFixed(d === undefined ? 1 : d); }
  function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;"); }
  var SHAPES = ["circle", "square", "triangle"];
  function marker(shape, x, y, r, fill, stroke, sw, extra) {
    extra = extra || "";
    var common = ' fill="' + fill + '" stroke="' + stroke + '" stroke-width="' + sw + '" ' + extra;
    if (shape === "square") {
      return '<rect x="' + f(x - r * 0.9, 2) + '" y="' + f(y - r * 0.9, 2) + '" width="' + f(1.8 * r, 2) +
        '" height="' + f(1.8 * r, 2) + '" rx="1.5"' + common + '/>';
    }
    if (shape === "triangle") {
      var h = r * 1.15;
      return '<path d="M' + f(x, 2) + ' ' + f(y - h, 2) + 'L' + f(x + h, 2) + ' ' + f(y + h * 0.8, 2) + 'L' +
        f(x - h, 2) + ' ' + f(y + h * 0.8, 2) + 'Z"' + common + '/>';
    }
    return '<circle cx="' + f(x, 2) + '" cy="' + f(y, 2) + '" r="' + f(r, 2) + '"' + common + '/>';
  }
  function text(x, y, s, opts) {
    opts = opts || {};
    return '<text x="' + f(x, 1) + '" y="' + f(y, 1) + '" font-size="' + (opts.size || 13) + '"' +
      (opts.anchor ? ' text-anchor="' + opts.anchor + '"' : "") +
      (opts.weight ? ' font-weight="' + opts.weight + '"' : "") +
      (opts.fill ? ' style="fill:' + opts.fill + '"' : "") +
      (opts.opacity !== undefined ? ' opacity="' + f(opts.opacity, 2) + '"' : "") +
      (opts.italic ? ' font-style="italic"' : "") + '>' + s + '</text>';
  }
  function line(x1, y1, x2, y2, stroke, sw, extra) {
    return '<line x1="' + f(x1, 2) + '" y1="' + f(y1, 2) + '" x2="' + f(x2, 2) + '" y2="' + f(y2, 2) +
      '" stroke="' + stroke + '" stroke-width="' + sw + '" ' + (extra || "") + '/>';
  }
  function arrowHead(x, y, angle, size, fill) {
    var a1 = angle + Math.PI * 0.85, a2 = angle - Math.PI * 0.85;
    return '<path d="M' + f(x, 2) + ' ' + f(y, 2) + 'L' + f(x + size * Math.cos(a1), 2) + ' ' +
      f(y + size * Math.sin(a1), 2) + 'L' + f(x + size * Math.cos(a2), 2) + ' ' + f(y + size * Math.sin(a2), 2) +
      'Z" fill="' + fill + '"/>';
  }
  function axisArrow(x1, x2, y, color, sw) {
    return line(x1, y, x2 - 6, y, color, sw) + arrowHead(x2, y, 0, 9, color);
  }

  // Tooltip shared logic: ``points`` is a list of {x, y, html} in SVG units.
  function attachTooltip(demo, svg, getPoints) {
    var tip = demo.querySelector(".tooltip");
    svg.addEventListener("mousemove", function (ev) {
      var box = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
      var sx = box.width / vb.width, sy = box.height / vb.height;
      var mx = (ev.clientX - box.left) / sx, my = (ev.clientY - box.top) / sy;
      var best = null, bestD = 14 / Math.min(sx, 1);
      getPoints().forEach(function (p) {
        var d = Math.hypot(p.x - mx, p.y - my);
        if (d < bestD) { bestD = d; best = p; }
      });
      if (!best) { tip.classList.remove("show"); return; }
      tip.innerHTML = best.html;
      var dbox = demo.getBoundingClientRect();
      var left = box.left - dbox.left + best.x * sx + 12, top = box.top - dbox.top + best.y * sy - 40;
      tip.style.left = Math.min(left, dbox.width - tip.offsetWidth - 8) + "px";
      tip.style.top = Math.max(4, top) + "px";
      tip.classList.add("show");
    });
    svg.addEventListener("mouseleave", function () { tip.classList.remove("show"); });
  }

  // ---------------------------------------------------------------- theme, nav, bibtex
  var themeBtn = document.getElementById("theme-switch");
  if (themeBtn) {
    themeBtn.addEventListener("click", function () {
      var dark = document.documentElement.getAttribute("data-theme") !== "dark";
      document.documentElement.setAttribute("data-theme", dark ? "dark" : "light");
      try { localStorage.setItem("surf-theme", dark ? "dark" : "light"); } catch (e) {}
      renderers.forEach(function (r) { r(); });
    });
  }

  var navLinks = Array.prototype.slice.call(document.querySelectorAll("nav.toc a"));
  if ("IntersectionObserver" in window && navLinks.length) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        navLinks.forEach(function (a) { a.classList.toggle("active", a.getAttribute("href") === "#" + e.target.id); });
      });
    }, { rootMargin: "-40% 0px -55% 0px" });
    document.querySelectorAll("main section").forEach(function (s) { io.observe(s); });
  }

  var copyBtn = document.getElementById("copy-bib");
  if (copyBtn) {
    copyBtn.addEventListener("click", function () {
      var txt = document.getElementById("bib-text").textContent;
      var done = function () { copyBtn.textContent = "Copied"; setTimeout(function () { copyBtn.textContent = "Copy"; }, 1600); };
      if (navigator.clipboard) navigator.clipboard.writeText(txt).then(done, done); else done();
    });
  }

  // ---------------------------------------------------------------- story clips
  // Each story GIF starts from its first frame when it first scrolls into view, and again on Replay.
  // A fresh object URL restarts a GIF (or a fresh query string when fetch is unavailable).
  (function () {
    var figs = Array.prototype.slice.call(document.querySelectorAll(".story-fig"));
    var plays = 0;
    function restart(img) {
      var src = img.getAttribute("data-gif");
      if (!img._blob) {
        img._blob = window.fetch && location.protocol !== "file:"
          ? fetch(src).then(function (r) { return r.ok ? r.blob() : null; }).catch(function () { return null; })
          : Promise.resolve(null);
      }
      img._blob.then(function (blob) {
        if (img._url) { URL.revokeObjectURL(img._url); img._url = null; }
        if (blob) { img._url = URL.createObjectURL(blob); img.src = img._url; return; }
        plays += 1;
        img.src = src + (src.indexOf("?") < 0 ? "?" : "&") + "play=" + plays;
      });
    }
    figs.forEach(function (fig) {
      var img = fig.querySelector("img"), btn = fig.querySelector(".replay");
      img.setAttribute("data-gif", img.getAttribute("src"));
      if (btn) btn.addEventListener("click", function () { restart(img); });
    });
    if (REDUCED || !("IntersectionObserver" in window)) return;
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (!e.isIntersecting) return;
        io.unobserve(e.target);
        restart(e.target.querySelector("img"));
      });
    }, { threshold: 0.5 });
    figs.forEach(function (f) { io.observe(f); });
  })();

  // ---------------------------------------------------------------- three-step clip player
  // Each step is its own GIF. Clips play in turn until the reader picks one; a GIF is restarted
  // from its first frame by giving it a fresh object URL (or a fresh query string off a server).
  (function () {
    var root = document.getElementById("steps");
    if (!root) return;
    var tabs = Array.prototype.slice.call(root.querySelectorAll(".step-tab"));
    var caps = Array.prototype.slice.call(root.querySelectorAll(".step-caps .caption"));
    var img = document.getElementById("step-img"), panel = document.getElementById("step-panel");
    var blobs = {}, liveUrl = null, plays = 0, timer = null, current = 0, auto = !REDUCED;

    function fetchBlob(src) {
      if (blobs[src] || !window.fetch || location.protocol === "file:") return;
      blobs[src] = fetch(src).then(function (r) { return r.ok ? r.blob() : null; }).catch(function () { return null; });
    }
    function freshUrl(src) {
      return (blobs[src] || Promise.resolve(null)).then(function (blob) {
        if (liveUrl) { URL.revokeObjectURL(liveUrl); liveUrl = null; }
        if (blob) { liveUrl = URL.createObjectURL(blob); return liveUrl; }
        plays += 1;
        return src + (src.indexOf("?") < 0 ? "?" : "&") + "play=" + plays;
      });
    }
    function startClock(tab) {
      var bar = tab.querySelector(".bar"), ms = +tab.getAttribute("data-ms");
      tabs.forEach(function (t) { var b = t.querySelector(".bar"); b.classList.remove("run", "full"); b.style.transitionDuration = "0ms"; });
      if (REDUCED) { bar.classList.add("full"); return; }
      void bar.offsetWidth;                                  // restart the CSS transition
      bar.style.transitionDuration = ms + "ms";
      bar.classList.add("run");
      clearTimeout(timer);
      if (auto) timer = setTimeout(function () { show((current + 1) % tabs.length, false); }, ms + 500);
    }
    function show(i, focus) {
      current = i;
      var tab = tabs[i], step = tab.id.replace("tab-", "");
      tabs.forEach(function (t, j) { t.setAttribute("aria-selected", j === i); t.tabIndex = j === i ? 0 : -1; });
      if (focus) tab.focus();
      panel.setAttribute("aria-labelledby", tab.id);
      caps.forEach(function (c) { c.hidden = c.getAttribute("data-step") !== step; });
      clearTimeout(timer);
      freshUrl(tab.getAttribute("data-src")).then(function (url) {
        if (current !== i) return;
        img.onload = function () { img.onload = null; startClock(tab); };
        img.alt = tab.getAttribute("data-alt");
        img.src = url;
      });
    }
    tabs.forEach(function (t, i) {
      t.tabIndex = i === 0 ? 0 : -1;
      t.addEventListener("click", function () { auto = false; show(i, false); });
      t.addEventListener("keydown", function (ev) {
        var j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[ev.key];
        if (j === undefined) return;
        ev.preventDefault();
        auto = false;
        show((j + tabs.length) % tabs.length, true);
      });
    });
    tabs.forEach(function (t) { fetchBlob(t.getAttribute("data-src")); });
    if (img.complete) startClock(tabs[0]);
    else img.addEventListener("load", function first() { img.removeEventListener("load", first); startClock(tabs[0]); });
  })();

  // ---------------------------------------------------------------- head sketches
  function drawSketches() {
    var P = palette();
    document.querySelectorAll("[data-shape]").forEach(function (g) {
      var kind = g.getAttribute("data-shape"), ev = [14, 82, 150], out = "", base = 62;
      out += line(4, base, 196, base, P.rule, 1.5);
      ev.forEach(function (x) { out += line(x, base, x, base - 56, P.faint, 1, 'stroke-dasharray="2 3"'); });
      var d = "";
      for (var i = 0; i < ev.length; i++) {
        var x0 = ev[i], x1 = i + 1 < ev.length ? ev[i + 1] : 196;
        for (var x = x0; x <= x1; x += 2) {
          var s = (x - x0) / 60, lam;
          if (kind === "moe") lam = 6 + 40 * Math.exp(-3 * s);
          else if (kind === "csb") lam = 6 + 42 * (1 - Math.exp(-1.6 * s)) * s;
          else lam = 8 + 44 * (s / 0.35) * Math.exp(1 - s / 0.35);
          d += (x === x0 ? "M" : "L") + f(x, 1) + " " + f(base - Math.min(lam, 54), 1);
        }
      }
      out += '<path d="' + d + '" fill="none" stroke="' + P.accent + '" stroke-width="2.4" stroke-linejoin="round"/>';
      g.innerHTML = out;
    });
  }
  drawSketches();
  renderers.push(drawSketches);

  // ================================================================ explainer 1
  // Three datasets in three clocks collapse onto one Exp(1) noise after time rescaling.
  (function () {
    var demo = document.getElementById("demo-collapse");
    if (!demo) return;
    var svg = demo.querySelector("svg"), layer = svg.querySelector(".layer"), status = demo.querySelector(".status");
    var rng = mulberry32(11);
    var N_SHOW = 24, N_CDF = 400;

    function hawkes(mu, alpha, beta, n) {          // one-type Hawkes, exponential kernel
      var ts = [], t = 0;
      while (ts.length < n) {
        var ub = mu;
        for (var j = 0; j < ts.length; j++) ub += alpha * beta * Math.exp(-beta * (t - ts[j]));
        t += -Math.log(1 - rng()) / ub;
        var lam = mu;
        for (j = 0; j < ts.length; j++) lam += alpha * beta * Math.exp(-beta * (t - ts[j]));
        if (rng() * ub <= lam) ts.push(t);
      }
      var z = [], prev = 0;
      for (var i = 0; i < ts.length; i++) {
        var s = mu * (ts[i] - prev);
        for (j = 0; j < i; j++) s += alpha * (Math.exp(-beta * (prev - ts[j])) - Math.exp(-beta * (ts[i] - ts[j])));
        z.push(s); prev = ts[i];
      }
      return { t: ts, z: z };
    }
    function weibull(k, scale, n) {
      var ts = [], z = [], t = 0;
      for (var i = 0; i < n; i++) {
        var e = -Math.log(1 - rng()), g = scale * Math.pow(e, 1 / k);
        t += g; ts.push(t); z.push(e);
      }
      return { t: ts, z: z };
    }
    function switching(fast, slow, stay, n) {
      var ts = [], z = [], t = 0, rate = 1, m = 0;
      for (var i = 0; i < n; i++) {
        var e = -Math.log(1 - rng());
        t += e / rate; ts.push(t); z.push(e);
        rate = m === 0 ? fast : slow;
        if (rng() > stay) m = 1 - m;
      }
      return { t: ts, z: z };
    }
    var rows = [
      { name: "Bursts", unit: "s", unitName: "seconds", toSec: 1, shape: "circle", sim: hawkes(0.25, 0.7, 1.5, N_CDF) },
      { name: "Regular arrivals", unit: "h", unitName: "hours", toSec: 3600, shape: "square", sim: weibull(3, 2, N_CDF) },
      { name: "Fast and slow regimes", unit: "d", unitName: "days", toSec: 86400, shape: "triangle",
        sim: switching(3, 0.2, 0.85, N_CDF) }
    ];
    rows.forEach(function (r) {
      var g = r.sim.t.map(function (t, i) { return t - (i ? r.sim.t[i - 1] : 0); });
      r.gaps = g;
      r.T = r.sim.t[N_SHOW - 1] * 1.03;
      r.zc = []; var c = 0;
      r.sim.z.forEach(function (z) { c += z; r.zc.push(c); });
      var sorted = g.slice().sort(function (a, b) { return a - b; });
      r.median = sorted[Math.floor(sorted.length / 2)];
      r.gSorted = sorted;
      r.zSorted = r.sim.z.slice().sort(function (a, b) { return a - b; });
    });
    var Z_MAX = Math.max.apply(null, rows.map(function (r) { return r.zc[N_SHOW - 1]; })) * 1.03;

    var X0 = 24, X1 = 600, ROW_Y = [78, 170, 262];
    var CX0 = 676, CX1 = 916, CY0 = 300, CY1 = 52;          // CDF panel
    var LOG_LO = -1.2, LOG_HI = 6.6, Z_HI = 5;
    function cdfXdata(g) { return CX0 + (Math.log10(g) - LOG_LO) / (LOG_HI - LOG_LO) * (CX1 - CX0); }
    function cdfXnoise(z) { return CX0 + Math.min(z, Z_HI) / Z_HI * (CX1 - CX0); }
    function cdfY(p) { return CY0 + (CY1 - CY0) * p; }
    var DASH = ["", "7 4", "2.5 3"];
    var mode = "data", u = 0, points = [];

    function fmtUnit(v, r) { return (v >= 10 ? f(v, 0) : f(v, 1)) + " " + r.unit; }
    function niceStep(span) {
      var raw = span / 3, p = Math.pow(10, Math.floor(Math.log10(raw))), m = raw / p;
      return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
    }

    function render() {
      var P = palette(), out = "", e = ease(u);
      points = [];
      rows.forEach(function (r, ri) {
        var y = ROW_Y[ri];
        out += text(X0, y - 30, r.name + ' <tspan style="fill:' + P.soft + '" font-weight="400">· recorded in ' +
          r.unitName + '</tspan>', { size: 14.5, weight: 600 });
        var stat = e < 0.5 ? "median gap " + fmtUnit(r.median, r) : "median z " + f(Math.LN2, 2);
        out += text(X1, y - 30, stat, { size: 13, anchor: "end", fill: P.soft });
        out += '<rect x="' + (X0 - 8) + '" y="' + (y - 16) + '" width="' + (X1 - X0 + 16) + '" height="32" rx="8" fill="' +
          P.bgSoft + '"/>';
        out += axisArrow(X0, X1 + 6, y, P.ink, 1.6);
        // ticks: own unit in data time, shared z in noise
        var step = niceStep(r.T), tk;
        for (tk = 0; tk <= r.T; tk += step) {
          var xd = X0 + tk / r.T * (X1 - X0);
          out += line(xd, y + 3, xd, y + 8, P.faint, 1, 'opacity="' + f(1 - e, 2) + '"');
          out += text(xd, y + 24, fmtUnit(tk, r).replace(/^0 \w+$/, "0"), { size: 12, anchor: "middle", fill: P.soft, opacity: 1 - e });
        }
        for (tk = 0; tk <= Z_MAX; tk += 5) {
          var xz = X0 + tk / Z_MAX * (X1 - X0);
          out += line(xz, y + 3, xz, y + 8, P.faint, 1, 'opacity="' + f(e, 2) + '"');
          out += text(xz, y + 24, String(tk), { size: 12, anchor: "middle", fill: P.soft, opacity: e });
        }
        for (var i = 0; i < N_SHOW; i++) {
          var xdat = X0 + r.sim.t[i] / r.T * (X1 - X0), xnz = X0 + r.zc[i] / Z_MAX * (X1 - X0);
          var x = xdat + (xnz - xdat) * e;
          out += marker(r.shape, x, y, 5.2, e > 0.5 ? P.accent : P.ink, P.card, 1.2);
          points.push({ x: x, y: y, html: esc(r.name) + " · event " + (i + 1) + "<br>gap " +
            fmtUnit(r.gaps[i], r) + " → z = " + f(r.sim.z[i], 2) });
        }
      });
      out += text(X1, ROW_Y[2] + 46, e < 0.5 ? "each row in its own time unit" : "z = Λ(t): no unit, the same axis for all three",
        { size: 12.5, anchor: "end", fill: P.faint, italic: true });

      // CDF panel
      out += text((CX0 + CX1) / 2, CY1 - 22, "CDF of the gaps", { size: 14.5, weight: 600, anchor: "middle" });
      out += line(CX0, CY0, CX1, CY0, P.ink, 1.4) + line(CX0, CY0, CX0, CY1 - 4, P.ink, 1.4);
      [0, 0.5, 1].forEach(function (p) {
        out += text(CX0 - 7, cdfY(p) + 4, String(p), { size: 11.5, anchor: "end", fill: P.soft });
        out += line(CX0, cdfY(p), CX1, cdfY(p), P.rule, 1);
      });
      var ticksD = [[1, "1 s"], [60, "1 min"], [3600, "1 h"], [86400, "1 d"]];
      ticksD.forEach(function (t) {
        var x = cdfXdata(t[0]);
        out += line(x, CY0, x, CY0 + 5, P.ink, 1, 'opacity="' + f(1 - e, 2) + '"');
        out += text(x, CY0 + 19, t[1], { size: 11.5, anchor: "middle", fill: P.soft, opacity: 1 - e });
      });
      for (var zt = 0; zt <= Z_HI; zt++) {
        var xz2 = cdfXnoise(zt);
        out += line(xz2, CY0, xz2, CY0 + 5, P.ink, 1, 'opacity="' + f(e, 2) + '"');
        out += text(xz2, CY0 + 19, String(zt), { size: 11.5, anchor: "middle", fill: P.soft, opacity: e });
      }
      out += text((CX0 + CX1) / 2, CY0 + 40, "gap (seconds, log scale)", { size: 12.5, anchor: "middle", fill: P.soft, opacity: 1 - e });
      out += text((CX0 + CX1) / 2, CY0 + 40, "rescaled gap z", { size: 12.5, anchor: "middle", fill: P.soft, opacity: e });
      if (e > 0) {
        var dExp = "";
        for (var k = 0; k <= 60; k++) {
          var zz = k / 60 * Z_HI;
          dExp += (k ? "L" : "M") + f(cdfXnoise(zz), 1) + " " + f(cdfY(1 - Math.exp(-zz)), 1);
        }
        out += '<path d="' + dExp + '" fill="none" stroke="' + P.accent + '" stroke-width="5" opacity="' + f(0.45 * e, 2) + '"/>';
        out += text(cdfXnoise(2.2), cdfY(0.68), "Exp(1)", { size: 13, weight: 600, fill: P.accent, opacity: e });
      }
      rows.forEach(function (r, ri) {
        var d = "", n = r.gSorted.length;
        for (var i = 0; i < n; i += 2) {
          var p = (i + 1) / n;
          var xa = cdfXdata(Math.max(r.gSorted[i] * r.toSec, Math.pow(10, LOG_LO))), xb = cdfXnoise(r.zSorted[i]);
          d += (i ? "L" : "M") + f(xa + (xb - xa) * e, 1) + " " + f(cdfY(p), 1);
        }
        out += '<path d="' + d + '" fill="none" stroke="' + P.ink + '" stroke-width="1.8"' +
          (DASH[ri] ? ' stroke-dasharray="' + DASH[ri] + '"' : "") + '/>';
        // stagger the labels so the close hours/days curves stay readable
        var LQ = [[0.45, "start", 8, 4], [0.8, "end", -7, 4], [0.25, "start", 7, 4]][ri];
        var lq = r.gSorted[Math.round(LQ[0] * (r.gSorted.length - 1))] * r.toSec;
        out += text(cdfXdata(lq) + LQ[2], cdfY(LQ[0]) + LQ[3], r.unitName,
          { size: 12, anchor: LQ[1], fill: P.ink, opacity: 1 - e, weight: 600 });
      });
      layer.innerHTML = out;
      status.textContent = e < 0.5
        ? "In data time the median gaps are " + fmtUnit(rows[0].median, rows[0]) + ", " + fmtUnit(rows[1].median, rows[1]) +
          " and " + fmtUnit(rows[2].median, rows[2]) + ", about five orders of magnitude apart."
        : "After rescaling, all three look like unit-rate Poisson streams on the same axis, and their gap CDFs match Exp(1).";
    }

    var chips = Array.prototype.slice.call(demo.querySelectorAll(".chip")), running = false;
    function go(target) {
      if (running || target === mode) return Promise.resolve();
      running = true; mode = target;
      chips.forEach(function (c) { var on = c.getAttribute("data-mode") === target; c.classList.toggle("on", on); c.setAttribute("aria-pressed", on); });
      var from = u, to = target === "noise" ? 1 : 0;
      return animate(1500, function (s) { u = from + (to - from) * s; render(); }).then(function () { running = false; });
    }
    chips.forEach(function (c) { c.addEventListener("click", function () { go(c.getAttribute("data-mode")); }); });
    attachTooltip(demo, svg, function () { return points; });
    render();
    renderers.push(render);
    if (!REDUCED && "IntersectionObserver" in window) {
      var seen = false;
      new IntersectionObserver(function (entries, obs) {
        if (seen || !entries[0].isIntersecting) return;
        seen = true; obs.disconnect();
        wait(1400).then(function () { if (mode === "data") go("noise"); });
      }, { threshold: 0.6 }).observe(svg);
    }
  })();

  // ================================================================ explainer 2
  // Noising and denoising of a three-type Hawkes process (A -> B -> C -> A).
  (function () {
    var demo = document.getElementById("demo-flow");
    if (!demo) return;
    var svg = demo.querySelector("svg"), layer = svg.querySelector(".layer"), status = demo.querySelector(".status");
    var buttons = {};
    demo.querySelectorAll("[data-act]").forEach(function (b) { buttons[b.getAttribute("data-act")] = b; });

    var MU = [0.15, 0.08, 0.08], BETA = 2.0, A = [[0, 0, 0.6], [0.6, 0, 0], [0, 0.6, 0]], MU_SUM = 0.31;
    var A_TOT = [0.6, 0.6, 0.6];
    var NAMES = ["A", "B", "C"], LANE_Y = [238, 168, 98], AXIS_Y = 345, X0 = 64, X1 = 912, MAX_GEN = 10;

    function lamK(t, ev) {
      var l = MU.slice();
      for (var j = 0; j < ev.length; j++) {
        if (ev[j].t >= t) break;
        var d = BETA * Math.exp(-BETA * (t - ev[j].t));
        for (var k = 0; k < 3; k++) l[k] += A[k][ev[j].k] * d;
      }
      return l;
    }
    function comp(u, v, ev) {                      // Lambda between u and v, events up to u
      var s = MU_SUM * (v - u);
      for (var j = 0; j < ev.length; j++) {
        if (ev[j].t > u) break;
        s += A_TOT[ev[j].k] * (Math.exp(-BETA * (u - ev[j].t)) - Math.exp(-BETA * (v - ev[j].t)));
      }
      return s;
    }
    function invert(u, z, ev) {                    // solve comp(u, u + dt) = z
      var lo = 0, hi = 1;
      while (comp(u, u + hi, ev) < z) hi *= 2;
      for (var i = 0; i < 60; i++) { var m = 0.5 * (lo + hi); if (comp(u, u + m, ev) < z) lo = m; else hi = m; }
      return 0.5 * (lo + hi);
    }
    function simulate(seed, n) {
      var r = mulberry32(seed), ev = [], t = 0;
      while (ev.length < n) {
        var ub = MU_SUM;
        for (var j = 0; j < ev.length; j++) ub += 0.6 * BETA * Math.exp(-BETA * (t - ev[j].t));
        t += -Math.log(1 - r()) / ub;
        var l = lamK(t, ev), s = l[0] + l[1] + l[2];
        if (r() * ub <= s) { var x = r() * s, k = 0; while (x > l[k] && k < 2) { x -= l[k]; k++; } ev.push({ t: t, k: k }); }
      }
      var prev = 0, zc = 0;
      ev.forEach(function (e, i) { e.z = comp(prev, e.t, ev.slice(0, i)); zc += e.z; e.zc = zc; e.fall = 0; prev = e.t; });
      return ev;
    }

    var state;
    function reset() {
      var ev = simulate(5, 14);
      state = { ev: ev, rng: mulberry32(2027), nGen: 0, encoded: false, pending: null,
                T: ev[ev.length - 1].t * 1.55, Z: ev[ev.length - 1].zc * 1.55, lamMax: 1.4 };
      setStatus("A Hawkes process with three event types. Press Encode to map every event onto the noise axis.");
      render();
    }
    function setStatus(s) { status.innerHTML = s; }
    function X(t) { return X0 + t / state.T * (X1 - X0); }
    function XZ(z) { return X0 + z / state.Z * (X1 - X0); }
    function H(l) { return 54 * Math.sqrt(Math.min(l / state.lamMax, 1.25)); }
    var points = [];

    function render() {
      var P = palette(), out = "", ev = state.ev, pend = state.pending;
      points = [];
      // header
      out += text(X1, 20, "data time t", { size: 12.5, anchor: "end", fill: P.soft });
      // lanes
      for (var k = 2; k >= 0; k--) {
        var y = LANE_Y[k];
        out += '<rect x="' + (X0 - 8) + '" y="' + (y - 60) + '" width="' + (X1 - X0 + 16) + '" height="70" rx="9" fill="' + P.bgSoft + '"/>';
        out += marker(SHAPES[k], 22, y - 8, 7, P.types[k], P.ink, 1);
        out += text(36, y - 3, NAMES[k], { size: 15, weight: 700 });
      }
      // intensities, up to the last event (or further while a new event is being decoded)
      var tEnd = ev[ev.length - 1].t, until = pend && pend.run !== undefined ? ev[ev.length - 1].t + pend.run * pend.dt : tEnd;
      var paths = ["", "", ""], edges = [0].concat(ev.map(function (e) { return e.t; }));
      if (until > tEnd) edges.push(until);
      for (var i = 0; i + 1 < edges.length; i++) {
        var a = edges[i], b = edges[i + 1], hist = ev.slice(0, i);
        for (var s = 0; s <= 24; s++) {
          var t = a + (b - a) * s / 24, l = lamK(Math.max(t, a + 1e-9), hist);
          for (k = 0; k < 3; k++) paths[k] += (i === 0 && s === 0 ? "M" : "L") + f(X(t), 1) + " " + f(LANE_Y[k] - 3 - H(l[k]), 1);
        }
      }
      for (k = 0; k < 3; k++) {
        var base = LANE_Y[k] - 3;
        out += '<path d="' + paths[k] + "L" + f(X(until), 1) + " " + base + "L" + X(0) + " " + base + 'Z" fill="' + P.types[k] +
          '" opacity="0.28"/>';
        out += '<path d="' + paths[k] + '" fill="none" stroke="' + P.types[k] + '" stroke-width="1.6"/>';
        out += axisArrow(X0, X1, LANE_Y[k], P.ink, 1.4);
      }
      // noise axis
      out += '<rect x="' + (X0 - 8) + '" y="' + (AXIS_Y - 16) + '" width="' + (X1 - X0 + 16) + '" height="32" rx="9" fill="' + P.bgSoft + '"/>';
      out += axisArrow(X0, X1, AXIS_Y, P.ink, 2);
      out += text(X0, AXIS_Y + 40, "noise z = Λ(t): one unit-free axis for all event types", { size: 13.5, fill: P.ink });
      out += text(X1, AXIS_Y + 40, "no unit", { size: 12.5, anchor: "end", fill: P.faint });
      // events, links and their noise values
      ev.forEach(function (e, i) {
        var y = LANE_Y[e.k], stroke = e.gen ? P.gold : P.card, sw = e.gen ? 2.6 : 1.3, x = X(e.t);
        if (e.fall > 0) {
          var xz = XZ(e.zc), fr = ease(e.fall), xm = x + (xz - x) * fr, ym = (y + 9) + (AXIS_Y - 9 - (y + 9)) * fr;
          out += line(x, y + 9, xm, ym, P.grey, 1.1);
          out += marker(SHAPES[e.k], xm, fr >= 1 ? AXIS_Y : ym, 6.5, P.types[e.k], stroke, sw);
          if (fr >= 1) points.push({ x: xz, y: AXIS_Y, html: "Type " + NAMES[e.k] + (e.gen ? " (generated)" : "") +
            "<br>rescaled gap z = " + f(e.z, 2) });
        }
        out += marker(SHAPES[e.k], x, y, 6.5, P.types[e.k], stroke, sw);
        points.push({ x: x, y: y, html: "Type " + NAMES[e.k] + (e.gen ? " (generated)" : "") + "<br>t = " + f(e.t, 2) +
          (e.fall >= 1 ? " · z = " + f(e.z, 2) : "") });
      });
      // a decoding step in progress
      if (pend) {
        var last = ev[ev.length - 1], zs = last.zc, zEnd = last.zc + pend.z * Math.min(1, pend.slide);
        out += line(XZ(zs), AXIS_Y + 20, XZ(zEnd), AXIS_Y + 20, P.gold, 2);
        out += text((XZ(zs) + XZ(zEnd)) / 2, AXIS_Y + 22 + 0, "", {});
        out += '<path d="' + starPath(XZ(zEnd), AXIS_Y, 11, 5) + '" fill="' + P.gold + '" stroke="' + P.ink + '" stroke-width="1.2"/>';
        if (pend.rise > 0) {
          var tx = X(last.t + pend.dt), ty = LANE_Y[0] + 16, sx = XZ(last.zc + pend.z), sy = AXIS_Y - 14;
          var ex = sx + (tx - sx) * pend.rise, ey = sy + (ty - sy) * pend.rise;
          out += line(sx, sy, ex, ey, P.gold, 2.6);
          out += arrowHead(ex, ey, Math.atan2(ey - sy, ex - sx), 11, P.gold);
        }
        if (pend.rise >= 1) out += line(X(last.t + pend.dt), 30, X(last.t + pend.dt), LANE_Y[0] + 8, P.gold, 1.6, 'stroke-dasharray="5 4"');
        if (pend.drop !== undefined) {
          var bx = Math.min(Math.max(X(last.t + pend.dt) - 70, X0), X1 - 140), cum = bx;
          out += '<rect x="' + (bx - 3) + '" y="26" width="146" height="20" rx="5" fill="' + P.card + '" stroke="' + P.ink + '"/>';
          pend.p.forEach(function (p, kk) {
            out += '<rect x="' + f(cum, 1) + '" y="29" width="' + f(140 * p, 1) + '" height="14" fill="' + P.types[kk] + '"/>';
            if (p > 0.14) out += text(cum + 70 * p, 40.5, NAMES[kk], { size: 11, anchor: "middle", weight: 700, fill: "#ffffff" });
            cum += 140 * p;
          });
          out += text(bx - 8, 40.5, "p(type | h, Δt)", { size: 12, anchor: "end", fill: P.soft });
          var yTop = 52, yk = LANE_Y[pend.k], yy = yTop + (yk - yTop) * ease(pend.drop);
          out += marker(SHAPES[pend.k], X(last.t + pend.dt), yy, 7.5, P.types[pend.k], P.gold, 2.8);
        }
      }
      layer.innerHTML = out;
    }
    function starPath(cx, cy, R, r) {
      var d = "";
      for (var i = 0; i < 10; i++) {
        var ang = -Math.PI / 2 + i * Math.PI / 5, rad = i % 2 ? r : R;
        d += (i ? "L" : "M") + f(cx + rad * Math.cos(ang), 2) + " " + f(cy + rad * Math.sin(ang), 2);
      }
      return d + "Z";
    }

    function setBusy(b) {
      Object.keys(buttons).forEach(function (k) { buttons[k].disabled = b; });
      if (!b) {
        buttons.encode.disabled = state.encoded;
        buttons.decode.disabled = state.nGen >= MAX_GEN;
      }
    }
    function encode() {
      if (state.encoded) return Promise.resolve();
      var ev = state.ev, n = ev.length, stagger = 120, fall = 600;
      setStatus("Each gap is rescaled as z<sub>i</sub> = Λ(t<sub>i</sub>) − Λ(t<sub>i−1</sub>). Events of all three types land on one axis and keep their type.");
      return animate(n * stagger + fall, function (s) {
        var ms = s * (n * stagger + fall);
        ev.forEach(function (e, i) { e.fall = Math.max(0, Math.min(1, (ms - i * stagger) / fall)); });
        render();
      }).then(function () {
        state.encoded = true;
        setStatus("On the noise axis the gaps are i.i.d. Exp(1) for every type. Press Decode to draw a new event.");
      });
    }
    function viewFits(t, z) { return t < 0.93 * state.T && z < 0.93 * state.Z; }
    function decode() {
      var ev = state.ev, last = ev[ev.length - 1];
      var z = -Math.log(1 - state.rng()), dt = invert(last.t, z, ev), tNew = last.t + dt;
      var l = lamK(tNew, ev), sum = l[0] + l[1] + l[2], p = l.map(function (x) { return x / sum; });
      var uu = state.rng(), k = 0, c = p[0];
      while (uu > c && k < 2) { k++; c += p[k]; }
      var pend = { z: z, dt: dt, p: p, k: k, slide: 0, rise: 0 };
      var grow = Promise.resolve();
      if (!viewFits(tNew, last.zc + z)) {
        var T0 = state.T, Z0 = state.Z, T1 = Math.max(T0, tNew * 1.3), Z1 = Math.max(Z0, (last.zc + z) * 1.3);
        grow = animate(600, function (s) { var e = ease(s); state.T = T0 + (T1 - T0) * e; state.Z = Z0 + (Z1 - Z0) * e; render(); });
      }
      return grow.then(function () {
        state.pending = pend;
        setStatus("We draw a noise value z ~ Exp(1) and get <b>z = " + f(z, 2) + "</b>, counted from the last event on the noise axis.");
        return animate(800, function (s) { pend.slide = ease(s); render(); });
      }).then(function () { return wait(350); }).then(function () {
        setStatus("Solving Λ(Δt | h) = z puts the next event <b>Δt = " + f(dt, 2) + "</b> after the last one. The intensity runs until it fires.");
        return animate(1000, function (s) { pend.rise = ease(s); pend.run = ease(s); render(); });
      }).then(function () { return wait(300); }).then(function () {
        setStatus("Its type is drawn from p(type | h, Δt), with A " + f(p[0], 2) + ", B " + f(p[1], 2) + " and C " + f(p[2], 2) +
          ". This gives <b>" + NAMES[k] + "</b>. The new event joins the history and changes the next intensities.");
        pend.drop = 0;
        return animate(700, function (s) { pend.drop = s; render(); });
      }).then(function () { return wait(400); }).then(function () {
        ev.push({ t: tNew, k: k, z: z, zc: last.zc + z, fall: 1, gen: true });
        state.pending = null; state.nGen += 1;
        render();
        if (state.nGen >= MAX_GEN) setStatus("That is " + MAX_GEN + " generated events. Press Reset to start again.");
      });
    }
    function run(fn) { setBusy(true); return fn().then(function () { setBusy(false); }); }
    buttons.encode.addEventListener("click", function () { run(encode); });
    buttons.decode.addEventListener("click", function () { run(function () { return encode().then(decode); }); });
    buttons.reset.addEventListener("click", function () { reset(); setBusy(false); });
    attachTooltip(demo, svg, function () { return points; });
    reset();
    setBusy(false);
    renderers.push(render);
  })();
})();
