(function (global) {
  "use strict";

  var SVG_NS = "http://www.w3.org/2000/svg";
  var WINDOWS = [6, 24, 72];
  var DEFAULT_HOURS = 72;
  var DEFAULT_POLL_MS = 10000;
  var DEFAULT_BASE = "/public/telemetry";

  var INK = "#111111";
  var MUTED = "#6b6b6b";
  var FAINT = "#9a9a9a";
  var GRID = "#dedede";
  var RUNNING = "#1f1f1f";
  var FINISHED = "#c2c2c2";
  var WON = "#2f7a59";
  var FAILED = "#c2c2c2";
  var QUEUE_FILL = "#e1e1e1";

  var W = 1000;
  var L = 52;
  var R = 16;
  var TOP = 34;
  var MAIN_BOTTOM = 292;
  var BAND_TOP = 318;
  var BAND_BOTTOM = 384;
  var H = 412;

  function pad(n) {
    return (n < 10 ? "0" : "") + n;
  }

  function fmtUtc(ms) {
    var d = new Date(ms);
    if (!Number.isFinite(d.getTime())) return "--";
    return (
      pad(d.getUTCMonth() + 1) +
      "-" +
      pad(d.getUTCDate()) +
      " " +
      pad(d.getUTCHours()) +
      ":" +
      pad(d.getUTCMinutes())
    );
  }

  function parseTs(v) {
    if (typeof v === "number" && Number.isFinite(v)) {
      return v > 1e12 ? v : v * 1000;
    }
    if (typeof v === "string" && v) {
      var ms = Date.parse(v);
      return Number.isFinite(ms) ? ms : NaN;
    }
    return NaN;
  }

  function shortHotkey(hk) {
    var s = String(hk || "");
    if (s.length <= 12) return s || "unknown";
    return s.slice(0, 4) + "\u2026" + s.slice(-4);
  }

  function colorOf(status) {
    if (status === "won") return WON;
    if (status === "running") return RUNNING;
    if (status === "failed") return FAILED;
    return FINISHED;
  }

  function statusLabel(status) {
    if (status === "won") return "Won";
    if (status === "running") return "Running";
    if (status === "failed") return "Failed";
    return "Finished";
  }

  function svgEl(doc, tag, attrs, text) {
    var el = doc.createElementNS(SVG_NS, tag);
    if (attrs) {
      var keys = Object.keys(attrs);
      for (var i = 0; i < keys.length; i++) {
        el.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    if (text !== undefined && text !== null) {
      el.textContent = String(text);
    }
    return el;
  }

  function htmlEl(doc, tag, attrs, text) {
    var el = doc.createElement(tag);
    if (attrs) {
      var keys = Object.keys(attrs);
      for (var i = 0; i < keys.length; i++) {
        el.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    if (text !== undefined && text !== null) {
      el.textContent = String(text);
    }
    return el;
  }

  function computeYScale(scores) {
    var minS = Infinity;
    var maxS = -Infinity;
    for (var i = 0; i < scores.length; i++) {
      var v = scores[i];
      if (Number.isFinite(v)) {
        if (v < minS) minS = v;
        if (v > maxS) maxS = v;
      }
    }
    if (!Number.isFinite(minS) || (minS >= 0.5 && maxS <= 0.75)) {
      return { yMin: 0.5, yMax: 0.75, ticks: [0.55, 0.65, 0.75] };
    }
    var span = Math.max(0.05, maxS - minS);
    var padY = span * 0.15;
    var yMin = Math.floor((minS - padY) * 20) / 20;
    var yMax = Math.ceil((maxS + padY) * 20) / 20;
    if (minS >= 0 && yMin < 0) yMin = 0;
    if (maxS <= 1 && yMax > 1) yMax = 1;
    if (yMax <= yMin) yMax = yMin + 0.1;
    var mid = (yMin + yMax) / 2;
    return { yMin: yMin, yMax: yMax, ticks: [yMin, mid, yMax] };
  }

  async function fetchJsonSafe(fetchImpl, url) {
    try {
      var opts = { cache: "no-store" };
      if (typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function") {
        opts.signal = AbortSignal.timeout(8000);
      }
      var res = await fetchImpl(url, opts);
      if (!res || !res.ok) return null;
      var data = await res.json();
      return data && typeof data === "object" ? data : null;
    } catch (_err) {
      return null;
    }
  }

  function createLiveChart(options) {
    var opts = options || {};
    var doc = opts.document || (typeof document !== "undefined" ? document : null);
    if (!doc) return null;
    var root = opts.root || doc.getElementById("live");
    if (!root) return null;

    var fetchImpl = opts.fetchImpl || (typeof fetch === "function" ? fetch.bind(global) : null);
    var nowFn = opts.nowFn || function () { return Date.now(); };
    var pollIntervalMs = Number.isFinite(opts.pollIntervalMs) ? opts.pollIntervalMs : DEFAULT_POLL_MS;
    var baseAttr = root.getAttribute && root.getAttribute("data-telemetry-base");
    var baseUrl = String(opts.baseUrl || baseAttr || DEFAULT_BASE).replace(/\/+$/, "");

    var statsEl = root.querySelector("#live-stats");
    var svgHost = root.querySelector("#live-svg");
    var drawerEl = root.querySelector("#live-drawer");
    var footEl = root.querySelector("#live-foot");
    var winBtns = Array.prototype.slice.call(root.querySelectorAll("[data-live-hours]"));

    var state = {
      hours: DEFAULT_HOURS,
      hoverId: null,
      pickedId: null,
      epochStatus: null,
      liveSeries: null,
      liveHistory: null,
      prevTotalRollouts: null,
      prevTotalRolloutsAt: null,
      clientRate: 0,
      pollCount: 0,
      timer: null,
      destroyed: false
    };

    function setHours(h) {
      if (WINDOWS.indexOf(h) === -1) return;
      state.hours = h;
      state.pickedId = null;
      state.hoverId = null;
      for (var i = 0; i < winBtns.length; i++) {
        var bh = Number(winBtns[i].getAttribute("data-live-hours"));
        winBtns[i].setAttribute("aria-pressed", bh === h ? "true" : "false");
      }
      render();
    }

    for (var i = 0; i < winBtns.length; i++) {
      (function (btn) {
        btn.addEventListener("click", function () {
          setHours(Number(btn.getAttribute("data-live-hours")));
        });
      })(winBtns[i]);
    }

    function normalizeData(nowMs) {
      var ep = state.epochStatus;
      var ls = state.liveSeries;
      var lh = state.liveHistory;

      var kingsRaw = lh && Array.isArray(lh.king) ? lh.king : [];
      var kingsSorted = [];
      for (var i = 0; i < kingsRaw.length; i++) {
        var k = kingsRaw[i];
        if (!k || typeof k !== "object") continue;
        var kt = parseTs(k.ts);
        var ks = Number(k.score);
        if (!Number.isFinite(kt) || !Number.isFinite(ks)) continue;
        kingsSorted.push({
          ts: kt,
          score: ks,
          hotkey: String(k.hotkey || ""),
          epoch: String(k.epoch || "")
        });
      }
      kingsSorted.sort(function (a, b) { return a.ts - b.ts; });

      var kingSteps = [];
      for (var j = 0; j < kingsSorted.length; j++) {
        var start = kingsSorted[j].ts;
        var end = j + 1 < kingsSorted.length ? kingsSorted[j + 1].ts : nowMs;
        if (end < start) end = start;
        kingSteps.push({
          start: start,
          end: end,
          score: kingsSorted[j].score,
          hotkey: kingsSorted[j].hotkey,
          epoch: kingsSorted[j].epoch
        });
      }

      function kingScoreAt(t) {
        var found = null;
        for (var idx = 0; idx < kingSteps.length; idx++) {
          if (kingSteps[idx].start <= t) found = kingSteps[idx].score;
          else break;
        }
        return found;
      }

      var evalsRaw = lh && Array.isArray(lh.evaluations) ? lh.evaluations : [];
      var evals = [];
      for (var eIdx = 0; eIdx < evalsRaw.length; eIdx++) {
        var ev = evalsRaw[eIdx];
        if (!ev || typeof ev !== "object") continue;
        var st = parseTs(ev.started_at);
        if (!Number.isFinite(st)) continue;
        var fin = ev.finished_at ? parseTs(ev.finished_at) : nowMs;
        if (!Number.isFinite(fin) || fin < st) fin = Math.max(st, nowMs);
        var sc = ev.score !== null && ev.score !== undefined ? Number(ev.score) : NaN;
        var status = String(ev.status || "finished").toLowerCase();
        if (status !== "running" && status !== "finished" && status !== "won" && status !== "failed") {
          status = "finished";
        }
        evals.push({
          id: String(ev.epoch || "") + ":" + String(ev.hotkey || "") + ":" + eIdx,
          epoch: String(ev.epoch || ""),
          hotkey: String(ev.hotkey || ""),
          uid: ev.uid !== null && ev.uid !== undefined && Number.isFinite(Number(ev.uid)) ? Number(ev.uid) : null,
          status: status,
          start: st,
          end: fin,
          score: Number.isFinite(sc) ? sc : null,
          kingScore: kingScoreAt(st),
          families: ev.families && typeof ev.families === "object" ? ev.families : null,
          rollouts: ev.rollouts !== null && ev.rollouts !== undefined && Number.isFinite(Number(ev.rollouts)) ? Number(ev.rollouts) : null
        });
      }

      var ptsRaw = ls && Array.isArray(ls.points) ? ls.points : [];
      var samples = [];
      for (var pIdx = 0; pIdx < ptsRaw.length; pIdx++) {
        var pt = ptsRaw[pIdx];
        if (!pt || typeof pt !== "object") continue;
        var ptTs = parseTs(pt.ts);
        if (!Number.isFinite(ptTs)) continue;
        var rate = Number(pt.rollouts_per_min);
        var queue = Number(pt.queued_hotkeys);
        var runSeats = Number(pt.running_seats);
        samples.push({
          t: ptTs,
          rate: Number.isFinite(rate) && rate >= 0 ? rate : 0,
          queue: Number.isFinite(queue) && queue >= 0 ? queue : 0,
          running: Number.isFinite(runSeats) && runSeats >= 0 ? runSeats : 0
        });
      }
      samples.sort(function (a, b) { return a.t - b.t; });

      var lastSample = samples.length ? samples[samples.length - 1] : null;

      var runningFromEvals = 0;
      for (var rIdx = 0; rIdx < evals.length; rIdx++) {
        if (evals[rIdx].status === "running") runningFromEvals++;
      }

      var running = 0;
      if (runningFromEvals > 0) {
        running = runningFromEvals;
      } else if (
        ep &&
        Number.isFinite(Number(ep.active_seats)) &&
        ep.phase !== "idle" &&
        ep.phase !== "closed"
      ) {
        running = Math.max(0, Math.round(Number(ep.active_seats)));
      } else if (lastSample && lastSample.running > 0) {
        running = Math.round(lastSample.running);
      }

      var queued = 0;
      if (lastSample) {
        queued = Math.round(lastSample.queue);
      } else if (ep && Number.isFinite(Number(ep.queued_hotkeys))) {
        queued = Math.max(0, Math.round(Number(ep.queued_hotkeys)));
      }

      var rateNow = 0;
      if (ep && ep.rollouts_per_min_1m !== undefined && ep.rollouts_per_min_1m !== null && Number.isFinite(Number(ep.rollouts_per_min_1m))) {
        rateNow = Math.max(0, Number(ep.rollouts_per_min_1m));
      } else if (state.clientRate > 0) {
        rateNow = state.clientRate;
      } else if (lastSample) {
        rateNow = lastSample.rate;
      }

      return {
        kingSteps: kingSteps,
        evals: evals,
        samples: samples,
        running: running,
        queued: queued,
        rateNow: Math.round(rateNow),
        hasEpochStatus: Boolean(ep && ep.epoch_id)
      };
    }

    function renderDrawer(sel, isIdle) {
      if (!drawerEl) return;
      drawerEl.replaceChildren();
      if (!sel) {
        drawerEl.appendChild(
          htmlEl(doc, "span", null, isIdle ? "Waiting for next run \u00b7 UTC" : "Hover or select a bar to inspect a hotkey.")
        );
        return;
      }
      var titleText = shortHotkey(sel.hotkey) + (sel.uid !== null ? " \u00b7 UID " + sel.uid : "");
      drawerEl.appendChild(htmlEl(doc, "span", { class: "live-drawer-key", title: sel.hotkey }, titleText));

      if (sel.score !== null) {
        var scoreStr = "score " + sel.score.toFixed(3);
        if (sel.kingScore !== null && Number.isFinite(sel.kingScore)) {
          var diff = sel.score - sel.kingScore;
          scoreStr +=
            " vs king " +
            sel.kingScore.toFixed(3) +
            " (" +
            (diff >= 0 ? "+" : "\u2212") +
            Math.abs(diff).toFixed(3) +
            ")";
        }
        drawerEl.appendChild(htmlEl(doc, "span", null, scoreStr));
      }

      if (sel.families) {
        var famKeys = Object.keys(sel.families).sort();
        var parts = [];
        for (var i = 0; i < famKeys.length; i++) {
          var fv = Number(sel.families[famKeys[i]]);
          if (Number.isFinite(fv)) {
            parts.push(famKeys[i] + " " + fv.toFixed(2));
          }
        }
        if (parts.length) {
          drawerEl.appendChild(htmlEl(doc, "span", null, parts.join(" \u00b7 ")));
        }
      }

      if (sel.rollouts !== null) {
        drawerEl.appendChild(htmlEl(doc, "span", null, sel.rollouts.toLocaleString("en-US") + " rollouts"));
      }

      drawerEl.appendChild(
        htmlEl(
          doc,
          "span",
          { class: sel.status === "won" ? "live-status-won" : "live-status-ink" },
          statusLabel(sel.status)
        )
      );
    }

    function render() {
      try {
        var nowMs = Number(nowFn());
        if (!Number.isFinite(nowMs)) nowMs = Date.now();
        var data = normalizeData(nowMs);
        var t0 = nowMs - state.hours * 3600000;

        var visibleEvals = [];
        for (var i = 0; i < data.evals.length; i++) {
          var ev = data.evals[i];
          if (ev.end >= t0 && ev.start <= nowMs && ev.score !== null) {
            visibleEvals.push(ev);
          }
        }
        // AFF-237 (Dec 22 2026): count every evaluation in the window by status. The footer used to
        // count only bars with a score, so running and failed evaluations showed as "0 evaluations".
        var windowEvals = [];
        for (var wi = 0; wi < data.evals.length; wi++) {
          var wev = data.evals[wi];
          if (wev.end >= t0 && wev.start <= nowMs) windowEvals.push(wev);
        }
        var nRunning = 0, nFailed = 0, nDone = 0;
        for (var wj = 0; wj < windowEvals.length; wj++) {
          var ws = windowEvals[wj].status;
          if (ws === "running") nRunning++;
          else if (ws === "failed") nFailed++;
          else nDone++;
        }
        var evalSummary = windowEvals.length + (windowEvals.length === 1 ? " evaluation" : " evaluations") +
          " (" + nRunning + " running, " + nDone + " finished, " + nFailed + " failed)";

        var visibleKings = [];
        for (var k = 0; k < data.kingSteps.length; k++) {
          var ks = data.kingSteps[k];
          if (ks.end >= t0 && ks.start <= nowMs) {
            visibleKings.push(ks);
          }
        }
        var visibleSamples = [];
        for (var s = 0; s < data.samples.length; s++) {
          var sp = data.samples[s];
          if (sp.t >= t0 && sp.t <= nowMs) {
            visibleSamples.push(sp);
          }
        }

        var isIdle =
          visibleEvals.length === 0 &&
          visibleKings.length === 0 &&
          visibleSamples.length === 0 &&
          data.running === 0 &&
          data.queued === 0 &&
          data.rateNow === 0;

        if (statsEl) {
          statsEl.textContent =
            data.running + " running \u00b7 " + data.queued + " queued \u00b7 " + data.rateNow + " rollouts/min";
        }

        var allScores = [];
        for (var a = 0; a < visibleEvals.length; a++) allScores.push(visibleEvals[a].score);
        for (var b = 0; b < visibleKings.length; b++) allScores.push(visibleKings[b].score);
        var scale = computeYScale(allScores);

        function x(t) {
          var clamped = Math.max(t, t0);
          return L + ((clamped - t0) / (nowMs - t0)) * (W - L - R);
        }

        function y(score) {
          var ratio = (score - scale.yMin) / (scale.yMax - scale.yMin);
          return MAIN_BOTTOM - ratio * (MAIN_BOTTOM - TOP);
        }

        var svg = svgEl(doc, "svg", {
          viewBox: "0 0 " + W + " " + H,
          width: "100%",
          role: "img",
          "aria-label": "Live miner evaluations, king score step-line, rollout rate, and queue depth"
        });
        svg.addEventListener("mouseleave", function () {
          if (state.hoverId !== null) {
            state.hoverId = null;
            render();
          }
        });

        var ticks = [];
        for (var ti = 0; ti <= 5; ti++) {
          ticks.push(t0 + (ti / 5) * (nowMs - t0));
        }

        // Vertical time grid lines
        for (var gi = 0; gi < ticks.length; gi++) {
          var gx = x(ticks[gi]).toFixed(1);
          svg.appendChild(
            svgEl(doc, "line", {
              x1: gx,
              x2: gx,
              y1: TOP,
              y2: BAND_BOTTOM,
              stroke: GRID,
              "stroke-width": 1
            })
          );
        }

        // Y-axis tick labels
        for (var yi = 0; yi < scale.ticks.length; yi++) {
          var yv = scale.ticks[yi];
          svg.appendChild(
            svgEl(
              doc,
              "text",
              { x: L - 8, y: (y(yv) + 4).toFixed(1), "text-anchor": "end", class: "live-axis-label" },
              yv.toFixed(2)
            )
          );
        }

        // Header labels inside SVG
        svg.appendChild(svgEl(doc, "text", { x: L, y: TOP - 14, class: "live-axis-label" }, "King"));
        svg.appendChild(
          svgEl(doc, "text", { x: W - R, y: TOP - 14, "text-anchor": "end", class: "live-axis-label" }, "UTC")
        );

        // Epoch / king transition dashed vertical lines
        for (var bi = 1; bi < visibleKings.length; bi++) {
          var bx = x(visibleKings[bi].start).toFixed(1);
          svg.appendChild(
            svgEl(doc, "line", {
              x1: bx,
              x2: bx,
              y1: TOP,
              y2: MAIN_BOTTOM,
              stroke: FAINT,
              "stroke-width": 1,
              "stroke-dasharray": "3 3"
            })
          );
        }

        // Miner evaluation bars
        var activeId = state.hoverId !== null ? state.hoverId : state.pickedId;
        var selectedEval = null;

        for (var ei = 0; ei < visibleEvals.length; ei++) {
          (function (ev) {
            var isActive = activeId === ev.id;
            if (isActive) selectedEval = ev;
            var x1 = x(ev.start);
            var x2 = x(ev.end);
            var bw = Math.max(2, x2 - x1);
            var yy = y(ev.score);

            var g = svgEl(doc, "g", {
              class: "live-eval-bar",
              "data-status": ev.status,
              tabindex: "0",
              role: "button",
              "aria-label": shortHotkey(ev.hotkey) + " score " + ev.score.toFixed(3) + " " + statusLabel(ev.status)
            });

            g.appendChild(
              svgEl(doc, "rect", {
                x: x1.toFixed(1),
                y: (yy - 5).toFixed(1),
                width: bw.toFixed(1),
                height: 10,
                fill: "transparent"
              })
            );
            g.appendChild(
              svgEl(doc, "rect", {
                class: "live-bar-rect",
                x: x1.toFixed(1),
                y: (yy - (isActive ? 2.5 : 1.5)).toFixed(1),
                width: bw.toFixed(1),
                height: isActive ? 5 : 3,
                fill: colorOf(ev.status)
              })
            );

            g.addEventListener("mouseenter", function () {
              if (state.hoverId !== ev.id) {
                state.hoverId = ev.id;
                render();
              }
            });
            g.addEventListener("click", function (evt) {
              if (evt && typeof evt.stopPropagation === "function") evt.stopPropagation();
              state.pickedId = state.pickedId === ev.id ? null : ev.id;
              render();
            });
            g.addEventListener("keydown", function (evt) {
              if (evt && (evt.key === "Enter" || evt.key === " ")) {
                if (typeof evt.preventDefault === "function") evt.preventDefault();
                state.pickedId = state.pickedId === ev.id ? null : ev.id;
                render();
              }
            });
            svg.appendChild(g);
          })(visibleEvals[ei]);
        }

        // King step-line & dots
        if (visibleKings.length > 0) {
          var kingPath = "";
          for (var ki = 0; ki < visibleKings.length; ki++) {
            var ksItem = visibleKings[ki];
            var kx1 = x(ksItem.start).toFixed(1);
            var kx2 = x(ksItem.end).toFixed(1);
            var ky = y(ksItem.score).toFixed(1);
            kingPath += (ki === 0 ? "M" + kx1 + " " + ky : " V" + ky) + " H" + kx2;
          }
          svg.appendChild(
            svgEl(doc, "path", {
              class: "live-king-line",
              d: kingPath,
              fill: "none",
              stroke: INK,
              "stroke-width": 1.5
            })
          );
          for (var kd = 0; kd < visibleKings.length; kd++) {
            var kDot = visibleKings[kd];
            if (kDot.start >= t0) {
              svg.appendChild(
                svgEl(doc, "circle", {
                  class: "live-king-dot",
                  cx: x(kDot.start).toFixed(1),
                  cy: y(kDot.score).toFixed(1),
                  r: 3,
                  fill: INK
                })
              );
            }
          }
        }

        // Idle empty-state message inside plot area
        if (isIdle) {
          svg.appendChild(
            svgEl(
              doc,
              "text",
              {
                class: "live-idle-msg",
                x: ((L + W - R) / 2).toFixed(1),
                y: ((TOP + MAIN_BOTTOM) / 2).toFixed(1),
                "text-anchor": "middle"
              },
              "Waiting for next run \u00b7 UTC"
            )
          );
        }

        // Divider between main plot and micro-band
        var midY = ((MAIN_BOTTOM + BAND_TOP) / 2).toFixed(1);
        svg.appendChild(
          svgEl(doc, "line", { x1: L, x2: W - R, y1: midY, y2: midY, stroke: GRID, "stroke-width": 1 })
        );

        // Bottom micro-band: queue step-area + rate polyline
        if (visibleSamples.length > 0) {
          var rateMax = 1;
          var queueMax = 1;
          for (var mi = 0; mi < visibleSamples.length; mi++) {
            if (visibleSamples[mi].rate > rateMax) rateMax = visibleSamples[mi].rate;
            if (visibleSamples[mi].queue > queueMax) queueMax = visibleSamples[mi].queue;
          }
          rateMax *= 1.1;
          queueMax *= 1.2;

          var ratePath = "";
          var queuePath = "";
          for (var si = 0; si < visibleSamples.length; si++) {
            var smp = visibleSamples[si];
            var sx = x(smp.t).toFixed(1);
            var yr = (BAND_BOTTOM - (smp.rate / rateMax) * (BAND_BOTTOM - BAND_TOP)).toFixed(1);
            var yq = (BAND_BOTTOM - (smp.queue / queueMax) * (BAND_BOTTOM - BAND_TOP)).toFixed(1);
            ratePath += (si === 0 ? "M" : "L") + sx + " " + yr + " ";
            if (si === 0) {
              queuePath = "M" + sx + " " + BAND_BOTTOM + " L" + sx + " " + yq + " ";
            } else {
              queuePath += "H" + sx + " V" + yq + " ";
            }
          }
          queuePath += "H" + x(nowMs).toFixed(1) + " V" + BAND_BOTTOM + " Z";

          svg.appendChild(
            svgEl(doc, "path", { class: "live-queue-area", d: queuePath, fill: QUEUE_FILL, stroke: "none" })
          );
          svg.appendChild(
            svgEl(doc, "path", {
              class: "live-rate-line",
              d: ratePath.trim(),
              fill: "none",
              stroke: RUNNING,
              "stroke-width": 1,
              "stroke-opacity": 0.75
            })
          );
        }

        // Micro-band left labels
        svg.appendChild(
          svgEl(doc, "text", { x: L - 8, y: BAND_TOP + 12, "text-anchor": "end", class: "live-axis-label" }, "Rate")
        );
        svg.appendChild(
          svgEl(doc, "text", { x: L - 8, y: BAND_TOP + 27, "text-anchor": "end", class: "live-axis-label" }, "Queue")
        );

        // Bottom UTC time ticks
        for (var lt = 0; lt < ticks.length; lt++) {
          svg.appendChild(
            svgEl(
              doc,
              "text",
              {
                x: x(ticks[lt]).toFixed(1),
                y: H - 6,
                "text-anchor": lt === 0 ? "start" : lt === 5 ? "end" : "middle",
                class: "live-axis-label"
              },
              fmtUtc(ticks[lt])
            )
          );
        }

        if (svgHost) {
          svgHost.replaceChildren(svg);
        }

        renderDrawer(selectedEval, isIdle);

        if (footEl) {
          footEl.textContent = isIdle
            ? "Waiting for next run \u00b7 UTC"
            : evalSummary +
              " \u00b7 " +
              data.rateNow +
              " rollouts/min \u00b7 " +
              data.queued +
              " queued \u00b7 UTC";
        }
      } catch (_err) {
        // Never allow uncaught exceptions on the live page
      }
    }

    async function poll() {
      if (state.destroyed || !fetchImpl) {
        render();
        return;
      }
      state.pollCount += 1;
      try {
        var results = await Promise.allSettled([
          fetchJsonSafe(fetchImpl, baseUrl + "/epoch_status.json"),
          fetchJsonSafe(fetchImpl, baseUrl + "/live_series.json"),
          fetchJsonSafe(fetchImpl, baseUrl + "/live_history.json")
        ]);
        var ep = results[0].status === "fulfilled" ? results[0].value : null;
        var ls = results[1].status === "fulfilled" ? results[1].value : null;
        var lh = results[2].status === "fulfilled" ? results[2].value : null;

        state.epochStatus = ep;
        state.liveSeries = ls;
        state.liveHistory = lh;

        // Client-side rate fallback if rollouts_per_min_1m is missing on epoch_status
        var nowMs = Number(nowFn());
        if (ep && (ep.rollouts_per_min_1m === undefined || ep.rollouts_per_min_1m === null)) {
          var total =
            ep.total_rollouts !== undefined && ep.total_rollouts !== null
              ? Number(ep.total_rollouts)
              : ep.completed_rollouts !== undefined && ep.completed_rollouts !== null
                ? Number(ep.completed_rollouts)
                : NaN;
          if (Number.isFinite(total) && total >= 0) {
            if (state.prevTotalRollouts !== null && state.prevTotalRolloutsAt !== null) {
              var dtMin = (nowMs - state.prevTotalRolloutsAt) / 60000;
              if (dtMin > 0) {
                state.clientRate = Math.max(0, (total - state.prevTotalRollouts) / dtMin);
              }
            }
            state.prevTotalRollouts = total;
            state.prevTotalRolloutsAt = nowMs;
          }
        }
      } catch (_err) {
        // Ignore network errors; render clean state
      }
      render();
    }

    function start() {
      setHours(DEFAULT_HOURS);
      poll();
      if (pollIntervalMs > 0 && typeof setInterval === "function") {
        state.timer = setInterval(poll, pollIntervalMs);
      }
    }

    function destroy() {
      state.destroyed = true;
      if (state.timer !== null && typeof clearInterval === "function") {
        clearInterval(state.timer);
        state.timer = null;
      }
    }

    return {
      start: start,
      poll: poll,
      render: render,
      setHours: setHours,
      destroy: destroy,
      state: state
    };
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { createLiveChart: createLiveChart };
  }
  if (global) {
    global.AffineLiveChart = { createLiveChart: createLiveChart };
  }

  if (typeof document !== "undefined" && typeof window !== "undefined") {
    var boot = function () {
      var el = document.getElementById("live");
      if (!el || el.getAttribute("data-live-manual") === "true") return;
      var chart = createLiveChart({ root: el });
      if (chart) chart.start();
    };
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", boot);
    } else {
      boot();
    }
  }
})(typeof globalThis !== "undefined" ? globalThis : this);
