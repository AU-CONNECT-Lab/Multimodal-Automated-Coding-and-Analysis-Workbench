// The time strip under a player: play, the time, speed, zoom, and lanes for the analysed part, lanes a person edits
// (segments, marks), listed moments, and lanes a page adds (stacked channels, lines and coded spans).
(function () {
  const STEPS = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600];
  const strips = new Map();
  // each strip's zoom by its id, so one drawn again for new settings keeps where it was
  const views = new Map();
  // each stack's gain by strip and lane, kept the same way
  const gains = new Map();
  // px per row of a stack
  const ROW_PX = 14;
  // the low-pass a stack may be drawn through, in Hz, by the position of its slider; 0 draws every sample
  const LOWPASS = [0, 0.5, 0.2, 0.1];
  const LOWPASS_KEY = 'macaw-lowpass|';
  // a stack's points come as base64 16-bit integers in these steps of its scale, the lowest a gap (lanes.py)
  const PACK_STEP = 0.002, PACK_GAP = -32768;
  const unpack = (text) => {
    const bytes = Uint8Array.from(atob(text), (c) => c.charCodeAt(0));
    return Array.from(new Int16Array(bytes.buffer), (v) => (v === PACK_GAP ? null : v * PACK_STEP));
  };

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const stored = (key) => { try { return window.localStorage.getItem(key); } catch (e) { return null; } };
  const store = (key, value) => { try { window.localStorage.setItem(key, value); } catch (e) { /* drawn as asked, not kept */ } };

  // one pass of a second-order Butterworth low-pass, from the level of its first value so it starts without a jump
  function pass(x, c) {
    const out = new Array(x.length);
    let z2 = (c.b2 - c.a2) * x[0], z1 = (c.b1 - c.a1) * x[0] + z2;
    for (let i = 0; i < x.length; i++) {
      const y = c.b0 * x[i] + z1;
      z1 = c.b1 * x[i] - c.a1 * y + z2;
      z2 = c.b2 * x[i] - c.a2 * y;
      out[i] = y;
    }
    return out;
  }

  // values every step seconds through a low-pass at cutoff Hz, forwards then backwards so nothing shifts in time; gaps split it
  function lowpass(values, step, cutoff) {
    if (!cutoff || cutoff * step >= 0.45) return values;
    const w = 2 * Math.PI * cutoff * step, cos = Math.cos(w), alpha = Math.sin(w) / Math.SQRT2, a0 = 1 + alpha;
    const c = { b0: (1 - cos) / 2 / a0, b1: (1 - cos) / a0, b2: (1 - cos) / 2 / a0, a1: -2 * cos / a0, a2: (1 - alpha) / a0 };
    const out = values.slice();
    for (let j = 0; j < values.length;) {
      if (values[j] === null) { j++; continue; }
      let e = j;
      while (e < values.length && values[e] !== null) e++;
      const run = values.slice(j, e), n = run.length;
      if (n > 2) {
        // mirrored about each end for a period of the cutoff, as filtfilt pads, so the ends do not bend
        const pad = Math.min(n - 1, Math.ceil(1 / (cutoff * step)));
        const ext = [...run.slice(1, pad + 1).reverse().map((v) => 2 * run[0] - v), ...run,
          ...run.slice(n - 1 - pad, n - 1).reverse().map((v) => 2 * run[n - 1] - v)];
        const done = pass(pass(ext, c).reverse(), c).reverse();
        for (let i = 0; i < n; i++) out[j + i] = done[pad + i];
      }
      j = e;
    }
    return out;
  }

  function lowpassSaid(cutoff, step) {
    if (!cutoff) return 'low-pass off';
    return cutoff * step >= 0.45 ? `${cutoff} Hz: no finer than drawn` : `low-pass ${cutoff} Hz`;
  }
  const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
  const send = (id, data) => window.dash_clientside && window.dash_clientside.set_props && id && window.dash_clientside.set_props(id, { data });

  function clock(t, long, tenths) {
    const sign = t < 0 ? '-' : '';
    t = Math.abs(t);
    const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t % 60;
    const sec = tenths ? s.toFixed(tenths).padStart(3 + tenths, '0') : String(Math.floor(s)).padStart(2, '0');
    return sign + (long || h ? `${h}:${String(m).padStart(2, '0')}:${sec}` : `${m}:${sec}`);
  }

  function parse(text) {
    const parts = String(text).trim().split(':').map(Number);
    if (!parts.length || parts.some((v) => !Number.isFinite(v))) return null;
    return parts.reduce((total, v) => total * 60 + v, 0);
  }

  function make(root) {
    const cfg = JSON.parse(root.dataset.strip);
    const smoothKey = (lane) => `${LOWPASS_KEY}${root.id}|${lane.name}`;
    // a stack's rows as drawn: through the low-pass its slider chose, kept for the next visit
    const smooth = (lane) => {
      const cutoff = LOWPASS[clamp(+(stored(smoothKey(lane)) || 0), 0, LOWPASS.length - 1)] || 0;
      lane.rows.forEach((row) => row.series.forEach((s) => { s.shown = lowpass(s.values, lane.step, cutoff); }));
      return cutoff;
    };
    (cfg.lanes || []).forEach((lane) => {
      if (lane.kind !== 'stack') return;
      lane.rows.forEach((row) => row.series.forEach((s) => { s.values = unpack(s.packed); }));
      lane.cutoff = smooth(lane);
    });
    const video = cfg.video ? document.getElementById(cfg.video) : null;
    const length = Math.max(cfg.length || (video && video.duration) || 1, 0.1);
    const long = (cfg.offset || 0) + length * (cfg.scale || 1) >= 3600;
    const editWindow = !!cfg.editWindow;
    const kept = root.id && views.get(root.id);
    // each lane a person edits: key, name, noun, segments, and notes, points (moments as well as stretches) and names offered
    const edits = (cfg.edits || []).map((e) => ({ ...e, segs: (e.segments || []).map((s) => ({ ...s })), last: null }));
    const S = {
      own: cfg.start || 0, view: kept && kept[1] <= length ? [...kept] : [0, length], sel: null, selE: null,
      win: cfg.window ? [...cfg.window] : null, oldWin: null, said: '', drag: null, ticks: [], n: 0, raf: 0, tell: 0, drawn: '',
    };
    const isPoint = (s) => Math.abs(s.b - s.a) < 1e-6;
    // a lane's name: a column on the left, or with namesInside in the lane's top right corner beside its legend
    const inside = !!cfg.namesInside;
    const lane = (name, title, track, extra = '', legend = '', cls = '') => inside
      ? `<div class="strip-lane${cls}">${track}<span class="strip-tag" title="${esc(title || name)}"><b>${esc(name)}</b>${extra}${legend}</span></div>`
      : `<div class="strip-lane${cls}"><span class="strip-name" title="${esc(title || name)}">${esc(name)}${extra}</span>${track}</div>`;
    const extraLane = (spec, k) => {
      if (spec.kind === 'stack') {
        const n = spec.rows.length, labels = spec.rows.map((row, i) => `<i style="top:${((i + 0.5) / n) * 100}%">${esc(row.name)}</i>`).join('');
        const series = [...new Map(spec.rows.flatMap((row) => row.series).map((s) => [s.name, s.colour])).entries()];
        const legend = (series.length > 1 ? series.map(([label, colour]) => `<b style="color:${colour}">${esc(label)}</b>`).join(' ') : '') + ' <i class="strip-scale"></i>';
        const position = Math.max(0, LOWPASS.indexOf(spec.cutoff));
        const slider = `<span class="strip-smooth" title="A low-pass for the drawing only: the files, their alignment and the export keep every sample">`
          + `<input type="range" min="0" max="${LOWPASS.length - 1}" step="1" value="${position}" data-s="${k}"><i>${esc(lowpassSaid(spec.cutoff, spec.step))}</i></span>`;
        const gain = `<span class="strip-gain">${spec.own ? '' : `<button type="button" data-g="0.5" data-x="${k}" title="Smaller">−</button><button type="button" data-g="2" data-x="${k}" title="Larger">+</button>`}${slider}</span>`;
        const track = `<div class="strip-track strip-stack" data-x="${k}" style="height:${Math.max(n * ROW_PX, 28)}px"><svg preserveAspectRatio="none" viewBox="0 0 100 ${n * 10}"></svg>`
          + `<span class="strip-rows">${labels}</span>${inside ? '' : `<span class="strip-legend">${legend}</span>`}</div>`;
        return lane(spec.name, spec.title, track, gain, inside ? legend : '');
      }
      if (spec.kind === 'lines') {
        const legend = spec.series.length > 1 || spec.scaled ? spec.series.map((s) => `<b style="color:${s.colour}">${esc(s.name)}</b>`).join(' ') : '';
        const range = spec.scaled ? '' : `<span class="strip-range"><i>${+spec.high.toPrecision(3)}${esc(spec.unit || '')}</i><i>${+spec.low.toPrecision(3)}${esc(spec.unit || '')}</i></span>`;
        const track = `<div class="strip-track strip-lines" data-x="${k}"><svg preserveAspectRatio="none" viewBox="0 0 100 100">`
          + spec.series.map((s) => `<path stroke="${s.colour}"/>`).join('') + `</svg>${range}${inside ? '' : `<span class="strip-legend">${legend}</span>`}</div>`;
        return lane(spec.name, spec.title, track, '', inside ? legend : '');
      }
      return lane(spec.name, spec.title, `<div class="strip-track thin strip-bars" data-x="${k}"></div>`, '', '', ' thin-lane');
    };
    // the sound's loudness is drawn behind the first lane a person edits
    const editLane = (e, i) => lane(e.name, e.title || '', `<div class="strip-track" data-edit="${i}">`
      + `${i === 0 ? '<svg class="strip-wave" preserveAspectRatio="none"><path/></svg>' : ''}</div>`);
    const rec = (own) => own * (cfg.scale || 1) + (cfg.offset || 0);
    const ownOf = (t) => (t - (cfg.offset || 0)) / (cfg.scale || 1);
    const lanes = [
      `<div class="strip-lane">${inside ? '' : '<span></span>'}<div class="strip-ruler"><b class="strip-hover"></b></div></div>`,
      lane('Analysed', '', `<div class="strip-track thin" data-lane="win"></div>`, '', '', ' thin-lane'),
      ...edits.map(editLane),
      cfg.ticks ? lane('On this page', '', `<div class="strip-track thin" data-lane="ticks"></div>`, '', '', ' strip-ticks-lane thin-lane').replace('<div class="strip-lane', '<div hidden class="strip-lane') : '',
      ...(cfg.lanes || []).map(extraLane),
    ];
    if (inside) root.classList.add('strip-inside');
    root.innerHTML = `
      <div class="strip-bar">
        ${video ? '<button type="button" class="strip-play" title="Play or pause (space)"></button>' : ''}
        <input class="strip-time" title="Type a time, as 1:43 or 103">
        <span class="strip-spacer"></span>
        ${video ? `<select class="strip-speed" title="Speed">${[0.5, 1, 1.5, 2].map((r) => `<option value="${r}"${r === 1 ? ' selected' : ''}>${r}×</option>`).join('')}</select>
        <button type="button" class="strip-mute" title="Sound on or off"></button>` : ''}
        <button type="button" class="strip-zoom" data-z="out" title="Zoom out (ctrl and scroll)">−</button>
        <button type="button" class="strip-zoom" data-z="in" title="Zoom in (ctrl and scroll)">+</button>
      </div>
      <div class="strip-lanes">${lanes.join('')}<div class="strip-head"></div></div>
      ${edits.length ? '<div class="strip-chosen"></div>' : ''}`;
    const $ = (sel) => root.querySelector(sel);
    const ruler = $('.strip-ruler'), hover = $('.strip-hover'), head = $('.strip-head'), timeBox = $('.strip-time');
    const winTrack = $('[data-lane=win]'), tickTrack = $('[data-lane=ticks]');
    const chosen = $('.strip-chosen'), lanesBox = $('.strip-lanes');
    const extraTracks = [...root.querySelectorAll('.strip-track[data-x]')];
    edits.forEach((e, i) => { e.track = $(`[data-edit="${i}"]`); });
    const marker = edits.find((e) => e.points);
    // a lane whose marks are kept with who set them takes none while the page has no name (assets/reviewer.js)
    const unnamed = (e) => !!(e && e.named && root.closest('.name-missing'));
    const NO_NAME = 'Type your name at the top of the page first: each mark is kept with who set it.';

    const span = () => S.view[1] - S.view[0];
    const pct = (own) => `${((own - S.view[0]) / span()) * 100}%`;
    const width = (a, b) => `${((b - a) / span()) * 100}%`;
    const ownAt = (x) => { const r = ruler.getBoundingClientRect(); return clamp(S.view[0] + ((x - r.left) / r.width) * span(), 0, length); };
    const now = () => (video && video.readyState ? video.currentTime : S.own);
    const playing = () => video && !video.paused;
    const snap = (t, skip) => {
      const near = (6 / ruler.clientWidth) * span();
      for (const lane of edits) for (const s of lane.segs) if (s !== skip) for (const e of [s.a, s.b]) if (Math.abs(e - t) < near) return e;
      return Math.round(t * 100) / 100;
    };

    function tell() {
      clearTimeout(S.tell);
      S.tell = setTimeout(() => {
        // a strip taken away meanwhile, as with another camera chosen, tells nothing more
        if (!root.isConnected) return;
        const own = Math.round(now() * 100) / 100;
        // on the Review player, the tool shown over it, the only one to draw a frame for the moment
        const tool = window.macawStage ? window.macawStage.tool(root) : undefined;
        send(cfg.timeStore, { camera: cfg.camera, own, t: Math.round(rec(own) * 100) / 100, ...(tool === undefined ? {} : { tool }) });
      }, 120);
    }

    function seek(own, play) {
      own = clamp(own, 0, length);
      S.own = own;
      if (video && video.readyState) video.currentTime = own; else tell();
      if (play && video) video.play();
      follow(true);
      draw();
    }

    function follow(centre) {
      const t = now(), w = span();
      if (w >= length) return;
      if (t < S.view[0] || t > S.view[1]) {
        const start = centre ? t - w / 2 : t - w * 0.1;
        S.view = [clamp(start, 0, length - w), 0];
        S.view[1] = S.view[0] + w;
      }
    }

    function zoom(factor, around) {
      const w = clamp(span() * factor, Math.min(2, length), length);
      const at = around === undefined ? now() : around;
      const share = (at - S.view[0]) / span();
      const start = clamp(at - share * w, 0, length - w);
      S.view = [start, start + w];
      draw();
    }

    function drawRuler() {
      const w = span(), px = ruler.clientWidth || 600;
      const step = STEPS.find((s) => (s / w) * px >= 64) || 3600;
      const tenths = step < 1 ? 1 : 0;
      let html = '';
      for (let t = Math.ceil(rec(S.view[0]) / step) * step; t <= rec(S.view[1]) + 1e-9; t += step) {
        html += `<span style="left:${pct(ownOf(t))}">${clock(t, long, tenths)}</span>`;
      }
      ruler.querySelectorAll('span').forEach((el) => el.remove());
      ruler.insertAdjacentHTML('afterbegin', html);
    }

    function drawWave() {
      const track = edits.length ? edits[0].track : null, svg = track && track.querySelector('svg');
      if (!svg || !cfg.loudness) return;
      const { step, values } = cfg.loudness, px = Math.max(track.clientWidth, 1);
      const first = Math.max(0, Math.floor(S.view[0] / step)), last = Math.min(values.length - 1, Math.ceil(S.view[1] / step));
      const every = Math.max(1, Math.floor((last - first) / px));
      const top = [], bottom = [];
      for (let i = first; i <= last; i += every) {
        let v = 0;
        for (let j = i; j < Math.min(i + every, values.length); j++) v = Math.max(v, values[j]);
        const x = (((i * step) - S.view[0]) / span()) * 100;
        top.push(`${x.toFixed(3)} ${(50 - 46 * v).toFixed(2)}`);
        bottom.push(`${x.toFixed(3)} ${(50 + 46 * v).toFixed(2)}`);
      }
      svg.setAttribute('viewBox', '0 0 100 100');
      svg.querySelector('path').setAttribute('d', top.length ? `M${top.join(' L')} L${bottom.reverse().join(' L')} Z` : '');
    }

    function drawWindow() {
      if (!S.win) { winTrack.innerHTML = ''; return; }
      const [a, b] = S.win;
      winTrack.innerHTML = `<i class="strip-out" style="left:0;width:${pct(a)}"></i><i class="strip-out" style="left:${pct(b)};right:0"></i>`
        + `<i class="strip-window" style="left:${pct(a)};width:${width(a, b)}"></i>`
        + (editWindow ? `<i class="strip-handle" data-h="0" style="left:${pct(a)}"></i><i class="strip-handle" data-h="1" style="left:${pct(b)}"></i>` : '');
    }

    function drawSegments() {
      for (const lane of edits) {
        const track = lane.track;
        track.querySelectorAll('.strip-block, .strip-out').forEach((el) => el.remove());
        if (S.win) track.insertAdjacentHTML('beforeend', `<i class="strip-out" style="left:0;width:${pct(S.win[0])}"></i><i class="strip-out" style="left:${pct(S.win[1])};right:0"></i>`);
        lane.segs.forEach((s, i) => {
          const state = `${s === S.sel ? ' chosen' : ''}${s.done ? '' : ' pending'}`;
          // a moment is a line with its name beside it, moved as a whole
          track.insertAdjacentHTML('beforeend', isPoint(s)
            ? `<div class="strip-block point${state}" data-i="${i}" style="left:${pct(s.a)}" title="${esc(s.name)}: ${clock(rec(s.a), long, 2)}">${esc(s.name)}</div>`
            : `<div class="strip-block${state}" data-i="${i}" style="left:${pct(s.a)};width:${width(s.a, s.b)}" title="${esc(s.name)}: ${clock(rec(s.a), long, 2)} to ${clock(rec(s.b), long, 2)}">`
              + `<i class="grip l"></i>${esc(s.name)}<small>${(s.b - s.a).toFixed(1)} s</small><i class="grip r"></i></div>`);
        });
      }
    }

    function drawTicks() {
      if (!tickTrack) return;
      tickTrack.closest('.strip-lane').hidden = !S.ticks.length;
      tickTrack.innerHTML = S.ticks.filter(([t]) => t >= S.view[0] && t <= S.view[1])
        .map(([t, what]) => `<i class="strip-tick" style="left:${pct(t)}" data-t="${t}" title="${esc(clock(rec(t), long, 1))}: ${esc(what)}"></i>`).join('');
    }

    function drawExtra() {
      const key = `${S.view[0]},${S.view[1]},${ruler.clientWidth}`;
      if (key === S.drawn) return;
      S.drawn = key;
      extraTracks.forEach((track) => {
        const lane = cfg.lanes[+track.dataset.x];
        if (lane.kind === 'stack') {
          drawStack(track, lane, +track.dataset.x);
        } else if (lane.kind === 'lines') {
          const size = lane.series[0].values.length, low = lane.low, high = lane.high;
          const first = Math.max(0, Math.floor(S.view[0] / lane.step) - 1), last = Math.min(size - 1, Math.ceil(S.view[1] / lane.step) + 1);
          track.querySelectorAll('path').forEach((path, i) => {
            const values = lane.series[i].values;
            let d = '', pen = false;
            for (let j = first; j <= last; j++) {
              const v = values[j];
              if (v === null) { pen = false; continue; }
              const x = (((j + 0.5) * lane.step - S.view[0]) / span()) * 100;
              const y = 96 - ((clamp(v, low, high) - low) / (high - low)) * 92;
              d += `${pen ? 'L' : 'M'}${x.toFixed(3)} ${y.toFixed(2)}`;
              pen = true;
            }
            path.setAttribute('d', d);
          });
        } else {
          track.innerHTML = lane.spans.filter((b) => b.b >= S.view[0] && b.a <= S.view[1]).map((b) => (isPoint(b)
            ? `<i class="strip-code point" data-t="${b.a}" style="left:${pct(b.a)}" title="${esc(b.label)}: ${clock(rec(b.a), long, 1)}">${esc(b.label)}</i>`
            : `<i class="strip-code" data-t="${b.a}" style="left:${pct(b.a)};width:${width(b.a, b.b)}" title="${esc(b.label)}: ${clock(rec(b.a), long, 1)} to ${clock(rec(b.b), long, 1)}">${esc(b.label)}</i>`)).join('');
        }
      });
    }

    function drawStack(track, lane, k) {
      const size = lane.rows[0].series[0].values.length, gain = gains.get(`${root.id}|${k}`) || 1, scale = lane.scale / gain;
      // values come in units of lane.scale
      const first = Math.max(0, Math.floor(S.view[0] / lane.step) - 1), last = Math.min(size - 1, Math.ceil(S.view[1] / lane.step) + 1);
      const x = (t) => (((t - S.view[0]) / span()) * 100).toFixed(3);
      let html = lane.events.filter((t) => t >= S.view[0] && t <= S.view[1])
        .map((t) => `<path class="strip-event" d="M${x(t)} 0V${lane.rows.length * 10}"/>`).join('');
      lane.rows.forEach((row, r) => {
        const centre = r * 10 + 5;
        row.series.forEach((s) => {
          let d = '', pen = false;
          for (let j = first; j <= last; j++) {
            const v = s.shown[j];
            if (v === null) { pen = false; continue; }
            d += `${pen ? 'L' : 'M'}${x((j + 0.5) * lane.step)} ${(centre - clamp(v * gain, -1, 1) * 4.7).toFixed(2)}`;
            pen = true;
          }
          html += `<path stroke="${s.colour}" d="${d}"/>`;
        });
      });
      track.querySelector('svg').innerHTML = html;
      const said = track.closest('.strip-lane').querySelector('.strip-scale');
      if (said) said.textContent = lane.own ? 'each row to its own range' : `row ±${+scale.toPrecision(2)}${lane.unit ? ` ${lane.unit}` : ''}`;
    }

    function drawChosen() {
      if (!chosen || (document.activeElement && chosen.contains(document.activeElement))) return;
      const s = S.sel, e = S.selE;
      if (!s) {
        const how = `Drag on an empty stretch to make a ${edits.map((lane) => lane.noun).join(' or ')}`
          + (marker ? `; M marks the moment playing as a ${marker.noun}.` : '.');
        chosen.innerHTML = `<span class="strip-said">${esc(S.said || how)}</span>`
          + (S.oldWin ? ' <button type="button" class="link" data-act="undo-window">Undo</button>' : '');
        return;
      }
      const box = (label, key, value, type) => `<label class="field"><span class="field-label">${label}</span><input data-k="${key}" value="${esc(value)}"${type ? ` type="${type}" step="0.01" min="0"` : ''}></label>`;
      const said = S.said || (e.notes ? '' : s.done ? 'summarised' : 'summarised after the next run');
      // names the page suggests, such as the events a signal file marked
      const listId = `${root.id || 'strip'}-names`;
      const nameBox = (e.names || []).length
        ? box('Name', 'name', s.name).replace('data-k="name"', `data-k="name" list="${listId}"`) + `<datalist id="${listId}">${e.names.map((n) => `<option value="${esc(n)}">`).join('')}</datalist>`
        : box('Name', 'name', s.name);
      // times as the ruler and the table give them, on the recording's clock
      const times = isPoint(s)
        ? `${box('At (s)', 'at', rec(s.a).toFixed(2), 'number')}<button type="button" class="button small" data-act="at">Here</button>`
        : `${box('From (s)', 'a', rec(s.a).toFixed(2), 'number')}<button type="button" class="button small" data-act="a">Start here</button>`
          + `${box('To (s)', 'b', rec(s.b).toFixed(2), 'number')}<button type="button" class="button small" data-act="b">End here</button>`;
      chosen.innerHTML = nameBox + times
        + (e.notes ? box('Note', 'note', s.note || '') : '')
        + `<span class="strip-said">${esc(said)}</span>`
        + `<button type="button" class="button small" data-act="play">Play it</button><button type="button" class="button small" data-act="remove">Remove</button>`;
    }

    function draw() {
      if (!root.isConnected) return;
      const t = now();
      if (document.activeElement !== timeBox) timeBox.value = clock(rec(t), long, 2);
      if (video) {
        root.querySelector('.strip-play').classList.toggle('on', !!playing());
        root.querySelector('.strip-mute').classList.toggle('off', video.muted);
      }
      const box = lanesBox.getBoundingClientRect(), r = ruler.getBoundingClientRect();
      const x = ((t - S.view[0]) / span()) * r.width;
      head.style.left = `${r.left - box.left + x}px`;
      head.hidden = x < 0 || x > r.width;
      drawRuler(); drawWindow(); drawSegments(); drawTicks(); drawWave(); drawExtra(); drawChosen();
      if (root.id) views.set(root.id, [...S.view]);
    }

    function loop() {
      cancelAnimationFrame(S.raf);
      if (!playing() || !root.isConnected) return;
      follow(false);
      draw();
      S.raf = requestAnimationFrame(loop);
    }

    function save(op) {
      S.n += 1;
      send(cfg.editStore, { ...op, n: S.n });
    }

    // what a person changed, in which lane, and what it was before, so a mark among several of one name is found again
    const setOp = (e, s, was) => ({ lane: e.key, op: 'set', name: s.name, old: was ? was.name : null, start: s.a, end: s.b, note: s.note || '', was });
    const before = (s) => ({ name: s.name, a: s.a, b: s.b, note: s.note || '' });
    const choose = (e, s) => { S.sel = s; S.selE = s ? e : null; if (s) e.last = s.name; };
    // a new mark takes the last one's name, as marks may share one, to mark the same thing again quickly
    const fresh = (e) => {
      let k = e.segs.length + 1;
      while (e.segs.some((s) => s.name === `${e.noun}_${k}`)) k += 1;
      return e.notes && e.last ? e.last : `${e.noun}_${k}`;
    };

    function markHere() {
      if (!marker) return false;
      if (unnamed(marker)) { S.said = NO_NAME; draw(); return true; }
      const t = Math.round(now() * 100) / 100, s = { name: fresh(marker), a: t, b: t, done: false, note: '' };
      marker.segs.push(s);
      choose(marker, s);
      S.said = 'saving';
      save(setOp(marker, s, null));
      draw();
      return true;
    }

    function readTicks() {
      if (!cfg.ticks) return;
      const found = [];
      document.querySelectorAll(cfg.ticks).forEach((button) => {
        if (button.closest('details:not([open]), .tab-panel:not(.open)')) return;
        let id;
        try { id = JSON.parse(button.id); } catch (e) { return; }
        const card = button.closest('.card'), row = button.closest('tr, figure, .clip');
        const title = card ? card.querySelector('.card-head h2') : null;
        const what = [title ? title.textContent : '', row ? row.textContent.replace(/\s+/g, ' ').trim().slice(0, 70) : ''].filter(Boolean).join(': ');
        found.push([ownOf(parseFloat(id.t)), what]);
      });
      S.ticks = found;
      drawTicks();
    }

    timeBox.addEventListener('keydown', (e) => { if (e.key === 'Enter') timeBox.blur(); });
    timeBox.addEventListener('change', () => { const t = parse(timeBox.value); timeBox.blur(); if (t !== null) seek(ownOf(t)); else draw(); });
    root.querySelectorAll('.strip-zoom').forEach((b) => b.addEventListener('click', () => zoom(b.dataset.z === 'in' ? 0.5 : 2)));
    if (video) {
      video.controls = false;
      root.querySelector('.strip-play').addEventListener('click', () => { if (video.paused) video.play(); else video.pause(); });
      root.querySelector('.strip-speed').addEventListener('change', (e) => { video.playbackRate = parseFloat(e.target.value); });
      root.querySelector('.strip-mute').addEventListener('click', () => { video.muted = !video.muted; draw(); });
      video.addEventListener('click', () => { if (video.paused) video.play(); else video.pause(); });
      video.addEventListener('dblclick', () => { if (video.requestFullscreen) video.requestFullscreen(); });
      video.addEventListener('play', loop);
      video.addEventListener('pause', () => { draw(); tell(); });
      video.addEventListener('seeked', () => { draw(); if (video.paused) tell(); });
      video.addEventListener('loadedmetadata', () => {
        if (cfg.start && !video.currentTime) video.currentTime = Math.min(cfg.start, video.duration || cfg.start);
        else tell();
        draw();
      });
      if (video.readyState && cfg.start && !video.currentTime) video.currentTime = Math.min(cfg.start, video.duration || cfg.start);
      else if (video.readyState) tell();
    } else {
      tell();
    }

    ruler.parentElement.parentElement.addEventListener('wheel', (e) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        zoom(e.deltaY > 0 ? 1.25 : 0.8, ownAt(e.clientX));
      } else if ((e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) && span() < length) {
        e.preventDefault();
        const d = ((e.deltaX || e.deltaY) / ruler.clientWidth) * span();
        const start = clamp(S.view[0] + d, 0, length - span());
        S.view = [start, start + span()];
        draw();
      }
    }, { passive: false });

    const move = (e) => {
      const t = ownAt(e.clientX);
      const track = e.currentTarget, lane = track.dataset && track.dataset.x !== undefined ? cfg.lanes[+track.dataset.x] : null;
      let row = '';
      if (lane && lane.kind === 'stack') {
        const r = track.getBoundingClientRect();
        row = lane.rows[clamp(Math.floor(((e.clientY - r.top) / r.height) * lane.rows.length), 0, lane.rows.length - 1)].name;
      }
      hover.textContent = clock(rec(t), long, 1) + (row ? ` · ${row}` : '');
      hover.style.left = pct(t);
      hover.style.opacity = 1;
      const d = S.drag;
      if (!d) return;
      if (d.scrub) { S.own = t; if (video && video.readyState) video.currentTime = t; }
      else if (d.win !== undefined) { S.win[d.win] = Math.round(t * 10) / 10; if (S.win[0] > S.win[1]) { S.win.reverse(); d.win = 1 - d.win; } }
      else if (d.part === 'move') {
        const w = d.b0 - d.a0;
        const a = snap(clamp(d.a0 + t - d.t0, 0, length - w), d.s);
        // a moment stays one; a stretch keeps its length to the millisecond, whatever edge it snapped to
        d.s.a = a; d.s.b = w === 0 ? a : Math.round((a + w) * 1000) / 1000;
      } else {
        d.s[d.part] = snap(t, d.s);
        if (d.s.a > d.s.b) { [d.s.a, d.s.b] = [d.s.b, d.s.a]; d.part = d.part === 'a' ? 'b' : 'a'; }
      }
      d.moved = true;
      draw();
    };
    const up = () => {
      const d = S.drag;
      S.drag = null;
      if (!d) return;
      if (d.scrub) { if (!video || !video.readyState) tell(); }
      else if (d.win !== undefined && d.moved) { save({ op: 'window', start: S.win[0], end: S.win[1] }); }
      else if (d.s && d.fresh && d.s.b - d.s.a < 0.5) { d.e.segs.splice(d.e.segs.indexOf(d.s), 1); choose(d.e, null); }
      else if (d.s && d.moved) { S.said = 'saving'; save(setOp(d.e, d.s, d.fresh ? null : d.was)); }
      draw();
    };
    ruler.addEventListener('pointerdown', (e) => { S.drag = { scrub: true }; ruler.setPointerCapture(e.pointerId); move(e); });
    if (editWindow) {
      winTrack.addEventListener('pointerdown', (e) => {
        const h = e.target.closest('.strip-handle');
        if (!h) return;
        S.oldWin = S.oldWin || [...S.win];
        S.drag = { win: +h.dataset.h };
        winTrack.setPointerCapture(e.pointerId);
      });
    }
    for (const lane of edits) {
      lane.track.addEventListener('pointerdown', (e) => {
        const t = ownAt(e.clientX), block = e.target.closest('.strip-block');
        if (unnamed(lane)) {
          // looked at, not changed
          choose(lane, block ? lane.segs[+block.dataset.i] : null);
          S.said = NO_NAME;
          draw();
          return;
        }
        S.said = '';
        if (block) {
          const s = lane.segs[+block.dataset.i];
          choose(lane, s);
          const part = e.target.classList.contains('l') ? 'a' : e.target.classList.contains('r') ? 'b' : 'move';
          S.drag = { e: lane, s, part, t0: t, a0: s.a, b0: s.b, was: before(s) };
        } else {
          const s = { name: fresh(lane), a: snap(t), b: snap(t), done: false, note: '' };
          lane.segs.push(s);
          choose(lane, s);
          S.drag = { e: lane, s, part: 'b', t0: t, a0: s.a, b0: s.b, fresh: true };
        }
        lane.track.setPointerCapture(e.pointerId);
        draw();
      });
    }
    if (chosen) {
      chosen.addEventListener('change', (e) => {
        const s = S.sel, lane = S.selE, key = e.target.dataset.k;
        if (!s || !key) return;
        if (unnamed(lane)) { e.target.blur(); S.said = NO_NAME; draw(); return; }
        const was = before(s);
        const typed = parseFloat(e.target.value);
        // an emptied or unreadable time puts back the one it had
        if (key !== 'name' && key !== 'note' && !Number.isFinite(typed)) { draw(); return; }
        if (key === 'name') s.name = e.target.value.trim() || was.name;
        else if (key === 'note') s.note = e.target.value.trim();
        else if (key === 'at') { s.a = clamp(ownOf(typed), 0, length); s.b = s.a; }
        else s[key] = clamp(ownOf(typed), 0, length);
        lane.last = s.name;
        e.target.blur();
        S.said = 'saving';
        save(setOp(lane, s, was));
        draw();
      });
      chosen.addEventListener('click', (e) => {
        const act = e.target.dataset.act, s = S.sel, lane = S.selE;
        if (act === 'undo-window' && S.oldWin) { S.win = S.oldWin; S.oldWin = null; save({ op: 'window', start: S.win[0], end: S.win[1] }); }
        if (!s) return draw();
        if (unnamed(lane) && ['a', 'b', 'at', 'remove'].includes(act)) { S.said = NO_NAME; draw(); return; }
        const here = Math.round(now() * 100) / 100;
        if (act === 'a' || act === 'b' || act === 'at') {
          const was = before(s);
          if (act === 'at') { s.a = here; s.b = here; } else s[act] = here;
          S.said = 'saving';
          save(setOp(lane, s, was));
        }
        if (act === 'play') seek(s.a, true);
        if (act === 'remove') { lane.segs.splice(lane.segs.indexOf(s), 1); choose(lane, null); save({ lane: lane.key, op: 'remove', name: s.name, start: s.a, end: s.b }); }
        draw();
      });
    }
    root.addEventListener('click', (e) => {
      const button = e.target.closest('[data-g]');
      if (!button) return;
      const key = `${root.id}|${button.dataset.x}`;
      gains.set(key, clamp((gains.get(key) || 1) * +button.dataset.g, 1 / 64, 64));
      S.drawn = '';
      draw();
    });
    root.addEventListener('input', (e) => {
      const slider = e.target.closest('[data-s]');
      if (!slider) return;
      const lane = cfg.lanes[+slider.dataset.s];
      store(smoothKey(lane), slider.value);
      lane.cutoff = smooth(lane);
      slider.nextElementSibling.textContent = lowpassSaid(lane.cutoff, lane.step);
      S.drawn = '';
      draw();
    });
    for (const track of extraTracks) {
      track.addEventListener('pointerdown', (e) => {
        const bar = e.target.closest('.strip-code');
        if (bar) { seek(+bar.dataset.t, true); return; }
        S.drag = { scrub: true };
        track.setPointerCapture(e.pointerId);
        move(e);
      });
    }
    for (const track of [ruler, winTrack, ...edits.map((lane) => lane.track), tickTrack, ...extraTracks].filter(Boolean)) {
      track.addEventListener('pointermove', move);
      track.addEventListener('pointerup', up);
      track.addEventListener('pointerleave', () => { hover.style.opacity = 0; });
    }
    if (tickTrack) tickTrack.addEventListener('click', (e) => { const k = e.target.closest('.strip-tick'); if (k) seek(+k.dataset.t, true); });

    const api = {
      root, seek, draw, readTicks, markHere, now, tell,
      seekRecording: (t, play) => seek(ownOf(t), play),
      random: () => { const [a, b] = S.win || [0, length]; seek(a + Math.random() * (b - a)); },
      // what the page saved, by lane: the lanes it gives are drawn again, the one chosen kept chosen
      shown: (data) => {
        const lane = S.selE, was = S.sel && before(S.sel);
        for (const e of edits) if (data.lanes && data.lanes[e.key]) e.segs = data.lanes[e.key].map((s) => ({ ...s }));
        const again = was ? lane.segs.find((s) => s.name === was.name && (!lane.notes || Math.abs(s.a - was.a) < 0.01)) : null;
        choose(lane, again || null);
        if (data.window !== undefined) S.win = data.window;
        S.said = data.said || '';
        if (data.op !== 'window') S.oldWin = null;
        draw();
      },
    };
    new ResizeObserver(draw).observe(ruler);
    draw();
    readTicks();
    return api;
  }

  function scan() {
    for (const [root, api] of strips) if (!root.isConnected) strips.delete(root);
    document.querySelectorAll('.time-strip').forEach((root) => {
      const api = strips.get(root);
      if (api && api.config === root.dataset.strip) return;
      const made = make(root);
      made.config = root.dataset.strip;
      strips.set(root, made);
    });
    for (const api of strips.values()) api.readTicks();
    pin();
  }

  // the corner window's distance from the right and bottom of the window, kept between visits
  const SPOT = 'macaw-player-spot', EDGE = 8;
  const tabsBottom = () => { const bar = document.getElementById('topbar'); return bar ? bar.getBoundingClientRect().bottom : 0; };
  function savedSpot() { try { return JSON.parse(localStorage.getItem(SPOT)) || { right: 16, bottom: 16 }; } catch { return { right: 16, bottom: 16 }; } }
  // where the window may stand: inside the page's window and below the tabs
  function placeAt(card, right, bottom) {
    const view = document.documentElement, r = card.getBoundingClientRect();
    right = clamp(right, EDGE, Math.max(EDGE, view.clientWidth - r.width - EDGE));
    bottom = clamp(bottom, EDGE, Math.max(EDGE, view.clientHeight - r.height - tabsBottom() - EDGE));
    Object.assign(card.style, { right: `${right}px`, bottom: `${bottom}px` });
    return { right, bottom };
  }

  // a player slot wholly under the tabs puts its card in a window in a corner, keeping its height in the page unseen
  function pin() {
    const bar = document.getElementById('topbar');
    const top = tabsBottom();
    // where a video held under the tabs sticks, as the tabs' height differs between styles
    if (bar) document.documentElement.style.setProperty('--topbar-bottom', `${bar.offsetHeight}px`);
    document.querySelectorAll('.player-slot').forEach((slot) => {
      const card = slot.firstElementChild, was = slot.classList.contains('away');
      if (!card) return;
      if (!was) { slot.dataset.full = slot.offsetHeight; slot.dataset.card = card.offsetHeight; }
      const full = +slot.dataset.full || 0, r = slot.getBoundingClientRect();
      const away = !!slot.querySelector('video.player') && slot.offsetParent !== null && r.top + (+slot.dataset.card || full) < top;
      if (away !== was) { slot.classList.toggle('away', away); slot.style.height = away ? `${full}px` : ''; }
      if (away) { const spot = savedSpot(); placeAt(card, spot.right, spot.bottom); }
      else if (was) Object.assign(card.style, { right: '', bottom: '' });
    });
  }
  addEventListener('scroll', pin, { passive: true });
  addEventListener('resize', pin);

  // the corner window moves by its head, the camera picker in it aside
  document.addEventListener('pointerdown', (e) => {
    const head = e.target.closest('.player-slot.away > .card > .card-head');
    if (!head || e.button !== 0 || e.target.closest('.actions')) return;
    const card = head.parentElement, r = card.getBoundingClientRect(), view = document.documentElement;
    const dx = e.clientX - r.left, dy = e.clientY - r.top;
    let spot = null;
    e.preventDefault();
    head.setPointerCapture(e.pointerId);
    const move = (m) => { spot = placeAt(card, view.clientWidth - (m.clientX - dx) - r.width, view.clientHeight - (m.clientY - dy) - r.height); };
    const end = () => {
      head.removeEventListener('pointermove', move);
      head.removeEventListener('pointerup', end);
      head.removeEventListener('pointercancel', end);
      if (spot) try { localStorage.setItem(SPOT, JSON.stringify(spot)); } catch { /* the window stays where it is for this visit */ }
    };
    head.addEventListener('pointermove', move);
    head.addEventListener('pointerup', end);
    head.addEventListener('pointercancel', end);
  });

  // every page stays in the document, so the strip meant is the first on the page showing
  const first = () => [...strips.values()].find((api) => api.root.isConnected && api.root.offsetParent !== null);
  const inside = (within) => [...strips.values()].find((api) => within.contains(api.root));
  window.macawStrip = {
    seek: (t, play) => { const api = first(); if (api) api.seekRecording(t, play); return !!api; },
    random: () => { const api = first(); if (api) api.random(); },
    shown: (id, data) => { for (const api of strips.values()) if (api.root.id === id) api.shown(data); },
    rescan: () => scan(),
    // the strip within a part of the page: the moment it stands on, and that moment told to the page again
    now: (within) => { const api = inside(within); return api ? api.now() : null; },
    tell: (within) => { const api = inside(within); if (api) api.tell(); },
  };

  let pending = 0;
  // a strip's own drawing inside it changes nothing a scan reads, and scanning draws it again, so it is passed over
  const drawn = (m) => m.type === 'childList' && m.target.nodeType === 1 && m.target.closest('.time-strip');
  new MutationObserver((list) => { if (list.every(drawn)) return; clearTimeout(pending); pending = setTimeout(scan, 60); })
    .observe(document.documentElement, { childList: true, subtree: true, attributes: true, attributeFilter: ['data-strip', 'open'] });
  document.addEventListener('toggle', () => { clearTimeout(pending); pending = setTimeout(scan, 60); }, true);
  document.addEventListener('keydown', (e) => {
    // a slider, or the tool picked over the player, keeps the focus once clicked, so space plays and M marks there too; neither key changes it
    const typing = e.target.closest('input:not([type=range]), textarea, select, [contenteditable]');
    if ((typing && !typing.matches('.stage-chooser input[type=radio]:checked')) || e.ctrlKey || e.metaKey || e.altKey) return;
    // M marks the moment playing, or paused at, on a strip with a lane of marks
    // by the letter, wherever the keyboard puts it, or where a keyboard writes another script by the key M sits on there;
    // a key held down marks once
    const letter = (e.key || '').toLowerCase();
    if (letter === 'm' || (e.code === 'KeyM' && /^\p{L}$/u.test(letter) && !/^[a-z]$/.test(letter))) { if (e.repeat) { e.preventDefault(); return; } const api = first(); if (api && api.markHere()) e.preventDefault(); return; }
    if (e.code !== 'Space') return;
    const api = first();
    const video = api && document.getElementById(JSON.parse(api.root.dataset.strip).video || '');
    if (!video) return;
    e.preventDefault();
    if (video.paused) video.play(); else video.pause();
  });
})();
