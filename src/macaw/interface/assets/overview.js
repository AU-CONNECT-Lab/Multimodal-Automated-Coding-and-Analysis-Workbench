// The Overview page: the workflow drawing, and pointing at and folding the grid's squares.
(function () {
  const NS = 'http://www.w3.org/2000/svg';
  const LEFT = 100, PAD = 16, GAP = 8, MIN_COL = 124, LINE = 14.5;
  let data = null, drawnFor = null;

  function el(name, attrs, parent) {
    const node = document.createElementNS(NS, name);
    for (const [key, value] of Object.entries(attrs || {})) node.setAttribute(key, value);
    if (parent) parent.appendChild(node);
    return node;
  }

  function open(href) {
    window.history.pushState({}, '', href);
    window.dispatchEvent(new PopStateEvent('popstate'));
  }

  function draw(next) {
    if (next !== undefined) { data = next; for (const key of Object.keys(above)) delete above[key]; }
    const box = document.getElementById('overview-flow');
    if (!box) return;
    box.replaceChildren();
    drawnFor = box;
    if (!data || !data.nodes || !data.nodes.length) return;
    const maxDepth = Math.max(...data.nodes.map((n) => n.depth));
    const colW = Math.max(MIN_COL, Math.floor((box.clientWidth - LEFT - 12) / (maxDepth + 1)));
    const width = LEFT + colW * (maxDepth + 1) + 12, nodeW = colW - 18;
    const svg = el('svg', { width, class: 'flow' }, box);
    // labels are measured as drawn, so a long name breaks onto more lines instead of running out of its box
    const probe = el('g', { class: 'node' }, svg);
    const measure = (text, cls) => { const t = el('text', cls ? { class: cls } : {}, probe); t.textContent = text; const w = t.getComputedTextLength(); t.remove(); return w; };
    const wrap = (text, room) => {
      const lines = [];
      let line = '';
      for (const word of text.split(' ')) {
        const longer = line ? `${line} ${word}` : word;
        if (line && measure(longer) > room) { lines.push(line); line = word; } else line = longer;
      }
      return [...lines, line];
    };
    const at = {};
    let y = 0;
    const bands = [];
    for (const lane of data.lanes) {
      const nodes = data.nodes.filter((n) => n.lane === lane);
      const stack = {};
      for (const n of nodes) {
        const room = nodeW - 30 - (n.issue ? measure(String(n.issue[0]), 'issue') + 10 : 0);
        const lines = wrap(n.label, room), h = lines.length > 1 ? 40 + LINE * (lines.length - 2) : 28;
        const top = stack[n.depth] ?? y + PAD;
        at[n.id] = { x: LEFT + n.depth * colW, y: top, h, lines };
        stack[n.depth] = top + h + GAP;
      }
      const bottom = Math.max(...Object.values(stack)) - GAP + PAD;
      // a short column sits in the middle of its lane
      for (const n of nodes) at[n.id].y += (bottom - y - 2 * PAD - (stack[n.depth] - GAP - y - PAD)) / 2;
      bands.push([lane, y, bottom - y]);
      y = bottom;
    }
    probe.remove();
    svg.setAttribute('height', y);
    svg.setAttribute('viewBox', `0 0 ${width} ${y}`);
    bands.forEach(([lane, top, height], k) => {
      if (k) el('line', { class: 'lane-rule', x1: 16, x2: width - 16, y1: top, y2: top }, svg);
      el('text', { class: 'lane-label', x: 20, y: top + height / 2 + 4 }, svg).textContent = lane.toUpperCase();
    });
    const edges = el('g', {}, svg);
    for (const [from, to] of data.edges) {
      const a = at[from], b = at[to];
      if (!a || !b) continue;
      const x0 = a.x + nodeW, y0 = a.y + a.h / 2, x1 = b.x, y1 = b.y + b.h / 2, bend = Math.max(30, (x1 - x0) / 2);
      el('path', { class: 'edge', 'data-from': from, 'data-to': to, d: `M${x0},${y0} C${x0 + bend},${y0} ${x1 - bend},${y1} ${x1},${y1}` }, edges);
    }
    for (const n of data.nodes) {
      const p = at[n.id];
      const g = el('g', { class: `node${n.check ? ' check' : ''}`, 'data-n': n.id }, svg);
      el('title', {}, g).textContent = n.tip;
      el('rect', { class: 'box', x: p.x, y: p.y, width: nodeW, height: p.h, rx: n.check ? Math.min(14, p.h / 2) : 6 }, g);
      el('circle', { class: `mark ${n.state}`, cx: p.x + 13, cy: p.y + (p.h > 30 ? 12.5 : p.h / 2), r: n.check ? 4.2 : 5 }, g);
      const lineY = (k) => (p.h > 30 ? p.y + 16.5 + LINE * k : p.y + 18.5);
      p.lines.forEach((line, k) => { el('text', { x: p.x + 24, y: lineY(k) }, g).textContent = line; });
      if (n.issue) el('text', { class: `issue ${n.issue[1]}`, x: p.x + nodeW - 9, y: lineY(0), 'text-anchor': 'end' }, g).textContent = n.issue[0];
      g.addEventListener('click', () => open(n.href));
    }
    svg.addEventListener('mouseover', (event) => {
      const g = event.target.closest('.node');
      if (!g) return;
      flowFocus(g.dataset.n);
      gridFocus(g.dataset.n);
    });
    svg.addEventListener('mouseleave', () => { flowClear(); gridFocus(null); });
  }

  // a step pointed at, in the drawing or in the grid, lights what it needs in both
  const above = {};
  function ancestors(id) {
    if (!data) return new Set();
    return above[id] || (above[id] = new Set(data.edges.filter(([, to]) => to === id).flatMap(([from]) => [from, ...ancestors(from)])));
  }
  function flowFocus(id) {
    const svg = document.querySelector('#overview-flow svg.flow');
    if (!svg) return;
    const lit = new Set([id, ...ancestors(id)]);
    svg.classList.add('focus');
    svg.querySelectorAll('.node').forEach((x) => x.classList.toggle('hot', lit.has(x.dataset.n)));
    svg.querySelectorAll('.edge').forEach((e) => e.classList.toggle('hot', lit.has(e.dataset.from) && lit.has(e.dataset.to)));
  }
  function flowClear() {
    const svg = document.querySelector('#overview-flow svg.flow');
    if (!svg) return;
    svg.classList.remove('focus');
    svg.querySelectorAll('.hot').forEach((x) => x.classList.remove('hot'));
  }
  function gridFocus(id) {
    const table = document.querySelector('table.standing');
    if (!table) return;
    table.querySelectorAll('.hl, .up').forEach((x) => x.classList.remove('hl', 'up'));
    if (!id) return;
    table.querySelectorAll(`[data-col="${CSS.escape(id)}"]`).forEach((x) => x.classList.add('hl'));
    ancestors(id).forEach((up) => table.querySelectorAll(`[data-col="${CSS.escape(up)}"]`).forEach((x) => x.classList.add('up')));
  }

  // the drawing follows the card's width
  let lastWidth = 0;
  new ResizeObserver(() => {
    const box = document.getElementById('overview-flow');
    if (!box || !data) return;
    if (box !== drawnFor || Math.abs(box.clientWidth - lastWidth) > 4) { lastWidth = box.clientWidth; draw(); }
  }).observe(document.documentElement);

  // pointing at a square shows it beside the grid and in a bubble by it; the grid lights its step and its recording
  let hint = null, tip = null;
  function bubble() {
    if (!tip) { tip = document.createElement('div'); tip.className = 'grid-tip'; document.body.appendChild(tip); }
    return tip;
  }
  function hideTip() { if (tip) tip.classList.remove('shown'); }
  function line(...parts) {
    const div = document.createElement('div');
    div.append(...parts);
    return div;
  }
  function span(text, cls) {
    const node = document.createElement(cls === 'code' ? 'code' : 'span');
    if (cls && cls !== 'code') node.className = cls;
    node.textContent = text;
    return node;
  }
  function showTip(cell, summary) {
    const box = bubble();
    const swatch = document.createElement('i');
    swatch.className = cell.querySelector('.cell')?.className || 'cell';
    const name = document.createElement('b'); name.textContent = cell.dataset.rec;
    box.replaceChildren(line(name, ' ', span(summary, 'muted')), line(cell.dataset.label, span(cell.dataset.col, 'code')),
      line(swatch, cell.dataset.state), line(span(`Click: opens ${cell.dataset.page}`, 'muted')));
    box.classList.add('shown');
    const r = cell.getBoundingClientRect(), w = box.offsetWidth, h = box.offsetHeight;
    const left = r.right + 10 + w > window.innerWidth - 8 ? r.left - w - 10 : r.right + 10;
    box.style.left = `${Math.max(8, left)}px`;
    box.style.top = `${Math.max(8, Math.min(r.top - 6, window.innerHeight - h - 8))}px`;
  }
  window.addEventListener('scroll', hideTip, { passive: true, capture: true });
  function clearGrid(table) {
    table.querySelectorAll('.hl, .hl-rec, .up').forEach((x) => x.classList.remove('hl', 'hl-rec', 'up'));
    flowClear();
    hideTip();
    const inspect = table.closest('.standing-card')?.querySelector('.inspect');
    if (inspect && hint !== null) inspect.innerHTML = hint;
  }
  let active = null;
  document.addEventListener('mouseover', (event) => {
    const table = event.target instanceof Element ? event.target.closest('table.standing') : null;
    if (active && active !== table) { clearGrid(active); active = null; }
    if (!table) return;
    active = table;
    const cell = event.target.closest('[data-col], [data-rec]');
    table.querySelectorAll('.hl, .hl-rec, .up').forEach((x) => x.classList.remove('hl', 'hl-rec', 'up'));
    if (!cell || !cell.dataset.col || !cell.dataset.rec) hideTip();
    if (!cell) { flowClear(); return; }
    if (cell.dataset.col) {
      table.querySelectorAll(`[data-col="${CSS.escape(cell.dataset.col)}"]`).forEach((x) => x.classList.add('hl'));
      flowFocus(cell.dataset.col);
    } else {
      flowClear();
    }
    if (cell.dataset.rec) table.querySelectorAll(`[data-rec="${CSS.escape(cell.dataset.rec)}"]`).forEach((x) => x.classList.add('hl-rec'));
    if (!cell.dataset.col || !cell.dataset.rec) return;
    const summary = table.querySelector(`th.rec[data-rec="${CSS.escape(cell.dataset.rec)}"]`)?.dataset.summary || '';
    showTip(cell, summary);
    const inspect = table.closest('.standing-card')?.querySelector('.inspect');
    if (!inspect) return;
    if (hint === null || !inspect.dataset.pointing) hint = inspect.innerHTML;
    inspect.dataset.pointing = '1';
    const rows = [[cell.querySelector('.check') ? 'Check' : 'Step', cell.dataset.label, cell.dataset.col],
      ['State', cell.dataset.state], ['Click', `opens ${cell.dataset.page}`], ['Recording', summary]];
    inspect.replaceChildren();
    const title = document.createElement('h3'); title.textContent = cell.dataset.rec; inspect.appendChild(title);
    const list = document.createElement('dl');
    for (const [name, value, code] of rows) {
      const dt = document.createElement('dt'); dt.textContent = name;
      const dd = document.createElement('dd'); dd.textContent = value;
      if (code) { const c = document.createElement('code'); c.textContent = code; dd.append(document.createElement('br'), c); }
      list.append(dt, dd);
    }
    inspect.appendChild(list);
  });
  document.addEventListener('mouseout', (event) => {
    const table = event.target instanceof Element ? event.target.closest('table.standing') : null;
    if (table && !(event.relatedTarget instanceof Element && table.contains(event.relatedTarget))) {
      clearGrid(table);
      const inspect = table.closest('.standing-card')?.querySelector('.inspect');
      if (inspect) delete inspect.dataset.pointing;
      active = null;
    }
  });

  // the recordings with everything done fold into one line under the grid
  document.addEventListener('click', (event) => {
    const fold = event.target instanceof Element ? event.target.closest('.standing-card .fold-line') : null;
    if (!fold) return;
    const table = fold.closest('.standing-card').querySelector('table.standing');
    if (!table) return;
    const closed = table.classList.toggle('folded');
    fold.textContent = (closed ? '▸' : '▾') + fold.textContent.slice(1);
  });

  window.macawOverview = { draw };
  if (window.macawOverviewPending !== undefined) draw(window.macawOverviewPending);
})();
