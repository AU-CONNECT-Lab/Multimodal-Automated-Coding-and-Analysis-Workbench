// The Review player as the place to click on: paused, the open tab's tool lays its frame over the picture and its
// controls stand under the time strip; a tab without a tool, or the player in its corner window, only plays.
(function () {
  // the frame's moment and the player's agree to this, both rounded to hundredths of a second
  const NEAR = 0.006;

  const tabOf = (wrap) => {
    const body = wrap.closest('#review-body');
    const panel = body && body.querySelector(':scope > .tab-panel.open');
    return panel ? panel.dataset.tab : '';
  };

  function toolOf(wrap, tab) {
    const has = (tool) => !!wrap.querySelector(`:scope > .stage-tool[data-tool="${tool}"]`);
    if (tab === 'who') return has('names') ? 'names' : '';
    if (tab !== 'frames') return '';
    const chooser = wrap.querySelector(':scope > .stage-chooser');
    const picked = chooser && (chooser.querySelector('input:checked') || chooser.querySelector('input'));
    return picked && has(picked.value) ? picked.value : '';
  }

  // the frame drawn last is of the camera and moment the player stands on, or a calibration clip's
  function fits(layer, wrap, video) {
    const graph = layer.querySelector('.js-plotly-plot'), meta = graph && graph.layout && graph.layout.meta;
    if (!meta) return false;
    if (meta.fixed) return true;
    // with no copy to play, the moment chosen on the strip
    const at = video ? video.currentTime : window.macawStrip && window.macawStrip.now(wrap);
    if (at == null) return true;
    return meta.camera === wrap.dataset.camera && Math.abs(meta.own - at) <= NEAR;
  }

  // the tool named when the player's moment was last told to the page: only that tool drew a frame for it
  const told = new WeakMap();
  const wrapOf = (inner) => inner.closest('#review-body .player-wrap');
  const shownTool = (wrap) => (wrap.closest('.player-slot.away') ? '' : toolOf(wrap, tabOf(wrap)));

  // a figure drawn while hidden, or on a player since grown, takes the player's size once shown; Plotly keeps an axis
  // widened to the picture's shape at the size it was drawn at, so both are set back to the picture's edges
  const fitting = new WeakSet();
  const fit = (layer) => {
    const graph = layer.querySelector('.js-plotly-plot'), meta = graph && graph.layout && graph.layout.meta;
    if (!meta || !window.Plotly || fitting.has(graph)) return;
    fitting.add(graph);
    const edges = { 'xaxis.range': [-0.5, meta.width - 0.5], 'yaxis.range': [meta.height - 0.5, -0.5] };
    window.Plotly.Plots.resize(graph).then(() => window.Plotly.relayout(graph, edges)).catch(() => {}).finally(() => fitting.delete(graph));
  };
  // a figure begun while hidden may finish drawing after its layer was shown and fitted, at Plotly's own size
  const misfit = (layer) => {
    const full = (layer.querySelector('.js-plotly-plot') || {})._fullLayout;
    return !!full && layer.clientWidth > 0 && (Math.abs(full.width - layer.clientWidth) > 2 || Math.abs(full.height - layer.clientHeight) > 2);
  };
  const watched = new WeakSet();
  const sized = new ResizeObserver((entries) => entries.forEach((entry) => entry.target.querySelectorAll('.stage-layer.on').forEach(fit)));

  function settle() {
    document.querySelectorAll('#review-body .player-wrap').forEach((wrap) => {
      const video = wrap.querySelector('video.player'), stage = wrap.querySelector(':scope > .stage');
      if (stage && !watched.has(stage)) { watched.add(stage); sized.observe(stage); }
      const away = !!wrap.closest('.player-slot.away');
      const tab = tabOf(wrap), tool = shownTool(wrap);
      const paused = !video || video.paused;
      const layer = tool ? wrap.querySelector(`.stage-layer[data-tool="${tool}"]`) : null;
      // a tool opened on a moment told for another draws its frame now
      if (layer && paused && told.get(wrap) !== tool && !fits(layer, wrap, video) && window.macawStrip) {
        told.set(wrap, tool);
        window.macawStrip.tell(wrap);
      }
      const grown = wrap.classList.contains('tooled') !== !!layer;
      wrap.classList.toggle('tooled', !!layer);
      wrap.classList.toggle('paused', paused);
      wrap.querySelectorAll('.stage-layer').forEach((each) => {
        const on = each === layer && paused && fits(each, wrap, video);
        const again = on && (grown || !each.classList.contains('on') || misfit(each));
        each.classList.toggle('on', on);
        if (again) fit(each);
      });
      wrap.querySelectorAll(':scope > .stage-tool').forEach((row) => row.classList.toggle('on', row.dataset.tool === tool));
      const chooser = wrap.querySelector(':scope > .stage-chooser');
      if (chooser) chooser.classList.toggle('on', !away && tab === 'frames' && chooser.querySelectorAll('input').length > 1);
    });
  }

  window.macawStage = {
    // the tool shown over the player a strip stands under, as its moment is told; none off the Review player
    tool: (inner) => {
      const wrap = wrapOf(inner);
      if (!wrap) return undefined;
      const tool = shownTool(wrap);
      told.set(wrap, tool);
      return tool;
    },
    // a time clicked in a tool's card: that tool on the player, and the player in view
    show: (tool) => {
      const wrap = document.querySelector('#review-body .player-wrap');
      if (!wrap) return;
      const input = wrap.querySelector(`:scope > .stage-chooser input[value="${tool}"]`);
      if (input && !input.checked) input.click();
      const slot = wrap.closest('.player-slot');
      if (slot && slot.classList.contains('away')) slot.scrollIntoView({ behavior: 'smooth', block: 'start' });
    },
  };

  let pending = 0;
  const soon = () => { if (!pending) pending = setTimeout(() => { pending = 0; settle(); }, 80); };
  ['play', 'pause', 'seeking', 'seeked', 'loadedmetadata'].forEach((name) => document.addEventListener(name, settle, true));
  document.addEventListener('change', soon, true);
  new MutationObserver(soon).observe(document.documentElement, { childList: true, subtree: true, attributes: true, attributeFilter: ['class'] });
})();
