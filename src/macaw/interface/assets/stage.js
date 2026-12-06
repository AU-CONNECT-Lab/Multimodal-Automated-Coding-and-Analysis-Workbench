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
    if (meta.fixed || !video) return true;
    return meta.camera === wrap.dataset.camera && Math.abs(meta.own - video.currentTime) <= NEAR;
  }

  // a figure drawn while hidden, or on a player since grown, takes the player's size; Plotly keeps an axis widened to
  // the picture's shape at the size it was drawn at, so both are set back to the picture's edges
  const fit = (layer) => {
    const graph = layer.querySelector('.js-plotly-plot'), meta = graph && graph.layout && graph.layout.meta;
    if (!meta || !window.Plotly) return;
    const edges = { 'xaxis.range': [-0.5, meta.width - 0.5], 'yaxis.range': [meta.height - 0.5, -0.5] };
    requestAnimationFrame(() => window.Plotly.Plots.resize(graph).then(() => window.Plotly.relayout(graph, edges)).catch(() => {}));
  };
  const watched = new WeakSet();
  const sized = new ResizeObserver((entries) => entries.forEach((entry) => entry.target.querySelectorAll('.stage-layer.on').forEach(fit)));

  function settle() {
    document.querySelectorAll('#review-body .player-wrap').forEach((wrap) => {
      const video = wrap.querySelector('video.player'), stage = wrap.querySelector(':scope > .stage');
      if (stage && !watched.has(stage)) { watched.add(stage); sized.observe(stage); }
      const away = !!wrap.closest('.player-slot.away');
      const tab = tabOf(wrap), tool = away ? '' : toolOf(wrap, tab);
      const paused = !video || video.paused;
      const layer = tool ? wrap.querySelector(`.stage-layer[data-tool="${tool}"]`) : null;
      const grown = wrap.classList.contains('tooled') !== !!layer;
      wrap.classList.toggle('tooled', !!layer);
      wrap.classList.toggle('paused', paused);
      wrap.querySelectorAll('.stage-layer').forEach((each) => {
        const on = each === layer && paused && fits(each, wrap, video);
        if (on && (grown || !each.classList.contains('on'))) fit(each);
        each.classList.toggle('on', on);
      });
      wrap.querySelectorAll(':scope > .stage-tool').forEach((row) => row.classList.toggle('on', row.dataset.tool === tool));
      const chooser = wrap.querySelector(':scope > .stage-chooser');
      if (chooser) chooser.classList.toggle('on', !away && tab === 'frames' && chooser.querySelectorAll('input').length > 1);
    });
  }

  window.macawStage = {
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
