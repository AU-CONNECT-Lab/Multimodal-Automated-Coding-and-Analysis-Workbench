// Tabs that show one panel of cards at a time; drawn again for the same recording, the tab open stays open.
(function () {
  // kept in this tab of the browser, so Refresh, which loads the page again, keeps it too
  const KEY = 'macaw-tab-open';
  let shown = (() => { try { return JSON.parse(sessionStorage.getItem(KEY)) || {}; } catch { return {}; } })(), lastSearch = null;

  function open(bar, tab) {
    bar.querySelectorAll('button[data-tab]').forEach((button) => button.classList.toggle('on', button.dataset.tab === tab));
    bar.parentElement.querySelectorAll(':scope > .tab-panel').forEach((panel) => panel.classList.toggle('open', panel.dataset.tab === tab));
    if (shown.rid === bar.dataset.rid && shown.tab === tab) return;
    shown = { rid: bar.dataset.rid, tab };
    try { sessionStorage.setItem(KEY, JSON.stringify(shown)); } catch { /* kept for this page only */ }
  }

  // runs before the page is painted, so a panel drawn again never shows the wrong tab first
  function settle() {
    document.querySelectorAll('.tab-bar').forEach((bar) => {
      const tabs = [...bar.querySelectorAll('button[data-tab]')];
      if (!tabs.length) return;
      const has = (tab) => tabs.some((button) => button.dataset.tab === tab);
      let pick = null;
      // a link to one check, as the Overview's squares give, opens the tab holding it once
      const check = new URLSearchParams(location.search).get('check');
      if (check && location.search !== lastSearch) {
        const holding = tabs.find((button) => (button.dataset.checks || '').split(' ').includes(check));
        if (holding) pick = holding.dataset.tab;
      }
      lastSearch = location.search;
      if (!pick && shown.rid === bar.dataset.rid && has(shown.tab)) pick = shown.tab;
      if (!pick) pick = (tabs.find((button) => button.classList.contains('on')) || tabs[0]).dataset.tab;
      open(bar, pick);
    });
  }
  new MutationObserver(settle).observe(document.documentElement, { childList: true, subtree: true, attributes: true, attributeFilter: ['class'] });

  document.addEventListener('click', (e) => {
    const button = e.target.closest('.tab-bar button[data-tab]');
    if (!button) return;
    open(button.closest('.tab-bar'), button.dataset.tab);
    if (window.macawStrip && window.macawStrip.rescan) window.macawStrip.rescan();
    // a figure drawn while its panel was hidden takes the panel's width
    window.dispatchEvent(new Event('resize'));
  });
})();
