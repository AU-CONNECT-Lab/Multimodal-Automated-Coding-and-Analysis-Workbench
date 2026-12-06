// Tabs that show one panel of cards at a time; drawn again for the same recording, the tab open stays open.
(function () {
  // kept in this tab of the browser, so Refresh, which loads the page again, keeps it too
  const KEY = 'macaw-tab-open';
  let shown = (() => { try { return JSON.parse(sessionStorage.getItem(KEY)) || {}; } catch { return {}; } })(), lastSearch = null;

  function open(bar, tab) {
    const was = bar.querySelector('button[data-tab].on');
    bar.querySelectorAll('button[data-tab]').forEach((button) => button.classList.toggle('on', button.dataset.tab === tab));
    bar.parentElement.querySelectorAll(':scope > .tab-panel').forEach((panel) => panel.classList.toggle('open', panel.dataset.tab === tab));
    // the strip marks only what the open panel holds, and does not see a class change by itself
    if (was && was.dataset.tab !== tab && window.macawStrip && window.macawStrip.rescan) window.macawStrip.rescan();
    if (shown.rid === bar.dataset.rid && shown.tab === tab) return;
    shown = { rid: bar.dataset.rid, tab };
    try { sessionStorage.setItem(KEY, JSON.stringify(shown)); } catch { /* kept for this page only */ }
  }

  const checksOf = (button) => { try { return JSON.parse(button.dataset.checks || '[]'); } catch { return []; } };

  // a link to one check, as the Overview's squares give, opens the tab holding it once, on the bar of the recording it names
  function linked(bar, tabs) {
    const asked = new URLSearchParams(location.search);
    const check = asked.get('check');
    if (!check || location.search === lastSearch) return null;
    const rid = asked.get('recording');
    // the bar of a recording shown earlier is still in the document until the one linked to is drawn
    if (rid && rid !== bar.dataset.rid) return null;
    asked.delete('check');
    const rest = asked.toString();
    // taken off the address, so Refresh keeps the tab chosen since
    try { history.replaceState(history.state, '', location.pathname + (rest ? `?${rest}` : '') + location.hash); } catch { /* used once all the same */ }
    lastSearch = location.search;
    const holding = tabs.find((button) => checksOf(button).includes(check));
    return holding ? holding.dataset.tab : null;
  }

  // runs before the page is painted, so a panel drawn again never shows the wrong tab first
  function settle() {
    document.querySelectorAll('.tab-bar').forEach((bar) => {
      const tabs = [...bar.querySelectorAll('button[data-tab]')];
      if (!tabs.length) return;
      const has = (tab) => tabs.some((button) => button.dataset.tab === tab);
      let pick = linked(bar, tabs);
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
    // a figure drawn while its panel was hidden takes the panel's width
    window.dispatchEvent(new Event('resize'));
  });
})();
