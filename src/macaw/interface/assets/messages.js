// A warning or a failure pinned in a corner of the window: put away by its button, kept off the corner player, and
// stacked with another pinned on the same page and with the banner asking for a name.
(function () {
  const PINNED = '.page-message:has(.warn-note, .bad-note, .pill.bad)';
  const EDGE = 16, GAP = 8;

  document.addEventListener('click', (e) => {
    const button = e.target.closest('.message-close');
    // emptied, it stops being pinned; the next message the page gives shows again
    if (button && window.dash_clientside) window.dash_clientside.set_props(button.dataset.for, { children: null });
  });

  const place = (item, spot) => Object.assign(item.style, spot);
  const LEFT_ALONE = { bottom: '', left: '', right: '', transform: '' };

  function arrange() {
    const page = document.querySelector('.page.shown');
    const banner = page && page.querySelector('.name-banner');
    const items = page ? [...(banner && getComputedStyle(banner).display !== 'none' ? [banner] : []), ...page.querySelectorAll(PINNED)] : [];
    document.querySelectorAll('.page-message, .name-banner').forEach((item) => { if (!items.includes(item) && item.style.bottom) place(item, LEFT_ALONE); });
    if (!items.length) return;
    // the corner player in the right half of the window sends them to the left, and the other way round
    const corner = page.querySelector('.player-slot.away > :first-child');
    let side = null;
    if (corner) { const r = corner.getBoundingClientRect(); side = r.left + r.width / 2 > window.innerWidth / 2 ? 'left' : 'right'; }
    let bottom = EDGE;
    for (const item of items) {
      const spot = { bottom: `${bottom}px` };
      if (side === 'left') Object.assign(spot, { left: `${EDGE}px`, right: 'auto', transform: 'none' });
      else if (side === 'right') Object.assign(spot, { left: 'auto', right: `${EDGE}px`, transform: 'none' });
      else Object.assign(spot, { left: '', right: '', transform: '' });
      place(item, spot);
      bottom += item.offsetHeight + GAP;
    }
  }

  let pending = 0;
  // the page changes all the time while it plays, so a wait put off by each change would never end
  const soon = () => { if (!pending) pending = setTimeout(() => { pending = 0; arrange(); }, 100); };
  new MutationObserver(soon).observe(document.documentElement, { childList: true, subtree: true, attributes: true, attributeFilter: ['class'] });
  window.addEventListener('resize', soon);
  // the corner player let go after being moved by its head
  document.addEventListener('pointerup', soon);
})();
