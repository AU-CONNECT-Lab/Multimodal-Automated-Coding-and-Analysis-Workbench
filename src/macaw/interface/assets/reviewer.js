// The reviewer's name: typed once, the same on every page that asks for it, and a page without it greyed out
(function () {
  const KEY = 'macaw-reviewer';
  const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;

  function mark(input) {
    const page = input.closest('.named-page');
    if (page) page.classList.toggle('name-missing', !input.value.trim());
  }

  function scan() {
    const kept = localStorage.getItem(KEY);
    document.querySelectorAll('input.reviewer-name').forEach((input) => {
      // the name typed last on any page; set as typing does, so the page hears of it and keeps it
      if (kept !== null && input.value !== kept && document.activeElement !== input) {
        setValue.call(input, kept);
        input.dispatchEvent(new Event('input', { bubbles: true }));
      }
      mark(input);
    });
  }

  document.addEventListener('input', (e) => {
    if (!(e.target instanceof HTMLInputElement) || !e.target.classList.contains('reviewer-name')) return;
    mark(e.target);
    // typed by a person: the other pages take it at once
    if (e.isTrusted) { localStorage.setItem(KEY, e.target.value); scan(); }
  }, true);

  // at most every 100 ms, as a playing strip changes the page every frame
  let pending = 0;
  new MutationObserver(() => { if (!pending) pending = setTimeout(() => { pending = 0; scan(); }, 100); })
    .observe(document.documentElement, { childList: true, subtree: true });
  addEventListener('storage', (e) => { if (e.key === KEY) scan(); });
})();
