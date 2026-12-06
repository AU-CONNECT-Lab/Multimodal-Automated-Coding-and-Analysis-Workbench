// The reviewer's name in the top bar: typed once, and every page that saves a decision greyed out while it is empty
(function () {
  const KEY = 'macaw-reviewer';
  // the box's own id: the input's class sits on a wrapper the box is drawn in
  const ID = 'app-reviewer';
  const setValue = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;

  function mark() {
    const input = document.getElementById(ID);
    if (!input) return;
    const empty = !input.value.trim();
    document.querySelectorAll('.named-page').forEach((page) => page.classList.toggle('name-missing', empty));
    const box = input.closest('.reviewer-box');
    if (box) box.classList.toggle('name-wanted', empty && !!document.querySelector('.page.shown .named-page'));
  }

  function restore() {
    const input = document.getElementById(ID);
    const kept = localStorage.getItem(KEY);
    // the name typed last; set as typing does, so the page hears of it
    if (input && kept !== null && input.value !== kept && document.activeElement !== input) {
      setValue.call(input, kept);
      input.dispatchEvent(new Event('input', { bubbles: true }));
    }
    mark();
  }

  document.addEventListener('input', (e) => {
    if (!(e.target instanceof HTMLInputElement) || e.target.id !== ID) return;
    if (e.isTrusted) localStorage.setItem(KEY, e.target.value);
    mark();
  }, true);

  // at most every 100 ms, as a playing strip changes the page every frame; a change of page changes a class
  let pending = 0;
  new MutationObserver(() => { if (!pending) pending = setTimeout(() => { pending = 0; restore(); }, 100); })
    .observe(document.documentElement, { childList: true, subtree: true, attributes: true, attributeFilter: ['class'] });
  addEventListener('storage', (e) => { if (e.key === KEY) restore(); });
})();
