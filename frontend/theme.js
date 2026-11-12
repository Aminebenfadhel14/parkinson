(function () {
  const storageKey = 'medix_theme';
  let saved = 'light';
  try { saved = localStorage.getItem(storageKey) || 'light'; } catch (_) { /* storage may be disabled */ }
  document.documentElement.dataset.theme = saved === 'dark' ? 'dark' : 'light';

  function updateButtons() {
    const dark = document.documentElement.dataset.theme === 'dark';
    document.querySelectorAll('[data-theme-toggle]').forEach(button => {
      button.setAttribute('aria-label', dark ? 'Switch to light mode' : 'Switch to dark mode');
      button.setAttribute('title', dark ? 'Switch to light mode' : 'Switch to dark mode');
      button.setAttribute('aria-pressed', String(dark));
      const icon = button.querySelector('.theme-toggle-icon');
      const label = button.querySelector('.theme-toggle-label');
      if (icon) icon.textContent = dark ? '☀' : '☾';
      if (label) label.textContent = dark ? 'Light mode' : 'Dark mode';
    });
  }

  function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    try { localStorage.setItem(storageKey, theme); } catch (_) { /* storage may be disabled */ }
    updateButtons();
    document.dispatchEvent(new CustomEvent('medix-theme-change', { detail: { theme } }));
  }

  document.addEventListener('DOMContentLoaded', () => {
    document.querySelectorAll('[data-theme-toggle]').forEach(button => button.addEventListener('click', event => {
      event.stopPropagation();
      setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
    }));
    updateButtons();
  });

  window.addEventListener('storage', event => {
    if (event.key === storageKey) setTheme(event.newValue === 'dark' ? 'dark' : 'light');
  });
})();
