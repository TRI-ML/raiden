document.addEventListener("DOMContentLoaded", function () {
  var title = document.querySelector(".md-header__title");
  if (title) {
    title.style.cursor = "pointer";
    title.addEventListener("click", function () {
      window.location.href = "https://tri-ml.github.io/raiden/";
    });
  }
});

// Simulation (docs/sim/, copied from raiden-sim) is blue, the rest of the docs red (extra.css): the pages under /sim/
// get data-rd-section="sim" on <html> (their content and contents list), and the Simulation section of the navigation
// gets it on its <li>, on every page.
(function () {
  if (/\/sim(\/|$)/.test(location.pathname)) document.documentElement.dataset.rdSection = "sim";
  document.addEventListener("DOMContentLoaded", function () {
    document.querySelectorAll(".md-nav--primary > .md-nav__list > .md-nav__item--section > .md-nav__link").forEach(function (l) {
      if (/^\s*simulation\s*$/i.test(l.textContent)) l.closest(".md-nav__item").dataset.rdSection = "sim";
    });
  });
})();
