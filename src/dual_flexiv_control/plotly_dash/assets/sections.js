(() => {
  "use strict";

  const SECTION_SELECTOR = ".plot-section";
  const PLOT_SELECTOR = ".js-plotly-plot";

  function resizeSection(section) {
    if (!section.open || !window.Plotly) return;
    // The first frame exposes the <details> contents; the second lets its grid
    // settle before Plotly measures each responsive graph.
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => {
        section.querySelectorAll(PLOT_SELECTOR).forEach((plot) => {
          window.Plotly.Plots.resize(plot);
        });
      });
    });
  }

  function bindSection(section) {
    if (section.dataset.dfcSectionBound === "1") return;
    section.dataset.dfcSectionBound = "1";
    section.addEventListener("toggle", () => resizeSection(section));
  }

  function bindAllSections() {
    document.querySelectorAll(SECTION_SELECTOR).forEach(bindSection);
  }

  const observer = new MutationObserver(bindAllSections);
  function start() {
    bindAllSections();
    observer.observe(document.body, {childList: true, subtree: true});
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start, {once: true});
  } else {
    start();
  }
})();
