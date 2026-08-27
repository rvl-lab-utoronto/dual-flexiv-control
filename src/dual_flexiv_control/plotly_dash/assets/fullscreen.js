(() => {
  "use strict";

  const CARD_SELECTOR = ".plot-card";
  const PLOT_SELECTOR = ".js-plotly-plot";
  const FULLSCREEN_CLASS = "plot-card-fullscreen";
  const BODY_CLASS = "plot-fullscreen-active";
  const DEFAULT_PLOT_HEIGHT = 189;
  let activeCard = null;
  let bindPending = false;

  function plotIn(card) {
    return card ? card.querySelector(PLOT_SELECTOR) : null;
  }

  function resizePlot(card, expanded) {
    const plot = plotIn(card);
    if (!plot || !window.Plotly) return;

    window.requestAnimationFrame(() => {
      const readout = card.querySelector(".plot-current-value");
      const readoutHeight = readout ? readout.offsetHeight : 0;
      const height = expanded
        ? Math.max(320, card.clientHeight - readoutHeight)
        : (card._dfcOriginalPlotHeight || DEFAULT_PLOT_HEIGHT);
      Promise.resolve(window.Plotly.relayout(plot, {height})).finally(() => {
        window.Plotly.Plots.resize(plot);
      });
    });
  }

  function closePlot(card = activeCard, exitBrowserFullscreen = true) {
    if (!card) return;
    card.classList.remove(FULLSCREEN_CLASS);
    card.setAttribute("aria-expanded", "false");
    document.body.classList.remove(BODY_CLASS);
    if (activeCard === card) activeCard = null;
    resizePlot(card, false);
    if (
      exitBrowserFullscreen
      && document.fullscreenElement === card
      && document.exitFullscreen
    ) {
      document.exitFullscreen().catch(() => {});
    }
  }

  function openPlot(card) {
    const plot = plotIn(card);
    if (!plot) return;
    if (activeCard && activeCard !== card) closePlot(activeCard);

    const layoutHeight = Number(plot.layout && plot.layout.height);
    card._dfcOriginalPlotHeight = Number.isFinite(layoutHeight)
      ? layoutHeight
      : DEFAULT_PLOT_HEIGHT;
    activeCard = card;
    card.classList.add(FULLSCREEN_CLASS);
    card.setAttribute("aria-expanded", "true");
    document.body.classList.add(BODY_CLASS);
    // Streamlit grants its Plotly iframe fullscreen permission. Use true browser
    // fullscreen when available; the fixed-position CSS remains the fallback.
    if (!document.fullscreenElement && card.requestFullscreen) {
      card.requestFullscreen().catch(() => {});
    }
    resizePlot(card, true);
  }

  function togglePlot(card) {
    if (!card) return;
    if (card === activeCard) closePlot(card);
    else openPlot(card);
  }

  function bindPlot(plot) {
    if (!plot || plot.dataset.dfcFullscreenBound === "1") return;
    if (typeof plot.on !== "function") return;
    plot.dataset.dfcFullscreenBound = "1";
    plot.on("plotly_doubleclick", () => {
      togglePlot(plot.closest(CARD_SELECTOR));
      // Suppress Plotly's normal double-click axis reset.
      return false;
    });
  }

  function bindAllPlots() {
    document.querySelectorAll(PLOT_SELECTOR).forEach(bindPlot);
  }

  function scheduleBind() {
    if (bindPending) return;
    bindPending = true;
    window.requestAnimationFrame(() => {
      bindPending = false;
      bindAllPlots();
    });
  }

  // Dash mounts Plotly graphs asynchronously and may replace them after a tab
  // or figure update, so bind both existing and newly inserted graph elements.
  const observer = new MutationObserver(scheduleBind);

  function start() {
    bindAllPlots();
    observer.observe(document.body, {childList: true, subtree: true});
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start, {once: true});
  } else {
    start();
  }

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && activeCard) closePlot(activeCard);
  });

  document.addEventListener("fullscreenchange", () => {
    // Browser/UI Escape exits fullscreen before the page sees a key event.
    if (activeCard && document.fullscreenElement !== activeCard) {
      closePlot(activeCard, false);
    }
  });

  window.addEventListener("resize", () => {
    if (activeCard) resizePlot(activeCard, true);
  });
})();
