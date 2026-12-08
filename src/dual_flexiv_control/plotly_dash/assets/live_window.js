(() => {
  "use strict";

  // Every mounted plot shows the same newest window (seconds since the run's
  // first sample).  Dash's extendData cannot move an axis, so the server
  // publishes the window each tick and this script pins every plot to it and
  // refreshes the newest-value readout below each plot.
  const PLOT_SELECTOR = ".js-plotly-plot";
  let liveWindow = null;
  let applyPending = false;

  function lastValueIndex(xValues, time) {
    if (!xValues || xValues.length === 0) return -1;
    if (Number(xValues[0]) > time) return -1;
    let low = 0;
    let high = xValues.length;
    while (low < high) {
      const middle = (low + high) >>> 1;
      if (Number(xValues[middle]) <= time) low = middle + 1;
      else high = middle;
    }
    return low - 1;
  }

  function formatValue(value) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return "—";
    if (numeric === 0) return "0";
    const magnitude = Math.abs(numeric);
    if (magnitude >= 100000 || magnitude < 0.001) {
      return numeric.toExponential(3);
    }
    return numeric.toPrecision(4);
  }

  function updateCurrentValue(plot) {
    const card = plot.closest(".plot-card");
    const readout = card && card.querySelector(".plot-current-value");
    if (!readout || !liveWindow) return;
    const values = [];
    for (const trace of Array.from(plot.data || [])) {
      const index = lastValueIndex(trace.x, liveWindow.max);
      if (index < 0 || !trace.y || index >= trace.y.length) continue;
      values.push(`${trace.name || "value"} ${formatValue(trace.y[index])}`);
    }
    const text = values.length
      ? `t ${Number(liveWindow.max).toFixed(3)}s  ·  ${values.join("  ·  ")}`
      : "waiting for samples";
    if (readout.textContent !== text) readout.textContent = text;
    readout.title = text;
  }

  function applyToPlot(plot) {
    if (!plot || !window.Plotly || !plot.layout || !liveWindow) return;
    updateCurrentValue(plot);
    const range = (plot.layout.xaxis || {}).range || [];
    if (
      Number(range[0]) === liveWindow.min
      && Number(range[1]) === liveWindow.max
    ) return;
    window.Plotly.relayout(plot, {
      "xaxis.range": [liveWindow.min, liveWindow.max],
    });
  }

  function applyToAllPlots() {
    document.querySelectorAll(PLOT_SELECTOR).forEach(applyToPlot);
  }

  function scheduleApply() {
    if (applyPending) return;
    applyPending = true;
    window.requestAnimationFrame(() => {
      applyPending = false;
      applyToAllPlots();
    });
  }

  window.dfcSetLiveWindow = (next) => {
    const min = Number(next && next.min);
    const max = Number(next && next.max);
    if (!Number.isFinite(min) || !Number.isFinite(max)) return;
    liveWindow = {min, max};
    scheduleApply();
  };

  // Newly mounted tab contents pick up the current window too.
  const observer = new MutationObserver(scheduleApply);
  function start() {
    applyToAllPlots();
    observer.observe(document.body, {childList: true, subtree: true});
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start, {once: true});
  } else {
    start();
  }
})();
