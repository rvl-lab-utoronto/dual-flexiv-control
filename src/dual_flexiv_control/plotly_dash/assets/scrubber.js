(() => {
  "use strict";

  const PLOT_SELECTOR = ".js-plotly-plot";
  const PLAYHEAD_NAME = "scrub-playhead";
  const PLAYHEAD_COLOR = "#f4d35e";
  let scrubTime = 0.0;
  let playheadVisible = false;
  let applyPending = false;

  function playhead(time) {
    return {
      name: PLAYHEAD_NAME,
      type: "line",
      xref: "x",
      yref: "paper",
      x0: time,
      x1: time,
      y0: 0,
      y1: 1,
      line: {color: PLAYHEAD_COLOR, width: 1.5},
      layer: "above",
      visible: playheadVisible,
    };
  }

  function sampleIndexAtOrBefore(xValues, time) {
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
    if (!readout) return;
    const values = [];
    for (const trace of Array.from(plot.data || [])) {
      const index = sampleIndexAtOrBefore(trace.x, scrubTime);
      if (index < 0 || !trace.y || index >= trace.y.length) continue;
      values.push(`${trace.name || "value"} ${formatValue(trace.y[index])}`);
    }
    const text = values.length
      ? `t ${scrubTime.toFixed(3)}s  ·  ${values.join("  ·  ")}`
      : "waiting for samples";
    if (readout.textContent !== text) readout.textContent = text;
    readout.title = text;
  }

  function applyToPlot(plot) {
    if (!plot || !window.Plotly || !plot.layout) return;
    updateCurrentValue(plot);
    const shapes = Array.from(plot.layout.shapes || []);
    const index = shapes.findIndex((shape) => shape.name === PLAYHEAD_NAME);
    const current = index >= 0 ? shapes[index] : null;
    if (!playheadVisible && current && current.visible === false) return;
    if (
      current
      && Number(current.x0) === scrubTime
      && Number(current.x1) === scrubTime
      && Boolean(current.visible) === playheadVisible
    ) return;

    if (index < 0) {
      shapes.push(playhead(scrubTime));
      window.Plotly.relayout(plot, {shapes});
      return;
    }
    window.Plotly.relayout(plot, {
      [`shapes[${index}].x0`]: scrubTime,
      [`shapes[${index}].x1`]: scrubTime,
      [`shapes[${index}].visible`]: playheadVisible,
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

  // The Dash clientside callback owns the selected time. Newly mounted tab
  // contents receive that same time through the observer below.
  window.dfcSetScrubTime = (time, visible = true) => {
    const numeric = Number(time);
    if (!Number.isFinite(numeric)) return;
    const nextVisible = Boolean(visible);
    if (numeric === scrubTime && nextVisible === playheadVisible) return;
    scrubTime = numeric;
    playheadVisible = nextVisible;
    scheduleApply();
  };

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
