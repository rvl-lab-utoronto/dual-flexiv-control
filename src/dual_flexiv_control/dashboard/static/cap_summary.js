// The live panels replace their contents on each update. Keep the selected
// summary and its public actions in a separate snapshot until dismissed.
document.addEventListener("click", (event) => {
  const button = event.target.closest(".cap-reason-open");
  if (!button) return;

  const summary = button.closest(".cap-reason");
  const turn = summary.closest(".cap-turn");
  const dialog = document.createElement("dialog");
  dialog.className = "cap-summary-dialog";
  dialog.setAttribute("aria-label", "Reasoning summary");
  dialog.innerHTML = `
    <header><h2>Reasoning summary</h2>
      <form method="dialog"><button type="submit" autofocus>Close</button></form>
    </header>
    <div class="cap-summary-body" tabindex="0"></div>`;
  const body = dialog.querySelector(".cap-summary-body");
  const text = summary.querySelector(".cap-reason-text");
  body.append(text.cloneNode(true));
  if (text.textContent.trim().split(/\s+/).length <= 10) {
    const hint = document.createElement("p");
    hint.className = "cap-muted";
    hint.textContent = "This is the entire summary returned for this step.";
    body.append(hint);
  }

  function section(label, content) {
    const heading = document.createElement("h3");
    heading.textContent = label;
    body.append(heading, content);
  }

  if (turn) {
    const note = summary.nextElementSibling;
    if (note && note.matches(".cap-decision-note")) {
      const copy = note.cloneNode(true);
      copy.querySelector("strong").remove();
      section("Decision note", copy);
    }
  }

  // A public update can follow several tool calls. Keep it distinct from
  // the selected summary and never include operator messages.
  if (turn) {
    for (let row = turn; row; row = row.nextElementSibling) {
      if (!row.matches(".cap-turn") || row.matches(".cap-operator")) break;
      const reply = Array.from(row.querySelectorAll(":scope > .cap-prose")).find(
        (node) => summary.compareDocumentPosition(node) & Node.DOCUMENT_POSITION_FOLLOWING
      );
      if (reply) {
        const message = reply.cloneNode(true);
        message.querySelector("strong").remove();
        section("Next agent message", message);
        break;
      }
    }
  } else {
    for (let row = summary.closest("article").nextElementSibling; row; row = row.nextElementSibling) {
      if (!row.matches("article")) continue;
      const update = row.querySelector(":scope > p");
      if (update) {
        const message = document.createElement("div");
        message.className = "cap-prose";
        message.textContent = update.textContent;
        section("Next reviewer update", message);
        break;
      }
    }
  }

  // Copy only rendered tool disclosures. Never read raw response metadata.
  const actions = document.createElement("div");
  if (turn) {
    actions.className = "cap-transcript-body";
    const previous = turn.previousElementSibling;
    if (previous && previous.matches(".cap-turn:not(.cap-operator)")) {
      const tool = previous.querySelector(":scope > details.cap-action");
      if (tool) {
        const context = document.createElement("div");
        context.className = "cap-transcript-body";
        context.append(tool.cloneNode(true));
        section("Previous tool call", context);
      }
    }
    for (let row = summary.nextElementSibling; row; row = row.nextElementSibling) {
      if (row.matches(".cap-reason")) break;
      if (row.matches("details.cap-action")) actions.append(row.cloneNode(true));
    }
  } else {
    actions.className = "cap-review-timeline";
    const tools = summary.closest("article").nextElementSibling;
    if (tools && tools.matches("details")) actions.append(tools.cloneNode(true));
  }
  if (actions.childElementCount) section("Related tool activity", actions);

  button.closest(".cap").append(dialog);
  dialog.addEventListener("close", () => dialog.remove(), { once: true });
  dialog.showModal();
});
