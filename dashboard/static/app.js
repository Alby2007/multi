/* app.js — Generative Agents Observer Dashboard */

let lastTick = -1;

// ── Populate agent selector once ──────────────────────────────────────────
async function loadAgents() {
  try {
    const names = await fetch("/api/agents").then(r => r.json());
    const sel = document.getElementById("retrieval-agent");
    sel.innerHTML = '<option value="">Agent…</option>' +
      names.map(n => `<option value="${n}">${n}</option>`).join("");
  } catch (_) {}
}

// ── Main poll ─────────────────────────────────────────────────────────────
async function fetchState() {
  try {
    const [state, convos, reflections] = await Promise.all([
      fetch("/api/state").then(r => r.json()),
      fetch("/api/conversations").then(r => r.json()),
      fetch("/api/reflections").then(r => r.json()),
    ]);

    // Header
    document.getElementById("sim-time").textContent = state.time || "--:--";
    document.getElementById("tick-label").textContent = `tick ${state.tick}`;
    document.getElementById("sim-status").textContent =
      state.tick > 0 ? "● running" : "waiting for sim…";

    // Agents
    const agentHtml = Object.entries(state.agents || {}).map(([name, d]) => {
      const changed = (d._prev_location !== d.location);
      return `<div class="agent-card${changed ? " highlight" : ""}">
        <div class="agent-name">${esc(name)}</div>
        <div class="agent-location">📍 ${esc(d.location)}</div>
        <div class="agent-action">${esc(d.action)}</div>
        <div class="agent-mem">${d.memory_count} memories</div>
      </div>`;
    }).join("");
    document.getElementById("agents-list").innerHTML = agentHtml || "<p style='color:#333;font-size:11px'>No agents yet.</p>";

    // Event log
    const evHtml = (state.event_log || []).map(e => {
      let cls = "event";
      if (e.includes("conversation")) cls += " ev-convo";
      else if (e.includes("reflected"))  cls += " ev-reflect";
      return `<div class="${cls}">${esc(e)}</div>`;
    }).join("");
    document.getElementById("event-log").innerHTML = evHtml || "";

    // Conversations
    const convoHtml = (convos || []).map(c => `
      <div class="convo">
        <div class="convo-header">${esc(c.time)} — ${esc((c.agents || []).join(" & "))}</div>
        ${(c.dialogue || []).slice(0, 5).map(t =>
          `<div class="convo-turn"><span class="speaker">${esc(t.speaker)}:</span> ${esc(t.text)}</div>`
        ).join("")}
      </div>`).join("");
    document.getElementById("convos-list").innerHTML =
      convoHtml || "<p style='color:#333;font-size:11px'>No conversations yet.</p>";

    // Reflections
    const reflHtml = (reflections || []).map(r => `
      <div class="reflection">
        <div class="reflection-agent">${esc(r.agent)} — ${esc(r.time)}</div>
        <div class="reflection-text">${esc(r.insight)}</div>
      </div>`).join("");
    document.getElementById("reflections-list").innerHTML =
      reflHtml || "<p style='color:#333;font-size:11px'>No reflections yet.</p>";

    lastTick = state.tick;
  } catch (err) {
    document.getElementById("sim-status").textContent = "⚠ server unreachable";
  }
}

// ── Retrieval inspector ───────────────────────────────────────────────────
async function runRetrieval() {
  const agent = document.getElementById("retrieval-agent").value;
  const query = document.getElementById("retrieval-query").value.trim();
  const container = document.getElementById("retrieval-results");

  if (!agent || !query) {
    container.innerHTML = "<span style='color:#333;font-size:11px'>Select an agent and enter a query.</span>";
    return;
  }

  container.innerHTML = "<span style='color:#333;font-size:11px'>Retrieving…</span>";
  try {
    const params = new URLSearchParams({ agent, query });
    const results = await fetch(`/api/retrieve?${params}`).then(r => r.json());

    if (!results.length) {
      container.innerHTML = "<span style='color:#333;font-size:11px'>No results.</span>";
      return;
    }

    container.innerHTML = results.map((m, i) => `
      <div class="mem-result${i < 3 ? " hi" : ""}">
        <div class="mem-meta">#${i+1} · i=${m.importance} · ${esc(m.timestamp)}</div>
        <div class="mem-content">${esc(m.content)}</div>
      </div>`).join("");
  } catch (_) {
    container.innerHTML = "<span style='color:#555;font-size:11px'>Error fetching results.</span>";
  }
}

// ── Utility ───────────────────────────────────────────────────────────────
function esc(str) {
  if (str == null) return "";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ── Bootstrap ─────────────────────────────────────────────────────────────
loadAgents();
fetchState();
setInterval(fetchState, 2000);

// Allow Enter key to trigger retrieval
document.addEventListener("keydown", e => {
  if (e.key === "Enter" && document.activeElement.id === "retrieval-query") {
    runRetrieval();
  }
});
