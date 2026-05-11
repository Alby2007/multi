"""
dashboard/server.py — Flask API server for the Generative Agents observer dashboard.

Exposes JSON endpoints that the browser polls every 2 seconds.
The _runner reference is injected by main.py after the runner is created.
"""
from __future__ import annotations

import sys
import os

# Ensure project root is on sys.path when server.py is imported
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from flask import Flask, jsonify, request
from simulation.state import sim_state, state_lock

app = Flask(__name__, static_folder="static", static_url_path="")

# Injected by main.py
_runner = None


def set_runner(runner) -> None:
    global _runner
    _runner = runner


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/api/state")
def state():
    with state_lock:
        return jsonify({
            "tick": sim_state.tick,
            "time": sim_state.time_str,
            "agents": dict(sim_state.agents),
            "event_log": list(sim_state.event_log)[:20],
        })


@app.route("/api/conversations")
def conversations():
    with state_lock:
        return jsonify(list(sim_state.recent_conversations))


@app.route("/api/reflections")
def reflections():
    with state_lock:
        return jsonify(list(sim_state.recent_reflections))


@app.route("/api/retrieve")
def retrieve_endpoint():
    agent_name = request.args.get("agent", "").strip()
    query = request.args.get("query", "").strip()

    if not agent_name or not query or _runner is None:
        return jsonify([])

    agent = _runner._get_agent(agent_name)
    if agent is None:
        return jsonify([])

    from memory.retrieval import retrieve
    with state_lock:
        current_tick = sim_state.tick

    results = retrieve(agent, query, current_tick, top_k=10)
    return jsonify([
        {
            "content": m.content,
            "importance": m.importance,
            "timestamp": m.timestamp,
        }
        for m in results
    ])


@app.route("/api/inject", methods=["POST"])
def inject():
    """Mutate a world object state from the dashboard."""
    data = request.get_json(force=True) or {}
    area = data.get("area")
    subarea = data.get("subarea")
    obj = data.get("object")
    state_val = data.get("state")

    if _runner and all([area, subarea, obj, state_val]):
        ok = _runner.set_object_state(area, subarea, obj, state_val)
        return jsonify({"ok": bool(ok)})
    return jsonify({"ok": False}), 400


@app.route("/api/agents")
def agents_list():
    """Return the list of known agent names."""
    if _runner is None:
        return jsonify([])
    return jsonify([a.name for a in _runner.agents])
