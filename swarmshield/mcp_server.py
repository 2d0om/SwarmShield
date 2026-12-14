"""MCP server: lets an LLM client (a desktop assistant, an IDE, another agent) work the incident queue.

    python -m swarmshield mcp
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import pipeline

RUN_DIR = pipeline.OUTPUT / "run"
PRIORITY_ORDER = ["low", "medium", "high", "critical"]


def _server(name: str):
    try:
        from mcp.server.mcpserver import MCPServer  # mcp >= 2
        return MCPServer(name)
    except ImportError:
        from mcp.server.fastmcp import FastMCP  # mcp 1.x
        return FastMCP(name)


def _incidents() -> list[dict]:
    path = RUN_DIR / "incidents.json"
    if not path.exists():
        pipeline.run(pipeline.Config())
    return json.loads(path.read_text())


def _approvals(path: Path = RUN_DIR / "approvals.json") -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def list_incidents(min_priority: str = "medium", limit: int = 20) -> list[dict]:
    """Open incidents at or above a priority (low, medium, high, critical), highest risk first."""
    floor = PRIORITY_ORDER.index(min_priority) if min_priority in PRIORITY_ORDER else 0
    keep = [i for i in _incidents() if PRIORITY_ORDER.index(i["priority"]) >= floor]
    return [{k: i[k] for k in ("id", "priority", "risk", "campaign_type", "p_malicious", "principal", "start", "n_events")}
            for i in keep[:limit]]


def get_incident(incident_id: str) -> dict:
    """Full incident: kill chain, campaign posterior, forecast, response actions and analyst summary."""
    inc = next((i for i in _incidents() if i["id"] == incident_id), None)
    if inc is None:
        return {"error": f"unknown incident {incident_id}"}
    decided = _approvals().get(incident_id, {})
    for a in inc["actions"]:
        a["status"] = decided.get(a["id"], a["status"])
    return {k: v for k, v in inc.items() if k not in ("event_ids", "truth")}


def query_events(principal: str = "", api: str = "", alerts_only: bool = True, limit: int = 50) -> list[dict]:
    """Search the audit log of the latest run by identity and/or API call."""
    ev = pd.read_parquet(RUN_DIR / "events.parquet")
    if principal:
        ev = ev[ev["principal"] == principal]
    if api:
        ev = ev[ev["api"] == api]
    if alerts_only:
        ev = ev[ev["alert"]]
    cols = ["ts", "principal", "api", "src_ip", "region", "user_agent", "error", "surprise"]
    out = ev.sort_values("ts", ascending=False).head(limit)[cols]
    out["ts"] = out["ts"].astype(str)
    return out.round(2).to_dict(orient="records")


def decide_action(incident_id: str, action_id: str, approve: bool) -> dict:
    """Record an analyst decision on a response action that is awaiting approval (actions are dry runs)."""
    inc = next((i for i in _incidents() if i["id"] == incident_id), None)
    act = next((a for a in (inc or {}).get("actions", []) if a["id"] == action_id), None)
    if act is None:
        return {"error": "unknown incident or action"}
    if act["status"] != "awaiting_approval":
        return {"error": f"action is '{act['status']}', not awaiting approval"}
    path = RUN_DIR / "approvals.json"
    data = _approvals(path)
    data.setdefault(incident_id, {})[action_id] = "approved" if approve else "rejected"
    path.write_text(json.dumps(data, indent=1))
    return {"incident": incident_id, "action": action_id, "status": data[incident_id][action_id]}


def run_simulation(seed: int = 7, campaigns: int = 8, days: int = 7) -> dict:
    """Simulate a fresh environment and run every agent on it. Replaces the current incident queue."""
    res = pipeline.run(pipeline.Config(seed=seed, campaigns=campaigns, days=days))
    m = res["meta"]
    return {k: m[k] for k in ("n_events", "n_alerts", "n_incidents", "runtime_s")}


def serve() -> None:
    server = _server("swarmshield")
    for fn in (list_incidents, get_incident, query_events, decide_action, run_simulation):
        server.tool()(fn)
    server.run()
