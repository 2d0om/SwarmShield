"""Analyst agent: writes the incident narrative.

With GEMINI_API_KEY set (and google-genai installed) the top incidents are
summarised by Gemini from structured facts only. Otherwise, or on any API
error, a deterministic template is used so runs stay reproducible offline.
"""

from __future__ import annotations

import json
import logging
import os

from .attack_path import BENIGN, Incident
from .catalog import tactic_label

log = logging.getLogger("swarmshield")
MODEL = os.getenv("SWARMSHIELD_LLM_MODEL", "gemini-2.5-flash")
TYPE_LABEL = {
    "ransomware": "ransomware", "data_exfiltration": "data exfiltration", "privilege_escalation": "privilege escalation",
    "cryptojacking": "cryptojacking", "credential_stuffing": "credential stuffing", BENIGN: "likely benign activity",
}


def facts(inc: Incident) -> dict:
    return {
        "principal": inc.principal, "role": inc.role, "window": [inc.start, inc.end], "events": inc.n_events,
        "source_ips": inc.src_ips, "threat_intel_match": inc.intel_hit, "api_calls": inc.top_apis,
        "kill_chain": [tactic_label(t) for t in inc.tactics],
        "assessment": TYPE_LABEL[inc.campaign_type], "confidence": inc.p_malicious,
        "likely_next": [(tactic_label(t), p) for t, p in inc.forecast],
        "actions": [(a["title"], a["status"]) for a in inc.actions],
    }


def template(inc: Incident) -> str:
    chain = " → ".join(tactic_label(t) for t in inc.tactics)
    apis = ", ".join(f"{k} ×{v}" for k, v in list(inc.top_apis.items())[:3])
    if inc.campaign_type == BENIGN:
        return (f"{inc.n_events} anomalous calls by {inc.principal} ({apis}). The sequence ({chain}) matches "
                f"benign patterns seen before; confidence it is malicious is {inc.p_malicious:.0%}. Watchlisted.")
    nxt = tactic_label(inc.forecast[0][0]) if inc.forecast else "unknown"
    ips = ", ".join(inc.src_ips[:2])
    intel = " One source IP is on the threat-intel feed." if inc.intel_hit else ""
    done = sum(a["status"] == "executed" for a in inc.actions)
    wait = sum(a["status"] == "awaiting_approval" for a in inc.actions)
    plural = lambda n, w: f"{n} {w}{'' if n == 1 else 's'}"
    response = f"{plural(done, 'containment step')} ran automatically"
    if wait:
        response += f"; {wait} {'needs' if wait == 1 else 'need'} analyst approval"
    if inc.p_complete > 0.5:
        outlook = "The chain looks complete, so expect damage to have occurred."
    else:
        outlook = f"If it continues, the next step is most likely {nxt.lower()}."
    return (f"Probable {TYPE_LABEL[inc.campaign_type]} on {inc.principal} ({inc.role}) from {ips}: "
            f"{inc.n_events} anomalous calls, led by {apis}. Observed chain: {chain}.{intel} "
            f"{outlook} {response}.")


def _gemini(incidents: list[Incident]) -> None:
    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    for inc in incidents:
        prompt = (
            "You are a SOC analyst. Write a 3-sentence incident summary for an on-call engineer: what happened, "
            "why it matters, what to do next. Use only these facts, do not invent any:\n"
            + json.dumps(facts(inc), default=str)
        )
        resp = client.models.generate_content(model=MODEL, contents=prompt)
        if resp.text:
            inc.summary = resp.text.strip()


def summarise(incidents: list[Incident], use_llm: bool = False, top_k: int = 5) -> None:
    for inc in incidents:
        inc.summary = template(inc)
    if not (use_llm and os.getenv("GEMINI_API_KEY")):
        return
    try:
        _gemini([i for i in incidents if i.campaign_type != BENIGN][:top_k])
    except Exception as e:  # network, quota, missing package: keep the template text
        log.warning("Gemini summary skipped: %s", e)
