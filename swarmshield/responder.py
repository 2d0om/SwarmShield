"""Responder agent: risk scoring, playbook selection and a guardrail on what may run unattended.

Nothing here touches a real cloud account; executed actions are recorded as dry runs.
"""

from __future__ import annotations

from .attack_path import BENIGN, Incident

SEVERITY = {
    "impact": 1.0, "exfiltration": 0.95, "defense_evasion": 0.85, "privilege_escalation": 0.8,
    "persistence": 0.75, "credential_access": 0.7, "execution": 0.65, "collection": 0.55,
    "discovery": 0.4, "initial_access": 0.35, "other": 0.2,
}
CRITICALITY = {"admin": 1.0, "service": 0.9, "developer": 0.7, "analyst": 0.7}
TRUSTED_NETWORKS = ("10.", "203.0.113.")  # VPC ranges and corporate egress: never auto-blocked
PRIORITIES = [("critical", 70), ("high", 45), ("medium", 20), ("low", 0)]

# action id -> (title, disruptive)
ACTIONS = {
    "revoke_sessions": ("Revoke active sessions", False),
    "block_ip": ("Block source IPs at WAF / NACL", False),
    "enable_versioning": ("Re-enable S3 versioning and object lock", False),
    "remove_bucket_policy": ("Remove public bucket policy", False),
    "revoke_snapshot_share": ("Revoke cross-account snapshot sharing", False),
    "restore_logging": ("Restart CloudTrail logging", False),
    "require_mfa": ("Require MFA on next sign-in", False),
    "disable_keys": ("Deactivate access keys", True),
    "detach_policies": ("Detach newly attached policies", True),
    "delete_backdoor_users": ("Disable users and keys created during the incident", True),
    "stop_instances": ("Stop instances launched in unused regions", True),
    "deny_regions": ("Apply SCP denying unused regions", True),
    "reset_password": ("Force password reset", True),
    "monitor": ("Add identity to watchlist", False),
}

PLAYBOOKS = {
    "ransomware": ["revoke_sessions", "block_ip", "enable_versioning", "disable_keys", "restore_logging"],
    "data_exfiltration": ["revoke_sessions", "block_ip", "remove_bucket_policy", "revoke_snapshot_share", "disable_keys"],
    "privilege_escalation": ["revoke_sessions", "restore_logging", "detach_policies", "delete_backdoor_users", "disable_keys"],
    "cryptojacking": ["revoke_sessions", "block_ip", "stop_instances", "deny_regions", "disable_keys"],
    "credential_stuffing": ["block_ip", "require_mfa", "revoke_sessions", "reset_password"],
    BENIGN: ["monitor"],
}


def risk_score(inc: Incident) -> float:
    severity = max((SEVERITY.get(t, 0.2) for t in inc.tactics), default=0.2)
    crit = CRITICALITY.get(inc.role, 0.7)
    r = inc.p_malicious * (0.45 + 0.55 * severity) * (0.75 + 0.25 * crit)
    if inc.intel_hit:
        r = 1 - (1 - r) * 0.8
    return round(100 * r, 1)


def _guardrail(action: str, inc: Incident) -> tuple[str, str]:
    _, disruptive = ACTIONS[action]
    if action == "monitor":
        return "executed", "low-impact"
    if inc.p_malicious < 0.6:
        return "skipped", f"confidence {inc.p_malicious:.0%} below 60%"
    if not disruptive:
        return "executed", "reversible containment"
    if inc.role == "service":
        return "awaiting_approval", "service account: production impact"
    if inc.p_malicious >= 0.9 and inc.priority == "critical":
        return "executed", f"critical and confidence {inc.p_malicious:.0%}"
    return "awaiting_approval", "disruptive action needs analyst sign-off"


def _target(action: str, inc: Incident) -> str:
    if action == "block_ip":
        ext = [ip for ip in inc.src_ips if not ip.startswith(TRUSTED_NETWORKS)]
        return ", ".join(ext)
    return inc.principal


def respond(inc: Incident) -> Incident:
    inc.risk = risk_score(inc)
    inc.priority = next(name for name, floor in PRIORITIES if inc.risk >= floor)
    if "defense_evasion" not in inc.tactics:
        steps = [a for a in PLAYBOOKS[inc.campaign_type] if a != "restore_logging"]
    else:
        steps = PLAYBOOKS[inc.campaign_type]
    inc.actions = []
    for a in steps:
        target = _target(a, inc)
        if not target:
            continue
        status, reason = _guardrail(a, inc)
        inc.actions.append({"id": a, "title": ACTIONS[a][0], "target": target, "disruptive": ACTIONS[a][1],
                            "status": status, "reason": reason})
    return inc
