from pathlib import Path

from swarmshield import analyst, responder
from swarmshield.attack_path import BENIGN, AttackPathModel, Incident, build_incidents


def toy_model(skip=0.0):
    seqs = [["initial_access", "discovery", "impact"]] * 5 + [["initial_access", "discovery", "exfiltration"]] * 5 + [["discovery"]] * 8
    labels = ["ransomware"] * 5 + ["data_exfiltration"] * 5 + [BENIGN] * 8
    return AttackPathModel(skip_decay=skip).fit(seqs, labels)


def make_incident(**kw):
    base = dict(id="INC-1", principal="dana.dev", role="developer", start="2026-11-05T10:00:00+00:00",
                end="2026-11-05T10:30:00+00:00", event_ids=list(range(40)), src_ips=["185.220.101.7", "203.0.113.4"],
                tactics=["initial_access", "discovery", "impact"], top_apis={"DeleteObject": 30}, max_score=1.0,
                max_surprise=8.0, duration_min=30.0, n_ips=2, intel_hit=False)
    base.update(kw)
    return Incident(**base)


def test_posterior_prefers_matching_chain():
    m = toy_model()
    assert max(m.posterior(["initial_access", "discovery", "impact"]).items(), key=lambda kv: kv[1])[0] == "ransomware"
    assert max(m.posterior(["discovery"]).items(), key=lambda kv: kv[1])[0] == BENIGN


def test_forecast_predicts_next_stage():
    top, _ = toy_model().forecast(["initial_access"])
    assert top[0][0] == "discovery"


def test_skip_tolerance_handles_missing_stage():
    gap = ["initial_access", "impact"]
    assert toy_model(0.5).posterior(gap)["ransomware"] > toy_model(0.0).posterior(gap)["ransomware"]


def test_model_roundtrip(tmp_path: Path, model):
    model.save(tmp_path / "m.json")
    again = AttackPathModel.load(tmp_path / "m.json")
    inc = make_incident()
    assert again.posterior(inc.tactics) == model.posterior(inc.tactics)
    assert abs(again.p_malicious(inc) - model.p_malicious(inc)) < 1e-9


def test_incidents_group_by_identity(scored):
    incidents = build_incidents(scored, scored)
    assert incidents and all(i.n_events > 0 for i in incidents)
    alerted = set(scored.loc[scored["alert"], "event_id"])
    assert set().union(*(set(i.event_ids) for i in incidents)) == alerted


def test_guardrail_never_auto_runs_disruptive_on_service_accounts():
    inc = make_incident(role="service", principal="svc-ci-deployer", campaign_type="ransomware", p_malicious=0.99)
    responder.respond(inc)
    disruptive = [a for a in inc.actions if a["disruptive"]]
    assert disruptive and all(a["status"] == "awaiting_approval" for a in disruptive)


def test_low_confidence_only_watchlists():
    inc = make_incident(campaign_type="ransomware", p_malicious=0.4)
    responder.respond(inc)
    assert all(a["status"] == "skipped" for a in inc.actions)


def test_trusted_networks_are_never_blocked():
    inc = make_incident(campaign_type="cryptojacking", p_malicious=0.95)
    responder.respond(inc)
    block = next(a for a in inc.actions if a["id"] == "block_ip")
    assert "203.0.113.4" not in block["target"] and "185.220.101.7" in block["target"]


def test_template_summary_without_llm(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    inc = responder.respond(make_incident(campaign_type="ransomware", p_malicious=0.97,
                                          forecast=[("exfiltration", 0.6)]))
    analyst.summarise([inc], use_llm=True)
    assert "ransomware" in inc.summary and "dana.dev" in inc.summary
