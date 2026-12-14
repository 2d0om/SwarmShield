import json

from swarmshield import mcp_server, pipeline


def test_end_to_end_run(tmp_path, small_cfg, model, monkeypatch):
    res = pipeline.run(small_cfg, model=model, out_dir=tmp_path)
    assert {"events.parquet", "incidents.json", "meta.json"} <= {p.name for p in tmp_path.iterdir()}
    risks = [i.risk for i in res["incidents"]]
    assert risks == sorted(risks, reverse=True)
    assert res["meta"]["n_alerts"] == int(res["events"]["alert"].sum())

    monkeypatch.setattr(mcp_server, "RUN_DIR", tmp_path)
    top = mcp_server.list_incidents(min_priority="low", limit=5)
    assert top and top[0]["id"] == res["incidents"][0].id
    detail = mcp_server.get_incident(top[0]["id"])
    assert "truth" not in detail and "actions" in detail

    pending = [(i.id, a["id"]) for i in res["incidents"] for a in i.actions if a["status"] == "awaiting_approval"]
    if pending:
        out = mcp_server.decide_action(*pending[0], approve=True)
        assert out["status"] == "approved"
        assert json.loads((tmp_path / "approvals.json").read_text())[pending[0][0]][pending[0][1]] == "approved"
