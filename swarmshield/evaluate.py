"""Multi-seed evaluation on held-out environments.

The attack-path model is trained on seeds 1000-1007; evaluation seeds start at
100 so no environment, campaign or identity is shared between the two.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from . import pipeline, telemetry
from .attack_path import BENIGN, AttackPathModel, build_incidents
from .detector import DETECTORS
from .responder import respond

OBJECTIVE = {
    "ransomware": "impact", "data_exfiltration": "exfiltration", "privilege_escalation": "persistence",
    "cryptojacking": "execution", "credential_stuffing": "credential_access",
}


def _event_metrics(ev: pd.DataFrame, fpr: float) -> dict:
    ev = ev[~ev["in_baseline"]]
    y = ev["gt_label"].to_numpy()
    out = {}
    for k in DETECTORS + ["score"]:
        name = "fused" if k == "score" else k
        pred = ev["alert"].to_numpy() if k == "score" else (ev[k] >= 1 - fpr).to_numpy()
        out[name] = {
            "pr_auc": average_precision_score(y, ev[k]), "roc_auc": roc_auc_score(y, ev[k]),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "fpr": float(pred[y == 0].mean()),
        }
    return out


def _campaign_metrics(ev: pd.DataFrame, campaigns: list[telemetry.Campaign], fpr: float) -> dict:
    out = {}
    for k in DETECTORS + ["score"]:
        name = "fused" if k == "score" else k
        alerts = ev["alert"] if k == "score" else ev[k] >= 1 - fpr
        detected, pre_objective, ttd = 0, 0, []
        for c in campaigns:
            ce = ev[ev["gt_campaign"] == c.id]
            hit = ce[alerts.loc[ce.index]]
            if hit.empty:
                continue
            detected += 1
            first = hit["ts"].min()
            ttd.append((first - c.start).total_seconds() / 60)
            obj = ce[ce["gt_stage"] == OBJECTIVE[c.type]]["ts"]
            if obj.empty or first < obj.min():
                pre_objective += 1
        n = len(campaigns)
        out[name] = {"detection_rate": detected / n, "pre_objective_rate": pre_objective / n,
                     "median_ttd_min": float(np.median(ttd)) if ttd else float("nan")}
    return out


def _incident_metrics(incidents, n_alerts: int) -> dict:
    y = np.array([i.truth["malicious"] for i in incidents])
    p = np.array([i.p_malicious for i in incidents])
    p_chain = np.array([1 - i.posterior.get(BENIGN, 0.0) for i in incidents])
    pred = p >= 0.5
    both = 0 < y.sum() < len(y)
    mal = [i for i in incidents if i.truth["malicious"]]
    type_ok = [max((c for c in i.posterior if c != BENIGN), key=i.posterior.get) == i.truth["type"] for i in mal]
    urgent = [i for i in incidents if i.priority in ("critical", "high")]
    return {
        "n_incidents": len(incidents),
        "alerts_per_incident": n_alerts / max(len(incidents), 1),
        "triage_roc_auc": roc_auc_score(y, p) if both else float("nan"),
        "triage_precision": precision_score(y, pred, zero_division=0),
        "triage_recall": recall_score(y, pred, zero_division=0),
        "chain_only_roc_auc": roc_auc_score(y, p_chain) if both else float("nan"),
        "chain_only_precision": precision_score(y, p_chain >= 0.5, zero_division=0),
        "chain_only_recall": recall_score(y, p_chain >= 0.5, zero_division=0),
        "type_accuracy": float(np.mean(type_ok)) if type_ok else float("nan"),
        "urgent_precision": float(np.mean([i.truth["malicious"] for i in urgent])) if urgent else float("nan"),
    }


def _forecast_cases(incidents) -> list[tuple[list[str], str]]:
    cases = []
    for i in incidents:
        if i.truth["malicious"] and len(i.tactics) >= 2:
            cases += [(i.tactics[:k], i.tactics[k]) for k in range(1, len(i.tactics))]
    return cases


def _forecast_metrics(cases, model: AttackPathModel, pooled: AttackPathModel, unigram: str) -> dict:
    if not cases:
        return {}
    res = {"n": len(cases)}
    for name, m in (("kill_chain", model), ("pooled_markov", pooled)):
        top = [[t for t, _ in m.forecast(prefix, k=3)[0]] for prefix, _ in cases]
        res[f"{name}_top1"] = float(np.mean([t[0] == y for t, (_, y) in zip(top, cases)]))
        res[f"{name}_top3"] = float(np.mean([y in t for t, (_, y) in zip(top, cases)]))
    res["most_frequent_top1"] = float(np.mean([y == unigram for _, y in cases]))
    return res


def evaluate(seeds: list[int], cfg: pipeline.Config | None = None) -> dict:
    cfg = cfg or pipeline.Config()
    train, labels = pipeline.training_incidents(cfg)
    seqs = [i.tactics for i in train]
    model = AttackPathModel(skip_decay=0.3).fit(seqs, labels).fit_triage(train, labels)
    mal_seqs = [s for s, l in zip(seqs, labels) if l != BENIGN]
    pooled = AttackPathModel().fit(mal_seqs, ["attack"] * len(mal_seqs))
    unigram = Counter(t for s in mal_seqs for t in s[1:]).most_common(1)[0][0]

    per_seed = []
    for seed in seeds:
        c = pipeline.Config(**{**cfg.__dict__, "seed": seed})
        tel = telemetry.generate(seed=seed, days=c.days, n_campaigns=c.campaigns)
        ev = pipeline.detect(tel, c)
        incidents = [respond(model.analyse(i)) for i in build_incidents(ev, ev, gap=c.gap)]
        per_seed.append({
            "seed": seed,
            "events": _event_metrics(ev, c.target_fpr),
            "campaigns": _campaign_metrics(ev, tel.campaigns, c.target_fpr),
            "incidents": _incident_metrics(incidents, int(ev["alert"].sum())),
            "forecast": _forecast_metrics(_forecast_cases(incidents), model, pooled, unigram),
        })
    return {"config": cfg.__dict__, "seeds": seeds, "train_seeds": pipeline.TRAIN_SEEDS,
            "per_seed": per_seed, "summary": summarise(per_seed)}


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else k
        out.update(_flatten(v, key) if isinstance(v, dict) else {key: v})
    return out


def summarise(per_seed: list[dict]) -> dict:
    flat = [_flatten({k: v for k, v in s.items() if k != "seed"}) for s in per_seed]
    keys = flat[0].keys()
    return {k: {"mean": float(np.nanmean([f.get(k, np.nan) for f in flat])),
                "std": float(np.nanstd([f.get(k, np.nan) for f in flat]))} for k in keys}


def to_markdown(report: dict) -> str:
    s = report["summary"]
    f = lambda k, pct=True: (f"{100 * s[k]['mean']:.1f} ± {100 * s[k]['std']:.1f}" if pct
                             else f"{s[k]['mean']:.1f} ± {s[k]['std']:.1f}")
    names = {"iforest": "Isolation Forest", "ueba": "Identity baseline (UEBA)", "rules": "Signature rules",
             "fused": "**Fused (Fisher)**"}
    lines = [
        f"Held-out seeds {report['seeds'][0]}–{report['seeds'][-1]} ({len(report['seeds'])} environments, "
        f"{report['config']['days']} days, {report['config']['campaigns']} campaigns each). "
        f"Target false-positive rate {report['config']['target_fpr']:.1%}. Mean ± std across seeds, in %.",
        "",
        "**Detection (event level and campaign level)**",
        "",
        "| Detector | PR-AUC | ROC-AUC | Event recall | Event FPR | Campaigns detected | Detected before objective | Median time to detect (min) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in DETECTORS + ["fused"]:
        lines.append(f"| {names[k]} | {f(f'events.{k}.pr_auc')} | {f(f'events.{k}.roc_auc')} | "
                     f"{f(f'events.{k}.recall')} | {f(f'events.{k}.fpr')} | {f(f'campaigns.{k}.detection_rate')} | "
                     f"{f(f'campaigns.{k}.pre_objective_rate')} | {f(f'campaigns.{k}.median_ttd_min', False)} |")
    lines += [
        "",
        "**Incident triage (attack-path agent)**",
        "",
        f"{f('incidents.alerts_per_incident', False)} alerts are grouped into each incident on average. "
        f"Campaign type accuracy on malicious incidents: {f('incidents.type_accuracy')}. "
        f"Precision of the critical/high queue: {f('incidents.urgent_precision')}.",
        "",
        "| Triage model | ROC-AUC | Precision | Recall |",
        "|---|---|---|---|",
        f"| Kill-chain posterior only | {f('incidents.chain_only_roc_auc')} | {f('incidents.chain_only_precision')} | "
        f"{f('incidents.chain_only_recall')} |",
        f"| **Two-stage (chain + incident evidence)** | {f('incidents.triage_roc_auc')} | {f('incidents.triage_precision')} | "
        f"{f('incidents.triage_recall')} |",
        "",
        "**Next-tactic forecast**",
        "",
        "| Model | Top-1 | Top-3 |",
        "|---|---|---|",
        f"| Most frequent tactic | {f('forecast.most_frequent_top1')} | – |",
        f"| Single Markov chain (all attacks pooled) | {f('forecast.pooled_markov_top1')} | {f('forecast.pooled_markov_top3')} |",
        f"| **Campaign-conditioned kill chain** | {f('forecast.kill_chain_top1')} | {f('forecast.kill_chain_top3')} |",
    ]
    return "\n".join(lines) + "\n"


def run(seeds: list[int], cfg: pipeline.Config | None = None, out: Path = pipeline.OUTPUT) -> dict:
    report = evaluate(seeds, cfg)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps(report, indent=1, default=float))
    (out / "eval.md").write_text(to_markdown(report))
    return report
