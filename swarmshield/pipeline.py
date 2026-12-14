"""End-to-end run: telemetry -> detector -> attack-path agent -> responder -> analyst."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import analyst, features, responder, telemetry
from .attack_path import BENIGN, AttackPathModel, Incident, build_incidents
from .detector import DETECTORS, Detector

log = logging.getLogger("swarmshield")

OUTPUT = Path("output")
MODEL_PATH = OUTPUT / "models" / "attack_path.json"
TRAIN_SEEDS = list(range(1000, 1008))


@dataclass
class Config:
    seed: int = 7
    days: int = 7
    campaigns: int = 8
    target_fpr: float = 0.002
    gap: str = "2h"
    llm: bool = False


def detect(tel: telemetry.Telemetry, cfg: Config) -> pd.DataFrame:
    f = features.build(tel.events, tel.threat_intel)
    train = (tel.events["ts"] < tel.train_end).to_numpy()
    det = Detector(target_fpr=cfg.target_fpr, seed=cfg.seed).fit(f[train])
    s = det.score(f)
    s.loc[train, "alert"] = False
    out = tel.events.join(s)
    out["intel_hit"] = f["intel_hit"].astype(bool)
    out["in_baseline"] = train
    return out


def training_incidents(cfg: Config, seeds: list[int] = TRAIN_SEEDS) -> tuple[list[Incident], list[str]]:
    incidents, labels = [], []
    for s in seeds:
        tel = telemetry.generate(seed=s, days=cfg.days, n_campaigns=10)
        ev = detect(tel, Config(seed=s, days=cfg.days, target_fpr=cfg.target_fpr))
        for inc in build_incidents(ev, ev, gap=cfg.gap):
            incidents.append(inc)
            labels.append(inc.truth["type"] if inc.truth["malicious"] else BENIGN)
    return incidents, labels


def train_attack_path(seeds: list[int] = TRAIN_SEEDS, cfg: Config | None = None) -> AttackPathModel:
    """Fit on simulated environments that never overlap with evaluation seeds (skip_decay picked on seeds 200-204)."""
    incidents, labels = training_incidents(cfg or Config(), seeds)
    return AttackPathModel(skip_decay=0.3).fit([i.tactics for i in incidents], labels).fit_triage(incidents, labels)


def load_or_train(cfg: Config, retrain: bool = False) -> AttackPathModel:
    if MODEL_PATH.exists() and not retrain:
        return AttackPathModel.load(MODEL_PATH)
    log.info("training attack-path model on seeds %s", TRAIN_SEEDS)
    model = train_attack_path(cfg=cfg)
    model.save(MODEL_PATH)
    return model


def run(cfg: Config, model: AttackPathModel | None = None, out_dir: Path | None = OUTPUT / "run") -> dict:
    t0 = time.time()
    tel = telemetry.generate(seed=cfg.seed, days=cfg.days, n_campaigns=cfg.campaigns)
    events = detect(tel, cfg)
    model = model or load_or_train(cfg)
    incidents: list[Incident] = [model.analyse(i) for i in build_incidents(events, events, gap=cfg.gap)]
    for inc in incidents:
        responder.respond(inc)
    incidents.sort(key=lambda i: -i.risk)
    analyst.summarise(incidents, use_llm=cfg.llm)

    meta = {
        "config": cfg.__dict__,
        "generated_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "window": [tel.events["ts"].min().isoformat(), tel.events["ts"].max().isoformat()],
        "baseline_end": tel.train_end.isoformat(),
        "baseline_days": int((tel.train_end - telemetry.START).days),
        "n_events": int(len(events)),
        "n_principals": int(events["principal"].nunique()),
        "n_alerts": int(events["alert"].sum()),
        "n_incidents": len(incidents),
        "campaigns": [c.to_dict() for c in tel.campaigns],
        "runtime_s": round(time.time() - t0, 2),
    }
    result = {"meta": meta, "events": events, "incidents": incidents}
    if out_dir:
        save(result, out_dir)
    return result


def save(result: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["event_id", "ts", "principal", "role", "src_ip", "user_agent", "region", "service", "api", "resource",
            "bytes", "error", *DETECTORS, "score", "surprise", "alert", "intel_hit", "in_baseline",
            "gt_label", "gt_campaign", "gt_type", "gt_stage", "gt_scenario"]
    result["events"][cols].to_parquet(out_dir / "events.parquet", index=False)
    (out_dir / "incidents.json").write_text(json.dumps([i.to_dict() for i in result["incidents"]], indent=1, default=str))
    (out_dir / "meta.json").write_text(json.dumps(result["meta"], indent=1, default=str))
