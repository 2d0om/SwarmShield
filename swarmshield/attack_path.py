"""Attack-path agent: correlates alerts into incidents and reasons about the kill chain.

Alerts from the same identity are chained into an incident while the gap
between them stays under `gap`. The incident's ordered tactic sequence is
scored under one first-order Markov chain per campaign type (plus a benign
chain learned from false-positive incidents). That gives a posterior over
campaign types and, by mixing the transition rows, a forecast of the next
tactic the attacker is likely to use.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import TACTICS, tactic_of

TOKENS = TACTICS + ["other"]
START, END = "<start>", "<end>"
BENIGN = "benign"


@dataclass
class Incident:
    id: str
    principal: str
    role: str
    start: str
    end: str
    event_ids: list[int]
    src_ips: list[str]
    tactics: list[str]
    top_apis: dict[str, int]
    max_score: float
    intel_hit: bool
    posterior: dict[str, float] = field(default_factory=dict)
    p_malicious: float = 0.0
    campaign_type: str = BENIGN
    forecast: list[tuple[str, float]] = field(default_factory=list)
    p_complete: float = 0.0
    risk: float = 0.0
    priority: str = "low"
    actions: list[dict] = field(default_factory=list)
    summary: str = ""
    truth: dict = field(default_factory=dict)

    @property
    def n_events(self) -> int:
        return len(self.event_ids)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["n_events"] = self.n_events
        return d


def collapse(seq: list[str]) -> list[str]:
    out: list[str] = []
    for s in seq:
        if not out or out[-1] != s:
            out.append(s)
    return out


def build_incidents(events: pd.DataFrame, scores: pd.DataFrame, gap: str = "2h") -> list[Incident]:
    alerted = events.loc[scores.index[scores["alert"]]].copy()
    if alerted.empty:
        return []
    alerted["score"] = scores.loc[alerted.index, "score"]
    alerted = alerted.sort_values(["principal", "ts"])
    new = alerted.groupby("principal")["ts"].diff() > pd.Timedelta(gap)
    alerted["inc"] = (new | (alerted["principal"] != alerted["principal"].shift())).cumsum()

    incidents = []
    for _, g in alerted.groupby("inc", sort=False):
        g = g.sort_values("ts")
        inc = Incident(
            id="",
            principal=g["principal"].iat[0],
            role=g["role"].iat[0],
            start=g["ts"].iat[0].isoformat(),
            end=g["ts"].iat[-1].isoformat(),
            event_ids=g["event_id"].astype(int).tolist(),
            src_ips=g["src_ip"].value_counts().index.tolist()[:5],
            tactics=collapse([tactic_of(a) for a in g["api"]]),
            top_apis={k: int(v) for k, v in g["api"].value_counts().head(6).items()},
            max_score=float(g["score"].max()),
            intel_hit=bool(g.get("intel_hit", pd.Series(False)).any()),
        )
        if "gt_label" in g:
            mal = g[g["gt_label"] == 1]
            inc.truth = {
                "malicious": bool(len(mal) * 2 >= len(g)) or bool(len(mal) >= 3),
                "type": mal["gt_type"].mode().iat[0] if len(mal) else BENIGN,
                "campaigns": sorted(mal["gt_campaign"].unique().tolist()),
                "scenario": g["gt_scenario"].mode().iat[0],
            }
        incidents.append(inc)
    incidents.sort(key=lambda i: i.start)
    for n, inc in enumerate(incidents, 1):
        inc.id = f"INC-{n:04d}"
    return incidents


class AttackPathModel:
    def __init__(self, alpha: float = 0.3, temperature: float = 1.0):
        self.alpha = alpha
        self.temperature = temperature
        self.classes: list[str] = []
        self.prior: dict[str, float] = {}
        self.trans: dict[str, dict[str, dict[str, float]]] = {}

    def fit(self, sequences: list[list[str]], labels: list[str]) -> "AttackPathModel":
        self.classes = sorted(set(labels))
        states = [START] + TOKENS
        nexts = TOKENS + [END]
        counts = {c: {s: {t: self.alpha for t in nexts} for s in states} for c in self.classes}
        n = {c: 0 for c in self.classes}
        for seq, c in zip(sequences, labels):
            n[c] += 1
            path = [START] + list(seq) + [END]
            for a, b in zip(path, path[1:]):
                counts[c][a][b] += 1
        total = sum(n.values())
        self.prior = {c: (n[c] + 1) / (total + len(self.classes)) for c in self.classes}
        self.trans = {
            c: {s: {t: v / sum(row.values()) for t, v in row.items()} for s, row in counts[c].items()}
            for c in self.classes
        }
        return self

    def loglik(self, seq: list[str], c: str, closed: bool = False) -> float:
        path = [START] + list(seq) + ([END] if closed else [])
        return float(sum(np.log(self.trans[c][a][b]) for a, b in zip(path, path[1:])))

    def posterior(self, seq: list[str]) -> dict[str, float]:
        logp = np.array([np.log(self.prior[c]) + self.loglik(seq, c) / self.temperature for c in self.classes])
        p = np.exp(logp - logp.max())
        p /= p.sum()
        return dict(zip(self.classes, p.round(4).tolist()))

    def forecast(self, seq: list[str], k: int = 3) -> tuple[list[tuple[str, float]], float]:
        """Next-tactic distribution, mixing malicious chains by their posterior weight."""
        post = self.posterior(seq)
        mal = {c: w for c, w in post.items() if c != BENIGN}
        z = sum(mal.values()) or 1.0
        last = seq[-1] if seq else START
        mix: dict[str, float] = {}
        for c, w in mal.items():
            for t, p in self.trans[c][last].items():
                mix[t] = mix.get(t, 0.0) + w / z * p
        p_end = mix.pop(END, 0.0)
        ranked = sorted(mix.items(), key=lambda kv: -kv[1])[:k]
        return [(t, round(p, 4)) for t, p in ranked], round(p_end, 4)

    def analyse(self, inc: Incident) -> Incident:
        inc.posterior = self.posterior(inc.tactics)
        inc.p_malicious = round(1 - inc.posterior.get(BENIGN, 0.0), 4)
        mal = {c: p for c, p in inc.posterior.items() if c != BENIGN}
        inc.campaign_type = max(mal, key=mal.get) if inc.p_malicious >= 0.5 else BENIGN
        inc.forecast, inc.p_complete = self.forecast(inc.tactics)
        return inc

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"alpha": self.alpha, "temperature": self.temperature, "classes": self.classes,
                                    "prior": self.prior, "trans": self.trans}))

    @classmethod
    def load(cls, path: Path) -> "AttackPathModel":
        d = json.loads(Path(path).read_text())
        m = cls(d["alpha"], d["temperature"])
        m.classes, m.prior, m.trans = d["classes"], d["prior"], d["trans"]
        return m
