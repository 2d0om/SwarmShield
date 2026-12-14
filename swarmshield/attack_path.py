"""Attack-path agent: correlates alerts into incidents and reasons about the kill chain.

Alerts from the same identity are chained into an incident while the gap
between them stays under `gap`. The incident's ordered tactic sequence is
scored under one first-order Markov chain per campaign type (plus a benign
chain learned from false-positive incidents). That gives a posterior over
campaign types and, by mixing the transition rows, a forecast of the next
tactic the attacker is likely to use.

Whether an incident is malicious at all is decided by a second stage: a
logistic model over incident evidence (alert volume, peak significance,
threat intel, IP spread, duration) plus the chain's benign-vs-attack
log-likelihood ratio, cross-fitted so the classifier never sees an
in-sample ratio.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .catalog import TACTICS, tactic_of

TOKENS = TACTICS + ["other"]
START, END = "<start>", "<end>"
BENIGN = "benign"
EVIDENCE = ["log_alerts", "max_surprise", "intel_hit", "n_ips", "n_tactics", "log_duration", "chain_llr"]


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
    max_surprise: float
    duration_min: float
    n_ips: int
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
    alerted["surprise"] = scores.loc[alerted.index, "surprise"]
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
            tactics=collapse([t for t in map(tactic_of, g["api"]) if t != "other"]) or ["other"],
            top_apis={k: int(v) for k, v in g["api"].value_counts().head(6).items()},
            max_score=float(g["score"].max()),
            max_surprise=float(g["surprise"].max()),
            duration_min=float((g["ts"].iat[-1] - g["ts"].iat[0]).total_seconds() / 60),
            n_ips=int(g["src_ip"].nunique()),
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
    def __init__(self, alpha: float = 0.3, temperature: float = 1.0, skip_decay: float = 0.0):
        self.alpha = alpha
        self.temperature = temperature
        # alerts only show part of an attack, so a->c also counts as evidence when b went unseen
        self.skip_decay = skip_decay
        self.classes: list[str] = []
        self.prior: dict[str, float] = {}
        self.trans: dict[str, dict[str, dict[str, float]]] = {}
        self.next_step: dict[str, dict[str, dict[str, float]]] = {}
        self.triage: dict | None = None

    def _table(self, sequences: list[list[str]], labels: list[str], decay: float) -> dict:
        states, nexts = [START] + TOKENS, TOKENS + [END]
        counts = {c: {s: {t: self.alpha for t in nexts} for s in states} for c in self.classes}
        for seq, c in zip(sequences, labels):
            path = [START] + list(seq) + [END]
            for i, a in enumerate(path[:-1]):
                for j in range(i + 1, len(path)):
                    w = 1.0 if j == i + 1 else decay ** (j - i - 1)
                    if w < 1e-3:
                        break
                    counts[c][a][path[j]] += w
        return {c: {s: {t: v / sum(row.values()) for t, v in row.items()} for s, row in counts[c].items()}
                for c in self.classes}

    def fit(self, sequences: list[list[str]], labels: list[str]) -> "AttackPathModel":
        self.classes = sorted(set(labels))
        n = {c: labels.count(c) for c in self.classes}
        self.prior = {c: (n[c] + 1) / (len(labels) + len(self.classes)) for c in self.classes}
        # skip-tolerant table for scoring partially observed chains, strict table for next-step forecasts
        self.trans = self._table(sequences, labels, self.skip_decay)
        self.next_step = self._table(sequences, labels, 0.0) if self.skip_decay else self.trans
        return self

    def loglik(self, seq: list[str], c: str, closed: bool = False) -> float:
        path = [START] + list(seq) + ([END] if closed else [])
        return float(sum(np.log(self.trans[c][a][b]) for a, b in zip(path, path[1:])))

    def posterior(self, seq: list[str]) -> dict[str, float]:
        logp = np.array([np.log(self.prior[c]) + self.loglik(seq, c) / self.temperature for c in self.classes])
        p = np.exp(logp - logp.max())
        p /= p.sum()
        return dict(zip(self.classes, p.round(4).tolist()))

    def chain_llr(self, seq: list[str]) -> float:
        p_benign = self.posterior(seq).get(BENIGN, 0.0)
        return float(np.log((1 - p_benign + 1e-6) / (p_benign + 1e-6)))

    @staticmethod
    def evidence(inc: Incident, llr: float) -> list[float]:
        return [np.log1p(inc.n_events), inc.max_surprise, float(inc.intel_hit), inc.n_ips, len(inc.tactics),
                np.log1p(inc.duration_min), llr]

    def fit_triage(self, incidents: list[Incident], labels: list[str], folds: int = 5) -> "AttackPathModel":
        idx = np.arange(len(incidents)) % folds
        llr = np.zeros(len(incidents))
        for k in range(folds):
            m = AttackPathModel(self.alpha, self.temperature, self.skip_decay).fit(
                [i.tactics for i, f in zip(incidents, idx) if f != k], [l for l, f in zip(labels, idx) if f != k])
            for j in np.where(idx == k)[0]:
                llr[j] = m.chain_llr(incidents[j].tactics)
        x = np.array([self.evidence(i, r) for i, r in zip(incidents, llr)])
        mu, sd = x.mean(0), x.std(0) + 1e-9
        clf = LogisticRegression(max_iter=2000).fit((x - mu) / sd, [l != BENIGN for l in labels])
        self.triage = {"mu": mu.tolist(), "sd": sd.tolist(), "coef": clf.coef_[0].tolist(),
                       "intercept": float(clf.intercept_[0])}
        return self

    def p_malicious(self, inc: Incident) -> float:
        if not self.triage:
            return 1 - self.posterior(inc.tactics).get(BENIGN, 0.0)
        t = self.triage
        z = (np.array(self.evidence(inc, self.chain_llr(inc.tactics))) - t["mu"]) / t["sd"]
        return float(1 / (1 + np.exp(-(z @ np.array(t["coef"]) + t["intercept"]))))

    def forecast(self, seq: list[str], k: int = 3) -> tuple[list[tuple[str, float]], float]:
        """Next-tactic distribution, mixing malicious chains by their posterior weight."""
        post = self.posterior(seq)
        mal = {c: w for c, w in post.items() if c != BENIGN}
        z = sum(mal.values()) or 1.0
        last = seq[-1] if seq else START
        mix: dict[str, float] = {}
        for c, w in mal.items():
            for t, p in self.next_step[c][last].items():
                mix[t] = mix.get(t, 0.0) + w / z * p
        p_end = mix.pop(END, 0.0)
        ranked = sorted(mix.items(), key=lambda kv: -kv[1])[:k]
        return [(t, round(p, 4)) for t, p in ranked], round(p_end, 4)

    def analyse(self, inc: Incident) -> Incident:
        inc.posterior = self.posterior(inc.tactics)
        inc.p_malicious = round(self.p_malicious(inc), 4)
        mal = {c: p for c, p in inc.posterior.items() if c != BENIGN}
        inc.campaign_type = max(mal, key=mal.get) if inc.p_malicious >= 0.5 else BENIGN
        inc.forecast, inc.p_complete = self.forecast(inc.tactics)
        return inc

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"alpha": self.alpha, "temperature": self.temperature,
                                    "skip_decay": self.skip_decay, "classes": self.classes,
                                    "prior": self.prior, "trans": self.trans, "next_step": self.next_step,
                                    "triage": self.triage}))

    @classmethod
    def load(cls, path: Path) -> "AttackPathModel":
        d = json.loads(Path(path).read_text())
        m = cls(d["alpha"], d["temperature"], d.get("skip_decay", 0.0))
        m.classes, m.prior, m.trans, m.triage = d["classes"], d["prior"], d["trans"], d.get("triage")
        m.next_step = d.get("next_step") or m.trans
        return m
