"""Causal per-event features. Each feature only looks at the past, so the detector can run as a stream."""

from __future__ import annotations

from collections import Counter, deque

import numpy as np
import pandas as pd

from .catalog import APIS

WINDOW_SECONDS = 15 * 60
DESTRUCTIVE = {"CopyObject", "DeleteObject", "TerminateInstances", "ScheduleKeyDeletion", "RunInstances"}

FEATURES = [
    "api_rarity", "api_rarity_global", "ip_novelty", "ua_novelty", "region_novelty", "hour_rarity",
    "ip_shared", "is_error", "risk", "win_count", "win_apis", "win_errors", "win_bytes", "win_destructive", "win_ips",
]


def _prior_count(df: pd.DataFrame, keys: list[str]) -> np.ndarray:
    return df.groupby(keys, sort=False).cumcount().to_numpy()


def _novelty(df: pd.DataFrame, keys: list[str], half_life_hours: float = 12.0) -> np.ndarray:
    """1.0 when the (principal, value) pair is brand new, decaying with how long ago it was first seen."""
    first = df.groupby(keys, sort=False)["ts"].transform("min")
    age_h = (df["ts"] - first).dt.total_seconds().to_numpy() / 3600
    return np.power(0.5, age_h / half_life_hours)


def _window_features(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    out = {k: np.zeros(n) for k in ("win_count", "win_apis", "win_errors", "win_bytes", "win_destructive", "win_ips")}
    t = (df["ts"] - df["ts"].iloc[0]).dt.total_seconds().to_numpy()
    api = df["api"].to_numpy()
    ip = df["src_ip"].to_numpy()
    err = (df["error"] != "").to_numpy()
    size = df["bytes"].to_numpy()
    for idx in df.groupby("principal", sort=False).indices.values():
        q: deque[int] = deque()
        apis, ips = Counter(), Counter()
        errors = destructive = 0
        total = 0
        for i in idx:
            while q and t[q[0]] < t[i] - WINDOW_SECONDS:
                j = q.popleft()
                apis[api[j]] -= 1
                if not apis[api[j]]:
                    del apis[api[j]]
                ips[ip[j]] -= 1
                if not ips[ip[j]]:
                    del ips[ip[j]]
                errors -= err[j]
                destructive -= api[j] in DESTRUCTIVE
                total -= size[j]
            q.append(i)
            apis[api[i]] += 1
            ips[ip[i]] += 1
            errors += err[i]
            destructive += api[i] in DESTRUCTIVE
            total += size[i]
            out["win_count"][i] = len(q)
            out["win_apis"][i] = len(apis)
            out["win_errors"][i] = errors
            out["win_bytes"][i] = total
            out["win_destructive"][i] = destructive
            out["win_ips"][i] = len(ips)
    return pd.DataFrame(out, index=df.index)


def build(events: pd.DataFrame, threat_intel: set[str] | None = None) -> pd.DataFrame:
    """Return a feature frame aligned with `events` (which must be sorted by time)."""
    df = events
    k = len(APIS)
    n_p = _prior_count(df, ["principal"])
    hour = df["ts"].dt.hour

    f = pd.DataFrame(index=df.index)
    f["api_rarity"] = -np.log((_prior_count(df, ["principal", "api"]) + 1) / (n_p + k))
    f["api_rarity_global"] = -np.log((_prior_count(df, ["api"]) + 1) / (np.arange(len(df)) + k))
    f["ip_novelty"] = _novelty(df, ["principal", "src_ip"])
    f["ua_novelty"] = _novelty(df, ["principal", "user_agent"])
    f["region_novelty"] = _novelty(df, ["principal", "region"])
    f["hour_rarity"] = -np.log((df.assign(h=hour).groupby(["principal", "h"], sort=False).cumcount() + 1) / (n_p + 24))

    # how many distinct principals have already been seen on this IP (shared corporate egress is normal)
    first_seen = ~df.duplicated(["src_ip", "principal"])
    f["ip_shared"] = np.log1p(first_seen.groupby(df["src_ip"]).cumsum() - first_seen)

    f["is_error"] = (df["error"] != "").astype(float)
    f["risk"] = df["api"].map(lambda a: APIS[a][2]).astype(float)
    w = _window_features(df)
    f["win_count"] = np.log1p(w["win_count"])
    f["win_apis"] = w["win_apis"]
    f["win_errors"] = np.log1p(w["win_errors"])
    f["win_bytes"] = np.log1p(w["win_bytes"])
    f["win_destructive"] = np.log1p(w["win_destructive"])
    f["win_ips"] = w["win_ips"]
    f["intel_hit"] = df["src_ip"].isin(threat_intel or set()).astype(float)
    return f
