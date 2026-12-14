"""Synthetic CloudTrail-style telemetry with labelled attack campaigns.

Benign activity is generated per principal from role profiles with diurnal
rhythms. On top of that we schedule benign look-alikes (admin onboarding,
audits, nightly backups, travel logins) and multi-stage attack campaigns
following ATT&CK tactics. Every event carries ground-truth columns (gt_*)
that only the evaluation code reads.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .catalog import APIS

START = pd.Timestamp("2026-11-02T00:00:00Z")  # a Monday
HOME_REGIONS = ["us-east-1", "eu-west-1"]
RARE_REGIONS = ["ap-southeast-1", "sa-east-1", "ap-northeast-3", "me-south-1", "af-south-1", "ca-central-1"]
BUCKETS = ["prod-data", "analytics-lake", "app-assets", "finance-reports", "ml-datasets", "backups-vault", "logs-archive"]

ROLE_APIS = {
    "developer": {
        "GetObject": 20, "PutObject": 10, "ListObjectsV2": 8, "DescribeInstances": 6, "Invoke": 10,
        "UpdateFunctionCode": 2, "FilterLogEvents": 10, "AssumeRole": 4, "GetCallerIdentity": 1,
        "ConsoleLogin": 0.6, "GetSecretValue": 1, "Decrypt": 2,
    },
    "analyst": {
        "GetObject": 30, "ListObjectsV2": 10, "StartQueryExecution": 15, "PutObject": 3,
        "ConsoleLogin": 0.6, "Decrypt": 3, "FilterLogEvents": 2,
    },
    "admin": {
        "ListUsers": 4, "ListRoles": 4, "DescribeInstances": 8, "RunInstances": 1, "TerminateInstances": 0.7,
        "GetBucketPolicy": 2, "PutBucketPolicy": 0.3, "DescribeTrails": 1, "CreateSnapshot": 0.5,
        "ConsoleLogin": 0.6, "AssumeRole": 4, "GetObject": 4, "ListBuckets": 2, "AttachUserPolicy": 0.2,
        "CreateAccessKey": 0.2, "GetSecretValue": 1, "AuthorizeSecurityGroupIngress": 0.4, "DescribeRegions": 0.3,
    },
}

SERVICE_ACCOUNTS = [
    # name, api weights, events/hour, schedule (local hours) or None for always on, user agent
    ("svc-ci-deployer", {"UpdateFunctionCode": 5, "PutObject": 10, "AssumeRole": 5, "RunInstances": 1,
                         "TerminateInstances": 1, "DescribeInstances": 5, "GetObject": 5}, 10, None, "terraform/1.9.8"),
    ("svc-backup", {"GetObject": 50, "CreateSnapshot": 1, "PutObject": 20, "ListObjectsV2": 5}, 500, (1, 3), "Boto3/1.35 Python/3.12"),
    ("svc-log-shipper", {"PutObject": 10, "PutMetricData": 3}, 25, None, "fluent-bit/3.1"),
    ("svc-monitoring", {"DescribeInstances": 5, "DescribeRegions": 0.3, "PutMetricData": 5, "FilterLogEvents": 3},
     15, None, "Boto3/1.35 Python/3.12"),
]

HUMAN_UAS = ["console.amazonaws.com", "aws-cli/2.17 Darwin", "aws-cli/2.17 Linux", "Boto3/1.35 Python/3.12"]
ATTACKER_UAS = ["aws-cli/2.13 Linux", "Boto3/1.28 Python/3.9", "python-requests/2.31", "aws-sdk-go/1.44"]

# Each stage: (ground-truth tactic, probability the stage happens, list of alternative step lists).
# A step is (api, min count, max count, probability of the step).
CAMPAIGNS = {
    "ransomware": [
        ("initial_access", 1.0, [[("ConsoleLogin", 1, 1, 1.0)], [("GetCallerIdentity", 1, 2, 1.0)]]),
        ("discovery", 1.0, [[("ListBuckets", 1, 3, 1.0), ("ListObjectsV2", 15, 60, 1.0)]]),
        ("defense_evasion", 0.7, [[("PutBucketVersioning", 1, 4, 1.0), ("StopLogging", 1, 1, 0.4)]]),
        ("impact", 1.0, [[("CopyObject", 80, 300, 1.0), ("DeleteObject", 40, 200, 1.0), ("PutObject", 1, 3, 1.0)]]),
    ],
    "data_exfiltration": [
        ("initial_access", 1.0, [[("ConsoleLogin", 1, 1, 1.0)], [("GetCallerIdentity", 1, 2, 1.0)]]),
        ("discovery", 1.0, [[("ListBuckets", 1, 2, 1.0), ("GetBucketPolicy", 1, 5, 0.7), ("ListObjectsV2", 10, 40, 1.0)]]),
        ("collection", 1.0, [[("GetObject", 80, 400, 1.0)]]),
        ("exfiltration", 1.0, [[("PutBucketPolicy", 1, 2, 1.0)],
                               [("CreateSnapshot", 1, 3, 1.0), ("ModifySnapshotAttribute", 1, 3, 1.0)]]),
    ],
    "privilege_escalation": [
        ("initial_access", 1.0, [[("GetCallerIdentity", 1, 2, 1.0)]]),
        ("discovery", 1.0, [[("ListUsers", 1, 5, 1.0), ("ListRoles", 1, 5, 1.0),
                             ("GetAccountAuthorizationDetails", 1, 1, 0.6)]]),
        ("privilege_escalation", 1.0, [[("AttachUserPolicy", 1, 2, 1.0)], [("PutUserPolicy", 1, 2, 1.0)],
                                       [("UpdateAssumeRolePolicy", 1, 1, 1.0)]]),
        ("persistence", 1.0, [[("CreateUser", 1, 1, 1.0), ("CreateLoginProfile", 1, 1, 0.6), ("CreateAccessKey", 1, 2, 1.0)]]),
        ("defense_evasion", 0.5, [[("StopLogging", 1, 1, 1.0)], [("DeleteTrail", 1, 1, 1.0)]]),
    ],
    "cryptojacking": [
        ("initial_access", 1.0, [[("ConsoleLogin", 1, 1, 1.0)], [("GetCallerIdentity", 1, 2, 1.0)]]),
        ("discovery", 1.0, [[("DescribeRegions", 1, 3, 1.0), ("DescribeInstances", 5, 17, 1.0)]]),
        ("execution", 1.0, [[("RunInstances", 8, 40, 1.0)]]),
        ("persistence", 0.5, [[("AuthorizeSecurityGroupIngress", 1, 3, 1.0)]]),
    ],
    "credential_stuffing": [
        ("initial_access", 1.0, [[("ConsoleLogin", 20, 90, 1.0)]]),
        ("credential_access", 1.0, [[("ListSecrets", 1, 2, 1.0), ("GetSecretValue", 3, 15, 1.0)]]),
        ("collection", 0.5, [[("GetObject", 10, 50, 1.0)]]),
    ],
}

CAMPAIGN_TYPES = list(CAMPAIGNS)

VICTIM_ROLES = {
    "ransomware": ["developer", "analyst", "admin"],
    "data_exfiltration": ["analyst", "developer"],
    "privilege_escalation": ["developer", "service"],
    "cryptojacking": ["developer", "service"],
    "credential_stuffing": ["developer", "analyst", "admin"],
}


@dataclass
class Principal:
    name: str
    role: str
    ips: list[str]
    ua: str
    regions: list[str]
    tz: int
    rate: float
    apis: dict[str, float]
    schedule: tuple[int, int] | None = None
    always_on: bool = False


@dataclass
class Campaign:
    id: str
    type: str
    victim: str
    start: pd.Timestamp
    end: pd.Timestamp
    stealth: float
    attacker_ips: list[str]
    stages: list[tuple[str, pd.Timestamp]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "type": self.type, "victim": self.victim,
            "start": self.start.isoformat(), "end": self.end.isoformat(),
            "stealth": round(self.stealth, 3), "attacker_ips": self.attacker_ips,
            "stages": [{"tactic": t, "start": ts.isoformat()} for t, ts in self.stages],
        }


@dataclass
class Telemetry:
    events: pd.DataFrame
    principals: dict[str, Principal]
    campaigns: list[Campaign]
    threat_intel: set[str]
    train_end: pd.Timestamp


def _ip(rng, prefix: str) -> str:
    parts = prefix.split(".")
    while len(parts) < 4:
        parts.append(str(rng.integers(1, 255)))
    return ".".join(parts)


def _make_principals(rng, n_dev: int, n_analyst: int, n_admin: int) -> dict[str, Principal]:
    first = ["alex", "sam", "jordan", "maya", "omar", "lina", "noah", "sara", "yusuf", "chen", "priya", "leo",
             "fatima", "ivan", "zoe", "ali", "nora", "eli", "hana", "max", "rana", "tom", "ines", "kai", "dana",
             "ravi", "mila", "amir", "lea", "ben", "aya", "luca"]
    names = rng.permutation(first)
    corp_ips = [_ip(rng, "203.0.113") for _ in range(3)]
    people = {}
    i = 0
    for role, count in (("developer", n_dev), ("analyst", n_analyst), ("admin", n_admin)):
        for _ in range(count):
            name = f"{names[i % len(names)]}.{role[:3]}{i // len(names) or ''}"
            i += 1
            weights = {k: v * rng.uniform(0.6, 1.4) for k, v in ROLE_APIS[role].items()}
            people[name] = Principal(
                name=name, role=role,
                ips=[rng.choice(corp_ips), _ip(rng, f"198.51.{rng.integers(0, 255)}")],
                ua=str(rng.choice(HUMAN_UAS)),
                regions=["us-east-1"] if rng.random() < 0.7 else HOME_REGIONS,
                tz=int(rng.choice([0, 0, 0, -4, 3, 4])),
                rate=float(rng.uniform(8, 30)),
                apis=weights,
            )
    for name, apis, rate, schedule, ua in SERVICE_ACCOUNTS:
        people[name] = Principal(
            name=name, role="service", ips=[_ip(rng, "10.20.0")], ua=ua, regions=HOME_REGIONS, tz=0,
            rate=rate, apis=apis, schedule=schedule, always_on=schedule is None,
        )
    return people


def _activity(p: Principal, hours: np.ndarray) -> np.ndarray:
    local = hours + p.tz
    hod = local % 24
    dow = (local // 24) % 7
    if p.always_on:
        return np.full(hours.shape, 1.0)
    if p.schedule:
        a, b = p.schedule
        return ((hod >= a) & (hod < b)).astype(float)
    act = np.where((hod >= 9) & (hod < 18), 1.0, np.where((hod == 8) | ((hod >= 18) & (hod < 21)), 0.3, 0.015))
    act = np.where(hod == 12, 0.6, act)
    return np.where(dow >= 5, act * 0.08, act)


def _bytes(rng, api: str, n: int, scale: float = 1.0) -> np.ndarray:
    if api in ("GetObject", "PutObject", "CopyObject"):
        return (rng.lognormal(12.5, 1.4, n) * scale).astype(np.int64)
    return np.zeros(n, dtype=np.int64)


def _rows(rng, p: Principal, api: str, times, ip=None, ua=None, region=None, error="", scale=1.0, **gt) -> list[dict]:
    times = list(times)
    sizes = _bytes(rng, api, len(times), scale)
    out = []
    for t, b in zip(times, sizes):
        out.append({
            "ts": t, "principal": p.name, "role": p.role,
            "src_ip": ip or p.ips[0], "user_agent": ua or p.ua,
            "region": region or p.regions[0], "service": APIS[api][0], "api": api,
            "resource": str(rng.choice(BUCKETS)) if APIS[api][0] == "s3" else "",
            "bytes": int(b), "error": error, **gt,
        })
    return out


def _benign(rng, people: dict[str, Principal], days: int) -> pd.DataFrame:
    hours = np.arange(days * 24)
    frames = []
    for p in people.values():
        lam = p.rate * _activity(p, hours) * rng.lognormal(0, 0.35, hours.shape)
        counts = rng.poisson(lam)
        n = int(counts.sum())
        if n == 0:
            continue
        hour_of = np.repeat(hours, counts)
        ts = START + pd.to_timedelta(hour_of * 3600 + rng.uniform(0, 3600, n), unit="s")
        apis = list(p.apis)
        w = np.array([p.apis[a] for a in apis])
        chosen = rng.choice(apis, size=n, p=w / w.sum())
        ip_idx = (rng.random(n) < 0.18).astype(int) if len(p.ips) > 1 else np.zeros(n, int)
        df = pd.DataFrame({
            "ts": ts, "principal": p.name, "role": p.role,
            "src_ip": np.array(p.ips)[ip_idx], "user_agent": p.ua,
            "region": rng.choice(p.regions, size=n), "service": [APIS[a][0] for a in chosen], "api": chosen,
        })
        df["resource"] = np.where(df["service"] == "s3", rng.choice(BUCKETS, size=n), "")
        size = rng.lognormal(12.5, 1.4, n) * (60 if p.name == "svc-backup" else 1)
        df["bytes"] = np.where(np.isin(chosen, ["GetObject", "PutObject", "CopyObject"]), size, 0).astype(np.int64)
        df["error"] = np.where(rng.random(n) < 0.008, "AccessDenied", "")
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["gt_label"] = 0
    df["gt_campaign"] = ""
    df["gt_type"] = "benign"
    df["gt_stage"] = ""
    df["gt_scenario"] = "baseline"
    return df


def _work_time(rng, p: Principal, day: int) -> pd.Timestamp:
    hour = rng.uniform(9.5, 17) - p.tz
    return START + pd.Timedelta(days=day, hours=hour)


def _lookalikes(rng, people: dict[str, Principal], days: int, travel_ips: list[str]) -> list[dict]:
    """Benign activity that resembles attacks. This is what makes the detection problem hard."""
    rows: list[dict] = []
    humans = [p for p in people.values() if p.role != "service"]
    admins = [p for p in humans if p.role == "admin"]
    analysts = [p for p in humans if p.role == "analyst"]
    gt = {"gt_label": 0, "gt_campaign": "", "gt_type": "benign", "gt_stage": ""}
    sec = lambda n, span: pd.to_timedelta(np.sort(rng.uniform(0, span, n)), unit="s")

    for day in range(days):
        if day % 7 >= 5:
            continue
        for _ in range(rng.poisson(0.5)):
            p = rng.choice(humans)
            t0 = _work_time(rng, p, day)
            ip = travel_ips[rng.integers(len(travel_ips))]
            ua = str(rng.choice(HUMAN_UAS))
            rows += _rows(rng, p, "ConsoleLogin", [t0], ip=ip, ua=ua, **gt, gt_scenario="travel_login")
            apis = list(p.apis)
            w = np.array([p.apis[a] for a in apis])
            for api in rng.choice(apis, size=rng.integers(10, 40), p=w / w.sum()):
                rows += _rows(rng, p, api, [t0 + pd.Timedelta(seconds=rng.uniform(30, 7200))], ip=ip, ua=ua,
                              **gt, gt_scenario="travel_login")
        for _ in range(rng.poisson(0.35)):
            p = rng.choice(admins)
            t0 = _work_time(rng, p, day)
            seq = ["CreateUser", "CreateLoginProfile", "AttachUserPolicy", "AttachUserPolicy", "CreateAccessKey"]
            for api, dt in zip(seq, sec(len(seq), 600)):
                rows += _rows(rng, p, api, [t0 + dt], **gt, gt_scenario="admin_onboarding")
        for _ in range(rng.poisson(0.2)):
            p = rng.choice(admins)
            t0 = _work_time(rng, p, day)
            seq = ["GetAccountAuthorizationDetails"] + ["ListUsers"] * 5 + ["ListRoles"] * 5 + ["DescribeTrails"] + ["GetBucketPolicy"] * 8
            for api, dt in zip(seq, sec(len(seq), 1800)):
                rows += _rows(rng, p, api, [t0 + dt], **gt, gt_scenario="security_audit")
        for _ in range(rng.poisson(0.4)):
            p = rng.choice(analysts)
            t0 = _work_time(rng, p, day)
            n = int(rng.integers(100, 350))
            rows += _rows(rng, p, "GetObject", t0 + sec(n, 1800), scale=8, **gt, gt_scenario="bulk_export")
        for _ in range(rng.poisson(1.0)):
            p = rng.choice(humans)
            t0 = _work_time(rng, p, day)
            n = int(rng.integers(2, 6))
            rows += _rows(rng, p, "ConsoleLogin", t0 + sec(n, 120), error="FailedAuthentication", **gt,
                          gt_scenario="failed_logins")
            rows += _rows(rng, p, "ConsoleLogin", [t0 + pd.Timedelta(seconds=150)], **gt, gt_scenario="failed_logins")
        if rng.random() < 0.15:
            p = people["svc-ci-deployer"]
            t0 = START + pd.Timedelta(days=day, hours=rng.uniform(0, 24))
            region = str(rng.choice(RARE_REGIONS))
            n = int(rng.integers(3, 10))
            rows += _rows(rng, p, "DescribeInstances", t0 + sec(n, 300), region=region, **gt, gt_scenario="region_rollout")
            rows += _rows(rng, p, "RunInstances", t0 + pd.Timedelta(minutes=6) + sec(n, 600), region=region, **gt,
                          gt_scenario="region_rollout")
    return rows


def _campaign(rng, cid: str, ctype: str, victim: Principal, start: pd.Timestamp,
              attacker_pool: list[str]) -> tuple[Campaign, list[dict]]:
    stealth = float(rng.beta(2, 3))
    n_ips = 1 + int(rng.random() < 0.3)
    ips = [attacker_pool[i] for i in rng.choice(len(attacker_pool), n_ips, replace=False)]
    ua = victim.ua if rng.random() < stealth else str(rng.choice(ATTACKER_UAS))
    camp = Campaign(cid, ctype, victim.name, start, start, stealth, ips)
    rows: list[dict] = []
    t = start
    scale = 1 - 0.7 * stealth
    for tactic, p_stage, alternatives in CAMPAIGNS[ctype]:
        if rng.random() > p_stage:
            continue
        steps = alternatives[rng.integers(len(alternatives))]
        camp.stages.append((tactic, t))
        stage_len = rng.uniform(120, 1200) * (1 + 5 * stealth)
        gt = {"gt_label": 1, "gt_campaign": cid, "gt_type": ctype, "gt_stage": tactic, "gt_scenario": ctype}
        for api, lo, hi, p_step in steps:
            if rng.random() > p_step:
                continue
            n = max(1, int(round(rng.integers(lo, hi + 1) * (scale if hi > 3 else 1))))
            times = t + pd.to_timedelta(np.sort(rng.uniform(0, stage_len, n)), unit="s")
            if ctype == "credential_stuffing" and api == "ConsoleLogin":
                spray_ips = ips + [_ip(rng, f"{rng.integers(30, 220)}.{rng.integers(0, 255)}") for _ in range(rng.integers(2, 8))]
                for i, ts in enumerate(times):
                    rows += _rows(rng, victim, api, [ts], ip=str(rng.choice(spray_ips)), ua=ua,
                                  error="FailedAuthentication", **gt)
                rows += _rows(rng, victim, api, [times[-1] + pd.Timedelta(seconds=30)], ip=ips[0], ua=ua, **gt)
                continue
            if api == "RunInstances" or (ctype == "cryptojacking" and api == "DescribeInstances"):
                regions = rng.choice(RARE_REGIONS, size=rng.integers(2, 6), replace=False)
                for ts in times:
                    err = "Client.InstanceLimitExceeded" if rng.random() < 0.25 else ""
                    rows += _rows(rng, victim, api, [ts], ip=str(rng.choice(ips)), ua=ua, region=str(rng.choice(regions)),
                                  error=err, **gt)
                continue
            err = "AccessDenied" if tactic == "discovery" and rng.random() < 0.3 else ""
            big = 4 if api == "GetObject" and ctype == "data_exfiltration" else 1
            for ts in times:
                rows += _rows(rng, victim, api, [ts], ip=str(rng.choice(ips)), ua=ua, error=err, scale=big, **gt)
        t = t + pd.Timedelta(seconds=stage_len + rng.uniform(60, 1800) * (1 + 5 * stealth))
    camp.end = max(r["ts"] for r in rows)
    return camp, rows


def generate(seed: int = 0, days: int = 7, n_campaigns: int = 8, train_days: int = 2,
             n_dev: int = 18, n_analyst: int = 8, n_admin: int = 4) -> Telemetry:
    rng = np.random.default_rng(seed)
    people = _make_principals(rng, n_dev, n_analyst, n_admin)
    attacker_pool = [_ip(rng, p) for p in ("185.220.101", "45.142.212", "193.32.162", "91.219.236", "5.188.206",
                                           "103.75.190", "179.43.128", "37.120.198") for _ in range(2)]
    travel_ips = [_ip(rng, f"{rng.integers(60, 200)}.{rng.integers(0, 255)}") for _ in range(12)]

    events = _benign(rng, people, days)
    extra = _lookalikes(rng, people, days, travel_ips)

    campaigns = []
    train_end = START + pd.Timedelta(days=train_days)
    for i in range(n_campaigns):
        ctype = CAMPAIGN_TYPES[i % len(CAMPAIGN_TYPES)] if i < len(CAMPAIGN_TYPES) else str(rng.choice(CAMPAIGN_TYPES))
        roles = VICTIM_ROLES[ctype]
        pool = [p for p in people.values() if p.role in roles and p.name != "svc-backup"]
        victim = pool[rng.integers(len(pool))]
        start = train_end + pd.Timedelta(hours=float(rng.uniform(2, (days - train_days) * 24 - 10)))
        camp, rows = _campaign(rng, f"C{i + 1:02d}", ctype, victim, start, attacker_pool)
        campaigns.append(camp)
        extra += rows

    if extra:
        events = pd.concat([events, pd.DataFrame(extra)], ignore_index=True)
    events["ts"] = pd.to_datetime(events["ts"], utc=True)
    end = START + pd.Timedelta(days=days)
    events = events[events["ts"] < end].sort_values("ts", kind="stable").reset_index(drop=True)
    events.insert(0, "event_id", np.arange(len(events)))

    # a partial, slightly noisy intel feed: half the attacker infrastructure plus two innocent travel IPs
    intel = {ip for ip in attacker_pool if rng.random() < 0.5} | {str(ip) for ip in rng.choice(travel_ips, 2, replace=False)}
    return Telemetry(events, people, campaigns, intel, train_end)
