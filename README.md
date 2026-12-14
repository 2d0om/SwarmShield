# SwarmShield

Multi-agent detection and response for cloud audit logs. SwarmShield watches CloudTrail-style
activity, raises calibrated anomaly alerts, stitches them into incidents, reasons about where each
attack sits in the MITRE ATT&CK kill chain, forecasts the attacker's next move and runs a
guard-railed response playbook. Every number below comes from a reproducible benchmark on
held-out simulated environments.

Started as an entry for GITEX Global 2025 (AI Startup Challenge, Track 2: AI-powered SIEM analyst).

![Incident queue](docs/dashboard.png)

## How it works

```mermaid
flowchart LR
    T[Telemetry simulator<br/>34 identities, labelled campaigns] --> F[Causal features<br/>15-min windows, novelty]
    F --> D[Detector agent<br/>iForest + UEBA + rules<br/>Fisher fusion]
    D -->|alerts| A[Attack-path agent<br/>kill-chain Markov models<br/>two-stage triage]
    A -->|incidents| R[Responder agent<br/>playbooks + guardrail]
    R --> N[Analyst agent<br/>Gemini or template]
    N --> UI[Dashboard]
    N --> M[MCP server]
```

**Telemetry.** `swarmshield/telemetry.py` generates a week of audit events for developers,
analysts, admins and service accounts, each with their own API mix, IPs, user agents, regions and
working hours. On top of normal activity it schedules benign look-alikes that a naive detector
confuses with attacks (admin onboarding that attaches policies and creates keys, security audits,
nightly 500-calls/hour backups, bulk exports, travel logins, region rollouts). It then injects
multi-stage campaigns: ransomware, data exfiltration, privilege escalation with persistence,
cryptojacking and credential stuffing. Each campaign has a random stealth level that slows it down,
shrinks it and makes it mimic the victim's user agent. Every event carries ground-truth columns that
only the evaluation reads.

**Detector agent.** Features are strictly causal; a test checks that an event's features never
change when later events arrive. Three detectors look at different evidence:

* Isolation Forest over the behavioural features (call rate, API diversity, error and destructive
  bursts, bytes moved, IP sharing).
* An identity baseline (UEBA): how new the IP, user agent and region are for this identity, plus how
  rare the API and hour are.
* Signature rules: per-API risk priors from an ATT&CK-mapped catalogue, burst rules and a partial,
  noisy threat-intel feed.

Each raw score becomes an empirical p-value against the environment's own two-day baseline. The
p-values are combined with Fisher's method, and the alert threshold is set for a target
false-positive rate (0.2% by default) instead of being a hand-tuned constant.

**Attack-path agent.** Alerts from one identity are chained into incidents. Each incident's tactic
sequence is scored under a first-order Markov chain per campaign type, plus a benign chain learned
from false-positive incidents. Because alerts only show part of an attack, the scoring table
also counts skipped stages with a decaying weight. A separate strict table forecasts the next
tactic. Whether an incident is malicious is decided by a second-stage logistic model over
incident evidence plus the chain's cross-fitted log-likelihood ratio.

**Responder agent.** Risk combines confidence, the most severe tactic reached, the asset's role and
threat-intel hits. Each campaign type maps to a playbook (revoke sessions, block IPs, re-enable
versioning, detach policies, stop rogue instances and so on). A guardrail decides what may run
unattended: reversible containment runs automatically, disruptive steps need analyst approval unless
the incident is critical with 90% or more confidence, service accounts always need approval, and
corporate ranges are never blocked. All actions are dry runs.

**Analyst agent.** With `GEMINI_API_KEY` set, the top incidents are summarised by Gemini from
structured facts only. Without it, or on any API error, a deterministic template keeps runs
reproducible offline.

## Results

Reproduce with `python -m swarmshield eval`, which takes about 30 seconds. The attack-path model is
trained on seeds 1000–1007. Its two hyperparameters were picked on dev seeds 200–204, and the
numbers below are from test seeds 100–104, which share no identities, campaigns or IPs with either.

Held-out seeds 100–104 (5 environments, 7 days, 8 campaigns each). Target false-positive rate 0.2%. Mean ± std across seeds, in %.

**Detection (event level and campaign level)**

| Detector | PR-AUC | ROC-AUC | Event recall | Event FPR | Campaigns detected | Detected before objective | Median time to detect (min) |
|---|---|---|---|---|---|---|---|
| Isolation Forest | 63.8 ± 3.9 | 95.4 ± 2.0 | 59.3 ± 7.7 | 0.5 ± 0.1 | 100.0 ± 0.0 | 90.0 ± 9.4 | 34.8 ± 24.1 |
| Identity baseline (UEBA) | 27.7 ± 8.7 | 84.7 ± 4.8 | 5.2 ± 1.6 | 0.0 ± 0.0 | 87.5 ± 11.2 | 72.5 ± 16.6 | 47.4 ± 21.6 |
| Signature rules | 65.5 ± 16.6 | 87.4 ± 7.7 | 61.3 ± 16.3 | 0.2 ± 0.1 | 85.0 ± 5.0 | 72.5 ± 12.2 | 39.2 ± 26.8 |
| **Fused (Fisher)** | 75.1 ± 12.3 | 95.9 ± 2.6 | 59.6 ± 8.5 | 0.2 ± 0.0 | 100.0 ± 0.0 | 97.5 ± 5.0 | 20.1 ± 13.9 |

**Incident triage (attack-path agent)**

16.8 ± 5.1 alerts are grouped into each incident on average. Campaign type accuracy on malicious incidents: 82.1 ± 11.5. Precision of the critical/high queue: 92.4 ± 6.6.

| Triage model | ROC-AUC | Precision | Recall |
|---|---|---|---|
| Kill-chain posterior only | 97.1 ± 3.3 | 79.6 ± 12.6 | 96.1 ± 4.8 |
| **Two-stage (chain + incident evidence)** | 99.5 ± 0.9 | 92.4 ± 6.6 | 91.7 ± 10.5 |

**Next-tactic forecast**

| Model | Top-1 | Top-3 |
|---|---|---|
| Most frequent tactic | 22.0 ± 5.0 | – |
| Single Markov chain (all attacks pooled) | 60.4 ± 5.4 | 81.2 ± 4.1 |
| **Campaign-conditioned kill chain** | 64.7 ± 6.4 | 92.5 ± 5.0 |

Takeaways:

* **Fusion helps.** No single detector catches every campaign before its objective. The Fisher
  combination catches 100% of campaigns, 97.5% of them before encryption, exfiltration or
  persistence, and cuts the median time to detect from 35 to 20 minutes compared with Isolation Forest alone.
* **Incident context matters.** The kill-chain posterior alone already ranks incidents well, but
  adding incident evidence lifts queue precision from about 80% to about 92%. Analysts see far
  fewer false incidents for a small loss in recall.
* **Conditioning on the campaign helps forecasting.** Conditioning on the inferred campaign type
  beats a single pooled chain and is three times better than guessing the most common tactic.

![Evaluation tab](docs/evaluation.png)

## Quick start

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

On first launch the dashboard simulates an environment and trains the attack-path model, which
takes about 15 seconds. From the sidebar you can generate new environments, change the number of
campaigns or the alert budget, approve or reject pending response actions, and rerun the benchmark.

Command line:

```bash
python -m swarmshield run --seed 7 --campaigns 8   # writes output/run/
python -m swarmshield eval --seeds 5               # writes output/eval.json and eval.md
python -m swarmshield mcp                          # MCP server over stdio
python -m pytest -q
```

For Gemini summaries, copy `.env.example` to `.env`, add a key and pass `--llm` (or use the toggle in
the dashboard). The model defaults to `gemini-2.5-flash` and can be changed with
`SWARMSHIELD_LLM_MODEL`.

### MCP tools

`python -m swarmshield mcp` exposes the incident queue to any MCP client (desktop assistants, IDEs, other
agents) through these tools: `list_incidents`, `get_incident`, `query_events`, `decide_action` (records an
approval or rejection, the same as the dashboard) and `run_simulation`.

## Project layout

```
swarmshield/
  telemetry.py     simulated audit logs with labelled campaigns
  catalog.py       API -> ATT&CK tactic and risk knowledge base
  features.py      causal per-event features
  detector.py      iForest, UEBA and rules, Fisher fusion, FPR-calibrated threshold
  attack_path.py   incidents, kill-chain models, forecasting, triage
  responder.py     risk, playbooks, guardrail
  analyst.py       Gemini or template summaries
  pipeline.py      end-to-end run and training
  evaluate.py      multi-seed benchmark and ablations
  mcp_server.py    MCP tools
dashboard.py       Streamlit console
tests/             unit and end-to-end tests
```

## Limitations

* All data is simulated. The simulator is designed to be hard (stealthy campaigns, benign
  look-alikes, a noisy intel feed), but results on real CloudTrail will differ. The pipeline only
  needs the event columns listed in `pipeline.save`, so pointing it at real logs is mainly an
  ingestion task.
* Each test seed has 8 campaigns, so incident-level metrics move in coarse steps and the standard
  deviations are wide. Use more seeds for tighter estimates.
* An incident's ground-truth label is a majority vote over its events, so incidents that mix benign
  and malicious activity are scored with that simplification.
* Gemini summaries are not evaluated; the template path is what the tests cover.
