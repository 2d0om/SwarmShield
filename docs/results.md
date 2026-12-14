Held-out seeds 100-104 (5 environments, 7 days, 8 campaigns each). Target false-positive rate 0.2%. Mean ± std across seeds, in %.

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
| Most frequent tactic | 22.0 ± 5.0 | n/a |
| Single Markov chain (all attacks pooled) | 60.4 ± 5.4 | 81.2 ± 4.1 |
| **Campaign-conditioned kill chain** | 64.7 ± 6.4 | 92.5 ± 5.0 |
