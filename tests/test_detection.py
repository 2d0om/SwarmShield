import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from swarmshield import features


def test_features_are_causal(tel):
    """Features of an event must not change when later events arrive."""
    ev = tel.events
    k = len(ev) // 2
    full = features.build(ev, tel.threat_intel).iloc[:k]
    prefix = features.build(ev.iloc[:k], tel.threat_intel)
    pd.testing.assert_frame_equal(full, prefix, check_exact=False, rtol=1e-9)


def test_alert_rate_matches_budget(scored, small_cfg):
    live_benign = scored[~scored["in_baseline"] & (scored["gt_label"] == 0)]
    assert live_benign["alert"].mean() < 3 * small_cfg.target_fpr


def test_fused_detector_ranks_attacks(scored):
    live = scored[~scored["in_baseline"]]
    assert average_precision_score(live["gt_label"], live["score"]) > 0.5


def test_most_campaigns_raise_an_alert(scored, tel):
    hit = [scored.loc[scored["gt_campaign"] == c.id, "alert"].any() for c in tel.campaigns]
    assert np.mean(hit) >= 0.8


def test_surprise_is_monotone_in_score(scored):
    s = scored.sort_values("score")
    assert (np.diff(s["surprise"].to_numpy()) >= -1e-6).all()
