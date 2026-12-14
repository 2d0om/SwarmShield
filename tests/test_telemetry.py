import pandas as pd

from swarmshield import telemetry


def test_same_seed_same_world():
    a = telemetry.generate(seed=3, days=4, n_campaigns=3)
    b = telemetry.generate(seed=3, days=4, n_campaigns=3)
    pd.testing.assert_frame_equal(a.events, b.events)


def test_attacks_only_after_baseline(tel):
    attacks = tel.events[tel.events["gt_label"] == 1]
    assert len(attacks) > 0
    assert attacks["ts"].min() >= tel.train_end


def test_every_campaign_is_labelled(tel):
    for c in tel.campaigns:
        ev = tel.events[tel.events["gt_campaign"] == c.id]
        assert len(ev) > 0
        assert set(ev["gt_stage"]) == {t for t, _ in c.stages}
        assert (ev["principal"] == c.victim).all()


def test_events_sorted_with_unique_ids(tel):
    assert tel.events["ts"].is_monotonic_increasing
    assert tel.events["event_id"].is_unique
