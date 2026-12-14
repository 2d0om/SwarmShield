import pytest

from swarmshield import pipeline, telemetry


@pytest.fixture(scope="session")
def small_cfg():
    return pipeline.Config(seed=11, days=5, campaigns=5)


@pytest.fixture(scope="session")
def tel(small_cfg):
    return telemetry.generate(seed=small_cfg.seed, days=small_cfg.days, n_campaigns=small_cfg.campaigns)


@pytest.fixture(scope="session")
def scored(tel, small_cfg):
    return pipeline.detect(tel, small_cfg)


@pytest.fixture(scope="session")
def model(small_cfg):
    return pipeline.train_attack_path(seeds=[1000, 1001, 1002], cfg=small_cfg)
