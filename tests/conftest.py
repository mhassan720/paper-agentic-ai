import pytest

from hiervulex.config import Config


@pytest.fixture(scope="session")
def cfg() -> Config:
    """The shipped configuration. Its paths are empty, so no test can reach a dataset."""
    return Config.load()


@pytest.fixture(scope="session")
def params(cfg):
    return cfg.params
